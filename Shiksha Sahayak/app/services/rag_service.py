"""Fail-closed retrieval for uploaded study notes."""

import hashlib
import logging
import re
from types import SimpleNamespace

from app.services.vector_store_service import VectorStoreService

logger = logging.getLogger(__name__)
DOCUMENT_INTENT = re.compile(
    r"\\b(pdf|uploaded|upload|document|notes|resume|page|chapter|"
    r"according to (?:the )?(?:file|document|notes)|in (?:the )?(?:file|document|pdf)|"
    r"from (?:the )?(?:file|document|pdf|notes)|this document|these notes)\\b",
    re.IGNORECASE,
)
DOCUMENT_OVERVIEW_INTENT = re.compile(
    r"\\b(?:about what\\b|"
    r"what(?:'s| is) (?:this|the) (?:pdf|document|file|notes?) about\\s*[?.!]*$|"
    r"what\\b.{0,48}\\b(?:pdf|document|file|notes?)\\b.{0,24}\\b"
    r"(?:about|cover|covers|contain|contains|discuss|discusses)\\s*[?.!]*$|"
    r"explain\\b.{0,24}\\b(?:about\\b.{0,12})?(?:pdf|document|file|notes?)\\s*[?.!]*$|"
    r"summar(?:y|ize|ise)\\b|overview\\b|main (?:topic|subject)\\b|describe (?:this|the) "
    r"(?:pdf|document|file|notes?)\\b)",
    re.IGNORECASE,
)
MAX_OVERVIEW_CHUNKS = 8
# Remove question scaffolding so fallback retrieval ranks document concepts,
# not generic words such as "what", "tell", or "according".
RETRIEVAL_STOP_WORDS = {
    "a", "about", "according", "an", "and", "are", "as", "at", "be", "brief",
    "can", "could", "describe", "did", "do", "does", "explain", "find", "for",
    "from", "give", "in", "is", "it", "me", "of", "on", "or", "please", "say",
    "should", "summarise", "summarize", "tell", "that", "the", "their", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with", "would",
}


class RAGService:
    """Retrieves document excerpts and returns stable, verifiable chunk IDs."""

    REFUSAL = "I couldn't verify an answer from the uploaded document. Please check that the relevant information is present in the document."

    def __init__(self, vector_db=None, redis_client=None, session_id=None):
        self.vector_service = VectorStoreService(
            redis_client=redis_client, session_id=session_id
        )
        self.vector_db = vector_db or self.vector_service.load_existing_db()
        self.active_document_name = getattr(self.vector_db, "document_name", None)

    def update_vector_db(self, vector_db):
        self.vector_db = vector_db
        self.active_document_name = getattr(vector_db, "document_name", None)

    @staticmethod
    def is_document_query(user_query: str) -> bool:
        return bool(DOCUMENT_INTENT.search(user_query or ""))

    @staticmethod
    def is_document_overview_query(user_query: str) -> bool:
        return bool(DOCUMENT_OVERVIEW_INTENT.search(user_query or ""))

    def _overview_documents(self):
        """Select representative stored chunks for a whole-document summary."""
        documents = getattr(self.vector_db, "documents", None) or []
        valid = [
            item for item in documents
            if isinstance(item, dict) and str(item.get("page_content", "")).strip()
        ]
        if len(valid) <= MAX_OVERVIEW_CHUNKS:
            selected = valid
        else:
            indexes = [
                round(index * (len(valid) - 1) / (MAX_OVERVIEW_CHUNKS - 1))
                for index in range(MAX_OVERVIEW_CHUNKS)
            ]
            selected = [valid[index] for index in dict.fromkeys(indexes)]
        return [
            SimpleNamespace(
                page_content=item.get("page_content", ""),
                metadata=item.get("metadata", {}),
            )
            for item in selected
        ]

    @staticmethod
    def _query_terms(user_query: str):
        tokens = re.findall(r"[a-z0-9]+", (user_query or "").lower())
        return {
            token for token in tokens
            if len(token) > 2 and token not in RETRIEVAL_STOP_WORDS
        }

    def _lexical_fallback(self, user_query: str, k: int):
        """Recover relevant chunks when TF-IDF has no usable match.

        This searches only the active session's stored chunks. It does not
        introduce external context and returns nothing when no query concept
        appears in the document, preserving fail-closed behavior.
        """
        query_terms = self._query_terms(user_query)
        if not query_terms:
            return []

        documents = getattr(self.vector_db, "documents", None) or []
        ranked = []
        for index, item in enumerate(documents):
            if not isinstance(item, dict):
                continue
            content = str(item.get("page_content", "") or "")
            if not content.strip():
                continue
            content_terms = set(re.findall(r"[a-z0-9]+", content.lower()))
            matched = query_terms & content_terms
            if not matched:
                continue
            # Coverage rewards chunks containing a larger share of the
            # meaningful query concepts; overlap breaks ties deterministically.
            coverage = len(matched) / len(query_terms)
            score = coverage + (len(matched) / max(len(content_terms), 1)) * 0.01
            ranked.append((score, index, item, matched))

        ranked.sort(key=lambda entry: (-entry[0], entry[1]))
        results = []
        for score, _, item, _ in ranked[:max(1, k)]:
            results.append(SimpleNamespace(
                page_content=item.get("page_content", ""),
                metadata={**(item.get("metadata") or {}), "score": float(score),
                          "retrieval_method": "lexical_fallback"},
            ))
        if results:
            logger.info(
                "TF-IDF returned no matches; lexical fallback selected %d chunks.",
                len(results),
            )
        return results

    def retrieve(self, user_query: str, k: int = 3):
        if not self.vector_db:
            return []

        if self.is_document_overview_query(user_query):
            docs = self._overview_documents()
        else:
            docs = self.vector_db.similarity_search(
                query=user_query, k=k, min_score=0.075
            )
            if not docs:
                docs = self._lexical_fallback(user_query, k)

        results = []
        for doc in docs:
            metadata = dict(getattr(doc, "metadata", {}) or {})
            content = getattr(doc, "page_content", "")
            if not content.strip():
                continue
            page = metadata.get("page")
            parsed_page = int(page) if str(page).isdigit() else None
            if parsed_page is not None and parsed_page < 1:
                parsed_page = None
            source = metadata.get("source") or self.active_document_name
            stable = hashlib.sha256(
                f"{source or ''}|{page or ''}|{content}".encode("utf-8")
            ).hexdigest()[:16]
            results.append({
                "chunk_id": stable,
                "page": parsed_page,
                "source": source,
                "page_content": content,
                "score": float(metadata.get("score", 0.0)),
            })
        return results

    def get_answer(self, user_query: str):
        """Compatibility helper; new chat flow consumes retrieve() directly."""
        chunks = self.retrieve(user_query)
        if not chunks:
            return None
        context = "\\n\\n".join(
            f"[{item['chunk_id']}] {item['page_content']}" for item in chunks
        )
        return (
            "Answer only from this uploaded-document context. If insufficient, say so.\\n"
            f"{context}\\nQuestion: {user_query}"
        )
