"""Fail-closed retrieval for uploaded study notes."""

import hashlib
import logging
import re
import time
from types import SimpleNamespace

from app.services.vector_store_service import VectorStoreService

logger = logging.getLogger(__name__)
DOCUMENT_INTENT = re.compile(
    r"\b(pdf|uploaded|upload|document|notes|resume|page|chapter|"
    r"according to (?:the )?(?:file|document|notes)|in (?:the )?(?:file|document|pdf)|"
    r"from (?:the )?(?:file|document|pdf|notes)|this document|these notes)\b",
    re.IGNORECASE,
)
DOCUMENT_OVERVIEW_INTENT = re.compile(
    r"\b(?:about what\b|"
    # A whole-document overview ends at the overview cue. Do not classify
    # targeted questions ("what does the PDF say about photosynthesis?")
    # as overviews: that would return every chunk and bypass relevance search.
    r"what(?:'s| is) (?:this|the) (?:pdf|document|file|notes?) about\s*[?.!]*$|"
    # Tolerate missing/garbled short words in casual overview questions such
    # as "what sithe pdf about" and "what this pdf about", but require the
    # query to end after the overview cue rather than a specific subject.
    r"what\b.{0,48}\b(?:pdf|document|file|notes?)\b.{0,24}\b"
    r"(?:about|cover|covers|contain|contains|discuss|discusses)\s*[?.!]*$|"
    r"explain\b.{0,24}\b(?:about\b.{0,12})?(?:pdf|document|file|notes?)\s*[?.!]*$|"
    r"summar(?:y|ize|ise)\b|overview\b|main (?:topic|subject)\b|describe (?:this|the) "
    r"(?:pdf|document|file|notes?)\b)",
    re.IGNORECASE,
)
MAX_OVERVIEW_CHUNKS = 8


class RAGService:
    """Retrieves document excerpts and returns stable, verifiable chunk IDs."""

    REFUSAL = "I couldn't verify an answer from the uploaded document. Please check that the relevant information is present in the document."

    def __init__(self, vector_db=None, redis_client=None, session_id=None):
        self.vector_service = VectorStoreService(
            redis_client=redis_client, session_id=session_id
        )
        load_started = time.perf_counter()
        self.vector_db = vector_db or self.vector_service.load_existing_db()
        index_load_ms = (time.perf_counter() - load_started) * 1000
        logger.info(
            "RAG index initialization completed [backend=%s] loaded=%s "
            "chunks=%d index_load_ms=%.2f",
            self.vector_service.backend,
            bool(self.vector_db),
            len(getattr(self.vector_db, "documents", []) or []),
            index_load_ms,
        )
        self.active_document_name = getattr(self.vector_db, "document_name", None)

    def update_vector_db(self, vector_db):
        self.vector_db = vector_db
        self.active_document_name = getattr(vector_db, "document_name", None)

    @staticmethod
    def is_document_query(user_query: str) -> bool:
        return bool(DOCUMENT_INTENT.search(user_query or ""))

    @staticmethod
    def is_document_overview_query(user_query: str) -> bool:
        """Recognize whole-document overview requests despite casual wording.

        Normalize punctuation/spacing first because browser chat queries often
        omit helper words (for example, "this pdf about what ?"). Keep targeted
        questions such as "what does the PDF say about SQL?" on normal retrieval.
        """
        query = re.sub(r"[^a-z0-9']+", " ", (user_query or "").lower())
        query = re.sub(r"\s+", " ", query).strip()
        if not query:
            return False

        document_term = r"(?:pdf|document|file|notes?)"
        overview_term = r"(?:about|cover|covers|contain|contains|discuss|discusses)"
        patterns = (
            rf"\b{overview_term}\s+what\s*$",
            rf"\bwhat\b.*\b{document_term}\b.*\b{overview_term}\s*$",
            rf"\b{document_term}\b.*\b{overview_term}\s+(?:what)?\s*$",
            rf"\b(?:summarize|summarise|summary|overview)\b",
            rf"\b(?:describe|explain)\b.*\b{document_term}\b\s*$",
            rf"\bexplain\b.*\babout\b.*\b{document_term}\b\s*$",
            rf"\b(?:tell|give)\s+me\b.*\b(?:about|overview|summary)\b.*\b{document_term}\b",
        )
        if any(re.search(pattern, query) for pattern in patterns):
            return True
        return bool(DOCUMENT_OVERVIEW_INTENT.search(query))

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
            # Sample across the complete document instead of only its first pages.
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

    def retrieve(self, user_query: str, k: int = 3, query_variants=None):
        if not self.vector_db:
            return []

        if self.is_document_overview_query(user_query):
            # A document-level overview has little lexical overlap with its
            # contents (e.g. "what is this PDF about?"). Use representative
            # chunks from the already-uploaded document, never outside context.
            docs = self._overview_documents()
        else:
            # Search the original wording plus LLM-generated retrieval variants.
            # Merge by source/page/content so repeated hits do not crowd out
            # distinct evidence passages.
            variants = [user_query]
            for variant in query_variants or []:
                cleaned = str(variant).strip()
                if cleaned and cleaned.casefold() != user_query.casefold():
                    variants.append(cleaned)
            merged = {}
            for variant in variants[:5]:
                # The vector-store backend owns candidate relevance filtering.
                # Do not tokenize or re-filter here: legacy/custom backends may
                # not expose private token helpers, and a second lexical gate
                # can discard useful paraphrase matches.
                for rank, doc in enumerate(self.vector_db.similarity_search(
                    query=variant, k=max(k, 3), min_score=0.01
                )):
                    metadata = dict(getattr(doc, "metadata", {}) or {})
                    identity = (
                        metadata.get("source"), metadata.get("page"),
                        getattr(doc, "page_content", ""),
                    )
                    score = 1.0 / (rank + 1)
                    if identity not in merged or score > merged[identity][0]:
                        merged[identity] = (score, doc)
            docs = [
                item[1] for item in sorted(
                    merged.values(), key=lambda item: item[0], reverse=True
                )[:k]
            ]

        results = []
        for doc in docs:
            metadata = dict(getattr(doc, "metadata", {}) or {})
            content = getattr(doc, "page_content", "")
            if not content.strip():
                continue
            page = metadata.get("page")
            parsed_page = int(page) if str(page).isdigit() else None
            if parsed_page is not None and parsed_page < 1:
                # Legacy indexes stored 0-based page numbers; omit invalid values
                # so RAGCitation(ge=1) does not fail without shifting 1-based pages.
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
