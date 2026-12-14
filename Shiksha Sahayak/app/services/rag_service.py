"""Fail-closed retrieval for uploaded study notes."""

import hashlib
import logging
import re

from app.services.vector_store_service import VectorStoreService

logger = logging.getLogger(__name__)
DOCUMENT_INTENT = re.compile(
    r"\b(pdf|uploaded|upload|document|notes|resume|page|chapter|"
    r"according to (?:the )?(?:file|document|notes)|in (?:the )?(?:file|document|pdf)|"
    r"from (?:the )?(?:file|document|pdf|notes)|this document|these notes)\b",
    re.IGNORECASE,
)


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

    def retrieve(self, user_query: str, k: int = 3):
        if not self.vector_db:
            return []
        docs = self.vector_db.similarity_search(query=user_query, k=k, min_score=0.075)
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
