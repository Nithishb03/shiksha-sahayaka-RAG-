"""Retrieval augmentation over Qdrant Cloud hybrid search results."""
import logging

from app.config import AppConfig
from app.services.vector_store_service import QdrantVectorStoreService

logger = logging.getLogger(__name__)


class RAGService:
    """Build a context prompt from structured Qdrant chunk dictionaries."""

    def __init__(self, vector_db=None):
        self.vector_service = QdrantVectorStoreService()
        self.vector_db = vector_db or self.vector_service.load_existing_db()
        self.active_document_name = getattr(self.vector_db, "document_name", None)
        if not self.vector_db:
            logger.info("Qdrant is not ready; PDF retrieval is unavailable.")

    def update_vector_db(self, vector_db):
        self.vector_db = vector_db
        self.active_document_name = getattr(vector_db, "document_name", None)

    def get_answer(self, user_query: str):
        if not self.vector_db:
            return None
        try:
            chunks = self.vector_db.similarity_search(
                query=user_query,
                k=4,
                min_score=AppConfig.RETRIEVAL_SCORE_THRESHOLD,
            )
        except Exception:
            logger.exception("Qdrant retrieval failed")
            return None
        if not chunks:
            return None

        context_parts = []
        for chunk in chunks:
            source = chunk.get("source_name") or "uploaded document"
            page = chunk.get("page_number") or "?"
            context_parts.append(
                f"[Source: {source}, page {page}]\n{chunk.get('text', '')}"
            )
        context_text = "\n\n---\n\n".join(context_parts)
        return f"""
You are answering using the retrieved study-document context below.

<context>
{context_text}
</context>

<student_query>
{user_query}
</student_query>

Answer using the supplied context. If it does not contain enough information, clearly say so. Do not invent document details.
"""
