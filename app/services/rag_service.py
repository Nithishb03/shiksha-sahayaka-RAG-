"""Retrieval augmentation for uploaded study notes."""

import logging
from types import SimpleNamespace

from app.services.vector_store_service import VectorStoreService

logger = logging.getLogger(__name__)


class RAGService:
    """Loads the local vector store and builds context prompts for the LLM."""

    def __init__(self, vector_db=None):
        logger.info("Initializing RAG service")
        self.vector_service = VectorStoreService()
        self.vector_db = vector_db or self.vector_service.load_existing_db(
            collection_name="shiksha_notes"
        )
        self.active_document_name = getattr(self.vector_db, "document_name", None)

        if not self.vector_db:
            logger.info("Vector database not found yet. Upload a PDF to enable RAG.")

    def update_vector_db(self, vector_db):
        """Update the active vector DB and document metadata."""
        self.vector_db = vector_db
        self.active_document_name = getattr(vector_db, "document_name", None)
        logger.info("RAG active document updated to %s", self.active_document_name)

    def get_answer(self, user_query: str):
        """Return an augmented prompt for the active document."""
        if not self.vector_db:
            return None

        document_name = self.active_document_name or getattr(self.vector_db, "document_name", None)
        query_lower = user_query.lower()
        force_doc_context = any(
            keyword in query_lower
            for keyword in ["pdf", "notes", "document", "resume", "page", "text", "analyze", "analysis"]
        )

        retrieved_docs = self.vector_db.similarity_search(query=user_query, k=3, min_score=0.075)
        if not retrieved_docs and force_doc_context:
            logger.info(
                "No strong RAG chunks found for PDF-related query on %s; using top document chunks instead.",
                document_name,
            )
            retrieved_docs = self.vector_db.similarity_search(query=user_query, k=3, min_score=0.0)

        if not retrieved_docs and force_doc_context:
            retrieved_docs = [
                SimpleNamespace(
                    page_content=doc["page_content"],
                    metadata={**doc.get("metadata", {}), "score": 0.0},
                )
                for doc in self.vector_db.documents[:3]
                if doc.get("page_content")
            ]

        if not retrieved_docs:
            logger.info("No RAG chunks retrieved for query using active document %s; falling back to general LLM.", document_name)
            return None

        context_text = "\n\n---\n\n".join(
            doc.page_content for doc in retrieved_docs if doc.page_content
        )

        logger.info("Retrieved %d RAG chunks for active document %s", len(retrieved_docs), document_name)
        source_label = f"\n<active_document>{document_name}</active_document>" if document_name else ""
        return f"""
You are answering from the currently active uploaded document only.{source_label}

<context>
{context_text}
</context>

<student_query>
{user_query}
</student_query>

Answer the student using only the active document context. If the context does not contain enough information from the active document, say that the document does not provide enough information to answer the question.
Do not use information from any previously uploaded documents or from your own general knowledge.
"""
