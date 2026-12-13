"""Fail-closed retrieval and post-generation citation verification."""
import logging

from app.config import AppConfig
from app.schemas.answer import Citation, RAGAnswer

logger = logging.getLogger(__name__)

REFUSAL_TEXT = (
    "I couldn't find enough supporting information in your uploaded documents "
    "to answer that question reliably. Please upload relevant notes or ask a "
    "question covered by the documents."
)


class RAGService:
    def __init__(self, vector_db=None, vector_service=None):
        from app.services.vector_store_service import WeaviateVectorStoreService

        self.vector_service = vector_service or WeaviateVectorStoreService()
        self.vector_db = vector_db or self.vector_service.load_existing_db()
        self.active_document_name = getattr(self.vector_db, "document_name", None)

    def update_vector_db(self, vector_db):
        self.vector_db = vector_db
        self.vector_service = vector_db if hasattr(vector_db, "health_check") else self.vector_service
        self.active_document_name = getattr(vector_db, "document_name", None)

    @staticmethod
    def refusal(reason: str = "insufficient_evidence") -> RAGAnswer:
        return RAGAnswer(
            answer=REFUSAL_TEXT, citations=[], grounded=False,
            refusal_reason=reason, conflicting_sources=False,
        )

    @staticmethod
    def _verified_citations(answer: RAGAnswer, chunk_map: dict) -> list[Citation]:
        verified, seen = [], set()
        for citation in answer.citations:
            chunk = chunk_map.get(citation.chunk_id)
            if not chunk or citation.chunk_id in seen:
                continue
            quote = citation.quote.strip()
            source_text = str(chunk.get("text") or "")
            # PDF extraction may insert line breaks or repeated spaces inside a sentence.
            # Compare normalized whitespace while preserving the model's readable quote.
            def normalize(value):
                return " ".join(value.split())

            if not quote or normalize(quote) not in normalize(source_text):
                continue
            try:
                verified.append(Citation(
                    chunk_id=citation.chunk_id,
                    doc_id=str(chunk["doc_id"]),
                    source_name=str(chunk["source_name"]),
                    page_number=int(chunk["page_number"]),
                    quote=quote,
                ))
                seen.add(citation.chunk_id)
            except (KeyError, TypeError, ValueError):
                continue
        return verified

    def answer_query(self, user_query: str, llm_service, session_id: str | None = None):
        if not self.vector_db:
            return self.refusal("document_store_unavailable"), None
        try:
            retrieved = self.vector_db.similarity_search(
                query=user_query, k=4, min_score=AppConfig.RETRIEVAL_SCORE_THRESHOLD
            )
        except Exception as exc:
            logger.error("Document retrieval failed (%s)", type(exc).__name__)
            return self.refusal("retrieval_error"), None

        threshold = float(AppConfig.RETRIEVAL_SCORE_THRESHOLD)
        logger.info(
            "RAG retrieval completed: query_length=%d candidates=%d threshold=%.3f scores=%s",
            len(user_query), len(retrieved or []), threshold,
            [round(float(item.get("score", 0.0)), 4) for item in (retrieved or []) if isinstance(item, dict)],
        )
        chunks = []
        for chunk in retrieved or []:
            if not isinstance(chunk, dict) or not chunk.get("chunk_id") or not chunk.get("text"):
                continue
            try:
                score = float(chunk.get("score", 0.0))
            except (TypeError, ValueError):
                continue
            if score >= threshold:
                chunks.append(chunk)
        if not chunks:
            logger.warning("RAG refused: no retrieved chunks met score threshold %.3f", threshold)
            return self.refusal("insufficient_retrieval_score"), None

        chunk_map = {chunk["chunk_id"]: chunk for chunk in chunks}
        try:
            llm_result = llm_service.generate_rag(
                user_query=user_query, retrieved_chunks=chunks, session_id=session_id
            )
        except Exception as exc:
            logger.error("Structured RAG generation failed (%s)", type(exc).__name__)
            return self.refusal("generation_error"), None

        generated = getattr(llm_result, "rag_answer", None)
        if not isinstance(generated, RAGAnswer):
            return self.refusal("invalid_model_output"), llm_result
        logger.info(
            "RAG model result: grounded=%s model_citations=%d refusal_reason=%s retrieved_chunks=%d",
            generated.grounded, len(generated.citations), generated.refusal_reason, len(chunks),
        )
        if not generated.grounded:
            return self.refusal(generated.refusal_reason or "insufficient_evidence"), llm_result

        citations = self._verified_citations(generated, chunk_map)
        logger.info(
            "RAG citation verification: accepted=%d submitted=%d",
            len(citations), len(generated.citations),
        )
        if not citations:
            return self.refusal("no_valid_citations"), llm_result
        if generated.conflicting_sources and len(citations) < 2:
            return self.refusal("conflict_not_fully_cited"), llm_result
        return generated.model_copy(update={"citations": citations}), llm_result

    def get_answer(self, user_query: str):
        """Compatibility context formatter for the multimodal image path only."""
        if not self.vector_db:
            return None
        try:
            chunks = self.vector_db.similarity_search(
                query=user_query, k=4, min_score=AppConfig.RETRIEVAL_SCORE_THRESHOLD
            )
            chunks = [
                item for item in (chunks or [])
                if float(item.get("score", 0.0)) >= AppConfig.RETRIEVAL_SCORE_THRESHOLD
            ]
        except Exception:
            logger.exception("Image-context retrieval failed")
            return None
        if not chunks:
            return None
        return "\n\n".join(
            f"[{item.get('chunk_id')}] (source: {item.get('source_name')}, "
            f"page: {item.get('page_number')})\n{item.get('text', '')}"
            for item in chunks
        )
