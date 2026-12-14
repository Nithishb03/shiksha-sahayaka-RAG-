"""Regression tests for document-grounding and citation contracts."""

import unittest
from types import SimpleNamespace

from app.schemas.answer import RAGAnswer, RAGCitation
from app.services.rag_service import RAGService


class RetrievalGuardrailTests(unittest.TestCase):
    def test_document_intent_is_detected(self):
        self.assertTrue(RAGService.is_document_query("Summarize the uploaded PDF"))
        self.assertTrue(RAGService.is_document_query("What does page 4 say?"))
        self.assertFalse(RAGService.is_document_query("Explain photosynthesis"))

    def test_retrieval_returns_stable_chunk_ids_and_source_metadata(self):
        db = SimpleNamespace(
            document_name="biology.pdf",
            similarity_search=lambda **kwargs: [
                SimpleNamespace(
                    page_content="Plants use sunlight for photosynthesis.",
                    metadata={"page": 2, "score": 0.8},
                )
            ],
        )
        service = RAGService(vector_db=db)
        first = service.retrieve("photosynthesis")
        second = service.retrieve("photosynthesis")
        self.assertEqual(first[0]["chunk_id"], second[0]["chunk_id"])
        self.assertEqual(first[0]["page"], 2)
        self.assertEqual(first[0]["source"], "biology.pdf")

    def test_no_matching_chunks_does_not_create_fallback_context(self):
        db = SimpleNamespace(
            document_name="biology.pdf",
            similarity_search=lambda **kwargs: [],
        )
        service = RAGService(vector_db=db)
        self.assertEqual(service.retrieve("unrelated query"), [])
        self.assertIsNone(service.get_answer("unrelated query"))


class CitationSchemaTests(unittest.TestCase):
    def test_citation_requires_chunk_id(self):
        with self.assertRaises(Exception):
            RAGCitation()

    def test_answer_schema_rejects_extra_fields(self):
        with self.assertRaises(Exception):
            RAGAnswer(
                answer="Supported answer", citations=[], grounded=True,
                unexpected="not allowed",
            )


if __name__ == "__main__":
    unittest.main()
