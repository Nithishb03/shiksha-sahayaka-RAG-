"""Regression tests for extraction integrity, retrieval precision, and evidence validation."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sklearn.feature_extraction.text import TfidfVectorizer

from app.services.document_loader import DocumentLoaderService
from app.services.vector_store_service import LocalVectorDB
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService
from app.services.text_splitter_service import TextSplitterService


class PdfExtractionIntegrityTests(unittest.TestCase):
    def test_loader_preserves_page_numbers_and_marks_empty_pages(self):
        import PyPDF2

        reader = SimpleNamespace(pages=[
            SimpleNamespace(extract_text=lambda: "Interview starts at 9:30 AM."),
            SimpleNamespace(extract_text=lambda: ""),
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"
            path.write_bytes(b"%PDF-1.7 test")
            with patch.object(PyPDF2, "PdfReader", return_value=reader):
                docs = DocumentLoaderService.load_single_pdf(str(path))

        self.assertEqual([doc.metadata["page"] for doc in docs], [1, 2])
        self.assertEqual(docs[0].metadata["extraction_status"], "extracted")
        self.assertEqual(docs[1].metadata["extraction_status"], "empty")
        self.assertEqual(docs[0].metadata["total_pages"], 2)

    def test_loader_rejects_pdf_with_no_extractable_text(self):
        import PyPDF2

        reader = SimpleNamespace(pages=[
            SimpleNamespace(extract_text=lambda: ""),
            SimpleNamespace(extract_text=lambda: None),
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scanned.pdf"
            path.write_bytes(b"%PDF-1.7 test")
            with patch.object(PyPDF2, "PdfReader", return_value=reader):
                with self.assertRaisesRegex(ValueError, "OCR is required"):
                    DocumentLoaderService.load_single_pdf(str(path))


class RetrievalPrecisionTests(unittest.TestCase):
    def _db(self):
        docs = [
            {"page_content": "Interviews start at 9:30 AM. The first technical round explains your solution.", "metadata": {"page": 1}},
            {"page_content": "Bring your laptop, charger, GitHub login, AI coding tool and photo ID.", "metadata": {"page": 2}},
            {"page_content": "The campus cafeteria serves breakfast and lunch.", "metadata": {"page": 3}},
        ]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([item["page_content"] for item in docs])
        return LocalVectorDB(docs, vectorizer, matrix)

    def test_plural_and_singular_question_matches_expected_chunk(self):
        results = self._db().similarity_search("What time does the interview start?", k=2)
        self.assertTrue(results)
        self.assertIn("9:30 AM", results[0].page_content)
        self.assertGreaterEqual(results[0].metadata["query_term_coverage"], 0.5)

    def test_multi_term_query_rejects_single_accidental_overlap(self):
        results = self._db().similarity_search(
            "cafeteria interview schedule 9:30", k=3, min_score=0.0
        )
        self.assertEqual(results, [])

    def test_exact_single_term_name_query_still_works(self):
        docs = [
            {"page_content": "Campus hiring process for Shadowfax interns.", "metadata": {"page": 1}},
            {"page_content": "SQL and database fundamentals are assessed in technical round two.", "metadata": {"page": 2}},
        ]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([item["page_content"] for item in docs])
        result = LocalVectorDB(docs, vectorizer, matrix).similarity_search("Shadowfax", k=1)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].metadata["page"], 1)


class VerbatimEvidenceValidationTests(unittest.TestCase):
    def test_parser_requires_structured_evidence_shape(self):
        parsed = LLMService._parse_rag_answer(
            '{"answer":"Interview starts at 9:30 AM.",'
            '"citations":[{"chunk_id":"chunk-1"}],'
            '"evidence":[{"claim":"Interview starts at 9:30 AM.",'
            '"quote":"Interviews start at 9:30 AM.","chunk_id":"chunk-1"}],'
            '"grounded":true}'
        )
        self.assertEqual(parsed.evidence[0].chunk_id, "chunk-1")
        self.assertEqual(parsed.evidence[0].quote, "Interviews start at 9:30 AM.")


if __name__ == "__main__":
    unittest.main()
