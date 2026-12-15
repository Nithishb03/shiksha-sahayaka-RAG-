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



class ShadowfaxPdfRegressionTests(unittest.TestCase):
    """Retrieval checks based on text extracted from the uploaded Shadowfax PDF."""

    def setUp(self):
        self.pdf_text = """RV Intern Hiring
Shadowfax Campus Intern Hiring
Tomorrow, it starts at 8:30 AM on campus.
Schedule for the day
AI build round, 8:30 AM to 9:30 AM sharp. You get one open problem each. You can use any AI coding tool. Same slot for everyone.
Technical round 1. The interviewer will ask about your own solution and ask for one small live change in your code.
Technical round 2. This covers CS basics, SQL, and one project from your resume.
HR round.
Interviews start at 9:30 AM.
What to bring
Laptop with charger, GitHub login, any AI coding tool you already use, and a photo ID.
Rules for the build round
The problem is deliberately incomplete. There is no question channel. Make suitable assumptions for the open points and list them in your SUBMIT.md.
Your repo: create your own public GitHub repo and paste its link in the shared sheet by 9:30 AM sharp. There is no common upload folder.
At least 3 commits, not one upload at the end. Your SUBMIT.md must have five short sections: How to run, Assumptions I made, One thing the AI got wrong and how I caught it, One bug I hit and how I fixed it, What I would do with more time. Commits after 9:30 AM do not count.
No logistics knowledge is needed. Everything you need is in the problem statement and the data files.
Do not copy another student's repo. The interviewers will check if you own your code.
Repo name: rv-build-your-name-student-id-p1-p2-p3-p4"""
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([self.pdf_text])
        db = LocalVectorDB(
            [{"page_content": self.pdf_text, "metadata": {"source": "shadowfax.pdf", "page": 1}}],
            vectorizer,
            matrix,
        )
        self.rag = RAGService(vector_db=db)

    def test_shadowfax_expected_questions_retrieve_source(self):
        questions = [
            "What time does the AI build round start?",
            "When do interviews start?",
            "What happens in technical round 1?",
            "What topics are covered in technical round 2?",
            "What should I bring?",
            "How many commits are required?",
            "What should SUBMIT.md contain?",
            "Is logistics knowledge needed?",
            "Is there a common upload folder?",
            "What is the repo name?",
        ]
        for question in questions:
            with self.subTest(question=question):
                hits = self.rag.retrieve(question, k=3)
                self.assertTrue(hits, f"No result for: {question}")
                self.assertEqual(hits[0]["source"], "shadowfax.pdf")
                self.assertEqual(hits[0]["page"], 1)

    def test_shadowfax_missing_details_are_not_retrieved(self):
        for question in (
            "What is the interviewer's phone number?",
            "What salary is offered?",
            "What is the exact street address of the campus?",
        ):
            with self.subTest(question=question):
                self.assertEqual(self.rag.retrieve(question, k=3), [])

    def test_page_aware_chunking_keeps_source_page_metadata(self):
        pages = [
            SimpleNamespace(page_content="## Schedule\nAI build round starts at 8:30 AM.\n\nTechnical interviews begin at 9:30 AM.", metadata={"source": "shadowfax.pdf", "page": 1}),
            SimpleNamespace(page_content="## Requirements\nBring a laptop and photo ID.", metadata={"source": "shadowfax.pdf", "page": 2}),
        ]
        chunks = TextSplitterService.chunk_documents(pages, chunk_size=48, chunk_overlap=8)
        self.assertTrue(chunks)
        self.assertEqual({chunk.metadata["page"] for chunk in chunks}, {1, 2})
        self.assertTrue(all(chunk.metadata["source"] == "shadowfax.pdf" for chunk in chunks))
        self.assertTrue(all(len(chunk.page_content) <= 48 for chunk in chunks))



if __name__ == "__main__":
    unittest.main()
