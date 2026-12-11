"""Focused tests for deterministic page-aware chunk metadata."""
import unittest

from langchain_core.documents import Document

from app.services.text_splitter_service import TextSplitterService


class TextSplitterMetadataTests(unittest.TestCase):
    def test_chunk_ids_are_stable_and_page_numbers_are_one_based(self):
        pages = [
            Document(
                page_content=("A useful study paragraph. " * 20),
                metadata={
                    "doc_id": "a" * 64,
                    "doc_version": "a" * 64,
                    "source_name": "lecture-notes.pdf",
                    "page_number": 2,
                },
            )
        ]
        first = TextSplitterService.chunk_documents(pages, chunk_size=120, chunk_overlap=20)
        second = TextSplitterService.chunk_documents(pages, chunk_size=120, chunk_overlap=20)

        self.assertEqual(
            [item.metadata["chunk_id"] for item in first],
            [item.metadata["chunk_id"] for item in second],
        )
        self.assertTrue(first)
        self.assertTrue(all(item.metadata["page_number"] == 2 for item in first))
        self.assertTrue(all(item.metadata["source_name"] == "lecture-notes.pdf" for item in first))
        self.assertEqual(first[0].metadata["chunk_id"], ("a" * 64) + "_p2_c0")

    def test_invalid_overlap_is_rejected(self):
        page = Document(
            page_content="Some content",
            metadata={"doc_id": "doc", "page_number": 1},
        )
        with self.assertRaises(ValueError):
            TextSplitterService.chunk_documents([page], chunk_size=100, chunk_overlap=100)


if __name__ == "__main__":
    unittest.main()
