"""Tests for the local TF-IDF vector store and query-vector cache."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from sklearn.feature_extraction.text import TfidfVectorizer

from app.services.vector_store_service import LocalVectorDB, VectorStoreService


class LocalVectorQueryCacheTests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            {"page_content": "photosynthesis converts sunlight into chemical energy", "metadata": {"page": 1}},
            {"page_content": "plant roots absorb water and minerals", "metadata": {"page": 2}},
        ]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(
            [item["page_content"] for item in self.documents]
        )

    def test_repeated_query_reuses_transformed_vector(self):
        transform = Mock(wraps=self.vectorizer.transform)
        self.vectorizer.transform = transform
        db = LocalVectorDB(self.documents, self.vectorizer, self.matrix, query_cache_size=2)

        first = db.similarity_search("how does photosynthesis work")
        second = db.similarity_search("how does photosynthesis work")

        self.assertEqual([doc.page_content for doc in first], [doc.page_content for doc in second])
        self.assertEqual(transform.call_count, 1)

    def test_cache_is_bounded_and_uses_lru_eviction(self):
        transform = Mock(wraps=self.vectorizer.transform)
        self.vectorizer.transform = transform
        db = LocalVectorDB(self.documents, self.vectorizer, self.matrix, query_cache_size=2)

        db.similarity_search("photosynthesis")
        db.similarity_search("plant roots")
        db.similarity_search("photosynthesis")  # Refresh first entry.
        db.similarity_search("water minerals")  # Evicts plant roots.
        db.similarity_search("photosynthesis")
        db.similarity_search("plant roots")

        self.assertEqual(transform.call_count, 4)
        self.assertLessEqual(len(db._query_vector_cache), 2)

    def test_zero_cache_size_disables_query_cache(self):
        transform = Mock(wraps=self.vectorizer.transform)
        self.vectorizer.transform = transform
        db = LocalVectorDB(self.documents, self.vectorizer, self.matrix, query_cache_size=0)

        db.similarity_search("photosynthesis")
        db.similarity_search("photosynthesis")

        self.assertEqual(transform.call_count, 2)
        self.assertEqual(len(db._query_vector_cache), 0)

    def test_empty_store_does_not_transform_query(self):
        transform = Mock(wraps=self.vectorizer.transform)
        self.vectorizer.transform = transform
        db = LocalVectorDB([], self.vectorizer, self.matrix)

        self.assertEqual(db.similarity_search("photosynthesis"), [])
        transform.assert_not_called()


class VectorStorePersistenceTests(unittest.TestCase):
    def test_saved_index_loads_with_empty_process_local_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            service = VectorStoreService()
            service.persist_directory = directory
            service.store_path = Path(directory) / "tfidf_store.pkl"
            chunks = [
                SimpleNamespace(
                    page_content="photosynthesis converts sunlight into energy",
                    metadata={"page": 1},
                ),
                SimpleNamespace(
                    page_content="roots absorb water from soil",
                    metadata={"page": 2},
                ),
            ]

            service.create_and_save_db(chunks, document_name="biology.pdf")
            loaded = service.load_existing_db()

            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.document_name, "biology.pdf")
            self.assertEqual(len(loaded._query_vector_cache), 0)
            self.assertTrue(loaded.similarity_search("photosynthesis"))


if __name__ == "__main__":
    unittest.main()
