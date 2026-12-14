"""Tests for the local TF-IDF vector store and query-vector cache."""

import os
import pickle
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flask import Flask
from sklearn.feature_extraction.text import TfidfVectorizer

from app.routes.chat import chat_bp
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

    def test_bm25_recovers_exact_terms_when_tfidf_threshold_is_too_strict(self):
        db = LocalVectorDB(self.documents, self.vectorizer, self.matrix)
        results = db.similarity_search(
            "chemical energy photosynthesis", k=1, min_score=0.99
        )

        self.assertEqual(len(results), 1)
        self.assertIn("photosynthesis", results[0].page_content)
        self.assertEqual(results[0].metadata["retrieval_method"], "tfidf_bm25_rrf")
        self.assertGreater(results[0].metadata["score"], 0)

    def test_hybrid_retrieval_does_not_return_arbitrary_chunks_without_overlap(self):
        db = LocalVectorDB(self.documents, self.vectorizer, self.matrix)

        self.assertEqual(
            db.similarity_search("quantum spacecraft nebula", k=3, min_score=0.0),
            [],
        )

    def test_bm25_handles_short_identifier_and_name_queries(self):
        documents = [
            {"page_content": "Campus hiring process for Shadowfax interns.", "metadata": {"page": 1}},
            {"page_content": "SQL and database fundamentals are assessed in technical round two.", "metadata": {"page": 2}},
        ]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([item["page_content"] for item in documents])
        db = LocalVectorDB(documents, vectorizer, matrix)

        results = db.similarity_search("Shadowfax", k=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].metadata["page"], 1)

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


    def test_duplicate_content_with_different_filename_reuses_index(self):
        with tempfile.TemporaryDirectory() as directory:
            service = VectorStoreService()
            service.persist_directory = directory
            service.store_path = Path(directory) / "tfidf_store.pkl"
            original = [
                SimpleNamespace(page_content="photosynthesis converts sunlight into energy", metadata={"page": 1}),
                SimpleNamespace(page_content="plant roots absorb water", metadata={"page": 2}),
            ]
            first = service.create_and_save_db(original, document_name="biology.pdf")
            original_matrix = first.matrix.copy()

            renamed = [
                SimpleNamespace(page_content=item.page_content, metadata={"source": "renamed.pdf"})
                for item in original
            ]
            with patch.object(TfidfVectorizer, "fit_transform", side_effect=AssertionError("index must not be rebuilt")):
                duplicate = service.create_and_save_db(renamed, document_name="new-name.pdf")

            self.assertTrue(duplicate.ingestion_skipped)
            self.assertEqual(duplicate.document_name, "new-name.pdf")
            self.assertEqual(duplicate.content_fingerprint, first.content_fingerprint)
            self.assertEqual((duplicate.matrix != original_matrix).nnz, 0)
            loaded = service.load_existing_db()
            self.assertEqual(loaded.document_name, "new-name.pdf")

    def test_changed_content_builds_a_new_index(self):
        with tempfile.TemporaryDirectory() as directory:
            service = VectorStoreService()
            service.persist_directory = directory
            service.store_path = Path(directory) / "tfidf_store.pkl"
            first = service.create_and_save_db(
                [SimpleNamespace(page_content="photosynthesis converts sunlight into energy", metadata={})],
                document_name="biology.pdf",
            )
            changed = service.create_and_save_db(
                [SimpleNamespace(page_content="volcanoes release molten rock and ash", metadata={})],
                document_name="geology.pdf",
            )

            self.assertFalse(changed.ingestion_skipped)
            self.assertNotEqual(changed.content_fingerprint, first.content_fingerprint)
            self.assertEqual(changed.document_name, "geology.pdf")

    def test_legacy_index_without_fingerprint_supports_duplicate_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            service = VectorStoreService()
            service.persist_directory = directory
            service.store_path = Path(directory) / "tfidf_store.pkl"
            chunks = [
                SimpleNamespace(page_content="photosynthesis converts sunlight into energy", metadata={}),
                SimpleNamespace(page_content="plant roots absorb water", metadata={}),
            ]
            service.create_and_save_db(chunks, document_name="old.pdf")
            with service.store_path.open("rb") as store_file:
                payload = pickle.load(store_file)
            payload.pop("content_fingerprint")
            with service.store_path.open("wb") as store_file:
                pickle.dump(payload, store_file)

            duplicate = service.create_and_save_db(chunks, document_name="renamed-old.pdf")

            self.assertTrue(duplicate.ingestion_skipped)
            self.assertEqual(duplicate.document_name, "renamed-old.pdf")
            with service.store_path.open("rb") as store_file:
                migrated_payload = pickle.load(store_file)
            self.assertTrue(migrated_payload["content_fingerprint"])


class SourcePdfFingerprintTests(unittest.TestCase):
    def test_identical_source_reuses_index_without_refitting(self):
        with tempfile.TemporaryDirectory() as directory:
            service = VectorStoreService()
            service.persist_directory = directory
            service.store_path = Path(directory) / "tfidf_store.pkl"
            chunks = [
                SimpleNamespace(page_content="photosynthesis converts sunlight into energy", metadata={"page": 1}),
                SimpleNamespace(page_content="plant roots absorb water", metadata={"page": 2}),
            ]
            first = service.create_and_save_db(
                chunks,
                document_name="biology.pdf",
                source_fingerprint="same-pdf-sha256",
            )
            original_matrix = first.matrix.copy()

            with patch.object(TfidfVectorizer, "fit_transform", side_effect=AssertionError("must reuse saved index")):
                duplicate = service.load_existing_source(
                    "same-pdf-sha256",
                    document_name="renamed-biology.pdf",
                )

            self.assertIsNotNone(duplicate)
            self.assertTrue(duplicate.ingestion_skipped)
            self.assertEqual(duplicate.document_name, "renamed-biology.pdf")
            self.assertEqual(duplicate.source_fingerprint, "same-pdf-sha256")
            self.assertEqual((duplicate.matrix != original_matrix).nnz, 0)
            loaded = service.load_existing_db()
            self.assertEqual(loaded.source_fingerprint, "same-pdf-sha256")
            self.assertEqual(loaded.document_name, "renamed-biology.pdf")

    def test_different_source_fingerprint_requires_normal_ingestion(self):
        with tempfile.TemporaryDirectory() as directory:
            service = VectorStoreService()
            service.persist_directory = directory
            service.store_path = Path(directory) / "tfidf_store.pkl"
            chunks = [SimpleNamespace(page_content="photosynthesis converts sunlight into energy", metadata={})]
            service.create_and_save_db(chunks, source_fingerprint="first-file")

            self.assertIsNone(service.load_existing_source("different-file"))

    def test_ingest_route_skips_pdf_loader_and_splitter_for_identical_file(self):
        from app.config import AppConfig
        from app.services.document_loader import DocumentLoaderService
        from app.services.rag_service import RAGService
        from app.services.text_splitter_service import TextSplitterService

        with tempfile.TemporaryDirectory() as directory:
            store_directory = str(Path(directory) / "store")
            upload_directory = str(Path(directory) / "uploads")
            Path(upload_directory).mkdir()
            pdf_bytes = b"%PDF-1.7 identical upload content"

            app = Flask(__name__)
            app.secret_key = "test-secret"
            app.config["UPLOAD_FOLDER"] = upload_directory
            app.register_blueprint(chat_bp)
            app.memory_service = Mock()
            app.memory_service.client = None

            lesson_chunks = [
                SimpleNamespace(
                    page_content="existing indexed lesson content",
                    metadata={"page": 1},
                )
            ]

            with patch.dict(os.environ, {"CHROMA_PERSIST_DIRECTORY": store_directory}), \
                 patch.object(AppConfig, "VECTOR_STORE_BACKEND", "local"):
                with app.test_client() as client_a, app.test_client() as client_b:
                    with patch.object(
                        DocumentLoaderService,
                        "load_single_pdf",
                        return_value=lesson_chunks,
                    ) as mock_load_a, patch.object(
                        TextSplitterService,
                        "chunk_documents",
                        return_value=lesson_chunks,
                    ) as mock_split_a:
                        first_response = client_a.post(
                            "/ingest",
                            data={"file": (BytesIO(pdf_bytes), "original.pdf")},
                            content_type="multipart/form-data",
                        )

                    self.assertEqual(first_response.status_code, 200)
                    first_payload = first_response.get_json()
                    self.assertFalse(first_payload["duplicate"])
                    self.assertEqual(first_payload["document"], "original.pdf")
                    self.assertEqual(first_payload["count"], 1)
                    mock_load_a.assert_called_once()
                    mock_split_a.assert_called_once()

                    with patch.object(
                        DocumentLoaderService,
                        "load_single_pdf",
                        side_effect=AssertionError("PDF extraction must be skipped"),
                    ), patch.object(
                        TextSplitterService,
                        "chunk_documents",
                        side_effect=AssertionError("chunking must be skipped"),
                    ):
                        second_response = client_a.post(
                            "/ingest",
                            data={"file": (BytesIO(pdf_bytes), "renamed.pdf")},
                            content_type="multipart/form-data",
                        )

                    self.assertEqual(second_response.status_code, 200)
                    second_payload = second_response.get_json()
                    self.assertTrue(second_payload["duplicate"])
                    self.assertEqual(second_payload["document"], "renamed.pdf")
                    self.assertEqual(second_payload["count"], 1)

                    with client_a.session_transaction() as sess_a:
                        session_a_id = sess_a["user_id"]

                    rag_a = RAGService(session_id=session_a_id)
                    self.assertIsNotNone(rag_a.vector_db)
                    self.assertEqual(rag_a.active_document_name, "renamed.pdf")
                    self.assertEqual(len(rag_a.vector_db.documents), 1)
                    retrieved_a = rag_a.retrieve("indexed lesson")
                    self.assertEqual(len(retrieved_a), 1)
                    self.assertEqual(retrieved_a[0]["source"], "renamed.pdf")

                    # A separate session uploading the exact same PDF bytes must not reuse
                    # Session A's source fingerprint or skip extraction/chunking.
                    other_chunks = [
                        SimpleNamespace(
                            page_content="separate session indexed lesson content",
                            metadata={"page": 1},
                        )
                    ]
                    with patch.object(
                        DocumentLoaderService,
                        "load_single_pdf",
                        return_value=other_chunks,
                    ) as mock_load_b, patch.object(
                        TextSplitterService,
                        "chunk_documents",
                        return_value=other_chunks,
                    ) as mock_split_b:
                        other_response = client_b.post(
                            "/ingest",
                            data={"file": (BytesIO(pdf_bytes), "other_student.pdf")},
                            content_type="multipart/form-data",
                        )

                    self.assertEqual(other_response.status_code, 200)
                    other_payload = other_response.get_json()
                    self.assertFalse(other_payload["duplicate"])
                    self.assertEqual(other_payload["document"], "other_student.pdf")
                    self.assertEqual(other_payload["count"], 1)
                    mock_load_b.assert_called_once()
                    mock_split_b.assert_called_once()

                    with client_b.session_transaction() as sess_b:
                        session_b_id = sess_b["user_id"]

                    self.assertNotEqual(session_a_id, session_b_id)
                    self.assertFalse((Path(store_directory) / "tfidf_store.pkl").exists())
                    self.assertEqual(len(list(Path(store_directory).glob("tfidf_store-*.pkl"))), 2)
                    self.assertFalse(hasattr(app, "rag_service"))
                    self.assertEqual(app.memory_service.clear_conversation.call_count, 3)

    def test_file_fingerprint_reads_exact_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            first_path = Path(directory) / "first.pdf"
            second_path = Path(directory) / "second.pdf"
            changed_path = Path(directory) / "changed.pdf"
            first_path.write_bytes(b"%PDF-1.7 sample bytes")
            second_path.write_bytes(b"%PDF-1.7 sample bytes")
            changed_path.write_bytes(b"%PDF-1.7 changed bytes")

            first_hash = VectorStoreService.fingerprint_file(str(first_path), block_size=4)
            second_hash = VectorStoreService.fingerprint_file(str(second_path), block_size=7)
            changed_hash = VectorStoreService.fingerprint_file(str(changed_path), block_size=5)

            self.assertEqual(first_hash, second_hash)
            self.assertNotEqual(first_hash, changed_hash)


if __name__ == "__main__":
    unittest.main()
