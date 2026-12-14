"""Regression tests for document-grounding and persistent vector storage."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.config import AppConfig
from app.schemas.answer import RAGAnswer, RAGCitation
from app.services.rag_service import RAGService
from app.services.vector_store_service import VectorStoreService


class FakeRedis:
    def __init__(self):
        self.values = {}
    def set(self, key, value):
        self.values[key] = value
        return True
    def get(self, key):
        return self.values.get(key)
    def delete(self, key):
        self.values.pop(key, None)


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
        db = SimpleNamespace(document_name="biology.pdf", similarity_search=lambda **kwargs: [])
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


class RedisVectorPersistenceTests(unittest.TestCase):
    def test_index_round_trips_through_json_redis_storage(self):
        redis_client = FakeRedis()
        chunks = [
            SimpleNamespace(page_content="photosynthesis converts sunlight into energy", metadata={"page": 1}),
            SimpleNamespace(page_content="plant roots absorb water and minerals", metadata={"page": 2}),
        ]
        with patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", "test:vector"), \
             patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 1024 * 1024):
            writer = VectorStoreService(redis_client=redis_client)
            original = writer.create_and_save_db(chunks, document_name="biology.pdf")
            reader = VectorStoreService(redis_client=redis_client)
            restored = reader.load_existing_db()

        self.assertIsNotNone(restored)
        self.assertEqual(restored.document_name, "biology.pdf")
        self.assertEqual(len(restored.documents), 2)
        self.assertTrue(restored.similarity_search("photosynthesis"))
        self.assertEqual(restored.content_fingerprint, original.content_fingerprint)

    def test_redis_backend_refuses_to_write_without_redis(self):
        with patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"):
            service = VectorStoreService(redis_client=None)
            with self.assertRaises(RuntimeError):
                service.create_and_save_db([
                    SimpleNamespace(page_content="test document content", metadata={})
                ])


    def test_sessions_persist_to_independent_vector_store_keys(self):
        redis_client = FakeRedis()
        chunks_a = [
            SimpleNamespace(page_content="biology plants use sunlight for photosynthesis", metadata={"page": 1})
        ]
        chunks_b = [
            SimpleNamespace(page_content="physics objects accelerate under applied force", metadata={"page": 1})
        ]
        with patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"), \\
             patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", "test:vector"), \\
             patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 1024 * 1024):
            alice = VectorStoreService(redis_client=redis_client, session_id="session-alice")
            bob = VectorStoreService(redis_client=redis_client, session_id="session-bob")
            alice_db = alice.create_and_save_db(chunks_a, document_name="biology.pdf")
            bob_db = bob.create_and_save_db(chunks_b, document_name="physics.pdf")

            alice_restored = VectorStoreService(
                redis_client=redis_client, session_id="session-alice"
            ).load_existing_db()
            bob_restored = VectorStoreService(
                redis_client=redis_client, session_id="session-bob"
            ).load_existing_db()

        self.assertNotEqual(alice.redis_key, bob.redis_key)
        self.assertEqual(len(redis_client.values), 2)
        self.assertEqual(alice_restored.document_name, "biology.pdf")
        self.assertEqual(bob_restored.document_name, "physics.pdf")
        self.assertTrue(alice_restored.similarity_search("photosynthesis"))
        self.assertFalse(alice_restored.similarity_search("accelerate force"))
        self.assertTrue(bob_restored.similarity_search("accelerate force"))
        self.assertFalse(bob_restored.similarity_search("photosynthesis"))


if __name__ == "__main__":
    unittest.main()
