"""Integration tests for Redis-backed session vector storage against real Redis.

These tests run in CI against the Redis service container and are skipped locally
when VECTOR_STORE_TEST_REDIS_URL is not configured.
"""

import json
import os
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sklearn.feature_extraction.text import TfidfVectorizer

import redis

from app.config import AppConfig
from app.services.rag_service import RAGService
from app.services.vector_store_service import VectorStoreService, _process_cache_invalidate


REDIS_URL = os.getenv("VECTOR_STORE_TEST_REDIS_URL")


@unittest.skipUnless(REDIS_URL, "VECTOR_STORE_TEST_REDIS_URL is not configured")
class RedisVectorStoreIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
        self.client.ping()
        self.key_prefix = f"vector-integration:{uuid.uuid4().hex}"
        self._patches = [
            patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"),
            patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", self.key_prefix),
            patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 1024 * 1024),
            patch.object(AppConfig, "VECTOR_STORE_REDIS_TTL", 60),
        ]
        for active_patch in self._patches:
            active_patch.start()

    def tearDown(self):
        try:
            for key in self.client.scan_iter(match=f"{self.key_prefix}:*"):
                self.client.delete(key)
        finally:
            self.client.close()
            for active_patch in reversed(self._patches):
                active_patch.stop()

    def test_real_redis_serialization_round_trip(self):
        chunks = [
            SimpleNamespace(
                page_content="Photosynthesis converts sunlight into glucose in green plants.",
                metadata={"page": 1, "source": "biology.pdf"},
            ),
            SimpleNamespace(
                page_content="Plant roots absorb water and mineral nutrients from soil.",
                metadata={"page": 2, "source": "biology.pdf"},
            ),
        ]
        writer = VectorStoreService(redis_client=self.client, session_id="alice-roundtrip")
        original = writer.create_and_save_db(
            chunks,
            document_name="biology.pdf",
            source_fingerprint="sha256-biology-pdf",
        )

        reader = VectorStoreService(redis_client=self.client, session_id="alice-roundtrip")
        # Version 2 stores the CSR matrix; loading must not re-transform all
        # document text on every request.
        with patch.object(
            TfidfVectorizer,
            "transform",
            autospec=True,
            side_effect=AssertionError("matrix should be restored directly"),
        ):
            restored = reader.load_existing_db()

        self.assertIsNotNone(restored)
        self.assertEqual((restored.matrix != original.matrix).nnz, 0)
        self.assertEqual(restored.document_name, "biology.pdf")
        self.assertEqual(restored.content_fingerprint, original.content_fingerprint)
        self.assertEqual(restored.source_fingerprint, "sha256-biology-pdf")
        self.assertEqual(len(restored.documents), 2)
        self.assertEqual(
            restored.documents[0]["page_content"],
            "Photosynthesis converts sunlight into glucose in green plants.",
        )
        self.assertTrue(restored.vectorizer.fixed_vocabulary_)
        self.assertEqual(
            restored.vectorizer.vocabulary_,
            original.vectorizer.vocabulary_,
        )

        rag = RAGService(redis_client=self.client, session_id="alice-roundtrip")
        hits = rag.retrieve("How do plants convert sunlight?")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["page"], 1)
        self.assertEqual(hits[0]["source"], "biology.pdf")


    def test_legacy_redis_index_rebuilds_matrix_and_remains_readable(self):
        chunks = [
            SimpleNamespace(
                page_content="Photosynthesis converts sunlight into glucose.",
                metadata={"page": 1, "source": "biology.pdf"},
            ),
            SimpleNamespace(
                page_content="Plant roots absorb water from soil.",
                metadata={"page": 2, "source": "biology.pdf"},
            ),
        ]
        writer = VectorStoreService(redis_client=self.client, session_id="legacy-format")
        writer.create_and_save_db(chunks, document_name="biology.pdf")
        payload = json.loads(self.client.get(writer.redis_key))
        self.assertEqual(payload["version"], 3)
        payload["version"] = 1
        payload.pop("matrix_npz_b64")
        self.client.set(writer.redis_key, json.dumps(payload), ex=60)

        reader = VectorStoreService(redis_client=self.client, session_id="legacy-format")
        original_transform = TfidfVectorizer.transform
        with patch.object(
            TfidfVectorizer,
            "transform",
            autospec=True,
            side_effect=original_transform,
        ) as transform:
            restored = reader.load_existing_db()

        self.assertIsNotNone(restored)
        transform.assert_called_once()
        self.assertEqual(restored.matrix.shape[0], len(chunks))
        self.assertTrue(restored.similarity_search("photosynthesis sunlight"))


    def test_version_two_redis_index_remains_readable(self):
        chunks = [
            SimpleNamespace(
                page_content="Photosynthesis converts sunlight into glucose.",
                metadata={"page": 1, "source": "biology.pdf"},
            ),
            SimpleNamespace(
                page_content="Plant roots absorb water from soil.",
                metadata={"page": 2, "source": "biology.pdf"},
            ),
        ]
        writer = VectorStoreService(redis_client=self.client, session_id="v2-format")
        writer.create_and_save_db(chunks, document_name="biology.pdf")
        payload = json.loads(self.client.get(writer.redis_key))
        self.assertEqual(payload["version"], 3)
        # Convert the current payload into the previous JSON-list matrix format.
        matrix = writer.load_existing_db().matrix.tocsr()
        payload["version"] = 2
        payload.pop("matrix_npz_b64")
        payload["matrix"] = {
            "data": matrix.data.tolist(),
            "indices": matrix.indices.tolist(),
            "indptr": matrix.indptr.tolist(),
            "shape": list(matrix.shape),
        }
        self.client.set(writer.redis_key, json.dumps(payload), ex=60)

        restored = VectorStoreService(
            redis_client=self.client, session_id="v2-format"
        ).load_existing_db()
        self.assertIsNotNone(restored)
        self.assertEqual(restored.matrix.shape[0], len(chunks))
        self.assertTrue(restored.similarity_search("photosynthesis sunlight"))

    def test_real_redis_ttl_set_refresh_read_and_expiration(self):
        chunks_v1 = [
            SimpleNamespace(
                page_content="Thermodynamics studies heat transfer and entropy.",
                metadata={"page": 1},
            )
        ]
        chunks_v2 = [
            SimpleNamespace(
                page_content="Electromagnetism describes electric and magnetic fields.",
                metadata={"page": 1},
            )
        ]

        service = VectorStoreService(
            redis_client=self.client,
            session_id="ttl-session",
            redis_ttl_seconds=3,
        )
        service.create_and_save_db(chunks_v1, document_name="thermo.pdf")

        initial_ttl = self.client.ttl(service.redis_key)
        self.assertGreaterEqual(initial_ttl, 1)
        self.assertLessEqual(initial_ttl, 3)

        # Wait so TTL decreases, then verify reading does NOT extend TTL.
        time.sleep(1.5)
        ttl_before_read = self.client.ttl(service.redis_key)
        self.assertGreaterEqual(ttl_before_read, 1)
        self.assertLessEqual(ttl_before_read, 2)

        rag = RAGService(redis_client=self.client, session_id="ttl-session")
        self.assertTrue(rag.retrieve("heat transfer entropy"))
        ttl_after_read = self.client.ttl(service.redis_key)
        self.assertLessEqual(ttl_after_read, ttl_before_read)

        # Updating the index must refresh TTL back to ~3 seconds.
        service.create_and_save_db(chunks_v2, document_name="em.pdf")
        ttl_after_update = self.client.ttl(service.redis_key)
        self.assertGreaterEqual(ttl_after_update, 2)
        self.assertLessEqual(ttl_after_update, 3)

        # Wait past expiration and verify Redis removed the key.
        time.sleep(3.5)
        self.assertEqual(self.client.ttl(service.redis_key), -2)
        self.assertIsNone(
            VectorStoreService(
                redis_client=self.client, session_id="ttl-session"
            ).load_existing_db()
        )

    def test_real_redis_multi_user_isolation_and_clear(self):
        alice = VectorStoreService(redis_client=self.client, session_id="student-alice")
        bob = VectorStoreService(redis_client=self.client, session_id="student-bob")

        self.assertNotEqual(alice.redis_key, bob.redis_key)
        self.assertNotIn("student-alice", alice.redis_key)
        self.assertNotIn("student-bob", bob.redis_key)

        alice.create_and_save_db(
            [SimpleNamespace(page_content="mitosis divides somatic cells", metadata={"page": 1})],
            document_name="alice_bio.pdf",
        )
        bob.create_and_save_db(
            [SimpleNamespace(page_content="quantum tunneling crosses barriers", metadata={"page": 1})],
            document_name="bob_physics.pdf",
        )

        alice_rag = RAGService(redis_client=self.client, session_id="student-alice")
        bob_rag = RAGService(redis_client=self.client, session_id="student-bob")

        self.assertTrue(alice_rag.retrieve("mitosis somatic cells"))
        self.assertEqual(alice_rag.retrieve("quantum tunneling"), [])
        self.assertTrue(bob_rag.retrieve("quantum tunneling"))
        self.assertEqual(bob_rag.retrieve("mitosis somatic cells"), [])

        alice.clear_store()
        self.assertEqual(self.client.ttl(alice.redis_key), -2)
        self.assertIsNone(
            VectorStoreService(redis_client=self.client, session_id="student-alice").load_existing_db()
        )
        self.assertGreater(self.client.ttl(bob.redis_key), 0)
        bob_after_clear = RAGService(redis_client=self.client, session_id="student-bob")
        self.assertTrue(bob_after_clear.retrieve("quantum tunneling"))

    def test_real_redis_connection_failure_does_not_fall_back_to_local(self):
        broken_client = redis.Redis.from_url(
            "redis://127.0.0.1:1/14",
            decode_responses=True,
            socket_connect_timeout=0.2,
            socket_timeout=0.2,
        )
        try:
            with tempfile.TemporaryDirectory() as tmpdir, \
                 patch.dict(os.environ, {"CHROMA_PERSIST_DIRECTORY": tmpdir}):
                service = VectorStoreService(
                    redis_client=broken_client,
                    session_id="failing-redis-session",
                )
                with self.assertRaises(redis.exceptions.RedisError):
                    service.create_and_save_db(
                        [SimpleNamespace(page_content="confidential notes", metadata={"page": 1})],
                        document_name="notes.pdf",
                    )
                self.assertEqual(list(Path(tmpdir).glob("*")), [])
        finally:
            broken_client.close()

    def test_real_redis_recovery_after_reconnect(self):
        writer = VectorStoreService(redis_client=self.client, session_id="recover-session")
        writer.create_and_save_db(
            [SimpleNamespace(page_content="plate tectonics shifts continents", metadata={"page": 1})],
            document_name="geology.pdf",
        )

        broken_client = redis.Redis.from_url(
            "redis://127.0.0.1:1/14",
            decode_responses=True,
            socket_connect_timeout=0.2,
            socket_timeout=0.2,
        )
        try:
            failing_reader = VectorStoreService(
                redis_client=broken_client, session_id="recover-session"
            )
            with self.assertRaises(redis.exceptions.RedisError):
                failing_reader.load_existing_db()
        finally:
            broken_client.close()

        reconnected = redis.Redis.from_url(REDIS_URL, decode_responses=True)
        try:
            recovered_rag = RAGService(redis_client=reconnected, session_id="recover-session")
            self.assertEqual(recovered_rag.active_document_name, "geology.pdf")
            hits = recovered_rag.retrieve("plate tectonics continents")
            self.assertTrue(hits)
        finally:
            reconnected.close()

    def test_real_redis_payload_limit_rejects_oversized_index(self):
        with patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 256):
            service = VectorStoreService(
                redis_client=self.client,
                session_id="oversized-session",
            )
            with self.assertRaisesRegex(ValueError, "VECTOR_STORE_MAX_BYTES"):
                service.create_and_save_db(
                    [
                        SimpleNamespace(
                            page_content="A" * 500,
                            metadata={"page": 1},
                        )
                    ],
                    document_name="large.pdf",
                )
            self.assertIsNone(self.client.get(service.redis_key))


    def test_process_cache_skips_payload_download_and_refreshes_on_new_revision(self):
        first_chunks = [
            SimpleNamespace(page_content="Photosynthesis converts sunlight into glucose.", metadata={"page": 1}),
            SimpleNamespace(page_content="Plant roots absorb water from soil.", metadata={"page": 2}),
        ]
        writer = VectorStoreService(redis_client=self.client, session_id="process-cache")
        writer.create_and_save_db(first_chunks, document_name="biology.pdf")

        reader = VectorStoreService(redis_client=self.client, session_id="process-cache")
        first = reader.load_existing_db()
        self.assertEqual(len(first.documents), 2)

        original_get = self.client.get
        with patch.object(self.client, "get", wraps=original_get) as get_spy:
            cached = reader.load_existing_db()
        self.assertIs(cached, first)
        # A cache hit reads only the small revision key, not the matrix payload.
        get_spy.assert_called_once_with(f"{reader.redis_key}:meta")

        second_chunks = [
            SimpleNamespace(page_content="Electromagnetism describes electric and magnetic fields.", metadata={"page": 1}),
        ]
        writer.create_and_save_db(second_chunks, document_name="physics.pdf")
        # Simulate a different worker performing the upload: this worker's
        # local entry is not updated, but its Redis revision check must detect it.
        _process_cache_invalidate(reader.redis_key)
        with patch.object(self.client, "get", wraps=original_get) as get_spy:
            refreshed = reader.load_existing_db()
        self.assertEqual(len(refreshed.documents), 1)
        self.assertEqual(refreshed.document_name, "physics.pdf")
        self.assertEqual(get_spy.call_count, 2)
        self.assertEqual(get_spy.call_args_list[0].args[0], f"{reader.redis_key}:meta")
        self.assertEqual(get_spy.call_args_list[1].args[0], reader.redis_key)



if __name__ == "__main__":
    unittest.main()
