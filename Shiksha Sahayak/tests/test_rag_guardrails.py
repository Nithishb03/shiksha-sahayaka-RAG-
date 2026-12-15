"""Regression tests for document-grounding and persistent vector storage."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.config import AppConfig
from app.schemas.answer import RAGAnswer, RAGCitation
from app.services.rag_service import RAGService
from app.services.llm_service import LLMService
from app.services.vector_store_service import VectorStoreService


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.expires_at = {}
        self.set_calls = []
        self.now = 0

    def _purge_if_expired(self, key):
        deadline = self.expires_at.get(key)
        if deadline is not None and self.now >= deadline:
            self.values.pop(key, None)
            self.expires_at.pop(key, None)

    def advance_time(self, seconds):
        self.now += seconds
        for key in list(self.values):
            self._purge_if_expired(key)

    def set(self, key, value, ex=None):
        self.set_calls.append((key, ex))
        self.values[key] = value
        if ex is None:
            self.expires_at.pop(key, None)
        else:
            self.expires_at[key] = self.now + ex
        return True

    def get(self, key):
        self._purge_if_expired(key)
        return self.values.get(key)

    def ttl(self, key):
        self._purge_if_expired(key)
        if key not in self.values:
            return -2
        if key not in self.expires_at:
            return -1
        return self.expires_at[key] - self.now

    def delete(self, key):
        self.values.pop(key, None)
        self.expires_at.pop(key, None)


class RetrievalGuardrailTests(unittest.TestCase):
    def test_document_intent_is_detected(self):
        self.assertTrue(RAGService.is_document_query("Summarize the uploaded PDF"))
        self.assertTrue(RAGService.is_document_query("this pdf about what ?"))
        self.assertTrue(RAGService.is_document_query("What does page 4 say?"))
        self.assertFalse(RAGService.is_document_query("Explain photosynthesis"))

    def test_document_overview_intent_is_detected(self):
        self.assertTrue(RAGService.is_document_overview_query("this pdf is about what?"))
        self.assertTrue(RAGService.is_document_overview_query("this pdf about what ?"))
        self.assertTrue(RAGService.is_document_overview_query("What is this document about?"))
        self.assertTrue(RAGService.is_document_overview_query("Give me an overview"))
        self.assertTrue(RAGService.is_document_overview_query("what sithe pdf about"))
        self.assertTrue(RAGService.is_document_overview_query("what this pdf about"))
        self.assertTrue(RAGService.is_document_overview_query("explain about pdf"))
        self.assertFalse(RAGService.is_document_overview_query("What does photosynthesis do?"))
        # A question about a specific subject must use relevance retrieval,
        # not the whole-document overview shortcut.
        self.assertFalse(
            RAGService.is_document_overview_query(
                "What does the uploaded PDF say about gravitational acceleration?"
            )
        )
        self.assertFalse(
            RAGService.is_document_overview_query(
                "What is this PDF about photosynthesis?"
            )
        )

    def test_document_overview_retrieves_stored_chunks_without_keyword_overlap(self):
        db = SimpleNamespace(
            document_name="shadowfax.pdf",
            documents=[
                {
                    "page_content": "Shadowfax campus intern hiring schedule. AI build round starts at 8:30 AM.",
                    "metadata": {"page": 1},
                },
                {
                    "page_content": "Technical rounds cover the candidate solution, CS basics, SQL and a resume project.",
                    "metadata": {"page": 1},
                },
            ],
            similarity_search=lambda **kwargs: [],
        )
        service = RAGService(vector_db=db)
        hits = service.retrieve("what sithe pdf about")
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0]["source"], "shadowfax.pdf")
        self.assertIn("campus intern hiring", hits[0]["page_content"].lower())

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


class GeminiRAGResponseNormalizationTests(unittest.TestCase):
    def test_normalizes_observed_gemini_citation_strings_and_extra_thought(self):
        raw = (
            '{"answer":"The document describes an IKS CIE assessment.",'
            '"citations":["2d2a94683456b821","95dc6ff628d33507"],'
            '"grounded":true,'
            '"thought":"This auxiliary field must not break answer validation."}'
        )

        answer = LLMService._parse_rag_answer(raw)

        self.assertTrue(answer.grounded)
        self.assertEqual(
            [item.chunk_id for item in answer.citations],
            ["2d2a94683456b821", "95dc6ff628d33507"],
        )
        self.assertIn("IKS CIE", answer.answer)

    def test_normalizes_object_citations_and_ignores_untrusted_metadata(self):
        raw = (
            '{"answer":"Supported answer.",'
            '"citations":[{"chunk_id":"chunk-1","page":999,"source":"invented.pdf"}],'
            '"grounded":true,"thought":"extra"}'
        )
        answer = LLMService._parse_rag_answer(raw)
        self.assertEqual(answer.citations[0].chunk_id, "chunk-1")

    def test_rejects_missing_answer_or_invalid_citation_shape(self):
        with self.assertRaises(Exception):
            LLMService._parse_rag_answer(
                '{"citations":["chunk-1"],"grounded":true}'
            )
        with self.assertRaises(ValueError):
            LLMService._parse_rag_answer(
                '{"answer":"No","citations":[42],"grounded":true}'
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
            writer = VectorStoreService(redis_client=redis_client, session_id="roundtrip-session")
            original = writer.create_and_save_db(chunks, document_name="biology.pdf")
            reader = VectorStoreService(redis_client=redis_client, session_id="roundtrip-session")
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
        with patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", "test:vector"), \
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
        self.assertEqual(len(redis_client.values), 4)
        self.assertEqual(alice_restored.document_name, "biology.pdf")
        self.assertEqual(bob_restored.document_name, "physics.pdf")
        self.assertTrue(alice_restored.similarity_search("photosynthesis"))
        self.assertFalse(alice_restored.similarity_search("accelerate force"))
        self.assertTrue(bob_restored.similarity_search("accelerate force"))
        self.assertFalse(bob_restored.similarity_search("photosynthesis"))

    def test_empty_or_missing_session_ids_do_not_share_indexes(self):
        redis_client = FakeRedis()
        chunks_a = [
            SimpleNamespace(page_content="biology plants use sunlight for photosynthesis", metadata={"page": 1})
        ]
        chunks_b = [
            SimpleNamespace(page_content="physics objects accelerate under applied force", metadata={"page": 1})
        ]
        with patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", "test:vector"), \
             patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 1024 * 1024):
            missing_first = VectorStoreService(redis_client=redis_client, session_id=None)
            missing_second = VectorStoreService(redis_client=redis_client, session_id=None)
            empty_session = VectorStoreService(redis_client=redis_client, session_id="")
            blank_session = VectorStoreService(redis_client=redis_client, session_id="   ")

            missing_first.create_and_save_db(chunks_a, document_name="alice.pdf")
            empty_session.create_and_save_db(chunks_b, document_name="bob.pdf")

            keys = {
                missing_first.redis_key,
                missing_second.redis_key,
                empty_session.redis_key,
                blank_session.redis_key,
            }
            paths = {
                missing_first.store_path,
                missing_second.store_path,
                empty_session.store_path,
                blank_session.store_path,
            }
            self.assertEqual(len(keys), 4)
            self.assertEqual(len(paths), 4)
            self.assertIsNone(missing_second.load_existing_db())
            self.assertIsNone(blank_session.load_existing_db())

    def test_session_updates_and_clears_do_not_overwrite_other_sessions(self):
        redis_client = FakeRedis()
        chunks_a1 = [SimpleNamespace(page_content="biology plants use sunlight for photosynthesis", metadata={"page": 1})]
        chunks_a2 = [SimpleNamespace(page_content="chemistry atoms form covalent bonds", metadata={"page": 1})]
        chunks_b = [SimpleNamespace(page_content="physics objects accelerate under applied force", metadata={"page": 1})]
        with patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", "test:vector"), \
             patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 1024 * 1024):
            alice = VectorStoreService(redis_client=redis_client, session_id="session-alice")
            bob = VectorStoreService(redis_client=redis_client, session_id="session-bob")
            alice.create_and_save_db(chunks_a1, document_name="bio.pdf")
            bob.create_and_save_db(chunks_b, document_name="physics.pdf")

            # Alice updates her index and then clears it; Bob's index must stay intact.
            alice.create_and_save_db(chunks_a2, document_name="chem.pdf")
            bob_after_update = RAGService(redis_client=redis_client, session_id="session-bob")
            self.assertEqual(bob_after_update.active_document_name, "physics.pdf")
            self.assertTrue(bob_after_update.retrieve("accelerate force"))
            self.assertEqual(bob_after_update.retrieve("covalent bonds"), [])

            alice.clear_store()
            bob_after_clear = RAGService(redis_client=redis_client, session_id="session-bob")
            self.assertEqual(bob_after_clear.active_document_name, "physics.pdf")
            self.assertTrue(bob_after_clear.retrieve("accelerate force"))
            self.assertIsNone(
                VectorStoreService(redis_client=redis_client, session_id="session-alice").load_existing_db()
            )

    def test_rag_service_and_routes_isolate_concurrent_student_sessions(self):
        import tempfile
        from io import BytesIO
        from pathlib import Path
        from unittest.mock import Mock
        from flask import Flask
        from app.routes.chat import chat_bp
        from app.services.document_loader import DocumentLoaderService
        from app.services.text_splitter_service import TextSplitterService

        redis_client = FakeRedis()
        memory_service = Mock()
        memory_service.client = redis_client
        memory_service.get_conversation_history.return_value = []

        captured_prompts = []

        def fake_generate_rag(user_query, retrieved_chunks, session_id=None):
            captured_prompts.append((session_id, user_query, [c["source"] for c in retrieved_chunks]))
            return SimpleNamespace(
                text=f"Answer from {retrieved_chunks[0]['source']}",
                rag_answer=RAGAnswer(
                    answer=f"Answer from {retrieved_chunks[0]['source']}",
                    citations=[RAGCitation(chunk_id=retrieved_chunks[0]["chunk_id"], page=1, source=retrieved_chunks[0]["source"])],
                    grounded=True,
                ),
                prompt_tokens=10,
                cached_tokens=0,
                cache_hit_rate=0.0,
                completion_tokens=5,
            )

        llm_service = Mock()
        llm_service.generate_rag.side_effect = fake_generate_rag
        tts_service = Mock()
        tts_service.synthesize.return_value = None

        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", "test:vector"), \
             patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 1024 * 1024):
            app = Flask(__name__)
            app.secret_key = "test-secret-key-for-session-isolation"
            app.config["UPLOAD_FOLDER"] = str(Path(tmpdir) / "uploads")
            app.register_blueprint(chat_bp)
            app.memory_service = memory_service
            app.llm_service = llm_service
            app.stt_service = Mock()
            app.tts_service = tts_service

            def fake_load_pdf(_path, **_kwargs):
                return [SimpleNamespace(page_content=current_pdf_text[0], metadata={"page": 1})]

            current_pdf_text = [""]
            with patch.object(DocumentLoaderService, "load_single_pdf", side_effect=fake_load_pdf), \
                 patch.object(TextSplitterService, "chunk_documents", side_effect=lambda docs: docs):
                client_a = app.test_client()
                client_b = app.test_client()

                current_pdf_text[0] = "Photosynthesis allows plants to convert sunlight into glucose."
                resp_a = client_a.post(
                    "/ingest",
                    data={"file": (BytesIO(b"%PDF-1.7 alice doc"), "alice_bio.pdf")},
                    content_type="multipart/form-data",
                )
                self.assertEqual(resp_a.status_code, 200)

                current_pdf_text[0] = "Newtonian mechanics explains gravitational force and acceleration."
                resp_b = client_b.post(
                    "/ingest",
                    data={"file": (BytesIO(b"%PDF-1.7 bob doc"), "bob_physics.pdf")},
                    content_type="multipart/form-data",
                )
                self.assertEqual(resp_b.status_code, 200)

                self.assertEqual(len(redis_client.values), 2)
                for key in redis_client.values:
                    self.assertTrue(key.startswith("test:vector:"))

                # Student A queries own document vs Student B's document.
                chat_a_own = client_a.post("/chat", json={"text": "What does the uploaded PDF say about photosynthesis?"}).get_json()
                chat_a_other = client_a.post("/chat", json={"text": "What does the uploaded PDF say about gravitational acceleration?"}).get_json()

                # Student B queries own document vs Student A's document.
                chat_b_own = client_b.post("/chat", json={"text": "What does the uploaded PDF say about gravitational acceleration?"}).get_json()
                chat_b_other = client_b.post("/chat", json={"text": "What does the uploaded PDF say about photosynthesis?"}).get_json()

                self.assertEqual(chat_a_own["citations"][0]["source"], "alice_bio.pdf")
                self.assertNotIn("citations", chat_a_other)
                self.assertIn("could not verify", chat_a_other["text"].lower())

                self.assertEqual(chat_b_own["citations"][0]["source"], "bob_physics.pdf")
                self.assertNotIn("citations", chat_b_other)
                self.assertIn("could not verify", chat_b_other["text"].lower())

    def test_redis_vector_keys_receive_configured_ttl_and_expire(self):
        redis_client = FakeRedis()
        chunks = [
            SimpleNamespace(page_content="photosynthesis converts sunlight into energy", metadata={"page": 1})
        ]
        with patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", "test:vector"), \
             patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 1024 * 1024), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_TTL", 1800):
            service = VectorStoreService(redis_client=redis_client, session_id="session-ttl")
            service.create_and_save_db(chunks, document_name="biology.pdf")

            self.assertIn((service.redis_key, 1800), redis_client.set_calls)
            self.assertIn((service.redis_key + ":meta", 1800), redis_client.set_calls)
            self.assertEqual(redis_client.ttl(service.redis_key), 1800)
            self.assertEqual(redis_client.ttl(service.redis_key + ":meta"), 1800)

            redis_client.advance_time(1799)
            self.assertIsNotNone(
                VectorStoreService(redis_client=redis_client, session_id="session-ttl").load_existing_db()
            )

            redis_client.advance_time(1)
            self.assertEqual(redis_client.ttl(service.redis_key), -2)
            self.assertIsNone(
                VectorStoreService(redis_client=redis_client, session_id="session-ttl").load_existing_db()
            )

            with self.assertRaises(ValueError):
                VectorStoreService(redis_client=redis_client, session_id="bad-ttl", redis_ttl_seconds=0)

    def test_updating_index_refreshes_ttl_while_reading_does_not(self):
        redis_client = FakeRedis()
        chunks_v1 = [
            SimpleNamespace(page_content="photosynthesis converts sunlight into energy", metadata={"page": 1})
        ]
        chunks_v2 = [
            SimpleNamespace(page_content="cellular respiration releases ATP energy", metadata={"page": 1})
        ]
        with patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", "test:vector"), \
             patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 1024 * 1024), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_TTL", 100):
            service = VectorStoreService(redis_client=redis_client, session_id="session-refresh")
            service.create_and_save_db(
                chunks_v1,
                document_name="bio1.pdf",
                source_fingerprint="fp-bio1",
            )
            self.assertEqual(redis_client.ttl(service.redis_key), 100)

            # Reading the index via RAGService must NOT extend its TTL.
            redis_client.advance_time(40)
            rag = RAGService(redis_client=redis_client, session_id="session-refresh")
            self.assertTrue(rag.retrieve("photosynthesis"))
            self.assertEqual(redis_client.ttl(service.redis_key), 60)

            # Duplicate-content update and source-reuse update both refresh TTL.
            service.create_and_save_db(chunks_v1, document_name="bio1-copy.pdf")
            self.assertEqual(redis_client.ttl(service.redis_key), 100)

            redis_client.advance_time(30)
            self.assertEqual(redis_client.ttl(service.redis_key), 70)
            reused = service.load_existing_source("fp-bio1", document_name="bio1-reupload.pdf")
            self.assertIsNotNone(reused)
            self.assertEqual(redis_client.ttl(service.redis_key), 100)

            # New-content update also refreshes TTL.
            redis_client.advance_time(50)
            self.assertEqual(redis_client.ttl(service.redis_key), 50)
            service.create_and_save_db(chunks_v2, document_name="bio2.pdf", source_fingerprint="fp-bio2")
            self.assertEqual(redis_client.ttl(service.redis_key), 100)

    def test_sessions_have_independent_expiration_and_clear_isolation(self):
        redis_client = FakeRedis()
        chunks_a = [SimpleNamespace(page_content="biology plants photosynthesis", metadata={"page": 1})]
        chunks_b = [SimpleNamespace(page_content="physics force acceleration", metadata={"page": 1})]
        chunks_b2 = [SimpleNamespace(page_content="physics momentum conservation", metadata={"page": 1})]
        with patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", "test:vector"), \
             patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 1024 * 1024), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_TTL", 100):
            alice = VectorStoreService(redis_client=redis_client, session_id="session-alice")
            bob = VectorStoreService(redis_client=redis_client, session_id="session-bob")
            alice.create_and_save_db(chunks_a, document_name="alice.pdf")
            bob.create_and_save_db(chunks_b, document_name="bob.pdf")

            redis_client.advance_time(60)
            bob.create_and_save_db(chunks_b2, document_name="bob-v2.pdf")
            self.assertEqual(redis_client.ttl(alice.redis_key), 40)
            self.assertEqual(redis_client.ttl(bob.redis_key), 100)

            # Alice expires at t=100; Bob still has 60s remaining.
            redis_client.advance_time(40)
            self.assertIsNone(alice.load_existing_db())
            bob_loaded = bob.load_existing_db()
            self.assertIsNotNone(bob_loaded)
            self.assertEqual(bob_loaded.document_name, "bob-v2.pdf")
            self.assertEqual(redis_client.ttl(bob.redis_key), 60)

            # Recreate Alice, then clear Alice: Bob and Bob's TTL remain untouched.
            alice.create_and_save_db(chunks_a, document_name="alice.pdf")
            alice.clear_store()
            self.assertIsNone(alice.load_existing_db())
            self.assertEqual(redis_client.ttl(bob.redis_key), 60)
            self.assertIsNotNone(bob.load_existing_db())

    def test_missing_or_failing_redis_does_not_fall_back_to_local_storage(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock

        chunks = [SimpleNamespace(page_content="secret lesson content", metadata={"page": 1})]
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.dict(os.environ, {"CHROMA_PERSIST_DIRECTORY": tmpdir}), \
             patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", "test:vector"), \
             patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 1024 * 1024), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_TTL", 1800):
            # Missing redis_client must fail closed on write/clear and never write local pickles.
            missing = VectorStoreService(redis_client=None, session_id="prod-session")
            with self.assertRaises(RuntimeError):
                missing.create_and_save_db(chunks, document_name="notes.pdf")
            with self.assertRaises(RuntimeError):
                missing.clear_store()
            self.assertIsNone(missing.load_existing_db())
            self.assertEqual(list(Path(tmpdir).glob("*")), [])

            # Redis client returning False or raising must not claim success or write locally.
            failing_client = Mock()
            failing_client.get.return_value = None
            failing_client.set.return_value = False
            failing_service = VectorStoreService(redis_client=failing_client, session_id="prod-session")
            with self.assertRaises(RuntimeError):
                failing_service.create_and_save_db(chunks, document_name="notes.pdf")
            self.assertEqual(list(Path(tmpdir).glob("*")), [])

            failing_client.set.side_effect = ConnectionError("Redis connection lost")
            with self.assertRaises(ConnectionError):
                failing_service.create_and_save_db(chunks, document_name="notes.pdf")
            self.assertEqual(list(Path(tmpdir).glob("*")), [])


class GenerateRAGCitationValidationTests(unittest.TestCase):
    def setUp(self):
        import json
        from unittest.mock import Mock
        from app.services.llm_service import LLMService
        from app.services.model_quota_manager import ModelQuotaManager
        from app.services.prompt_manager import PromptManager

        self._json = json
        self.service = object.__new__(LLMService)
        self.service.config = SimpleNamespace(
            LLM_MODEL="gemini-3.8-flash",
            LLM_FALLBACK_MODELS=(),
            LLM_MAX_TOKENS=1024,
        )
        self.service.prompt_manager = PromptManager()
        self.service._quota_manager = ModelQuotaManager(
            base_cooldown_seconds=60, max_cooldown_seconds=300
        )
        self.service._client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock())
        )
        self.chunks = [
            {
                "chunk_id": "chunk-a1",
                "page": 2,
                "source": "biology.pdf",
                "page_content": "Photosynthesis converts sunlight into glucose in chloroplasts.",
                "score": 0.91,
            },
            {
                "chunk_id": "chunk-a2",
                "page": 3,
                "source": "biology.pdf",
                "page_content": "Chlorophyll absorbs red and blue wavelengths of light.",
                "score": 0.78,
            },
        ]

    def _set_model_response(self, raw_text: str):
        self.service._client.models.generate_content.return_value = SimpleNamespace(
            text=raw_text,
            usage_metadata=SimpleNamespace(
                prompt_token_count=120,
                cached_content_token_count=30,
                candidates_token_count=25,
            ),
        )

    def _assert_refused(self, result):
        self.assertEqual(
            result.text,
            "I couldn't verify an answer from the uploaded document. Please check that the relevant information is present in the document.",
        )
        self.assertIsNotNone(result.rag_answer)
        self.assertFalse(result.rag_answer.grounded)
        self.assertEqual(result.rag_answer.citations, [])
        self.assertEqual(result.rag_answer.refusal_reason, "insufficient_context")

    def test_gemini_rag_uses_json_mode_without_unsupported_provider_schema(self):
        self._set_model_response(self._json.dumps({
            "answer": "Photosynthesis converts sunlight into glucose.",
            "citations": [{"chunk_id": "chunk-a1", "page": 2, "source": "biology.pdf"}],
            "evidence": [{"claim": "Photosynthesis converts sunlight into glucose.", "quote": "Photosynthesis converts sunlight into glucose in chloroplasts.", "chunk_id": "chunk-a1"}],
            "grounded": True,
        }))

        result = self.service.generate_rag(
            user_query="What does photosynthesis do?",
            retrieved_chunks=self.chunks,
            session_id="session-json-mode",
        )

        self.assertTrue(result.rag_answer.grounded)
        call = self.service._client.models.generate_content.call_args
        config = call.kwargs["config"]
        self.assertEqual(config.response_mime_type, "application/json")
        self.assertIsNone(config.response_schema)

    def test_valid_response_returns_grounded_answer_and_trusted_citations(self):
        self._set_model_response(self._json.dumps({
            "answer": "**Photosynthesis** converts sunlight into glucose.",
            "citations": [{"chunk_id": "chunk-a1", "page": 2, "source": "biology.pdf"}],
            "evidence": [{"claim": "Photosynthesis converts sunlight into glucose.", "quote": "Photosynthesis converts sunlight into glucose in chloroplasts.", "chunk_id": "chunk-a1"}],
            "grounded": True,
        }))

        result = self.service.generate_rag(
            user_query="What does photosynthesis do?",
            retrieved_chunks=self.chunks,
            session_id="session-1",
        )

        self.assertEqual(result.text, "Photosynthesis converts sunlight into glucose.")
        self.assertTrue(result.rag_answer.grounded)
        self.assertEqual(len(result.rag_answer.citations), 1)
        citation = result.rag_answer.citations[0]
        self.assertEqual(citation.chunk_id, "chunk-a1")
        self.assertEqual(citation.page, 2)
        self.assertEqual(citation.source, "biology.pdf")
        self.assertEqual(result.prompt_tokens, 120)
        self.assertEqual(result.cached_tokens, 30)
        self.assertEqual(result.completion_tokens, 25)

    def test_verbatim_quote_cannot_support_an_unrelated_answer_claim(self):
        self._set_model_response(self._json.dumps({
            "answer": "Plants produce oxygen.",
            "citations": [{"chunk_id": "chunk-a1", "page": 2, "source": "biology.pdf"}],
            "evidence": [{
                "claim": "Plants produce oxygen.",
                "quote": "Photosynthesis converts sunlight into glucose in chloroplasts.",
                "chunk_id": "chunk-a1",
            }],
            "grounded": True,
        }))
        result = self.service.generate_rag(
            user_query="What does photosynthesis produce?",
            retrieved_chunks=self.chunks,
            session_id="session-unsupported-claim",
        )
        self._assert_refused(result)

    def test_fabricated_citation_is_rejected(self):
        self._set_model_response(self._json.dumps({
            "answer": "Plants convert sunlight into glucose.",
            "citations": [
                {"chunk_id": "chunk-a1", "page": 2, "source": "biology.pdf"},
                {"chunk_id": "fabricated-chunk-999", "page": 9, "source": "biology.pdf"},
            ],
            "grounded": True,
        }))

        result = self.service.generate_rag(
            user_query="What does photosynthesis do?",
            retrieved_chunks=self.chunks,
            session_id="session-1",
        )

        self._assert_refused(result)

    def test_ungrounded_response_is_refused(self):
        self._set_model_response(self._json.dumps({
            "answer": "This is probably related to general plant biology.",
            "citations": [{"chunk_id": "chunk-a1", "page": 2, "source": "biology.pdf"}],
            "grounded": False,
        }))

        result = self.service.generate_rag(
            user_query="What does photosynthesis do?",
            retrieved_chunks=self.chunks,
            session_id="session-1",
        )

        self._assert_refused(result)

    def test_missing_citations_are_refused(self):
        self._set_model_response(self._json.dumps({
            "answer": "Photosynthesis converts sunlight into glucose.",
            "citations": [],
            "grounded": True,
        }))

        result = self.service.generate_rag(
            user_query="What does photosynthesis do?",
            retrieved_chunks=self.chunks,
            session_id="session-1",
        )

        self._assert_refused(result)

    def test_malformed_json_fails_safely(self):
        self._set_model_response("{not valid json")

        result = self.service.generate_rag(
            user_query="What does photosynthesis do?",
            retrieved_chunks=self.chunks,
            session_id="session-1",
        )

        self._assert_refused(result)

    def test_invalid_response_schema_is_rejected(self):
        for bad_payload in (
            {
                "answer": "Photosynthesis converts sunlight into glucose.",
                "citations": [{"chunk_id": "chunk-a1", "page": 2, "source": "biology.pdf"}],
                "grounded": True,
                "unexpected_extra": "forbidden",
            },
            {
                "answer": "Photosynthesis converts sunlight into glucose.",
                "citations": [{"chunk_id": "", "page": 2, "source": "biology.pdf"}],
                "grounded": True,
            },
            {
                "answer": "Photosynthesis converts sunlight into glucose.",
                "citations": [{"chunk_id": "chunk-a1", "page": 0, "source": "biology.pdf"}],
                "grounded": True,
            },
        ):
            with self.subTest(payload=bad_payload):
                self._set_model_response(self._json.dumps(bad_payload))
                result = self.service.generate_rag(
                    user_query="What does photosynthesis do?",
                    retrieved_chunks=self.chunks,
                    session_id="session-1",
                )
                self._assert_refused(result)

    def test_metadata_manipulation_is_overwritten_with_trusted_chunk_metadata(self):
        self._set_model_response(self._json.dumps({
            "answer": "Chlorophyll absorbs red and blue light.",
            "citations": [
                {"chunk_id": "chunk-a2", "page": 999, "source": "forged-source.pdf"},
                {"chunk_id": "chunk-a2", "page": 1, "source": "another-forged.pdf"},
            ],
            "evidence": [{"claim": "Chlorophyll absorbs red and blue light.", "quote": "Chlorophyll absorbs red and blue wavelengths of light.", "chunk_id": "chunk-a2"}],
            "grounded": True,
        }))

        result = self.service.generate_rag(
            user_query="What does chlorophyll absorb?",
            retrieved_chunks=self.chunks,
            session_id="session-1",
        )

        self.assertTrue(result.rag_answer.grounded)
        self.assertEqual(len(result.rag_answer.citations), 1)
        citation = result.rag_answer.citations[0]
        self.assertEqual(citation.chunk_id, "chunk-a2")
        self.assertEqual(citation.page, 3)
        self.assertEqual(citation.source, "biology.pdf")

    def test_transient_gemini_outage_returns_retrieved_excerpts_with_citations(self):
        class ProviderUnavailable(Exception):
            code = 503

        with patch.object(
            self.service,
            "_generate_with_fallback",
            side_effect=ProviderUnavailable("503 UNAVAILABLE"),
        ):
            result = self.service.generate_rag(
                user_query="What does photosynthesis do?",
                retrieved_chunks=self.chunks,
                session_id="session-provider-outage",
            )

        self.assertTrue(result.rag_answer.grounded)
        self.assertIn("temporarily unavailable", result.text)
        self.assertIn(self.chunks[0]["page_content"], result.text)
        self.assertIn(self.chunks[1]["page_content"], result.text)
        self.assertEqual(
            [citation.chunk_id for citation in result.rag_answer.citations],
            ["chunk-a1", "chunk-a2"],
        )
        self.assertEqual(
            [citation.page for citation in result.rag_answer.citations],
            [2, 3],
        )
        self.assertEqual(
            [citation.source for citation in result.rag_answer.citations],
            ["biology.pdf", "biology.pdf"],
        )
        self.assertEqual(len(result.rag_answer.evidence), 2)
        self.assertTrue(all(item.quote == item.claim for item in result.rag_answer.evidence))

    def test_loaded_pdf_uses_one_based_pages_through_retrieval_and_citations(self):
        import os
        import tempfile
        from pathlib import Path
        import PyPDF2
        from app.services.document_loader import DocumentLoaderService
        from app.services.text_splitter_service import TextSplitterService

        fake_pages = [
            SimpleNamespace(extract_text=lambda: "Photosynthesis converts sunlight into glucose inside leaves."),
            SimpleNamespace(extract_text=lambda: "Cellular respiration breaks down glucose to release ATP energy."),
        ]
        fake_reader = SimpleNamespace(pages=fake_pages)

        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.dict(os.environ, {"CHROMA_PERSIST_DIRECTORY": tmpdir}), \
             patch.object(AppConfig, "VECTOR_STORE_BACKEND", "local"), \
             patch.object(PyPDF2, "PdfReader", return_value=fake_reader):
            pdf_path = str(Path(tmpdir) / "biology.pdf")
            Path(pdf_path).write_bytes(b"%PDF-1.7 mock")

            docs = DocumentLoaderService.load_single_pdf(pdf_path)
            self.assertEqual([doc.metadata["page"] for doc in docs], [1, 2])

            chunks = TextSplitterService.chunk_documents(docs)
            self.assertEqual([chunk.metadata["page"] for chunk in chunks], [1, 2])

            store = VectorStoreService(session_id="pdf-page-session")
            store.create_and_save_db(chunks, document_name="biology.pdf")
            rag = RAGService(session_id="pdf-page-session")

            first_hits = rag.retrieve("photosynthesis sunlight leaves", k=1)
            second_hits = rag.retrieve("cellular respiration ATP energy", k=1)
            self.assertEqual(first_hits[0]["page"], 1)
            self.assertEqual(second_hits[0]["page"], 2)

            # Verify first-page and second-page citations pass RAGCitation validation
            # and ignore model-forged metadata.
            for hit, expected_page in ((first_hits[0], 1), (second_hits[0], 2)):
                self._set_model_response(self._json.dumps({
                    "answer": hit["page_content"],
                    "citations": [{"chunk_id": hit["chunk_id"], "page": 99, "source": "forged.pdf"}],
                    "evidence": [{"claim": hit["page_content"], "quote": hit["page_content"], "chunk_id": hit["chunk_id"]}],
                    "grounded": True,
                }))
                result = self.service.generate_rag(
                    user_query="Summarize this section",
                    retrieved_chunks=[hit],
                    session_id="pdf-page-session",
                )
                self.assertTrue(result.rag_answer.grounded)
                self.assertEqual(len(result.rag_answer.citations), 1)
                self.assertEqual(result.rag_answer.citations[0].page, expected_page)
                self.assertEqual(result.rag_answer.citations[0].source, "biology.pdf")

    def test_legacy_zero_based_page_in_persisted_index_does_not_break_citation(self):
        legacy_db = SimpleNamespace(
            document_name="legacy.pdf",
            similarity_search=lambda **kwargs: [
                SimpleNamespace(
                    page_content="Photosynthesis uses light energy.",
                    metadata={"page": 0, "score": 0.9},
                )
            ],
        )
        rag = RAGService(vector_db=legacy_db)
        hits = rag.retrieve("photosynthesis")
        self.assertIsNone(hits[0]["page"])

        self._set_model_response(self._json.dumps({
            "answer": "Photosynthesis uses light energy.",
            "citations": [{"chunk_id": hits[0]["chunk_id"], "page": 5, "source": "forged.pdf"}],
            "evidence": [{"claim": "Photosynthesis uses light energy.", "quote": "Photosynthesis uses light energy.", "chunk_id": hits[0]["chunk_id"]}],
            "grounded": True,
        }))
        result = self.service.generate_rag(
            user_query="What uses light energy?",
            retrieved_chunks=hits,
            session_id="legacy-session",
        )
        self.assertTrue(result.rag_answer.grounded)
        self.assertIsNone(result.rag_answer.citations[0].page)
        self.assertEqual(result.rag_answer.citations[0].source, "legacy.pdf")


if __name__ == "__main__":
    unittest.main()
