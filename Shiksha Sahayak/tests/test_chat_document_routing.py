"""Tests that an active uploaded PDF is used for natural follow-up questions."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flask import Flask

from app.routes.chat import _process_text_query


class ActiveDocumentRoutingTests(unittest.TestCase):
    def _app(self):
        app = Flask(__name__)
        app.secret_key = "test-secret"
        return app

    def _services(self):
        memory = Mock()
        memory.get_conversation_history.return_value = []
        tts = Mock()
        tts.synthesize.return_value = None
        return memory, tts

    def test_natural_question_uses_active_pdf_without_saying_pdf(self):
        chunks = [{
            "chunk_id": "chunk-1",
            "page": 1,
            "source": "shadowfax.pdf",
            "page_content": "The interview starts at 9:30 AM.",
            "score": 0.02,
        }]
        rag = SimpleNamespace(
            vector_db=SimpleNamespace(documents=[{"page_content": "interview schedule"}]),
            vector_service=SimpleNamespace(redis_key="test:session-key"),
            retrieve=Mock(return_value=chunks),
            is_document_overview_query=Mock(return_value=False),
        )

        class FakeRAGService:
            def __new__(cls, **kwargs):
                return rag

            @staticmethod
            def is_document_query(_query):
                return False

            @staticmethod
            def is_document_overview_query(_query):
                return False

        llm = Mock()
        llm.generate_rag.return_value = SimpleNamespace(
            text="The interview starts at 9:30 AM.",
            rag_answer=SimpleNamespace(grounded=True, citations=[]),
            prompt_tokens=10, cached_tokens=0,
            cache_hit_rate=0.0, completion_tokens=8,
        )
        memory, tts = self._services()

        with self._app().test_request_context("/chat", method="POST"):
            with patch("app.routes.chat.RAGService", FakeRAGService):
                result = _process_text_query(
                    "session-1", "What time does the interview start?",
                    llm, memory, tts,
                )

        rag.retrieve.assert_called_once_with("What time does the interview start?")
        llm.generate_rag.assert_called_once()
        llm.generate.assert_not_called()
        self.assertEqual(result["text"], "The interview starts at 9:30 AM.")

    def test_general_chat_remains_available_when_no_pdf_is_active(self):
        class FakeRAGService:
            def __init__(self, **kwargs):
                self.vector_db = None
                self.vector_service = SimpleNamespace(redis_key="test:session-key")

            @staticmethod
            def is_document_query(_query):
                return False

            @staticmethod
            def is_document_overview_query(_query):
                return False

        llm = Mock()
        llm.generate.return_value = SimpleNamespace(
            text="Hello!",
            prompt_tokens=10, cached_tokens=0,
            cache_hit_rate=0.0, completion_tokens=4,
        )
        memory, tts = self._services()

        with self._app().test_request_context("/chat", method="POST"):
            with patch("app.routes.chat.RAGService", FakeRAGService):
                result = _process_text_query(
                    "session-2", "Hello",
                    llm, memory, tts,
                )

        llm.generate.assert_called_once()
        llm.generate_rag.assert_not_called()
        self.assertEqual(result["text"], "Hello!")


if __name__ == "__main__":
    unittest.main()
