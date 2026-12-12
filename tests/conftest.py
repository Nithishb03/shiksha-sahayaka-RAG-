"""Shared offline Flask test fixtures."""
import pytest
from types import SimpleNamespace


class FakeMemory:
    def __init__(self, healthy=True):
        self.healthy = healthy
        self.messages = []

    def health_check(self):
        return self.healthy

    def add_to_conversation(self, session_id, role, content):
        self.messages.append((session_id, role, content))

    def clear_conversation(self, session_id):
        return None


class FakeTTS:
    def synthesize(self, text):
        return None


class FakeSTT:
    def transcribe(self, path):
        return "transcribed question"


@pytest.fixture
def app(tmp_path):
    from app import create_app

    config = SimpleNamespace(
        TESTING=True,
        FLASK_ENV="testing",
        SECRET_KEY="test-secret-key",
        INGEST_API_KEY="test-ingest-key",
        GEMINI_API_KEY="test-gemini-key",
        QDRANT_URL="https://qdrant.test",
        QDRANT_API_KEY="test-qdrant-key",
        REDIS_URL="redis://localhost:6379",
        UPLOAD_FOLDER=str(tmp_path / "uploads"),
        AUDIO_FOLDER=str(tmp_path / "audio"),
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,
        SESSION_COOKIE_SECURE=False,
    )
    application = create_app(config)
    application.memory_service = FakeMemory()
    application.stt_service = FakeSTT()
    application.tts_service = FakeTTS()
    application.llm_service = object()
    application.rag_service = None
    return application


@pytest.fixture
def client(app):
    return app.test_client()
