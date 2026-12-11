"""Production reverse-proxy configuration tests."""
from types import SimpleNamespace
from unittest.mock import patch

from flask import request

from app import create_app


def test_production_proxyfix_honors_render_forwarded_https_and_host(tmp_path):
    config = SimpleNamespace(
        TESTING=True,
        FLASK_ENV="production",
        SECRET_KEY="production-test-secret",
        INGEST_API_KEY="production-test-ingest-key",
        GROQ_API_KEY="production-test-groq-key",
        QDRANT_URL="https://qdrant.example.test",
        QDRANT_API_KEY="production-test-qdrant-key",
        REDIS_URL="rediss://default:password@redis.example.test:6379",
        UPLOAD_FOLDER=str(tmp_path / "uploads"),
        AUDIO_FOLDER=str(tmp_path / "audio"),
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,
        SESSION_COOKIE_SECURE=True,
    )
    with patch("app.initialize_services"):
        application = create_app(config)

    with application.test_request_context(
        "/", headers={
            "X-Forwarded-Proto": "https",
            "X-Forwarded-Host": "study.example.test",
            "X-Forwarded-For": "203.0.113.10",
        },
    ):
        assert request.is_secure
        assert request.host == "study.example.test"
        assert request.remote_addr == "203.0.113.10"

    response = application.test_client().post(
        "/api/admin/login", json={"api_key": "production-test-ingest-key"}
    )
    assert response.status_code == 200
    assert "Secure" in response.headers["Set-Cookie"]
