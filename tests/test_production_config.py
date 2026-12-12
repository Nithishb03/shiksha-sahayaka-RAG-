"""Production reverse-proxy configuration tests."""
from types import SimpleNamespace
from unittest.mock import patch

from flask import jsonify, request

from app import create_app


def test_production_proxyfix_honors_render_forwarded_https_and_host(tmp_path):
    config = SimpleNamespace(
        TESTING=True,
        FLASK_ENV="production",
        SECRET_KEY="production-test-secret",
        INGEST_API_KEY="production-test-ingest-key",
        GEMINI_API_KEY="production-test-gemini-key",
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

    @application.get("/proxy-check")
    def proxy_check():
        return jsonify({
            "secure": request.is_secure,
            "host": request.host,
            "remote_addr": request.remote_addr,
        })

    client = application.test_client()
    proxy_response = client.get("/proxy-check", headers={
        "X-Forwarded-Proto": "https",
        "X-Forwarded-Host": "study.example.test",
        "X-Forwarded-For": "203.0.113.10",
    })
    assert proxy_response.get_json() == {
        "secure": True,
        "host": "study.example.test",
        "remote_addr": "203.0.113.10",
    }

    response = client.post(
        "/api/admin/login", json={"api_key": "production-test-ingest-key"}
    )
    assert response.status_code == 200
    assert "Secure" in response.headers["Set-Cookie"]
