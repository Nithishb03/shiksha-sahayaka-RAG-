"""Tests for production deployment configuration and sanitized /debug/status."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import redis

from app import create_app
from app.config import AppConfig


class ProductionConfigTests(unittest.TestCase):
    def _clean_env(self, **overrides):
        removed = {
            "FLASK_ENV",
            "FLASK_SECRET_KEY",
            "FLASK_DEBUG",
            "VERCEL",
            "RENDER",
            "RENDER_SERVICE_ID",
            "VECTOR_STORE_BACKEND",
            "REDIS_URL",
            "REDIS_HOST",
            "REDIS_USERNAME",
            "REDIS_PASSWORD",
            "GEMINI_API_KEY",
        }
        base = {k: v for k, v in os.environ.items() if k not in removed}
        base.update(overrides)
        return base

    def test_docker_and_render_env_resolve_production_defaults(self):
        dockerfile = (Path(__file__).resolve().parent.parent / "Dockerfile").read_text(
            encoding="utf-8"
        )
        self.assertIn("ENV FLASK_ENV=production", dockerfile)
        self.assertIn("ENV VECTOR_STORE_BACKEND=redis", dockerfile)

        with patch.dict(os.environ, self._clean_env(RENDER="true"), clear=True):
            render_cfg = AppConfig.from_env()
            self.assertEqual(render_cfg.ENVIRONMENT, "production")
            self.assertEqual(render_cfg.VECTOR_STORE_BACKEND, "redis")
            self.assertFalse(render_cfg.DEBUG)
            self.assertIsNone(render_cfg.SECRET_KEY)
            self.assertIsNone(render_cfg.REDIS_HOST)

        with patch.dict(
            os.environ,
            self._clean_env(FLASK_ENV="production", FLASK_DEBUG="true"),
            clear=True,
        ):
            docker_cfg = AppConfig.from_env()
            self.assertEqual(docker_cfg.ENVIRONMENT, "production")
            self.assertEqual(docker_cfg.VECTOR_STORE_BACKEND, "redis")
            self.assertFalse(docker_cfg.DEBUG)
            self.assertIsNone(docker_cfg.SECRET_KEY)
            self.assertIsNone(docker_cfg.REDIS_HOST)

    def test_missing_or_weak_production_secret_is_rejected(self):
        for secret in (
            None,
            "too-short",
            "dev-secret-key-change-in-production",
            "replace-with-a-random-secret-at-least-32-characters",
        ):
            with self.subTest(secret=secret):
                env = self._clean_env(
                    FLASK_ENV="production",
                    REDIS_URL="redis://redis.internal:6379/0",
                )
                if secret is not None:
                    env["FLASK_SECRET_KEY"] = secret
                with patch.dict(os.environ, env, clear=True):
                    cfg = AppConfig.from_env()
                    with self.assertRaisesRegex(RuntimeError, "FLASK_SECRET_KEY"):
                        create_app(cfg)

    def test_missing_or_local_production_redis_configuration_fails_closed(self):
        strong_secret = "p" * 40

        # Production must reject local vector-store backend.
        with patch.dict(
            os.environ,
            self._clean_env(
                FLASK_ENV="production",
                FLASK_SECRET_KEY=strong_secret,
                VECTOR_STORE_BACKEND="local",
                REDIS_URL="redis://redis.internal:6379/0",
            ),
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "VECTOR_STORE_BACKEND"):
                create_app(AppConfig.from_env())

        # Production must reject missing REDIS_URL and REDIS_HOST.
        with patch.dict(
            os.environ,
            self._clean_env(
                FLASK_ENV="production",
                FLASK_SECRET_KEY=strong_secret,
            ),
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "REDIS_URL or REDIS_HOST"):
                create_app(AppConfig.from_env())

        # Unreachable Redis in production must fail startup rather than falling back.
        with patch.dict(
            os.environ,
            self._clean_env(
                FLASK_ENV="production",
                FLASK_SECRET_KEY=strong_secret,
                REDIS_URL="redis://unreachable-host:6379/0",
            ),
            clear=True,
        ), patch.object(redis.Redis, "from_url", side_effect=ConnectionError("down")):
            with self.assertRaisesRegex(RuntimeError, "Active Redis connection"):
                create_app(AppConfig.from_env())

    def test_valid_production_and_vercel_configurations_start_with_safe_debug_status(self):
        strong_secret = "s" * 48
        fake_redis = Mock()
        fake_redis.ping.return_value = True

        for extra_env in (
            {"FLASK_ENV": "production", "FLASK_DEBUG": "true"},
            {"VERCEL": "1"},
        ):
            with self.subTest(env=extra_env), tempfile.TemporaryDirectory() as tmpdir:
                env = self._clean_env(
                    FLASK_SECRET_KEY=strong_secret,
                    REDIS_URL="rediss://default:super-secret-pass@redis.example.com:6379",
                    REDIS_USERNAME="prod_user",
                    REDIS_PASSWORD="super-secret-password",
                    GEMINI_API_KEY="AIza-fake-test-key",
                    UPLOAD_FOLDER=str(Path(tmpdir) / "uploads"),
                    AUDIO_FOLDER=str(Path(tmpdir) / "audio"),
                    **extra_env,
                )
                with patch.dict(os.environ, env, clear=True), \
                     patch.object(redis.Redis, "from_url", return_value=fake_redis):
                    cfg = AppConfig.from_env()
                    app = create_app(cfg)

                self.assertEqual(app.config["ENVIRONMENT"], "production")
                self.assertFalse(app.config["DEBUG"])
                self.assertEqual(app.config["VECTOR_STORE_BACKEND"], "redis")
                self.assertFalse(hasattr(app, "rag_service"))

                with app.test_client() as client:
                    response = client.get("/debug/status")
                self.assertEqual(response.status_code, 200)
                payload = response.get_json()
                self.assertEqual(
                    payload,
                    {
                        "environment": "production",
                        "debug": False,
                        "llm_configured": True,
                        "vector_store_backend": "redis",
                        "rag_scope": "per_request_session",
                        "rag_initialized_per_request": True,
                        "rag_available": True,
                        "redis_configured": True,
                        "redis_connected": True,
                    },
                )
                raw = response.get_data(as_text=True)
                for secret_text in (
                    strong_secret,
                    "super-secret-pass",
                    "super-secret-password",
                    "prod_user",
                    "redis.example.com",
                    "AIza-fake-test-key",
                    "active_document",
                ):
                    self.assertNotIn(secret_text, raw)

                # Simulate Redis outage after startup: debug status reports unavailable safely.
                fake_redis.ping.return_value = False
                with app.test_client() as client:
                    degraded = client.get("/debug/status").get_json()
                self.assertFalse(degraded["redis_connected"])
                self.assertFalse(degraded["rag_available"])
                fake_redis.ping.return_value = True

    def test_local_development_configuration_remains_functional(self):
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch.dict(
                 os.environ,
                 self._clean_env(
                     UPLOAD_FOLDER=str(Path(tmpdir) / "uploads"),
                     AUDIO_FOLDER=str(Path(tmpdir) / "audio"),
                 ),
                 clear=True,
             ), \
             patch.object(redis, "Redis", side_effect=ConnectionError("local redis not running")):
            cfg = AppConfig.from_env()
            self.assertEqual(cfg.ENVIRONMENT, "development")
            self.assertEqual(cfg.VECTOR_STORE_BACKEND, "local")
            self.assertEqual(cfg.REDIS_HOST, "localhost")
            self.assertTrue(cfg.SECRET_KEY)

            app = create_app(cfg)
            self.assertFalse(hasattr(app, "rag_service"))

            with app.test_client() as client:
                response = client.get("/debug/status")
            self.assertEqual(response.status_code, 200)
            payload = response.get_json()
            self.assertEqual(payload["environment"], "development")
            self.assertEqual(payload["vector_store_backend"], "local")
            self.assertEqual(payload["rag_scope"], "per_request_session")
            self.assertTrue(payload["rag_initialized_per_request"])
            self.assertTrue(payload["rag_available"])
            self.assertFalse(payload["redis_connected"])


if __name__ == "__main__":
    unittest.main()
