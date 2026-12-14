"""Environment detection tests for hosted deployment safety."""

import unittest
from unittest.mock import patch

from app.config import _resolve_environment, _build_env_values


class EnvironmentResolutionTests(unittest.TestCase):
    def test_vercel_forces_production_even_with_development_override(self):
        with patch.dict("os.environ", {
            "VERCEL": "1",
            "FLASK_ENV": "development",
            "VECTOR_STORE_BACKEND": "local",
        }, clear=True):
            self.assertEqual(_resolve_environment(), "production")
            values = _build_env_values()
            self.assertEqual(values["VECTOR_STORE_BACKEND"], "redis")
            self.assertFalse(values["DEBUG"])

    def test_render_forces_production_even_with_development_override(self):
        with patch.dict("os.environ", {
            "RENDER": "true",
            "FLASK_ENV": "development",
            "VECTOR_STORE_BACKEND": "local",
        }, clear=True):
            self.assertEqual(_resolve_environment(), "production")
            self.assertEqual(_build_env_values()["VECTOR_STORE_BACKEND"], "redis")

    def test_local_explicit_environment_is_respected(self):
        with patch.dict("os.environ", {"FLASK_ENV": "testing"}, clear=True):
            self.assertEqual(_resolve_environment(), "testing")

    def test_local_defaults_to_development(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(_resolve_environment(), "development")


if __name__ == "__main__":
    unittest.main()
