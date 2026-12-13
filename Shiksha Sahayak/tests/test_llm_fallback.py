"""Unit tests for classified Gemini generation fallback."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from app.services.llm_service import LLMService
from app.services.model_quota_manager import ModelQuotaManager


class ProviderError(Exception):
    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


class LLMFallbackTests(unittest.TestCase):
    def setUp(self):
        self.service = object.__new__(LLMService)
        self.service.config = SimpleNamespace(LLM_FALLBACK_MODELS=("secondary-model",))
        self.service._quota_manager = ModelQuotaManager(
            base_cooldown_seconds=60, max_cooldown_seconds=300
        )
        self.service._client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock())
        )

    def test_quota_error_uses_secondary_model(self):
        expected = SimpleNamespace(text="recovered")
        self.service._client.models.generate_content.side_effect = [
            ProviderError("quota exceeded", 429),
            expected,
        ]

        result = self.service._generate_with_fallback(
            model="primary-model", contents="hello", config=None
        )

        self.assertIs(result, expected)
        self.assertEqual(
            [call.kwargs["model"] for call in self.service._client.models.generate_content.call_args_list],
            ["primary-model", "secondary-model"],
        )

    def test_transient_server_error_uses_secondary_model(self):
        expected = SimpleNamespace(text="recovered")
        self.service._client.models.generate_content.side_effect = [
            ProviderError("server unavailable", 503),
            expected,
        ]

        result = self.service._generate_with_fallback(
            model="primary-model", contents="hello", config=None
        )

        self.assertIs(result, expected)
        self.assertEqual(self.service._client.models.generate_content.call_count, 2)

    def test_non_retryable_error_does_not_call_secondary(self):
        error = ProviderError("invalid API key", 401)
        self.service._client.models.generate_content.side_effect = error

        with self.assertRaises(ProviderError):
            self.service._generate_with_fallback(
                model="primary-model", contents="hello", config=None
            )

        self.assertEqual(self.service._client.models.generate_content.call_count, 1)

    def test_error_classification(self):
        self.assertEqual(
            LLMService.classify_generation_error(ProviderError("rate limit", 429)),
            "quota",
        )
        self.assertEqual(
            LLMService.classify_generation_error(ProviderError("backend unavailable", 503)),
            "transient",
        )
        self.assertEqual(
            LLMService.classify_generation_error(ProviderError("invalid request", 400)),
            "non_retryable",
        )

    def test_quota_cooldown_skips_primary_on_next_request(self):
        self.service._client.models.generate_content.side_effect = [
            ProviderError("quota exceeded", 429),
            SimpleNamespace(text="first fallback"),
            SimpleNamespace(text="second fallback"),
        ]

        first = self.service._generate_with_fallback(
            model="primary-model", contents="first", config=None
        )
        second = self.service._generate_with_fallback(
            model="primary-model", contents="second", config=None
        )

        self.assertEqual(first.text, "first fallback")
        self.assertEqual(second.text, "second fallback")
        called_models = [
            call.kwargs["model"]
            for call in self.service._client.models.generate_content.call_args_list
        ]
        self.assertEqual(
            called_models,
            ["primary-model", "secondary-model", "secondary-model"],
        )

    def test_all_models_in_cooldown_are_not_called(self):
        self.service._quota_manager.record_quota_error(
            "primary-model", ProviderError("quota", 429)
        )
        self.service._quota_manager.record_quota_error(
            "secondary-model", ProviderError("quota", 429)
        )

        with self.assertRaisesRegex(RuntimeError, "All configured generation models"):
            self.service._generate_with_fallback(
                model="primary-model", contents="hello", config=None
            )

        self.service._client.models.generate_content.assert_not_called()

    def test_primary_model_is_retried_after_its_cooldown_expires(self):
        now = [100.0]
        self.service._quota_manager = ModelQuotaManager(
            base_cooldown_seconds=10,
            max_cooldown_seconds=30,
            clock=lambda: now[0],
        )
        primary_success = SimpleNamespace(text="primary recovered")
        self.service._client.models.generate_content.side_effect = [
            ProviderError("quota exceeded", 429),
            SimpleNamespace(text="fallback response"),
            primary_success,
        ]

        first = self.service._generate_with_fallback(
            model="primary-model", contents="first", config=None
        )
        now[0] += 10
        second = self.service._generate_with_fallback(
            model="primary-model", contents="second", config=None
        )

        self.assertEqual(first.text, "fallback response")
        self.assertIs(second, primary_success)
        called_models = [
            call.kwargs["model"]
            for call in self.service._client.models.generate_content.call_args_list
        ]
        self.assertEqual(
            called_models,
            ["primary-model", "secondary-model", "primary-model"],
        )

if __name__ == "__main__":
    unittest.main()
