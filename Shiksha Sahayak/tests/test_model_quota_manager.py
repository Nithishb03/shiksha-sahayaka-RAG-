"""Tests for per-model quota cooldown tracking."""

import unittest

from app.services.model_quota_manager import ModelQuotaManager


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class ModelQuotaManagerTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.manager = ModelQuotaManager(
            base_cooldown_seconds=10,
            max_cooldown_seconds=25,
            clock=self.clock,
        )

    def test_new_model_is_available(self):
        self.assertTrue(self.manager.is_available("primary"))

    def test_quota_error_temporarily_blocks_model(self):
        self.manager.record_quota_error("primary", RuntimeError("quota exceeded"))
        self.assertFalse(self.manager.is_available("primary"))
        self.assertEqual(
            self.manager.get_status("primary").remaining_seconds(self.clock()),
            10,
        )

    def test_model_recovers_automatically_after_cooldown(self):
        self.manager.record_quota_error("primary", RuntimeError("429"))
        self.clock.advance(10)
        self.assertTrue(self.manager.is_available("primary"))

    def test_repeated_quota_errors_increase_cooldown_to_cap(self):
        first = self.manager.record_quota_error("primary", RuntimeError("429"))
        second = self.manager.record_quota_error("primary", RuntimeError("429"))
        third = self.manager.record_quota_error("primary", RuntimeError("429"))
        self.assertEqual(first.remaining_seconds(self.clock()), 10)
        self.assertEqual(second.remaining_seconds(self.clock()), 20)
        self.assertEqual(third.remaining_seconds(self.clock()), 25)
        self.assertEqual(third.quota_failures, 3)

    def test_success_clears_quota_history(self):
        self.manager.record_quota_error("primary", RuntimeError("429"))
        self.manager.record_success("primary")
        status = self.manager.get_status("primary")
        self.assertEqual(status.quota_failures, 0)
        self.assertTrue(self.manager.is_available("primary"))

    def test_models_are_tracked_independently(self):
        self.manager.record_quota_error("primary", RuntimeError("429"))
        self.assertFalse(self.manager.is_available("primary"))
        self.assertTrue(self.manager.is_available("secondary"))

    def test_invalid_cooldown_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            ModelQuotaManager(base_cooldown_seconds=0)
        with self.assertRaises(ValueError):
            ModelQuotaManager(base_cooldown_seconds=20, max_cooldown_seconds=10)


if __name__ == "__main__":
    unittest.main()
