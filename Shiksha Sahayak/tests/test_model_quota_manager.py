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

class FakeRedis:
    """Small shared Redis substitute for deterministic unit tests."""

    def __init__(self):
        self.data = {}
        self.fail = False

    def hgetall(self, key):
        if self.fail:
            raise ConnectionError("Redis unavailable")
        return dict(self.data.get(key, {}))

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, ex=None):
        self.data[key] = str(value)

    def eval(self, script, numkeys, key, reset_key, base, maximum, now, message, retention, local_failures=0):
        if self.fail:
            raise ConnectionError("Redis unavailable")
        self.data.pop(reset_key, None)
        state = self.data.setdefault(key, {})
        failures = max(
            int(state.get("quota_failures", 0)),
            int(local_failures),
        ) + 1
        cooldown = min(float(base) * (2 ** (failures - 1)), float(maximum))
        until = float(now) + cooldown
        state.update({
            "quota_failures": str(failures),
            "cooldown_until": str(until),
            "last_quota_error": message,
            "updated_at": str(now),
        })
        return [failures, until, cooldown]

    def delete(self, key):
        if self.fail:
            raise ConnectionError("Redis unavailable")
        self.data.pop(key, None)


class SharedRedisQuotaTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.redis = FakeRedis()
        self.first = ModelQuotaManager(
            base_cooldown_seconds=10,
            max_cooldown_seconds=30,
            clock=self.clock,
            redis_client=self.redis,
        )
        self.second = ModelQuotaManager(
            base_cooldown_seconds=10,
            max_cooldown_seconds=30,
            clock=self.clock,
            redis_client=self.redis,
        )

    def test_cooldown_is_shared_between_manager_instances(self):
        self.first.record_quota_error("primary", RuntimeError("429"))
        self.assertFalse(self.second.is_available("primary"))
        self.assertEqual(self.second.get_status("primary").quota_failures, 1)

    def test_repeated_failures_increment_shared_counter(self):
        self.first.record_quota_error("primary", RuntimeError("429"))
        status = self.second.record_quota_error("primary", RuntimeError("429"))
        self.assertEqual(status.quota_failures, 2)
        self.assertEqual(status.remaining_seconds(self.clock()), 20)

    def test_success_clears_shared_cooldown(self):
        self.first.record_quota_error("primary", RuntimeError("429"))
        self.second.record_success("primary")
        self.assertTrue(self.first.is_available("primary"))

    def test_redis_failure_uses_local_fallback(self):
        self.redis.fail = True
        status = self.first.record_quota_error("primary", RuntimeError("429"))
        self.assertEqual(status.quota_failures, 1)
        self.assertFalse(self.first.is_available("primary"))

    def test_shared_redis_cooldown_expires_automatically(self):
        self.first.record_quota_error("primary", RuntimeError("429"))
        self.assertFalse(self.second.is_available("primary"))

        self.clock.advance(10)

        self.assertTrue(self.second.is_available("primary"))

    def test_local_cooldown_survives_redis_recovery_without_shared_key(self):
        self.redis.fail = True
        self.first.record_quota_error("primary", RuntimeError("429"))
        self.redis.fail = False

        # A recovered Redis connection with no stored key must not erase
        # the cooldown recorded locally while Redis was unavailable.
        self.assertFalse(self.first.is_available("primary"))
        self.clock.advance(10)
        self.assertTrue(self.first.is_available("primary"))

    def test_newer_local_failures_win_over_stale_redis_state_after_recovery(self):
        self.first.record_quota_error("primary", RuntimeError("initial 429"))
        self.redis.fail = True
        self.first.record_quota_error("primary", RuntimeError("outage 429"))
        self.redis.fail = False

        status = self.first.get_status("primary")
        self.assertEqual(status.quota_failures, 2)
        self.assertEqual(status.remaining_seconds(self.clock()), 20)

    def test_redis_write_after_recovery_preserves_local_failure_history(self):
        self.first.record_quota_error("primary", RuntimeError("initial 429"))
        self.redis.fail = True
        self.first.record_quota_error("primary", RuntimeError("outage 429"))
        self.redis.fail = False

        status = self.first.record_quota_error("primary", RuntimeError("recovered 429"))
        self.assertEqual(status.quota_failures, 3)
        self.assertEqual(status.remaining_seconds(self.clock()), 30)

    def test_expired_local_state_keeps_failure_history_when_redis_key_is_missing(self):
        self.redis.fail = True
        self.first.record_quota_error("primary", RuntimeError("429"))
        self.clock.advance(10)
        self.redis.fail = False

        status = self.first.get_status("primary")
        self.assertEqual(status.quota_failures, 1)
        self.assertTrue(self.first.is_available("primary"))


if __name__ == "__main__":
    unittest.main()
