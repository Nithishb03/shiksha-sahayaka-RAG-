"""Integration tests for the quota manager against a real Redis server.

These tests run in CI with the Redis service container and skip locally when
QUOTA_TEST_REDIS_URL is not configured.
"""
import os
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor

import redis

from app.services.model_quota_manager import ModelQuotaManager


REDIS_URL = os.getenv("QUOTA_TEST_REDIS_URL")


@unittest.skipUnless(REDIS_URL, "QUOTA_TEST_REDIS_URL is not configured")
class RedisQuotaIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
        self.client.ping()
        self.prefix = f"quota-integration:{uuid.uuid4().hex}:"
        self.manager = ModelQuotaManager(
            base_cooldown_seconds=2,
            max_cooldown_seconds=8,
            redis_client=self.client,
            key_prefix=self.prefix,
            redis_retention_seconds=30,
        )

    def tearDown(self):
        for key in self.client.scan_iter(match=f"{self.prefix}*"):
            self.client.delete(key)
        self.client.close()

    def test_real_redis_shares_cooldown_between_manager_instances(self):
        other = ModelQuotaManager(
            base_cooldown_seconds=2,
            max_cooldown_seconds=8,
            redis_client=self.client,
            key_prefix=self.prefix,
            redis_retention_seconds=30,
        )

        status = self.manager.record_quota_error("primary", RuntimeError("429"))

        self.assertEqual(status.quota_failures, 1)
        self.assertFalse(other.is_available("primary"))
        self.assertGreater(other.remaining_seconds("primary"), 0)

    def test_lua_counter_is_atomic_for_concurrent_failures(self):
        workers = 8
        with ThreadPoolExecutor(max_workers=workers) as pool:
            statuses = list(pool.map(
                lambda _: self.manager.record_quota_error(
                    "primary", RuntimeError("429")
                ),
                range(workers),
            ))

        stored = self.client.hgetall(f"{self.prefix}primary")
        self.assertEqual(int(stored["quota_failures"]), workers)
        self.assertEqual(max(s.quota_failures for s in statuses), workers)

    def test_success_deletes_redis_cooldown_and_failure_history(self):
        self.manager.record_quota_error("primary", RuntimeError("429"))
        key = f"{self.prefix}primary"
        self.assertTrue(self.client.exists(key))

        self.manager.record_success("primary")

        self.assertFalse(self.client.exists(key))
        self.assertTrue(self.manager.is_available("primary"))

    def test_local_outage_failures_override_stale_redis_state_after_recovery(self):
        self.manager.record_quota_error("primary", RuntimeError("initial 429"))
        redis_client = self.manager._redis
        self.manager._redis = None
        self.manager.record_quota_error("primary", RuntimeError("outage 429"))
        self.manager._redis = redis_client

        status = self.manager.get_status("primary")
        self.assertEqual(status.quota_failures, 2)
        self.assertGreater(status.remaining_seconds(time.time()), 0)

    def test_recovered_redis_write_continues_local_failure_counter(self):
        self.manager.record_quota_error("primary", RuntimeError("initial 429"))
        redis_client = self.manager._redis
        self.manager._redis = None
        self.manager.record_quota_error("primary", RuntimeError("outage 429"))
        self.manager._redis = redis_client

        status = self.manager.record_quota_error("primary", RuntimeError("recovered 429"))
        stored = self.client.hgetall(f"{self.prefix}primary")
        self.assertEqual(status.quota_failures, 3)
        self.assertEqual(int(stored["quota_failures"]), 3)


if __name__ == "__main__":
    unittest.main()
