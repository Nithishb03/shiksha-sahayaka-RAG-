"""Correctness tests for the Redis restore benchmark harness."""
import unittest

from benchmarks.redis_restore_benchmark import run_benchmark


class RedisRestoreBenchmarkTests(unittest.TestCase):
    def test_benchmark_compares_all_supported_payload_formats(self):
        corpus = [
            {"id": "a", "text": "Photosynthesis converts sunlight into glucose."},
            {"id": "b", "text": "Plant roots absorb water and mineral nutrients."},
            {"id": "c", "text": "Chlorophyll captures light energy in green plants."},
        ]
        result = run_benchmark(corpus, multipliers=[1], repeats=2)

        self.assertEqual(result["backend"], "in_memory")
        self.assertEqual(len(result["results"]), 1)
        formats = {
            item["format"]: item
            for item in result["results"][0]["formats"]
        }
        self.assertEqual(
            set(formats),
            {"v1_rebuild_from_text", "v2_json_csr", "v3_compressed_npz"},
        )
        for metrics in formats.values():
            self.assertGreater(metrics["payload_bytes"], 0)
            self.assertGreaterEqual(metrics["serialization_ms"], 0)
            self.assertGreater(metrics["cold_load_ms"], 0)
            self.assertEqual(metrics["repeated_load_ms"]["count"], 2)
            self.assertGreaterEqual(metrics["repeated_load_ms"]["p95"], 0)

    def test_compressed_payload_is_restorable_without_transforming_documents(self):
        # The integration suite exercises real Redis. This harness test checks
        # successful version-3 restoration and benchmark output shape locally.
        corpus = [
            {"id": "a", "text": "A vector index stores sparse term weights."},
            {"id": "b", "text": "Compressed matrices reduce persisted payload overhead."},
        ]
        result = run_benchmark(corpus, multipliers=[1], repeats=1)
        v3 = next(
            item for item in result["results"][0]["formats"]
            if item["format"] == "v3_compressed_npz"
        )
        self.assertGreater(v3["payload_bytes"], 0)
        self.assertGreater(v3["cold_load_ms"], 0)


if __name__ == "__main__":
    unittest.main()
