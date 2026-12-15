import unittest

from benchmarks.hybrid_retrieval_benchmark import (
    evaluate_rankings,
    reciprocal_rank_fusion,
)


class HybridRetrievalBenchmarkTests(unittest.TestCase):
    def test_rrf_promotes_consensus_and_is_deterministic(self):
        fused = reciprocal_rank_fusion([
            ["exact-match", "shared", "sparse-only"],
            ["shared", "semantic-match", "dense-only"],
        ])
        self.assertEqual(fused[0], "shared")
        self.assertEqual(len(fused), 5)
        self.assertEqual(
            fused,
            reciprocal_rank_fusion([
                ["exact-match", "shared", "sparse-only"],
                ["shared", "semantic-match", "dense-only"],
            ]),
        )

    def test_rrf_ignores_duplicate_ids_inside_one_ranking(self):
        fused = reciprocal_rank_fusion([["a", "a", "b"], ["b", "c"]])
        self.assertEqual(fused[0], "b")
        self.assertEqual(set(fused), {"a", "b", "c"})

    def test_metrics_use_human_labelled_relevant_ids(self):
        queries = [
            {"query": "q1", "relevant_ids": ["b"]},
            {"query": "q2", "relevant_ids": ["c", "d"]},
        ]
        result = evaluate_rankings(queries, [["a", "b"], ["c", "x"]], [1, 2])
        self.assertEqual(result["metrics"]["recall_at_1"], 0.25)
        self.assertEqual(result["metrics"]["recall_at_2"], 0.75)
        self.assertEqual(result["metrics"]["mrr"], 0.75)


if __name__ == "__main__":
    unittest.main()
