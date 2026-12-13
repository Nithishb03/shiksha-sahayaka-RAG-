import unittest

from app.services.retrieval_metrics import (
    evaluate_rankings,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


class RetrievalMetricsTests(unittest.TestCase):
    def test_recall_at_k(self):
        self.assertAlmostEqual(recall_at_k(["a", "b", "c"], {"b", "d"}, 3), 0.5)

    def test_recall_empty_relevance_and_non_positive_k(self):
        self.assertEqual(recall_at_k(["a"], set(), 3), 0.0)
        self.assertEqual(recall_at_k(["a"], {"a"}, 0), 0.0)

    def test_reciprocal_rank_uses_first_relevant_result(self):
        self.assertAlmostEqual(reciprocal_rank(["x", "b", "a"], {"a", "b"}), 0.5)
        self.assertEqual(reciprocal_rank(["x"], {"a"}), 0.0)

    def test_ndcg_perfect_order_is_one(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], {"a": 2, "b": 1}, 2), 1.0)

    def test_ndcg_penalizes_wrong_order(self):
        self.assertLess(ndcg_at_k(["b", "a"], {"a": 2, "b": 1}, 2), 1.0)

    def test_ndcg_rejects_negative_relevance(self):
        with self.assertRaises(ValueError):
            ndcg_at_k(["a"], {"a": -1}, 1)

    def test_evaluate_rankings_macro_averages_queries(self):
        result = evaluate_rankings(
            {"q1": ["a", "b"], "q2": ["x", "y"]},
            {"q1": {"a": 1}, "q2": {"z": 1}},
            k_values=(1, 2),
        )
        self.assertEqual(result["query_count"], 2)
        self.assertAlmostEqual(result["mrr"], 0.5)
        self.assertAlmostEqual(result["recall"][1], 0.5)
        self.assertAlmostEqual(result["recall"][2], 0.5)

    def test_evaluate_requires_relevance_labels(self):
        with self.assertRaises(ValueError):
            evaluate_rankings({}, {})


if __name__ == "__main__":
    unittest.main()
