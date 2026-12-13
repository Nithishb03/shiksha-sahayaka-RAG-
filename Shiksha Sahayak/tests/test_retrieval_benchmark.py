import unittest

from benchmarks.retrieval_benchmark import evaluate_tfidf, validate_inputs


class RetrievalBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.corpus = [
            {"id": "a", "text": "Plants use sunlight to make food through photosynthesis."},
            {"id": "b", "text": "Fractions have a numerator and denominator."},
            {"id": "c", "text": "Cellular respiration releases energy from glucose."},
        ]
        self.queries = [
            {"query": "How do plants make food?", "relevant_ids": ["a"]},
            {"query": "What are numerator and denominator?", "relevant_ids": ["b"]},
            {"query": "Which process releases energy?", "relevant_ids": ["c"]},
        ]

    def test_evaluation_reports_quality_and_latency_metrics(self):
        result = evaluate_tfidf(self.corpus, self.queries, [1, 3])
        self.assertEqual(result["method"], "tfidf")
        self.assertEqual(result["query_count"], 3)
        self.assertIn("recall_at_1", result["metrics"])
        self.assertIn("recall_at_3", result["metrics"])
        self.assertIn("mrr", result["metrics"])
        self.assertGreaterEqual(result["query_latency_ms"]["p95"], 0)
        self.assertEqual(len(result["per_query"]), 3)

    def test_validation_rejects_unknown_relevance_ids(self):
        invalid_queries = [{"query": "question", "relevant_ids": ["missing"]}]
        with self.assertRaisesRegex(ValueError, "unknown corpus ids"):
            validate_inputs(self.corpus, invalid_queries)

    def test_validation_rejects_duplicate_corpus_ids(self):
        invalid_corpus = self.corpus + [{"id": "a", "text": "duplicate"}]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_inputs(invalid_corpus, self.queries)


if __name__ == "__main__":
    unittest.main()
