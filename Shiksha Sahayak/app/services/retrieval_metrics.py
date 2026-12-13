"""Metrics for offline retrieval evaluation.

This module is intentionally independent of the live RAG pipeline and model
providers. It lets the benchmark compare ranked chunk IDs from different
retrievers using the same relevance labels.
"""

import math
from typing import Hashable, Iterable, Mapping, Sequence


def recall_at_k(
    ranked_ids: Sequence[Hashable],
    relevant_ids: Iterable[Hashable],
    k: int = 5,
) -> float:
    """Return the fraction of relevant IDs present in the first k results."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    if k <= 0:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def reciprocal_rank(
    ranked_ids: Sequence[Hashable],
    relevant_ids: Iterable[Hashable],
) -> float:
    """Return the reciprocal rank of the first relevant result."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    for rank, item_id in enumerate(ranked_ids, start=1):
        if item_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked_ids: Sequence[Hashable],
    relevance: Mapping[Hashable, float],
    k: int = 5,
) -> float:
    """Return normalized discounted cumulative gain at k.

    Relevance grades must be non-negative. Missing IDs are treated as grade 0.
    """
    if k <= 0:
        return 0.0
    if any(grade < 0 for grade in relevance.values()):
        raise ValueError("Relevance grades must be non-negative.")

    def gain(grade: float) -> float:
        return (2**grade - 1) if grade > 0 else 0.0

    dcg = sum(
        gain(float(relevance.get(item_id, 0.0))) / math.log2(rank + 1)
        for rank, item_id in enumerate(ranked_ids[:k], start=1)
    )
    ideal_grades = sorted((float(v) for v in relevance.values()), reverse=True)[:k]
    ideal_dcg = sum(
        gain(grade) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / ideal_dcg if ideal_dcg else 0.0


def evaluate_rankings(
    rankings: Mapping[Hashable, Sequence[Hashable]],
    relevance_by_query: Mapping[Hashable, Mapping[Hashable, float]],
    k_values: Sequence[int] = (3, 5),
) -> dict:
    """Calculate macro-averaged Recall@k, MRR, and nDCG@k across queries."""
    query_ids = list(relevance_by_query)
    if not query_ids:
        raise ValueError("At least one query with relevance labels is required.")

    result = {
        "query_count": len(query_ids),
        "mrr": sum(
            reciprocal_rank(rankings.get(qid, ()), relevance_by_query[qid])
            for qid in query_ids
        ) / len(query_ids),
        "recall": {},
        "ndcg": {},
    }
    for k in k_values:
        if k <= 0:
            raise ValueError("k values must be positive.")
        result["recall"][k] = sum(
            recall_at_k(
                rankings.get(qid, ()),
                [doc_id for doc_id, grade in relevance_by_query[qid].items() if grade > 0],
                k,
            )
            for qid in query_ids
        ) / len(query_ids)
        result["ndcg"][k] = sum(
            ndcg_at_k(rankings.get(qid, ()), relevance_by_query[qid], k)
            for qid in query_ids
        ) / len(query_ids)
    return result
