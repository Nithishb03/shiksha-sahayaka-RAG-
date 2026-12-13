"""Reproducible retrieval benchmark for Shiksha Sahayaka.

Input files are JSONL:
  corpus: {"id": "chunk-1", "text": "..."}
  queries: {"query": "...", "relevant_ids": ["chunk-1"]}

This first benchmark intentionally reproduces the production TF-IDF settings.
Alternative embedding backends can be added later behind the same evaluation
contract so every method is measured against identical queries and relevance
labels. No production retrieval code is changed by this script.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each line must be a JSON object")
            rows.append(row)
    return rows


def validate_inputs(corpus: list[dict[str, Any]], queries: list[dict[str, Any]]) -> None:
    if not corpus:
        raise ValueError("Corpus must contain at least one chunk.")
    ids = [str(row.get("id", "")).strip() for row in corpus]
    texts = [row.get("text") for row in corpus]
    if any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Every corpus row needs a unique, non-empty id.")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every corpus row needs non-empty text.")
    if not queries:
        raise ValueError("Queries file must contain at least one query.")
    known_ids = set(ids)
    for index, row in enumerate(queries, start=1):
        if not isinstance(row.get("query"), str) or not row["query"].strip():
            raise ValueError(f"Query row {index} needs a non-empty 'query'.")
        relevant = row.get("relevant_ids")
        if not isinstance(relevant, list) or not relevant:
            raise ValueError(f"Query row {index} needs a non-empty 'relevant_ids' list.")
        unknown = set(map(str, relevant)) - known_ids
        if unknown:
            raise ValueError(f"Query row {index} references unknown corpus ids: {sorted(unknown)}")


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def evaluate_tfidf(
    corpus: list[dict[str, Any]], queries: list[dict[str, Any]], k_values: list[int]
) -> dict[str, Any]:
    texts = [row["text"] for row in corpus]
    ids = [str(row["id"]) for row in corpus]

    tracemalloc.start()
    fit_started = time.perf_counter()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    fit_seconds = time.perf_counter() - fit_started
    _, peak_python_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    max_k = min(max(k_values), len(corpus))
    query_latencies = []
    reciprocal_ranks = []
    recalls = {k: [] for k in k_values}
    details = []

    for row in queries:
        started = time.perf_counter()
        query_vector = vectorizer.transform([row["query"]])
        scores = cosine_similarity(query_vector, matrix).ravel()
        ranked_indexes = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), i))[:max_k]
        elapsed = time.perf_counter() - started
        query_latencies.append(elapsed)

        ranked_ids = [ids[i] for i in ranked_indexes]
        relevant = set(map(str, row["relevant_ids"]))
        first_relevant_rank = next(
            (rank for rank, item_id in enumerate(ranked_ids, start=1) if item_id in relevant),
            None,
        )
        reciprocal_ranks.append(1 / first_relevant_rank if first_relevant_rank else 0.0)
        for k in k_values:
            retrieved = set(ranked_ids[: min(k, len(ranked_ids))])
            recalls[k].append(len(retrieved & relevant) / len(relevant))

        details.append(
            {
                "query": row["query"],
                "relevant_ids": sorted(relevant),
                "top_ids": ranked_ids,
                "reciprocal_rank": reciprocal_ranks[-1],
            }
        )

    return {
        "method": "tfidf",
        "corpus_chunks": len(corpus),
        "query_count": len(queries),
        "fit_seconds": fit_seconds,
        "query_latency_ms": {
            "mean": statistics.mean(query_latencies) * 1000,
            "p50": percentile(query_latencies, 0.50) * 1000,
            "p95": percentile(query_latencies, 0.95) * 1000,
        },
        "metrics": {
            **{f"recall_at_{k}": statistics.mean(values) for k, values in recalls.items()},
            "mrr": statistics.mean(reciprocal_ranks),
        },
        "peak_traced_python_memory_bytes": peak_python_bytes,
        "notes": [
            "TF-IDF settings match production: English stop words and unigram/bigram features.",
            "Query latency includes vector transformation and cosine ranking, but excludes file loading.",
            "Memory is tracemalloc-tracked Python memory; native library allocations may not be included.",
            "Use the same corpus, query set, and relevance labels for every compared method.",
        ],
        "per_query": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="Corpus JSONL file")
    parser.add_argument("--queries", type=Path, required=True, help="Queries/relevance JSONL file")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--output", type=Path, help="Optional path for JSON results")
    args = parser.parse_args()

    if any(k < 1 for k in args.k):
        parser.error("All --k values must be positive.")
    corpus = load_jsonl(args.corpus)
    queries = load_jsonl(args.queries)
    validate_inputs(corpus, queries)
    result = evaluate_tfidf(corpus, queries, sorted(set(args.k)))
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
