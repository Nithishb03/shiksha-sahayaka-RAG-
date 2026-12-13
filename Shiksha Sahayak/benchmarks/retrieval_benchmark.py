"""Reproducible retrieval benchmark for Shiksha Sahayaka.

Corpus JSONL:  {"id": "chunk-1", "text": "..."}
Queries JSONL: {"query": "...", "relevant_ids": ["chunk-1"]}

TF-IDF reproduces the production vectorizer. The optional sentence-transformers
backend is evaluation-only and does not alter the production application.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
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


def score_rankings(
    ids: list[str], queries: list[dict[str, Any]], score_query, k_values: list[int]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    max_k = min(max(k_values), len(ids))
    latencies, reciprocal_ranks = [], []
    recalls = {k: [] for k in k_values}
    details = []
    for row in queries:
        started = time.perf_counter()
        scores = np.asarray(score_query(row["query"])).ravel()
        ranked_indexes = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), i))[:max_k]
        latencies.append(time.perf_counter() - started)
        ranked_ids = [ids[i] for i in ranked_indexes]
        relevant = set(map(str, row["relevant_ids"]))
        first_rank = next((rank for rank, item in enumerate(ranked_ids, 1) if item in relevant), None)
        reciprocal_ranks.append(1 / first_rank if first_rank else 0.0)
        for k in k_values:
            retrieved = set(ranked_ids[: min(k, len(ranked_ids))])
            recalls[k].append(len(retrieved & relevant) / len(relevant))
        details.append({
            "query": row["query"],
            "relevant_ids": sorted(relevant),
            "top_ids": ranked_ids,
            "reciprocal_rank": reciprocal_ranks[-1],
        })
    metrics = {
        **{f"recall_at_{k}": statistics.mean(values) for k, values in recalls.items()},
        "mrr": statistics.mean(reciprocal_ranks),
    }
    latency = {
        "mean": statistics.mean(latencies) * 1000,
        "p50": percentile(latencies, 0.50) * 1000,
        "p95": percentile(latencies, 0.95) * 1000,
    }
    return {"metrics": metrics, "query_latency_ms": latency}, details


def evaluate_tfidf(corpus, queries, k_values):
    ids = [str(row["id"]) for row in corpus]
    texts = [row["text"] for row in corpus]
    tracemalloc.start()
    started = time.perf_counter()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    fit_seconds = time.perf_counter() - started
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    scored, details = score_rankings(
        ids, queries,
        lambda query: cosine_similarity(vectorizer.transform([query]), matrix).ravel(),
        k_values,
    )
    return {
        "method": "tfidf",
        "model": "scikit-learn TfidfVectorizer (production settings)",
        "corpus_chunks": len(corpus),
        "query_count": len(queries),
        "fit_seconds": fit_seconds,
        **scored,
        "peak_traced_python_memory_bytes": peak_memory,
        "notes": [
            "TF-IDF uses English stop words and unigram/bigram features, matching production.",
            "Query latency includes vector transformation and cosine ranking, excluding file loading.",
            "tracemalloc may not include native-library allocations.",
        ],
        "per_query": details,
    }


def evaluate_sentence_transformer(corpus, queries, k_values, model_name):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Install optional benchmark dependencies with: "
            "pip install -r requirements-benchmark.txt"
        ) from exc

    ids = [str(row["id"]) for row in corpus]
    texts = [row["text"] for row in corpus]
    tracemalloc.start()
    started = time.perf_counter()
    model = SentenceTransformer(model_name)
    corpus_vectors = model.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )
    fit_seconds = time.perf_counter() - started
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    def score_query(query):
        vector = model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )[0]
        return corpus_vectors @ vector

    scored, details = score_rankings(ids, queries, score_query, k_values)
    return {
        "method": "sentence-transformers",
        "model": model_name,
        "corpus_chunks": len(corpus),
        "query_count": len(queries),
        "fit_seconds": fit_seconds,
        **scored,
        "peak_traced_python_memory_bytes": peak_memory,
        "notes": [
            "fit_seconds includes model loading and corpus embedding generation.",
            "Query latency includes query embedding generation and vector scoring.",
            "Embeddings are L2-normalized; dot product therefore gives cosine similarity.",
            "tracemalloc may not include native-library allocations or model weights held by native runtimes.",
        ],
        "per_query": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--method", choices=["tfidf", "sentence-transformers"], default="tfidf")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(k < 1 for k in args.k):
        parser.error("All --k values must be positive.")
    corpus, queries = load_jsonl(args.corpus), load_jsonl(args.queries)
    validate_inputs(corpus, queries)
    k_values = sorted(set(args.k))
    if args.method == "tfidf":
        result = evaluate_tfidf(corpus, queries, k_values)
    else:
        result = evaluate_sentence_transformer(corpus, queries, k_values, args.model)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
