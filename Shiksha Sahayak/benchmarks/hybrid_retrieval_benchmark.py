"""Evaluation-only RRF benchmark: production sparse retrieval + dense embeddings.

Run from the "Shiksha Sahayak" directory:
pip install -r requirements-benchmark.txt
python benchmarks/hybrid_retrieval_benchmark.py \
  --corpus benchmarks/corpus.jsonl \
  --queries benchmarks/expanded_queries.jsonl \
  --model BAAI/bge-small-en-v1.5 \
  --output benchmarks/results/hybrid_bge_small.json

No production dependencies, index formats, or runtime retrieval paths are changed.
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

from app.services.vector_store_service import LocalVectorDB


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each line must be an object")
            rows.append(row)
    return rows


def reciprocal_rank_fusion(rankings: list[list[str]], rrf_k: int = 60) -> list[str]:
    """Fuse ranked IDs without adding incomparable raw model scores."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen = set()
        for rank, item_id in enumerate(ranking, 1):
            if item_id in seen:
                continue
            seen.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores, key=lambda item_id: (-scores[item_id], item_id))


def evaluate_rankings(queries, ranked_by_query, k_values):
    recalls = {k: [] for k in k_values}
    reciprocal_ranks = []
    details = []
    for query, ranked in zip(queries, ranked_by_query):
        relevant = set(map(str, query["relevant_ids"]))
        first = next((i for i, item in enumerate(ranked, 1) if item in relevant), None)
        reciprocal_ranks.append(1 / first if first else 0.0)
        for k in k_values:
            top = set(ranked[:k])
            recalls[k].append(len(top & relevant) / len(relevant))
        details.append({
            "query": query["query"],
            "relevant_ids": sorted(relevant),
            "top_ids": ranked[:max(k_values)],
            "reciprocal_rank": reciprocal_ranks[-1],
        })
    return {
        "metrics": {
            **{f"recall_at_{k}": statistics.mean(values) for k, values in recalls.items()},
            "mrr": statistics.mean(reciprocal_ranks),
        },
        "per_query": details,
    }


def run(corpus, queries, model_name, k_values, rrf_k):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Install optional dependencies: pip install -r requirements-benchmark.txt"
        ) from exc

    ids = [str(row["id"]) for row in corpus]
    texts = [row["text"] for row in corpus]
    documents = [
        {"page_content": text, "metadata": {"benchmark_id": item_id}}
        for item_id, text in zip(ids, texts)
    ]

    tracemalloc.start()
    fit_started = time.perf_counter()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    sparse_db = LocalVectorDB(documents, vectorizer, matrix)
    model = SentenceTransformer(model_name)
    dense_vectors = model.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False,
    )
    fit_seconds = time.perf_counter() - fit_started
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sparse_rankings, dense_rankings, fused_rankings = [], [], []
    sparse_latencies, dense_latencies, fusion_latencies = [], [], []
    for row in queries:
        query = row["query"]
        started = time.perf_counter()
        sparse_hits = sparse_db.similarity_search(query, k=len(ids), min_score=0.0)
        sparse_rank = [
            str(hit.metadata["benchmark_id"]) for hit in sparse_hits
        ]
        sparse_latencies.append((time.perf_counter() - started) * 1000)

        started = time.perf_counter()
        query_vector = model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        dense_scores = dense_vectors @ query_vector
        dense_order = np.argsort(-dense_scores, kind="stable")
        dense_rank = [ids[int(index)] for index in dense_order]
        dense_latencies.append((time.perf_counter() - started) * 1000)

        started = time.perf_counter()
        fused_rank = reciprocal_rank_fusion(
            [sparse_rank, dense_rank], rrf_k=rrf_k
        )
        fusion_latencies.append((time.perf_counter() - started) * 1000)

        sparse_rankings.append(sparse_rank)
        dense_rankings.append(dense_rank)
        fused_rankings.append(fused_rank)

    def latency(values):
        ordered = sorted(values)
        def pct(f):
            pos = (len(ordered) - 1) * f
            lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
            return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)
        return {
            "mean": statistics.mean(values),
            "p50": pct(0.5),
            "p95": pct(0.95),
        }

    return {
        "benchmark": "production_sparse_plus_dense_rrf",
        "model": model_name,
        "corpus_chunks": len(corpus),
        "query_count": len(queries),
        "rrf_k": rrf_k,
        "fit_seconds_sparse_plus_model_and_embeddings": fit_seconds,
        "peak_traced_python_memory_bytes": peak_memory,
        "sparse_production_hybrid": {
            **evaluate_rankings(queries, sparse_rankings, k_values),
            "query_latency_ms": latency(sparse_latencies),
        },
        "dense": {
            **evaluate_rankings(queries, dense_rankings, k_values),
            "query_latency_ms": latency(dense_latencies),
        },
        "sparse_dense_rrf": {
            **evaluate_rankings(queries, fused_rankings, k_values),
            "query_latency_ms": latency([
                a + b + c for a, b, c in zip(
                    sparse_latencies, dense_latencies, fusion_latencies
                )
            ]),
        },
        "notes": [
            "Sparse ranking uses the production LocalVectorDB TF-IDF + BM25 + lexical eligibility + RRF implementation.",
            "Dense ranking uses normalized sentence-transformer embeddings and cosine dot product.",
            "Sparse+dense fusion uses reciprocal-rank fusion with no score-scale assumptions.",
            "The benchmark is offline and evaluation-only; it does not alter production retrieval.",
            "Peak tracemalloc excludes substantial native PyTorch/model allocations; measure OS RSS separately.",
            "Corpus embedding and model initialization are included in fit_seconds.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(k < 1 for k in args.k) or args.rrf_k < 1:
        parser.error("k values and --rrf-k must be positive")
    corpus, queries = load_jsonl(args.corpus), load_jsonl(args.queries)
    if not corpus or not queries:
        parser.error("Corpus and queries must not be empty")
    ids = [str(row.get("id", "")).strip() for row in corpus]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        parser.error("Corpus IDs must be unique and non-empty")
    known = set(ids)
    for row in corpus:
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            parser.error("Every corpus row needs non-empty text")
    for row in queries:
        if not isinstance(row.get("query"), str) or not row["query"].strip():
            parser.error("Every query needs non-empty text")
        if not isinstance(row.get("relevant_ids"), list) or not row["relevant_ids"]:
            parser.error("Every query needs relevant_ids")
        if set(map(str, row["relevant_ids"])) - known:
            parser.error("A query references unknown relevant_ids")

    result = run(corpus, queries, args.model, sorted(set(args.k)), args.rrf_k)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
