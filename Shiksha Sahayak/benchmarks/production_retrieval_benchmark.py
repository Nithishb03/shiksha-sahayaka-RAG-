"""Scale benchmark for the production TF-IDF + BM25 retrieval implementation.

Run from the "Shiksha Sahayak" directory:
python benchmarks/production_retrieval_benchmark.py \
  --corpus benchmarks/corpus.jsonl \
  --queries benchmarks/expanded_queries.jsonl \
  --multipliers 1 2 5 10 --repeats 20 \
  --output benchmarks/results/production_scale.json

This isolates index construction/precomputation from query latency. It does not
include Redis network transfer or answer-generation latency.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import tracemalloc
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from app.services.vector_store_service import LocalVectorDB


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return rows


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def build_scaled_documents(corpus: list[dict], multiplier: int) -> list[dict]:
    documents = []
    for replica in range(multiplier):
        for row in corpus:
            text = str(row["text"]).strip()
            if replica:
                text = f"{text} benchmark_replica_{replica}"
            documents.append({
                "page_content": text,
                "metadata": {
                    "source": "benchmark-corpus",
                    "page": len(documents) + 1,
                    "benchmark_id": str(row["id"]),
                    "replica": replica,
                },
            })
    return documents


def run_benchmark(corpus: list[dict], queries: list[dict], multipliers: list[int], repeats: int) -> dict:
    results = []
    for multiplier in multipliers:
        documents = build_scaled_documents(corpus, multiplier)
        texts = [item["page_content"] for item in documents]

        tracemalloc.start()
        build_started = time.perf_counter()
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(texts)
        fit_seconds = time.perf_counter() - build_started

        init_started = time.perf_counter()
        vector_db = LocalVectorDB(documents, vectorizer, matrix)
        initialization_seconds = time.perf_counter() - init_started
        _, peak_memory_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies = []
        result_count = 0
        for row in queries:
            for _ in range(repeats):
                started = time.perf_counter()
                hits = vector_db.similarity_search(row["query"], k=5, min_score=0.01)
                latencies.append((time.perf_counter() - started) * 1000)
                result_count += len(hits)

        results.append({
            "multiplier": multiplier,
            "chunks": len(documents),
            "vocabulary_size": len(vectorizer.vocabulary_),
            "matrix_nonzero_values": int(matrix.nnz),
            "tfidf_fit_seconds": fit_seconds,
            "localvectordb_initialization_seconds": initialization_seconds,
            "query_count": len(latencies),
            "query_latency_ms": {
                "mean": statistics.mean(latencies),
                "p50": percentile(latencies, 0.50),
                "p95": percentile(latencies, 0.95),
                "max": max(latencies),
            },
            "peak_traced_python_memory_bytes": peak_memory_bytes,
            "total_returned_hits": result_count,
        })

    return {
        "benchmark": "production_tfidf_bm25_scale",
        "base_corpus_chunks": len(corpus),
        "base_query_count": len(queries),
        "repeats_per_query": repeats,
        "results": results,
        "limitations": [
            "Corpus scaling duplicates source chunks with a replica marker; it measures computational scaling, not retrieval quality.",
            "TF-IDF fit and LocalVectorDB initialization are measured separately.",
            "LocalVectorDB initialization includes BM25 token/statistic precomputation performed when a persisted index is reconstructed.",
            "Redis transfer/JSON parsing, persisted matrix reconstruction, process RSS, and LLM generation are not included.",
            "Run on the deployment-class machine for representative latency and memory figures.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--multipliers", type=int, nargs="+", default=[1, 2, 5, 10])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if any(value < 1 for value in args.multipliers):
        parser.error("All multipliers must be positive.")
    if args.repeats < 1:
        parser.error("--repeats must be positive.")

    corpus = read_jsonl(args.corpus)
    queries = read_jsonl(args.queries)
    if not corpus or any(not isinstance(row.get("text"), str) or not row["text"].strip() for row in corpus):
        parser.error("Corpus must contain non-empty text rows.")
    if not queries or any(not isinstance(row.get("query"), str) or not row["query"].strip() for row in queries):
        parser.error("Queries must contain non-empty query rows.")

    result = run_benchmark(corpus, queries, sorted(set(args.multipliers)), args.repeats)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
