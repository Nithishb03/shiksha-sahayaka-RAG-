"""Measure Redis vector-index payload size and restore latency.

Uses the production VectorStoreService serializer/loader. By default a tiny
in-memory Redis-compatible client avoids external services; set
VECTOR_STORE_BENCHMARK_REDIS_URL to measure a real Redis deployment.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import statistics
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.config import AppConfig
from app.services.vector_store_service import LocalVectorDB, VectorStoreService
from sklearn.feature_extraction.text import TfidfVectorizer


class MemoryRedis:
    """Minimal Redis-compatible store for repeatable local benchmark runs."""

    def __init__(self):
        self.values = {}

    def set(self, key, value, ex=None):
        self.values[key] = value
        return True

    def get(self, key):
        return self.values.get(key)

    def delete(self, key):
        return int(self.values.pop(key, None) is not None)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def make_documents(corpus: list[dict], multiplier: int) -> list[dict]:
    documents = []
    for replica in range(multiplier):
        for row in corpus:
            text = str(row["text"]).strip()
            if replica:
                text = f"{text} benchmark_replica_{replica}"
            documents.append({
                "page_content": text,
                "metadata": {"source": "redis-restore-benchmark", "page": len(documents) + 1},
            })
    return documents


def build_payloads(service: VectorStoreService, vector_db: LocalVectorDB) -> dict[str, tuple[str, float]]:
    """Build v1/v2 compatibility payloads and production v3 payload."""
    started = time.perf_counter()
    v3 = service._redis_payload(vector_db, "redis_restore_benchmark")
    v3_seconds = time.perf_counter() - started

    base = json.loads(v3)
    payloads = {"v3_compressed_npz": (v3, v3_seconds)}

    v2_data = dict(base)
    v2_data["version"] = 2
    matrix = vector_db.matrix.tocsr()
    v2_data.pop("matrix_npz_b64", None)
    v2_data["matrix"] = {
        "data": matrix.data.tolist(),
        "indices": matrix.indices.tolist(),
        "indptr": matrix.indptr.tolist(),
        "shape": list(matrix.shape),
    }
    started = time.perf_counter()
    v2 = json.dumps(v2_data, separators=(",", ":"), ensure_ascii=False)
    payloads["v2_json_csr"] = (v2, time.perf_counter() - started)

    v1_data = dict(base)
    v1_data["version"] = 1
    v1_data.pop("matrix_npz_b64", None)
    started = time.perf_counter()
    v1 = json.dumps(v1_data, separators=(",", ":"), ensure_ascii=False)
    payloads["v1_rebuild_from_text"] = (v1, time.perf_counter() - started)
    return payloads


def run_benchmark(corpus: list[dict], multipliers: list[int], repeats: int) -> dict:
    redis_url = os.getenv("VECTOR_STORE_BENCHMARK_REDIS_URL")
    backend = "redis" if redis_url else "in_memory"
    redis_client = None
    if redis_url:
        import redis
        redis_client = redis.Redis.from_url(redis_url, decode_responses=True)
        redis_client.ping()
    else:
        redis_client = MemoryRedis()

    all_results = []
    try:
        with patch.object(AppConfig, "VECTOR_STORE_BACKEND", "redis"), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_KEY", "redis-restore-benchmark"), \
             patch.object(AppConfig, "VECTOR_STORE_MAX_BYTES", 256 * 1024 * 1024), \
             patch.object(AppConfig, "VECTOR_STORE_REDIS_TTL", 300):
            for multiplier in multipliers:
                documents = make_documents(corpus, multiplier)
                vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
                matrix = vectorizer.fit_transform([item["page_content"] for item in documents])
                vector_db = LocalVectorDB(documents, vectorizer, matrix, "benchmark-corpus")
                service = VectorStoreService(
                    redis_client=redis_client,
                    session_id=f"benchmark-{uuid.uuid4().hex}",
                )
                versions = []
                for format_name, (payload, serialization_seconds) in build_payloads(service, vector_db).items():
                    payload_bytes = len(payload.encode("utf-8"))
                    service.redis_client.set(service.redis_key, payload, ex=300)

                    started = time.perf_counter()
                    restored = service.load_existing_db()
                    cold_load_ms = (time.perf_counter() - started) * 1000
                    if restored is None or restored.matrix.shape != matrix.shape:
                        raise RuntimeError(f"Restore failed for {format_name}")

                    repeated_ms = []
                    for _ in range(repeats):
                        started = time.perf_counter()
                        restored = service.load_existing_db()
                        repeated_ms.append((time.perf_counter() - started) * 1000)

                    versions.append({
                        "format": format_name,
                        "payload_bytes": payload_bytes,
                        "serialization_ms": serialization_seconds * 1000,
                        "cold_load_ms": cold_load_ms,
                        "repeated_load_ms": {
                            "count": len(repeated_ms),
                            "mean": statistics.mean(repeated_ms),
                            "p50": percentile(repeated_ms, 0.50),
                            "p95": percentile(repeated_ms, 0.95),
                            "max": max(repeated_ms),
                        },
                    })
                    service.redis_client.delete(service.redis_key)

                all_results.append({
                    "multiplier": multiplier,
                    "chunks": len(documents),
                    "vocabulary_size": len(vectorizer.vocabulary_),
                    "matrix_nnz": int(matrix.nnz),
                    "formats": versions,
                })
    finally:
        if redis_url:
            redis_client.close()

    return {
        "benchmark": "redis_vector_store_restore",
        "backend": backend,
        "base_corpus_chunks": len(corpus),
        "repeats_per_format": repeats,
        "results": all_results,
        "notes": [
            "The production VectorStoreService loader is used for all three persisted formats.",
            "Version 1 rebuilds the TF-IDF matrix from document text; version 2 restores JSON CSR arrays; version 3 restores compressed NPZ data.",
            "The in-memory backend isolates serialization and Python restore costs; use VECTOR_STORE_BENCHMARK_REDIS_URL to include real Redis network transfer.",
            "Cold load is the first restore after writing the payload; repeated-load values are subsequent full restores, not cached LocalVectorDB reuse.",
            "Corpus replication measures scaling, not retrieval quality. Run on deployment-class infrastructure for operational conclusions.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--multipliers", type=int, nargs="+", default=[1, 2, 5])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(value < 1 for value in args.multipliers):
        parser.error("Multipliers and repeats must be positive.")
    corpus = read_jsonl(args.corpus)
    if not corpus or any(not str(row.get("text", "")).strip() for row in corpus):
        parser.error("Corpus must contain non-empty text rows.")
    result = run_benchmark(corpus, sorted(set(args.multipliers)), args.repeats)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    raise SystemExit(main())
