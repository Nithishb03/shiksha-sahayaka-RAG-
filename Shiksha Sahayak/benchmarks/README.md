# Retrieval benchmark

This directory contains an evaluation-only harness. It does not change the
application's production retrieval backend.

## Input format

Create a corpus JSONL file with one chunk per line:

```json
{"id":"chunk-001","text":"A chunk of extracted course material."}
```

Create a query JSONL file with manually verified relevant chunk IDs:

```json
{"query":"What is photosynthesis?","relevant_ids":["chunk-001"]}
```

Every query must have at least one relevant ID, and every ID must exist in the
corpus. Label relevance using the source PDF, not the model's own retrieval
results, to avoid biased evaluation.

## Run the production TF-IDF baseline

From the `Shiksha Sahayak` directory:

```bash
python benchmarks/retrieval_benchmark.py \
  --corpus benchmarks/sample_corpus.jsonl \
  --queries benchmarks/sample_queries.jsonl \
  --method tfidf --k 1 3 5 \
  --output benchmark-results/tfidf-baseline.json
```

## Run an embedding model

Install optional dependencies. This does not modify production dependencies:

```bash
pip install -r requirements-benchmark.txt
```

MiniLM:

```bash
python benchmarks/retrieval_benchmark.py \
  --corpus benchmarks/sample_corpus.jsonl \
  --queries benchmarks/sample_queries.jsonl \
  --method sentence-transformers \
  --model sentence-transformers/all-MiniLM-L6-v2 \
  --output benchmark-results/minilm.json
```

BGE-small:

```bash
python benchmarks/retrieval_benchmark.py \
  --corpus benchmarks/sample_corpus.jsonl \
  --queries benchmarks/sample_queries.jsonl \
  --method sentence-transformers \
  --model BAAI/bge-small-en-v1.5 \
  --output benchmark-results/bge-small.json
```

The first run downloads the selected model. Run on the same machine, corpus,
query set and relevance labels for fair comparisons. Model loading and corpus
embedding are included in `fit_seconds`; query latency includes query
embedding and ranking. The memory number is Python `tracemalloc` data and
does not fully capture native allocations or model weights, so use operating
system process memory measurements for a complete RAM comparison.

The included six-item sample dataset is only a smoke test. Do not draw quality
conclusions from it. Use a representative course PDF and manually verified
relevance labels before choosing a production retrieval model.


## Measure production retrieval scaling

The scale harness exercises the application's actual `LocalVectorDB` hybrid
TF-IDF + BM25 implementation, rather than a TF-IDF-only approximation:

```bash
python benchmarks/production_retrieval_benchmark.py \
  --corpus benchmarks/corpus.jsonl \
  --queries benchmarks/expanded_queries.jsonl \
  --multipliers 1 2 5 10 --repeats 20 \
  --output benchmarks/results/production_scale.json
```

It reports TF-IDF fit time, `LocalVectorDB` initialization time (including
BM25 precomputation), and warm query mean/p50/p95 latency at increasing corpus
sizes. The corpus is replicated to measure computational scaling, so these
results are not retrieval-quality scores. Redis transfer/reconstruction and
LLM generation are intentionally excluded and must be measured separately on
the deployment environment.

## Compare production sparse retrieval with dense and hybrid retrieval

The Phase 4 evaluation found that dense-only MiniLM and BGE-small were less
accurate than TF-IDF on the existing 60-query dataset. Before considering any
production change, evaluate whether dense semantics help when fused with the
actual production sparse retriever (TF-IDF + BM25 + lexical eligibility):

```bash
pip install -r requirements-benchmark.txt
python benchmarks/hybrid_retrieval_benchmark.py \
  --corpus benchmarks/corpus.jsonl \
  --queries benchmarks/expanded_queries.jsonl \
  --model BAAI/bge-small-en-v1.5 \
  --output benchmarks/results/hybrid_bge_small.json
```

The output reports Recall@1/3/5, MRR, query latency, and per-query rankings
for three methods: production sparse hybrid, dense-only, and sparse+dense
reciprocal-rank fusion (RRF). Run again with
`--model sentence-transformers/all-MiniLM-L6-v2` to compare MiniLM.

This is evaluation-only. Do not add transformer dependencies to production or
replace the active retriever unless the hybrid method improves retrieval
quality on independently verified data and its CPU latency/RAM costs are
acceptable. Compare per-query wins and regressions, not only aggregate metrics.


## Measure Redis vector-store payload and restore latency

The Redis restore benchmark compares the three formats supported by the
production loader: legacy version 1 (rebuild the matrix from text), version 2
(JSON CSR arrays), and version 3 (compressed NPZ matrix). It uses the actual
`VectorStoreService._redis_payload` serializer and `load_existing_db` loader.

Run from the `Shiksha Sahayak` directory with the included corpus:

```bash
python benchmarks/redis_restore_benchmark.py \
  --corpus benchmarks/corpus.jsonl \
  --multipliers 1 2 5 --repeats 20 \
  --output benchmarks/results/redis_restore.json
```

By default, the harness uses an in-memory Redis-compatible client, which
measures serialization and Python restore work without network variability.
To include Redis transfer and server behavior, set
`VECTOR_STORE_BENCHMARK_REDIS_URL` to a dedicated benchmark Redis instance.
The harness writes only a temporary, uniquely scoped key and deletes it after
each format; use a non-production Redis database.

The output reports payload bytes, serialization time, first (cold) restore
time, and repeated full-restore mean/p50/p95/max. It does not reuse a
`LocalVectorDB` object between loads. No performance thresholds are enforced
in CI because timing depends on machine and Redis conditions. Results are
measurements, not a promise that one format wins for every corpus.


## Redis process-local restore cache

The Redis vector store now keeps a bounded, short-lived in-process copy of
reconstructed indexes. Each load checks a small per-session revision key first.
If the revision matches, the worker reuses its existing TF-IDF matrix and BM25
statistics without downloading or decoding the large JSON payload. Writes update
the payload and revision atomically with Redis transactions, so a new upload
invalidates cached copies across workers on the next request.

The cache is bounded (default 64 session indexes) and expires entries after
30 seconds. Tune with `VECTOR_STORE_PROCESS_CACHE_MAX_ENTRIES` and
`VECTOR_STORE_PROCESS_CACHE_TTL_SECONDS`. Setting the TTL to `0` disables
the process-local cache. Legacy Redis records without a revision key remain
readable; their first load follows the normal restore path.
