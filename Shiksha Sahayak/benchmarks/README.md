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
