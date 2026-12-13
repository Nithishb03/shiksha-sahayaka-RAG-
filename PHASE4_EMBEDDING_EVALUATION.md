# Phase 4: Embedding Model Evaluation

## Objective

Evaluate whether a semantic embedding model improves retrieval quality over the current local TF-IDF baseline. This phase is evaluation-only: it must not change the live retrieval pipeline or overwrite the existing `chroma_db/tfidf_store.pkl` index.

## Current baseline

The active PDF retrieval implementation uses scikit-learn `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))` and cosine similarity. The persisted index contains the TF-IDF vectorizer, document chunks, and sparse matrix.

## Candidate models

| Candidate | Hosting | License / cost note | Reason to evaluate |
|---|---|---|---|
| Current TF-IDF | Local | Existing dependency; no embedding API cost | Baseline for quality, latency, and resource use |
| `sentence-transformers/all-MiniLM-L6-v2` | Local | Apache-2.0 | Small English semantic model; 384-dimensional vectors |
| `BAAI/bge-small-en-v1.5` | Local | MIT | English retrieval-oriented model; 384-dimensional vectors |
| `voyage-4-lite` | Hosted API | Voyage pricing currently lists the first 200 million embedding tokens per account as free; verify account terms before use | Hosted semantic-embedding comparison without local model-weight downloads |

Jina `jina-embeddings-v5-text-small` is not included in the default candidate set because its published license is CC-BY-NC-4.0, which is unsuitable for commercial use without separate licensing. Reconsider only if the project's intended use and licensing are confirmed compatible.

## Evaluation rules

1. Use a separate evaluation copy of the PDF chunks. Never modify or replace the production TF-IDF pickle.
2. Prepare a small, representative set of real study questions and mark which source chunks contain the answer. Avoid using generated questions as the only evaluation set.
3. Run every candidate against the same chunk set, questions, and relevance labels.
4. Build a separate index for each embedding model. A query vector must always be produced by the same model that produced the document vectors.
5. Compare:
   - Recall@3 and Recall@5: whether a relevant chunk appears in the top results.
   - Mean Reciprocal Rank (MRR): how high the first relevant chunk appears.
   - nDCG@5: ranking quality when multiple chunks have graded relevance.
   - Indexing time, query latency, model download size / memory, and hosted token usage.
6. Record model version, chunking configuration, hardware, date, and any API pricing/usage assumptions with the results.
7. Do not select a winner based on public leaderboard scores alone; the project's own questions and PDFs determine suitability.

## Privacy and operational constraints

- The local candidates process PDF text locally after model weights have been downloaded.
- Voyage requires sending document chunks and queries to its hosted API. Do not enable it for user uploads until data handling, retention, and privacy requirements are reviewed.
- Hosted free allowances and pricing can change. Do not assume an account has a particular credit balance.
- Keep the existing TF-IDF implementation as the production fallback until evaluation is complete and a separate migration is approved.

## Exit criteria

Phase 4 is complete only when a reproducible benchmark has been run on representative project material, results are recorded, trade-offs are documented, and a model choice is justified. This phase does not authorize switching the production embedding model.
