# Phase 4: Retrieval Benchmark and Final Evaluation Report

**Project:** Shiksha Sahayaka RAG (`Nithishb03/shiksha-sahayaka-RAG-`)  
**Branch:** `phase-4-retrieval-benchmark-harness`  
**Evaluation Date:** 2026-12-14  
**Status:** Completed (Evaluation-only; production retrieval logic and dependencies unchanged)

---

## 1. Project Overview

Shiksha Sahayaka is a Flask-based Retrieval-Augmented Generation (RAG) study assistant that ingests uploaded PDF course notes, extracts and chunks their text, builds a local retrieval index, and retrieves top-matching passages to ground Gemini LLM responses for student queries.

## 2. Objective of Phase 4

Phase 4 evaluates whether local dense semantic embedding models—specifically `sentence-transformers/all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5`—provide a meaningful retrieval-quality improvement over the existing production TF-IDF retriever on representative technical PDF course/project material, and whether any accuracy gains justify the added latency, memory footprint, and dependency overhead.

This evaluation is strictly offline and non-invasive: it uses the evaluation-only harness in `Shiksha Sahayak/benchmarks/retrieval_benchmark.py` without altering production RAG retrieval logic, index persistence formats, `Shiksha Sahayak/requirements.txt`, or model-generation configuration.

## 3. Existing Production Retrieval Architecture

Based on direct inspection of `Shiksha Sahayak/app/services/`:

- **PDF Extraction (`document_loader.py`):** `DocumentLoaderService.load_single_pdf` extracts text page by page using `PyPDF2.PdfReader`, storing `page_content` and `{"source": path, "page": i}` metadata.
- **Chunking (`text_splitter_service.py`):** `TextSplitterService.chunk_documents` splits extracted pages using LangChain's `RecursiveCharacterTextSplitter` with `DEFAULT_CHUNK_SIZE=1000` characters and `DEFAULT_CHUNK_OVERLAP=200` characters.
- **Vectorization & Persistence (`vector_store_service.py`):**
  - `VectorStoreService.create_and_save_db` fits a scikit-learn `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))` and transforms chunk texts into a sparse TF-IDF matrix.
  - The fitted vectorizer, sparse matrix, serialized documents, `content_fingerprint` (SHA-256 over length-prefixed ordered chunk text), and `source_fingerprint` (streaming SHA-256 of the uploaded PDF) are atomically persisted via temporary file + rename to `./chroma_db/tfidf_store.pkl`.
  - Duplicate source PDFs or duplicate extracted content reuse the existing fitted index instead of rebuilding it.
- **Query Serving & Caching (`vector_store_service.py` & `rag_service.py`):**
  - `LocalVectorDB` caches recent query TF-IDF vectors in an LRU `OrderedDict` (default `QUERY_VECTOR_CACHE_SIZE=256`).
  - `LocalVectorDB.similarity_search` computes `cosine_similarity(query_vector, self.matrix)` and filters results above `min_score`.
  - `RAGService.get_answer` queries `k=3` with `min_score=0.075` (falling back to `min_score=0.0` or the first 3 document chunks when `force_doc_context` keywords appear, and returning `None` for general LLM fallback otherwise).

## 4. Benchmark Environment and Hardware

### Hardware & OS
- **OS / Kernel:** `Linux-7.3.6-arch1-2-x86_64-with-glibc2.44` (`x86_64`)
- **CPU:** `AMD Ryzen 5 7535HS with Radeon Graphics` (1 socket, 6 cores, 12 threads, max boost `4604.76 MHz`, L3 cache `16 MiB`)
- **GPU:** None used (`nvidia-smi` not present; PyTorch CPU-only wheel executed on CPU)
- **System RAM / Swap:** `7.0 GiB` RAM / `4.0 GiB` Swap

### Python Virtual Environment & Dependencies
- **Virtual Environment:** `.venv` (`Python 3.14.10`, `[GCC 16.2.1 20260810]`)
- **Python 3.14 Compatibility Investigation:** `sentence-transformers` and `torch` do publish Python 3.14 (`cp314`) Linux wheels, so creating a separate Python 3.12 virtual environment was not necessary. However, a default `pip install -r "Shiksha Sahayak/requirements-benchmark.txt"` pulled CUDA-enabled `torch` plus multi-hundred-megabyte NVIDIA CUDA runtime wheels (`nvidia_cudnn_cu13`, `nvidia_cusparselt_cu13`, etc.), which triggered `[Errno 122] Disk quota exceeded` on the available partition/temp space. Because this machine has no NVIDIA GPU, installing the CPU-only PyTorch wheel (`https://download.pytorch.org/whl/cpu`) followed by `Shiksha Sahayak/requirements-benchmark.txt` (`--no-cache-dir`) resolved the disk issue cleanly inside `.venv` without altering `Shiksha Sahayak/requirements.txt`.
- **Installed Benchmark Package Versions:**
  - `torch==2.15.0+cpu`
  - `sentence-transformers==5.7.0`
  - `transformers==5.27.1`
  - `huggingface-hub==2.7.0`
  - `tokenizers==0.23.3`
  - `scikit-learn==1.10.0`
  - `scipy==1.18.1`
  - `numpy==2.5.5`
  - `safetensors==0.8.0`

## 5. Dataset Description

- **Source Document:** `/home/nithish/Pictures/Wallpapers/INTERNSHIP REPORT.pdf`  
  - Title: *“PrivWatch: A Non-Persistent Edge-Oriented Video Anomaly Detection Framework for Privacy-Preserving Surveillance”*  
  - Total PDF pages: `59`  
  - Source PDF SHA-256: `1e6579f63e2d5b089a388c191fe5da2a14c617b5bbb646091d5b9908a74b53e6`
- **Corpus File:** `Shiksha Sahayak/benchmarks/corpus.jsonl`  
  - SHA-256: `68a1c31a4c9f0313b41a9313fb3d051419c1b03cd33a556b9d22e800550b1b22`  
  - Chunk count: **`38`** page-based chunks (`privwatch-p13` through `privwatch-p56`, excluding front matter, section divider pages, and bibliography)  
  - Character length: min `374`, max `2,539`, mean `1,556.3` chars  
  - Word count: min `52`, max `376`, mean `225.9` words  
  - Token count (BERT/WordPiece tokenizers of MiniLM & BGE-small): min `68`, max `582`, mean `345.5` tokens
- **Query File:** `Shiksha Sahayak/benchmarks/expanded_queries.jsonl`  
  - SHA-256: `44a406c7d10c05a568da876c235f7c8f1e043fd391090408db1a326b8da725a8`  
  - Query count: **`60`** student-style questions spanning Chapters 1–6 and Appendix A  
  - Relevant chunk IDs per query: min `1`, max `4`, mean `1.85`  
  - Corpus coverage: `38 / 38` chunks (`100%`) referenced by at least one query

## 6. Dataset Preparation and Relevance-Label Limitations

1. **Page Filtering & Cleaning:** Text was extracted per page with `pdftotext`. Front matter (PDF pages `1–11`: title page, certificate, company letterhead, acknowledgements, abstract, table of contents, lists of figures/tables/abbreviations), chapter/appendix title divider pages (`12, 18, 25, 34, 42, 48, 52`), and bibliography (`57–59`) were excluded. Running headers/footers and page numbers were stripped, leaving `38` substantive content pages across Chapters 1–6 (`34` pages) and Appendix A code listings (`4` pages).
2. **Input Validation:** Verified via `validate_inputs(corpus, queries)` in `retrieval_benchmark.py`: all `38` chunk IDs are unique and non-empty, all chunk texts are non-empty, all `60` questions are non-empty, every question has at least one relevant ID, and `0` unknown IDs exist.
3. **Draft Relevance-Label Limitation (Critical):** The `relevant_ids` in `expanded_queries.jsonl` are **draft relevance labels** assigned directly from inspecting the extracted PDF pages and reviewed for initial evaluation. They have **not been independently human-verified by multiple annotators**. Therefore, benchmark metrics reflect performance against these draft labels and **do not establish definitive ground-truth retrieval quality**.
4. **Chunking Granularity Difference:** These `38` chunks are full page-based chunks (`mean=1,556` chars), which are larger than the production `RecursiveCharacterTextSplitter` default (`1,000` chars with `200` overlap). As observed in Section 12, page-level chunking directly triggers sequence-length truncation in `all-MiniLM-L6-v2`.

## 7. Methodology

All three retrievers were executed through the **unmodified** `Shiksha Sahayak/benchmarks/retrieval_benchmark.py` script against the exact same `corpus.jsonl` (`38` chunks) and `expanded_queries.jsonl` (`60` queries), computing `Recall@1`, `Recall@3`, `Recall@5`, `MRR`, `fit_seconds`, per-query latency (`mean`, `p50`, `p95` in ms), and `peak_traced_python_memory_bytes` (`tracemalloc`).

- **TF-IDF (`tfidf.json`):** `scikit-learn TfidfVectorizer(stop_words="english", ngram_range=(1, 2))` with L2-normalized TF-IDF cosine similarity (matching production `VectorStoreService` settings, without production's `QUERY_VECTOR_CACHE_SIZE` cache so every query is timed fresh).
- **MiniLM (`minilm.json`):** `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")` (`384`-dim embeddings, `max_seq_length=256`, L2-normalized dot product).
- **BGE-small (`bge_small.json`):** `SentenceTransformer("BAAI/bge-small-en-v1.5")` (`384`-dim embeddings, `max_seq_length=512`, L2-normalized dot product).

### BGE-small Query Instruction Investigation
Per `BAAI/bge-small-en-v1.5`'s model card (`README.md` in the cached Hugging Face snapshot), BGE v1.5 improves instruction-free retrieval and reduces similarity-distribution collapse compared to v1.0, noting that omitting instructions causes only minor difference while recommending `"Represent this sentence for searching relevant passages: "` for short-query-to-long-passage (`s2p`) retrieval if it improves task performance. In `sentence-transformers==5.7.0`, `SentenceTransformer("BAAI/bge-small-en-v1.5")` loads `prompts={'query': '', 'document': ''}` and `default_prompt_name=None`, so no instruction prefix is applied automatically.

To preserve methodological parity and keep `retrieval_benchmark.py` unmodified, `bge_small.json` was run without a custom prefix. A separate non-destructive diagnostic check applying `"Represent this sentence for searching relevant passages: "` to all `60` queries yielded `Recall@1 = 0.4500`, `Recall@3 = 0.6333`, `Recall@5 = 0.7306`, `MRR = 0.7692` (slightly *lower* `Recall@1` and `MRR` than the raw query run, and `16.03 ms` mean latency). Thus, leaving the harness unmodified did not penalize BGE-small.

### Fit-Time & Memory Accounting
- **`fit_seconds`:** For TF-IDF, includes `TfidfVectorizer.fit_transform`. For MiniLM and BGE-small in `minilm.json` and `bge_small.json`, `fit_seconds` represents a **cold first run** that includes **model download from Hugging Face Hub, model weight loading/initialization, and 38-chunk corpus encoding**. Separate offline warm-cache runs (`HF_HUB_OFFLINE=1`, excluding network download) were measured in `memory_and_warm_fit.log` to isolate local initialization + encoding time.
- **Memory:** `retrieval_benchmark.py` records Python `tracemalloc` peak allocations (`peak_traced_python_memory_bytes`), which **excludes native C/C++ PyTorch tensor buffers, model weights, OpenBLAS/MKL buffers, and shared libraries**. Separate isolated subprocess measurements of OS Peak Resident Set Size (`resource.getrusage(RUSAGE_SELF).ru_maxrss`) were recorded in `memory_and_warm_fit.log` for a realistic RAM comparison.

---

## 8. TF-IDF Results (`tfidf.json`)

**Measured Results:**
- **Model identifier:** `scikit-learn TfidfVectorizer (production settings)`
- **Evaluated corpus / queries:** `38` chunks / `60` queries (`0` failed/missing queries)
- **Recall@1:** `0.5403` (`0.5402777777777777`)
- **Recall@3:** `0.8083` (`0.8083333333333333`)
- **Recall@5:** `0.8944` (`0.8944444444444445`)
- **MRR:** `0.8875`
- **Rank-1 Hit Count (`RR = 1.0`):** `50 / 60` queries (`83.3%`)
- **Zero-Hit in Top-5 (`RR = 0.0`):** `2 / 60` queries (`3.3%`)
- **Fit time (`fit_seconds`):** `0.0530` s (`53.03` ms)
- **Query latency:** mean `0.7478` ms, p50 `0.7219` ms, p95 `0.8466` ms
- **Python `tracemalloc` peak:** `1,672,842` bytes (`1.60` MiB)
- **Diagnostic OS Peak RSS (`ru_maxrss`):** `127.62` MiB

**Observations:** TF-IDF missed top-5 on only 2 queries: Query 9 (*"Why does PrivWatch argue that architectural privacy is easier to trust than a written retention policy?"*, which paraphrases `privwatch-p13`) and Query 55 (*"What security measures are suggested for incident clips and event logs in future scope?"*, `privwatch-p50`).

---

## 9. MiniLM Results (`minilm.json`)

**Measured Results:**
- **Model identifier:** `sentence-transformers/all-MiniLM-L6-v2` (`384`-dim, `max_seq_length=256`, `88M` cached snapshot)
- **Evaluated corpus / queries:** `38` chunks / `60` queries (`0` failed/missing queries)
- **Recall@1:** `0.3750` (`0.375`)
- **Recall@3:** `0.5722` (`0.5722222222222222`)
- **Recall@5:** `0.6986` (`0.6986111111111111`)
- **MRR:** `0.6842` (`0.6841666666666667`)
- **Rank-1 Hit Count (`RR = 1.0`):** `34 / 60` queries (`56.7%`)
- **Zero-Hit in Top-5 (`RR = 0.0`):** `8 / 60` queries (`13.3%`)
- **Fit time (`fit_seconds`, cold first run incl. HF download + init + encode):** `34.3060` s
- **Diagnostic warm-cache `fit_seconds` (offline local load + encode):** `1.4946` s
- **Query latency:** mean `8.3685` ms, p50 `8.2608` ms, p95 `9.2330` ms
- **Python `tracemalloc` peak:** `14,805,334` bytes (`14.12` MiB)
- **Diagnostic OS Peak RSS (`ru_maxrss`):** `846.02` MiB

**Observations:** MiniLM truncated `30 / 38` (`78.9%`) corpus chunks because their WordPiece lengths exceeded its `256`-token limit. It outperformed TF-IDF on `3 / 60` queries (notably Query 9 where it found `privwatch-p13` at rank 2, and Queries 34 and 42) while scoring strictly worse than TF-IDF on exact-identifier and full-page queries such as Queries 3, 7, 8, 11, 22, 23, 26, and 33.

---

## 10. BGE-small Results (`bge_small.json`)

**Measured Results:**
- **Model identifier:** `BAAI/bge-small-en-v1.5` (`384`-dim, `max_seq_length=512`, `129M` cached snapshot)
- **Evaluated corpus / queries:** `38` chunks / `60` queries (`0` failed/missing queries)
- **Recall@1:** `0.4611` (`0.4611111111111111`)
- **Recall@3:** `0.6250` (`0.625`)
- **Recall@5:** `0.7347` (`0.7347222222222222`)
- **MRR:** `0.7769` (`0.7769444444444444`)
- **Rank-1 Hit Count (`RR = 1.0`):** `42 / 60` queries (`70.0%`)
- **Zero-Hit in Top-5 (`RR = 0.0`):** `7 / 60` queries (`11.7%`)
- **Fit time (`fit_seconds`, cold first run incl. HF download + init + encode):** `50.2867` s
- **Diagnostic warm-cache `fit_seconds` (offline local load + encode):** `4.4527` s
- **Query latency:** mean `14.9382` ms, p50 `14.8623` ms, p95 `15.7651` ms
- **Python `tracemalloc` peak:** `16,063,829` bytes (`15.32` MiB)
- **Diagnostic OS Peak RSS (`ru_maxrss`):** `1,193.40` MiB

**Observations:** BGE-small's `512`-token context window reduced chunk truncation to `3 / 38` (`7.9%`) chunks and improved retrieval quality over MiniLM across every metric (`+0.0861` Recall@1, `+0.0528` Recall@3, `+0.0361` Recall@5, `+0.0928` MRR), while remaining below TF-IDF on all quality metrics (`-0.0792` Recall@1, `-0.1833` Recall@3, `-0.1597` Recall@5, `-0.1106` MRR).

---

## 11. Consolidated Comparison Table

| Metric | TF-IDF (`tfidf.json`) | MiniLM (`minilm.json`) | BGE-small (`bge_small.json`) |
|---|---|---|---|
| **Recall@1** | **0.5403** | 0.3750 | 0.4611 |
| **Recall@3** | **0.8083** | 0.5722 | 0.6250 |
| **Recall@5** | **0.8944** | 0.6986 | 0.7347 |
| **MRR** | **0.8875** | 0.6842 | 0.7769 |
| **Fit time (official run)** | **0.0530 s** | 34.3060 s *(incl. download)* | 50.2867 s *(incl. download)* |
| **Fit time (warm offline diagnostic)** | **0.0548 s** | 1.4946 s | 4.4527 s |
| **Mean latency** | **0.7478 ms** | 8.3685 ms | 14.9382 ms |
| **p50 latency** | **0.7219 ms** | 8.2608 ms | 14.8623 ms |
| **p95 latency** | **0.8466 ms** | 9.2330 ms | 15.7651 ms |
| **Memory (`tracemalloc` Python peak)** | **1.60 MiB** (`1,672,842 B`) | 14.12 MiB (`14,805,334 B`) | 15.32 MiB (`16,063,829 B`) |
| **Memory (OS Peak RSS diagnostic)** | **127.62 MiB** | 846.02 MiB | 1,193.40 MiB |

---

## 12. Performance Analysis

1. **Retrieval Quality Winner (on this dataset):** **TF-IDF** achieved the highest score on all four quality metrics (`Recall@1 = 0.5403`, `Recall@3 = 0.8083`, `Recall@5 = 0.8944`, `MRR = 0.8875`), placing a relevant chunk at rank 1 on `50 / 60` questions and missing top-5 on only `2 / 60` questions. Between the two neural embedders, **BGE-small** consistently beat MiniLM (`MRR 0.7769` vs `0.6842`), while still trailing TF-IDF.
2. **Interpretation — Why TF-IDF Outperformed Dense Embeddings Here:**
   - **Token Truncation Penalty:** Page-based chunks averaged `345.5` tokens (max `582`). `all-MiniLM-L6-v2` silently truncates inputs beyond `256` tokens, discarding the latter portion of `30 / 38` (`78.9%`) pages (e.g., `privwatch-p17`, `privwatch-p20`, `privwatch-p28`). BGE-small's `512`-token window cut truncation to `3 / 38` (`7.9%`), which explains much of BGE-small's advantage over MiniLM. TF-IDF scores every term across the entire page regardless of length.
   - **Exact Technical & Code Identifier Matching:** Course and engineering notes contain high-information symbols and proper nouns (`SmartGuard`, `AlertRegistry`, `VolatileBuffer`, `MemorySanitizer`, `decode_frames_from_bytes`, `SEQ_LEN`, `IMG_SIZE`, `test_phase2a_remediation.py`, `PyAV`, `psutil`, `BGR`). TF-IDF unigrams/bigrams match these tokens directly, whereas compact `384`-dim general-purpose dense vectors compress whole-page semantics and attenuate rare identifiers.
   - **Where Dense Semantics Helped:** On paraphrased questions without strong shared vocabulary—such as Query 9 (*"architectural privacy is easier to trust than a written retention policy"* vs *"stated as policy rather than demonstrated in the architecture"* on `privwatch-p13`)—TF-IDF returned `0` in top-5 while MiniLM ranked it #2 and BGE-small ranked it #3. On Query 5, BGE-small placed `privwatch-p15` at rank 1 while TF-IDF placed it at rank 4.
   - **Corpus Size Factor:** With `38` documents, TF-IDF's inverse-document-frequency discrimination across pages is sharp and uncrowded; larger, multi-document corpora with heavy synonymy might narrow this gap.

## 13. Accuracy and Latency Trade-Offs

- **Query Latency:** TF-IDF (`0.75 ms` mean, `0.85 ms` p95) is **`11.2x` faster** than MiniLM (`8.37 ms` mean, `9.23 ms` p95) and **`20.0x` faster** than BGE-small (`14.94 ms` mean, `15.77 ms` p95) on CPU. In production, `LocalVectorDB` also caches repeated query vectors (`QUERY_VECTOR_CACHE_SIZE=256`), making repeated TF-IDF queries even faster.
- **Ingestion / Setup Latency:** TF-IDF builds its index in `0.053 s` (`53 ms`). Even with models already cached on disk (excluding the `34–50 s` first-time Hugging Face download), warm-cache load + 38-chunk encoding takes `1.49 s` for MiniLM (`~27x` slower) and `4.45 s` for BGE-small (`~81x` slower).
- **Combined Trade-Off:** Neither MiniLM nor BGE-small delivered an accuracy gain over TF-IDF on this dataset, yet both incurred an order-of-magnitude latency penalty on CPU.

## 14. Memory and Computational Requirements

- **Python `tracemalloc` vs. Real Process RAM:** `tracemalloc` reports only `1.60 MiB` (TF-IDF), `14.12 MiB` (MiniLM), and `15.32 MiB` (BGE-small), which severely understates dense-model RAM because PyTorch C++ tensors, safetensors weights, and BLAS arenas bypass Python's allocator.
- **Measured OS Peak RSS (`ru_maxrss`):**
  - TF-IDF: **`127.62 MiB`**
  - MiniLM: **`846.02 MiB`** (`6.63x` TF-IDF)
  - BGE-small: **`1,193.40 MiB`** (`9.35x` TF-IDF)
- **Dependency & Image Footprint:** Adding `sentence-transformers` requires `torch` (`~209.5 MiB` wheel for CPU-only; multiple gigabytes if CUDA wheels are pulled by default), `transformers`, `tokenizers`, `huggingface-hub`, plus `88 MiB` (MiniLM) or `129 MiB` (BGE-small) of model weights. On constrained hosts (such as this `7.0 GiB` RAM machine or free/small cloud containers like Render/Vercel/Docker), loading a `~0.85–1.17 GiB` RSS transformer model alongside Flask increases OOM risk and cold-start times.

## 15. Limitations

1. **Unverified Draft Labels:** All `60` queries use draft `relevant_ids` derived from the source PDF without independent human verification; metric differences may shift under multi-annotator ground truth.
2. **Single-Document, Page-Chunk Corpus:** Only one `59`-page computer science/cybersecurity report (`38` chunks) was evaluated. Results may not generalize to non-technical subjects, multi-PDF corpora, or `1,000`-character overlapping chunks used in production (`text_splitter_service.py`), where MiniLM's `256`-token truncation would be far less severe.
3. **CPU-Only Execution:** All timings reflect CPU inference on `AMD Ryzen 5 7535HS`; GPU acceleration would narrow query latency differences (at higher infrastructure cost).
4. **Cold vs. Warm `fit_seconds`:** Official `minilm.json` and `bge_small.json` `fit_seconds` include one-time Hugging Face weight downloads (`34.31 s` and `50.29 s`); warm offline `fit_seconds` (`1.49 s` and `4.45 s`) were measured separately.
5. **Memory Measurement Scope:** `tracemalloc` misses native allocations; OS `ru_maxrss` captures peak process RSS including Python interpreter baseline (`127.62 MiB`).
6. **Zero-Shot Dense Retrieval Only:** Neither hybrid scoring (TF-IDF + dense RRF) nor fine-tuning / chunk-size tuning for dense models was tested in this harness.

## 16. Recommendation

**Recommendation: Retain the existing production TF-IDF retriever (`VectorStoreService` with `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))`) and do NOT replace it with `all-MiniLM-L6-v2` or `BAAI/bge-small-en-v1.5`.**

**Justification from Measured Evidence:**
- TF-IDF achieved the highest measured retrieval quality across every metric (`Recall@1 = 0.5403`, `Recall@3 = 0.8083`, `Recall@5 = 0.8944`, `MRR = 0.8875`), outperforming both BGE-small (`MRR = 0.7769`) and MiniLM (`MRR = 0.6842`).
- TF-IDF is `11.2x–20.0x` faster at query time (`0.75 ms` vs `8.37–14.94 ms`), `27x–81x` faster at warm index fitting (`0.055 s` vs `1.49–4.45 s`), and uses `6.6x–9.4x` less process RAM (`127.62 MiB` vs `846.02–1,193.40 MiB`).
- Replacing TF-IDF with either dense model right now would **reduce** measured retrieval quality on this benchmark while adding `torch` + `sentence-transformers` dependencies and ~1 GiB RAM pressure.
- **Optional Future Investigation (Non-Blocking):** Because semantic retrieval did rescue paraphrased conceptual queries where TF-IDF scored zero (e.g., Query 9), a future phase could evaluate a lightweight **hybrid TF-IDF + BGE-small re-ranking** experiment on `1,000`-character production chunks with independently human-verified labels before making any production architecture changes.

## 17. Conclusion

Phase 4 completed a reproducible benchmark comparing production TF-IDF, `sentence-transformers/all-MiniLM-L6-v2`, and `BAAI/bge-small-en-v1.5` across `38` page-based chunks and `60` student-style questions from the PrivWatch report. Under the unmodified evaluation harness and draft relevance labels, **TF-IDF was the strongest overall method** across accuracy, latency, setup speed, and memory efficiency, while BGE-small ranked second (benefiting from its `512`-token window over MiniLM's `256`-token truncation). Based on measured evidence, no production retrieval change is warranted.

---

## 18. Reproduction Commands

From the `Shiksha Sahayak` directory with `.venv` active (note: first-time embedding runs require internet access to download Hugging Face weights; subsequent runs work offline with `HF_HUB_OFFLINE=1`):

```bash
# 1. Verify dataset integrity
sha256sum benchmarks/corpus.jsonl benchmarks/expanded_queries.jsonl

# 2. Run TF-IDF baseline
../.venv/bin/python benchmarks/retrieval_benchmark.py \
  --corpus benchmarks/corpus.jsonl \
  --queries benchmarks/expanded_queries.jsonl \
  --method tfidf --k 1 3 5 \
  --output benchmarks/results/tfidf.json

# 3. Run MiniLM
../.venv/bin/python benchmarks/retrieval_benchmark.py \
  --corpus benchmarks/corpus.jsonl \
  --queries benchmarks/expanded_queries.jsonl \
  --method sentence-transformers \
  --model sentence-transformers/all-MiniLM-L6-v2 --k 1 3 5 \
  --output benchmarks/results/minilm.json

# 4. Run BGE-small
../.venv/bin/python benchmarks/retrieval_benchmark.py \
  --corpus benchmarks/corpus.jsonl \
  --queries benchmarks/expanded_queries.jsonl \
  --method sentence-transformers \
  --model BAAI/bge-small-en-v1.5 --k 1 3 5 \
  --output benchmarks/results/bge_small.json

# 5. Run benchmark unit tests
../.venv/bin/python -m unittest tests/test_retrieval_benchmark.py -v
```

---

## 19. Test Execution Results

Executed inside `Shiksha Sahayak` using `.venv/bin/python` (`Python 3.14.10`) after all benchmark datasets and results were generated (saved in `benchmarks/results/unit_tests.log`):

```text
test_evaluation_reports_quality_and_latency_metrics (tests.test_retrieval_benchmark.RetrievalBenchmarkTests.test_evaluation_reports_quality_and_latency_metrics) ... ok
test_validation_rejects_duplicate_corpus_ids (tests.test_retrieval_benchmark.RetrievalBenchmarkTests.test_validation_rejects_duplicate_corpus_ids) ... ok
test_validation_rejects_unknown_relevance_ids (tests.test_retrieval_benchmark.RetrievalBenchmarkTests.test_validation_rejects_unknown_relevance_ids) ... ok

----------------------------------------------------------------------
Ran 3 tests in 0.017s

OK
```

### Saved Result & Log Artifacts (`Shiksha Sahayak/benchmarks/results/`)
- `tfidf.json` (TF-IDF full metrics & per-query rankings; `tfidf.log`)
- `minilm.json` (MiniLM full metrics & per-query rankings; `minilm.log`)
- `bge_small.json` (BGE-small full metrics & per-query rankings; `bge_small.log`)
- `dataset_checksums.sha256` (SHA-256 hashes for `corpus.jsonl` and `expanded_queries.jsonl`)
- `environment_diagnostics.log` (OS, CPU, RAM, package versions, token-length truncation counts)
- `memory_and_warm_fit.log` (isolated OS Peak RSS, warm-cache `fit_seconds`, and BGE query-prefix diagnostic)
- `unit_tests.log` (`tests/test_retrieval_benchmark.py` execution output)
- `PHASE_4_FINAL_REPORT.md` (this report)
