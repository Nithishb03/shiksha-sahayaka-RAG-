# Shiksha Sahayaka RAG

Flask-based study assistant with PDF ingestion, Gemini chat/voice services, Qdrant Cloud hybrid retrieval, and Redis-backed conversation memory.

## Local setup

1. Copy `.env.example` to `.env`.
2. Set the required application and cloud credentials in `.env` for live use.
3. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
python run.py
```

The app listens on port 5000 by default. For local HTTP testing, set `SESSION_COOKIE_SECURE=false`. Never commit `.env`.

## Phase 1: retrieval and cloud services

Qdrant Cloud stores document chunks and metadata. Dense and sparse retrieval are fused using Reciprocal Rank Fusion (RRF). Enable Qdrant Cloud Inference for the configured dense and sparse models. Upstash Redis uses a TLS `rediss://` connection for persistent conversation memory. Redis and Qdrant credentials are needed for live service use, not for the offline tests.

## Phase 2: fail-closed answers and citations

Text and voice questions use document-grounded retrieval. If Qdrant is unavailable, retrieval is empty, or no result reaches `RETRIEVAL_SCORE_THRESHOLD`, the API refuses instead of falling back to a general text answer. The default threshold is `0.025` and should be calibrated against real documents and questions.

Grounded responses use the `RAGAnswer` Pydantic schema. Every citation must refer to a retrieved chunk and contain a supporting quote. Document IDs, filenames, and page numbers are hydrated from retrieved metadata. Invalid JSON, invented chunk IDs, and unsupported quotes fail closed. The quote verifier tolerates whitespace differences introduced by PDF extraction while still requiring the normalized quote to occur in the retrieved passage.

## Phase 3: automated tests and RAG evaluation

Install development dependencies (pytest and Ruff) separately from production dependencies:

```bash
pip install -r requirements-dev.txt
```

Run the complete offline test suite:

```bash
python -m pytest -v
```

Run the repository's scoped Ruff checks:

```bash
ruff check app tests evals
```

Run the deterministic golden-dataset evaluation and quality gates:

```bash
python evals/run_evaluation.py
```

The offline evaluation uses the real `RAGService` and citation verifier with deterministic mock retrieval and LLM responses. It writes `evals/latest_report.json` and `evals/latest_report.md`; these generated reports are gitignored. The quality gates cover retrieval hit rate, citation validity, grounded-answer accuracy, and refusal accuracy. No Qdrant, Redis, Gemini credentials, or paid LLM calls are needed.

### Optional live evaluation

Live evaluation is deliberately not enabled by default. Set `RUN_LIVE_EVALS=true` only after configuring a real document corpus, Qdrant, and Gemini credentials and implementing/choosing a corpus-specific live evaluation adapter. The current harness exits with an explicit message rather than silently sending requests to paid services. A future live adapter may add RAGAS or an LLM judge for faithfulness, with explicit cost controls.

## API smoke checks

```bash
curl -s http://localhost:5000/health
curl -s -X POST http://localhost:5000/ingest \\
  -H "X-API-Key: $INGEST_API_KEY" \\
  -F "file=@./sample.pdf"
```

A healthy status requires both Qdrant and Redis connectivity. Successful PDF ingestion requires valid Qdrant Cloud credentials and enabled Cloud Inference.

## Production configuration

Set `FLASK_ENV=production` and provide non-placeholder values for `SECRET_KEY`, `INGEST_API_KEY`, `GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, and `REDIS_URL`. Production does not silently fall back to ephemeral conversation memory when Redis is unavailable.

## Google Gemini configuration

The app uses `google-genai` for text generation, image understanding, audio transcription, and speech generation. Set `GEMINI_API_KEY` in `.env`. The default text and image model is `gemini-3.8-flash`; uploaded audio is transcribed with `gemini-3.8-flash`; speech audio is generated with `gemini-3.8-flash-tts` using the `Aoede` voice. Change `LLM_MODEL`, `LLM_VISION_MODEL`, `STT_MODEL`, `TTS_MODEL`, or `TTS_VOICE` only to a model/voice enabled for your Gemini API key.
