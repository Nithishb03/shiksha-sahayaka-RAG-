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


## Production Deployment (Render + Qdrant Cloud + Upstash Redis)

### 1. Create the external services

- **Qdrant Cloud:** Create a cluster, copy its HTTPS cluster URL and API key, and enable Qdrant Cloud Inference for the dense and sparse models configured in this project. Keep the collection name as `shiksha_sahayaka_docs`.
- **Upstash Redis:** Create a Redis database in a region close to the Render service. Copy its TLS connection URL (`rediss://...`) into `REDIS_URL`.
- **Gemini:** Create an API key for chat and speech model access. Set it as `GEMINI_API_KEY`.

### 2. Deploy the Render Blueprint

1. Push this repository to GitHub and open the Render dashboard.
2. For a temporary pre-merge preview, you may select `phase-4-deployment` and use a separate preview service. For the production service, create the Blueprint from `main` after the Phase 4 pull request has been reviewed and merged.
3. Review the Docker Web Service named `shiksha-sahayaka-rag`. The Blueprint uses the free plan, `/health` health check, and `autoDeploy: false`.
4. Enter the six secret values requested by Render:
   - `SECRET_KEY`: a long random secret (generate with `python -c "import secrets; print(secrets.token_urlsafe(48))"`).
   - `INGEST_API_KEY`: a separate strong random key for protected PDF ingestion.
   - `GEMINI_API_KEY`: your Gemini API key.
   - `QDRANT_URL` and `QDRANT_API_KEY`: your Qdrant Cloud endpoint and API key.
   - `REDIS_URL`: the Upstash TLS Redis connection URL.
5. Confirm the non-secret defaults in `render.yaml`, create the service, and wait for the first deploy. Render assigns `PORT`; Gunicorn binds to it automatically.

The app requires all six secrets and successful Qdrant and Redis health checks before `/health` returns HTTP 200. The health response exposes only connected/degraded states, never credentials or service URLs. Render terminates HTTPS at its proxy; production enables `ProxyFix` and secure, HTTP-only, SameSite=Lax session cookies. The Docker image runs as a non-root user and has its own container health check.

### 3. Configure GitHub Actions deployment

After the Render service exists, open its **Settings → Deploy Hook** section and copy the deploy-hook URL. In GitHub, open **Settings → Secrets and variables → Actions → New repository secret** and create:

- Name: `RENDER_DEPLOY_HOOK`
- Secret: the Render deploy-hook URL

The `Deploy to Render` workflow is intentionally separate from CI. It triggers after the **CI** workflow succeeds for a push to `main`, or can be started manually with `workflow_dispatch` on `main`. Keep the production Render service linked to `main`; a service linked to the temporary feature branch will continue deploying that branch rather than future main commits. It fails with an actionable message if the secret is missing. Because `autoDeploy: false`, Render does not deploy every Git push. The deploy hook should only be enabled after the intended branch has been merged to `main` and main's CI is green. Do not put the hook URL in source code or logs.

### 4. Run live smoke tests

After Render reports the service as live, run this from the repository root (use the actual Render service URL and the same ingestion key configured in Render):

```bash
export LIVE_BASE_URL="https://YOUR-SERVICE.onrender.com"
export INGEST_API_KEY="YOUR_INGEST_API_KEY"
python scripts/smoke_test.py
```

The script checks that `/health` confirms Qdrant and Redis, verifies unauthenticated ingestion is rejected with HTTP 401, uploads a generated one-page PDF using the valid API key, and confirms an out-of-scope question is refused with `grounded: false`. To use your own PDF and additionally verify a grounded cited answer, run:

```bash
python scripts/smoke_test.py --base-url "$LIVE_BASE_URL" --ingest-api-key "$INGEST_API_KEY" --pdf ./sample.pdf --question "What is the main concept explained in this PDF?"
```

The optional question must be answerable from the uploaded PDF. Successful ingestion requires Qdrant credentials and Cloud Inference to be correctly configured. The smoke test writes no credentials to the repository.

### 5. Deployment and merge safety

Keep deployment changes on a feature branch until review is complete. Open a pull request from `phase-4-deployment` into `main`, wait for the required CI checks, review the diff and Render environment variables, then merge only after approval. The deploy workflow will trigger from the successful CI run on `main`; verify the Render deployment completes and rerun the live smoke test against the production URL. This branch has not been merged into `main`.

## Google Gemini configuration

The app uses `google-genai` for text generation, image understanding, audio transcription, and speech generation. Set `GEMINI_API_KEY` in `.env`. The default text and image model is `gemini-3.8-flash`; uploaded audio is transcribed with `gemini-3.8-flash`; speech audio is generated with `gemini-3.8-flash-tts` using the `Aoede` voice. Change `LLM_MODEL`, `LLM_VISION_MODEL`, `STT_MODEL`, `TTS_MODEL`, or `TTS_VOICE` only to a model/voice enabled for your Gemini API key.
