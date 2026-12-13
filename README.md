# Shiksha Sahayaka RAG

Flask-based study assistant with PDF ingestion, Gemini chat/voice services, Weaviate Cloud vector retrieval with Gemini embeddings, and best-effort in-process conversation memory.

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

Weaviate Cloud stores document chunks and metadata. Gemini `gemini-embedding-001` generates 768-dimensional vectors using `RETRIEVAL_DOCUMENT` for chunks and `RETRIEVAL_QUERY` for questions. Conversation memory is held in the current function instance only; it can reset on cold starts or across instances. Weaviate and Gemini credentials are needed for live RAG service use, not for offline tests.

## Phase 2: fail-closed answers and citations

Text and voice questions use document-grounded retrieval. If Weaviate is unavailable, retrieval is empty, or no result reaches `RETRIEVAL_SCORE_THRESHOLD`, the API refuses instead of falling back to a general text answer. The initial cosine similarity threshold is `0.35` and should be calibrated against real documents and questions.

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

The offline evaluation uses the real `RAGService` and citation verifier with deterministic mock retrieval and LLM responses. It writes `evals/latest_report.json` and `evals/latest_report.md`; these generated reports are gitignored. The quality gates cover retrieval hit rate, citation validity, grounded-answer accuracy, and refusal accuracy. No Weaviate, Redis, Gemini credentials, or paid LLM calls are needed.

### Optional live evaluation

Live evaluation is deliberately not enabled by default. Set `RUN_LIVE_EVALS=true` only after configuring a real document corpus, Weaviate, and Gemini credentials and implementing/choosing a corpus-specific live evaluation adapter. The current harness exits with an explicit message rather than silently sending requests to paid services. A future live adapter may add RAGAS or an LLM judge for faithfulness, with explicit cost controls.

## API smoke checks

```bash
curl -s http://localhost:5000/health
curl -s -X POST http://localhost:5000/ingest \\
  -H "X-API-Key: $INGEST_API_KEY" \\
  -F "file=@./sample.pdf"
```

A healthy status requires Weaviate and Gemini embedding connectivity. Successful PDF ingestion requires valid Weaviate and Gemini credentials.

## Production configuration

Set `FLASK_ENV=production` and provide non-placeholder values for `SECRET_KEY`, `INGEST_API_KEY`, `GEMINI_API_KEY`, `WEAVIATE_URL` and `WEAVIATE_API_KEY`. Conversation memory is intentionally ephemeral on Vercel; no Redis service is required.


## Production Deployment (Vercel + Weaviate Cloud + Gemini)

### 1. Create the external services

- **Weaviate Cloud:** Create a Free database, copy its REST endpoint and admin API key, and use the collection name `ShikshaSahayakaDocs`.
- **Gemini embeddings:** The existing Gemini API key is also used to create document and query embeddings with `gemini-embedding-001`.
- **Gemini:** Create a Gemini API key in Google AI Studio and set it as `GEMINI_API_KEY`.

### 2. Import the GitHub repository into Vercel

1. Sign in to Vercel and choose **Add New → Project**.
2. Import `Nithishb03/shiksha-sahayaka-RAG-`.
3. Set the project root to the repository root. Vercel detects the Flask app from the root `index.py`; do not add a custom build command or output directory.
4. For the first preview deployment, choose the `phase-4-vercel-deployment` branch. Keep the production branch set to `main`; do not merge this feature branch just to test a preview.
5. Add the environment variables below to Preview and Production as appropriate, then deploy.

### 3. Configure Vercel environment variables

Add these in **Project → Settings → Environment Variables**. Add secrets to Preview and Production without committing them to GitHub.

| Variable | Value |
|---|---|
| `FLASK_ENV` | `production` |
| `DEBUG` | `false` |
| `SESSION_COOKIE_SECURE` | `true` |
| `SECRET_KEY` | A long random secret |
| `INGEST_API_KEY` | A separate strong key for protected PDF ingestion |
| `GEMINI_API_KEY` | Your Google Gemini API key |
| `WEAVIATE_URL` | Your Weaviate Cloud REST endpoint |
| `WEAVIATE_API_KEY` | Your Weaviate admin API key |
| `WEAVIATE_COLLECTION` | `ShikshaSahayakaDocs` |
| `EMBEDDING_MODEL` | `gemini-embedding-001` |
| `EMBEDDING_DIMENSIONS` | `768` |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.35` (initial cosine threshold; calibrate against real documents) |
| `MAX_UPLOAD_MB` | `4` |
| `SITE_URL` | Your deployed Vercel URL, including `https://` |

Generate random secrets locally (do not paste them into chat or commit them):

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Vercel sets `VERCEL=1` automatically. The app uses `/tmp` for temporary uploads and generated audio instead of trying to write into the deployed source directory. PDF upload is capped at 4 MB because Vercel Functions have a 4.5 MB request-body limit by default. Do not raise this limit unless you deliberately enable and test Vercel's larger-request-body feature or move uploads to direct object storage.

The frontend CSS and JavaScript are mirrored under `public/static/` so Vercel can serve them as static assets. The original `app/static/` files remain in the Flask project for local development.

### 4. Verify the deployment

After Vercel finishes deploying, open the deployment URL and check that the page loads with styling and JavaScript. Then run:

```bash
export LIVE_BASE_URL="https://YOUR-PROJECT.vercel.app"
export INGEST_API_KEY="YOUR_INGEST_API_KEY"
python scripts/smoke_test.py
```

The smoke test checks `/health`, verifies that unauthenticated ingestion is rejected, uploads a small generated PDF, and checks that an out-of-scope question is refused. For a grounded-answer check, use a real PDF and a question answerable from it:

```bash
python scripts/smoke_test.py --base-url "$LIVE_BASE_URL" --ingest-api-key "$INGEST_API_KEY" --pdf ./sample.pdf --question "What is the main concept explained in this PDF?"
```

A healthy `/health` response requires Weaviate and Gemini embeddings to be reachable and all required production settings to be present. Conversation history is ephemeral on Vercel and is not durable across cold starts or instances.

### 5. Vercel runtime notes

- Vercel runs this Flask app as a Python Function, not as a persistent Gunicorn server. The Dockerfile and Gunicorn configuration remain for optional container-based deployments; Vercel does not use them.
- Function instances are stateless and may be replaced or scaled independently. Weaviate is the persistent document vector store. Conversation memory is process-local and should not be treated as durable.
- Generated TTS audio is written to the function's temporary directory. A later audio request may be routed to a different instance, so durable voice playback needs external object storage (for example, Vercel Blob) before it can be treated as production-reliable.
- The Vercel deployment is connected to Git. Preview deployments can test feature branches; production deployments should come from `main` after review and merge. No Vercel token or deploy hook is required for the normal Git integration workflow.

### 6. Merge safety

Keep all Vercel changes on `phase-4-vercel-deployment` until review is complete. Open a pull request into `main`, wait for CI, review the diff, and merge only after explicit approval. This branch has not been merged into `main`.

## Google Gemini configuration

The app uses `google-genai` for text generation, image understanding, audio transcription, and speech generation. Set `GEMINI_API_KEY` in `.env`. The same key is used for Gemini embeddings. The default text and image model is `gemini-3.8-flash`; uploaded audio is transcribed with `gemini-3.8-flash`; speech audio is generated with `gemini-3.8-flash-tts` using the `Aoede` voice. Change `LLM_MODEL`, `LLM_VISION_MODEL`, `STT_MODEL`, `TTS_MODEL`, or `TTS_VOICE` only to a model/voice enabled for your Gemini API key.
