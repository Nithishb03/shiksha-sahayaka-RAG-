# Shiksha Sahayaka RAG

Flask-based study assistant with PDF ingestion, Gemini chat/voice services, Qdrant Cloud hybrid retrieval, and Redis-backed conversation memory.

## Phase 1 cloud services

- **Qdrant Cloud** stores chunks and metadata. Dense vectors use Qdrant Cloud Inference with `sentence-transformers/all-minilm-l6-v2` (384 dimensions); sparse retrieval uses `qdrant/bm25`; results are fused with Reciprocal Rank Fusion (RRF).
- Enable **Cloud Inference** for the Qdrant cluster in the Qdrant Cloud console. The application sends text plus model identifiers; it does not load local PyTorch or sentence-transformer models.
- Flask's built-in session is a signed, HttpOnly cookie; Redis is used for persistent conversation history (Flask-Session is not required).\n- **Upstash Redis** uses a TLS `rediss://` connection URL for persistent conversation history.
- Chunk IDs are deterministic from the document content hash, page number, and per-page chunk index. Re-ingesting identical content upserts the same Qdrant point IDs.

## Local setup

1. Copy `.env.example` to `.env`.
2. Keep `FLASK_ENV=development`; set `SECRET_KEY`, `INGEST_API_KEY`, `GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, and `REDIS_URL` to your own values.
3. Ensure Qdrant Cloud Inference is enabled. The selected dense model must be available in your cluster's region.
4. Install and run:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

The focused ingestion metadata tests can be run with `python -m unittest discover -s tests`. The local app listens on port 5000 by default. Use `SESSION_COOKIE_SECURE=false` for local HTTP testing. Do not commit `.env`.

## API smoke checks

```bash
curl -s http://localhost:5000/health
curl -s -X POST http://localhost:5000/ingest \
  -H "X-API-Key: $INGEST_API_KEY" \
  -F "file=@./sample.pdf"
```

Redis health is reported by `/health`. A successful Qdrant ingestion requires valid cloud credentials and enabled Cloud Inference.

## Production

Set `FLASK_ENV=production` and provide non-placeholder values for `SECRET_KEY`, `INGEST_API_KEY`, `GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, and `REDIS_URL`. Production does not fall back to ephemeral conversation memory when Redis is unavailable.

## Google Gemini configuration

The app uses `google-genai` for text generation, image understanding, audio transcription, and speech generation. Set `GEMINI_API_KEY` in `.env`. The default text and image model is `gemini-3.8-flash`; uploaded audio is transcribed with `gemini-3.8-flash`; speech audio is generated with `gemini-3.8-flash-tts` using the `Aoede` voice. Change `LLM_MODEL`, `LLM_VISION_MODEL`, `STT_MODEL`, `TTS_MODEL`, or `TTS_VOICE` only to a model/voice enabled for your Gemini API key.
