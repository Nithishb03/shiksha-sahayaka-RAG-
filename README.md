# Shiksha Sahayaka

A Flask-based academic assistant that uses a retrieval-augmented generation workflow to answer questions about uploaded study material.

## Run locally

1. Create and activate a virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`. For production, also set strong `SECRET_KEY` and `INGEST_API_KEY` values.
4. Start the application with `python run.py`.
5. Open `http://127.0.0.1:5000`.

PDF ingestion is protected. Use the Admin unlock control in the browser and enter the ingestion key configured on the server. The key is sent only to the backend login endpoint and is not stored in frontend code.

## Project structure

- `app/routes/`: Flask routes.
- `app/services/`: document loading, retrieval, LLM, memory, STT and TTS services.
- `app/templates/` and `app/static/`: browser interface.
- `app/utils/security.py`: ingestion authorization and temporary upload handling.
- `run.py`: local application entry point.

The current retrieval implementation is TF-IDF-based; Qdrant settings are reserved for the later vector-database integration phase.

## Google Gemini configuration

The app uses `google-genai` for text generation, image understanding, audio transcription, and speech generation. Set `GEMINI_API_KEY` in `.env`. The default text and image model is `gemini-3.8-flash`; uploaded audio is transcribed with `gemini-3.8-flash`; speech audio is generated with `gemini-3.8-flash-tts` using the `Aoede` voice. Change `LLM_MODEL`, `LLM_VISION_MODEL`, `STT_MODEL`, `TTS_MODEL`, or `TTS_VOICE` only to a model/voice enabled for your Gemini API key.
