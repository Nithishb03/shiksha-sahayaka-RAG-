# Shiksha Sahayaka

A Flask-based academic assistant that uses a retrieval-augmented generation workflow to answer questions about uploaded study material.

## Run locally

1. Create and activate a virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set `GROQ_API_KEY`. For production, also set strong `SECRET_KEY` and `INGEST_API_KEY` values.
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
