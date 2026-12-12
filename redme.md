# Shiksha Sahayak

A Python-based educational assistant with retrieval-augmented generation (RAG), multimodal input, and voice support.

## Technology

- Python 3.11 and Flask
- Google Gemini through the official `google-genai` Python SDK
- ChromaDB for the original local vector-store workflow
- Redis for conversation memory
- Gemini multimodal models for text, image understanding, audio transcription, and speech generation

## Project layout

- `run.py`: repository-level runner for the application in `Shiksha Sahayak/`
- `Shiksha Sahayak/app/`: Flask application, routes, and Gemini services
- `Shiksha Sahayak/.env.example`: environment-variable template

## Setup

```bash
cd "Shiksha Sahayak"
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Gemini API key to `.env` as `GEMINI_API_KEY`, then start the application:

```bash
python run.py
```

Default model settings are `gemini-3.8-flash` for text/image/audio understanding and `gemini-3.8-flash-tts` for generated speech. You can change them through `LLM_MODEL`, `LLM_VISION_MODEL`, `STT_MODEL`, and `TTS_MODEL`.

Never commit `.env` or paste API keys into source code or chat.
