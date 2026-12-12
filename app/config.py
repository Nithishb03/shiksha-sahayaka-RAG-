"""Application configuration loaded from environment variables."""
import os
from typing import Optional
from urllib.parse import unquote, urlparse


def _as_bool(value, default=False):
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


class AppConfig:
    FLASK_ENV = os.getenv("FLASK_ENV", "development").lower()
    SECRET_KEY = os.getenv("SECRET_KEY") or os.getenv("FLASK_SECRET_KEY", "")
    DEBUG = _as_bool(os.getenv("DEBUG", os.getenv("FLASK_DEBUG")), False)
    INGEST_API_KEY = os.getenv("INGEST_API_KEY", "")
    MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "4" if os.getenv("VERCEL") else "10"))
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024
    ALLOWED_EXTENSIONS = {"pdf"}
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = _as_bool(
        os.getenv("SESSION_COOKIE_SECURE"), FLASK_ENV == "production"
    )

    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "/tmp/shiksha-sahayaka/uploads" if os.getenv("VERCEL") else os.path.join(PROJECT_ROOT, "uploads"))
    AUDIO_FOLDER = os.getenv(
        "AUDIO_FOLDER", "/tmp/shiksha-sahayaka/audio" if os.getenv("VERCEL") else os.path.join(PROJECT_ROOT, "app", "static", "audio")
    )
    ALLOWED_AUDIO_EXTENSIONS = {"webm", "wav", "mp3", "ogg", "m4a", "mp4"}
    ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "gif", "webp"}
    MAX_IMAGE_SIZE = 3 * 1024 * 1024

    GROQ_API_KEY: Optional[str] = os.getenv("GROQ_API_KEY")
    LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    LLM_VISION_MODEL = os.getenv("LLM_VISION_MODEL", "qwen/qwen3.6-27b")
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))

    STT_MODEL = os.getenv("STT_MODEL", "whisper-large-v3-turbo")
    STT_PROVIDER = os.getenv("STT_PROVIDER", "groq")
    STT_LANGUAGE: Optional[str] = os.getenv("STT_LANGUAGE") or None
    STT_PROMPT: Optional[str] = os.getenv("STT_PROMPT") or None
    STT_RESPONSE_FORMAT = os.getenv("STT_RESPONSE_FORMAT", "json")
    STT_TEMPERATURE = float(os.getenv("STT_TEMPERATURE", "0"))
    TTS_PROVIDER = os.getenv("TTS_PROVIDER", "groq")
    TTS_MODEL = os.getenv("TTS_MODEL", "playai-tts")
    TTS_VOICE = os.getenv("TTS_VOICE", os.getenv("VOICE", "Fritz-PlayAI"))
    TTS_RESPONSE_FORMAT = os.getenv("TTS_RESPONSE_FORMAT", "wav")
    TTS_SAMPLE_RATE = int(os.getenv("TTS_SAMPLE_RATE", "48000"))
    TTS_SPEED = float(os.getenv("TTS_SPEED", "1"))

    REDIS_URL = os.getenv("REDIS_URL")
    _redis = urlparse(REDIS_URL) if REDIS_URL else None
    REDIS_HOST = os.getenv("REDIS_HOST") or (_redis.hostname if _redis else "localhost")
    REDIS_PORT = int(os.getenv("REDIS_PORT") or (_redis.port if _redis and _redis.port else 6379))
    REDIS_USERNAME = os.getenv("REDIS_USERNAME") or (
        unquote(_redis.username) if _redis and _redis.username else None
    ) or os.getenv("USERNAME")
    REDIS_PASSWORD = os.getenv("REDIS_PASSWORD") or (
        unquote(_redis.password) if _redis and _redis.password else None
    ) or os.getenv("PASSWORD")
    REDIS_SSL = _as_bool(
        os.getenv("REDIS_SSL"),
        bool(_redis and _redis.scheme == "rediss") if _redis else False,
    )
    REDIS_SESSION_TTL = int(os.getenv("REDIS_SESSION_TTL", "3600"))

    QDRANT_URL = os.getenv("QDRANT_URL")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "shiksha_sahayaka_docs")
    QDRANT_DENSE_MODEL = os.getenv(
        "QDRANT_DENSE_MODEL", "sentence-transformers/all-minilm-l6-v2"
    )
    QDRANT_SPARSE_MODEL = os.getenv("QDRANT_SPARSE_MODEL", "qdrant/bm25")
    RETRIEVAL_SCORE_THRESHOLD = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.025"))

    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def validate(cls, config=None):
        values = config or {
            key: getattr(cls, key)
            for key in (
                "FLASK_ENV", "SECRET_KEY", "GROQ_API_KEY", "INGEST_API_KEY",
                "QDRANT_URL", "QDRANT_API_KEY", "REDIS_URL",
            )
        }
        if str(values.get("FLASK_ENV", "development")).lower() == "production":
            required = (
                "SECRET_KEY", "GROQ_API_KEY", "INGEST_API_KEY",
                "QDRANT_URL", "QDRANT_API_KEY", "REDIS_URL",
            )
            placeholders = ("replace-with-", "your-", "your_", "gsk_your_")
            missing = [
                key for key in required
                if not values.get(key)
                or any(token in str(values.get(key)).lower() for token in placeholders)
            ]
            if missing:
                raise RuntimeError(
                    "Missing required production environment variables: "
                    + ", ".join(missing)
                )
