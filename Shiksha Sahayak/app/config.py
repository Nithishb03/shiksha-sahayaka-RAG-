"""Application Configuration Module.

Centralizes all configuration from environment variables following
the principle of single responsibility and enabling easy testing.
"""

import os
import secrets
from typing import Optional


class AppConfig:
    """Application configuration loaded from environment variables.

    Follows the Singleton pattern conceptually - one configuration
    object is created at app startup and reused throughout.
    """

    # Flask
    ENVIRONMENT: str = os.getenv('FLASK_ENV', 'production' if os.getenv('VERCEL') else 'development').lower()
    SECRET_KEY: Optional[str] = os.getenv('FLASK_SECRET_KEY') or (None if ENVIRONMENT == 'production' else secrets.token_urlsafe(32))
    DEBUG: bool = os.getenv('FLASK_DEBUG', 'false').strip().lower() in {'1', 'true', 'yes', 'on'}
    MAX_PDF_SIZE: int = int(os.getenv('MAX_PDF_SIZE', str(16 * 1024 * 1024)))
    VECTOR_STORE_BACKEND: str = os.getenv('VECTOR_STORE_BACKEND', 'redis' if os.getenv('VERCEL') else 'local').lower()
    VECTOR_STORE_REDIS_KEY: str = os.getenv('VECTOR_STORE_REDIS_KEY', 'shiksha_sahayaka:vector_store:v1')
    VECTOR_STORE_MAX_BYTES: int = int(os.getenv('VECTOR_STORE_MAX_BYTES', str(8 * 1024 * 1024)))

    # File uploads
    UPLOAD_FOLDER: str = os.getenv('UPLOAD_FOLDER', os.path.join(os.path.dirname(os.path.dirname(__file__)), 'uploads'))
    AUDIO_FOLDER: str = os.getenv('AUDIO_FOLDER', os.path.join(os.path.dirname(os.path.dirname(__file__)), 'app', 'static', 'audio'))
    MAX_CONTENT_LENGTH: int = 16 * 1024 * 1024  # 16 MB
    ALLOWED_AUDIO_EXTENSIONS: set = {'webm', 'wav', 'mp3', 'ogg', 'm4a', 'mp4'}

    # Google Gemini
    GEMINI_API_KEY: Optional[str] = os.getenv('GEMINI_API_KEY')
    LLM_MODEL: str = os.getenv('LLM_MODEL', 'gemini-3.8-flash')
    LLM_FALLBACK_MODELS: tuple = tuple(
        model.strip()
        for model in os.getenv('LLM_FALLBACK_MODELS', 'gemini-4-hydrogen').split(',')
        if model.strip() and model.strip() != os.getenv('LLM_MODEL', 'gemini-3.8-flash')
    )
    LLM_QUOTA_COOLDOWN_SECONDS: float = float(
        os.getenv('LLM_QUOTA_COOLDOWN_SECONDS', '60')
    )
    LLM_QUOTA_MAX_COOLDOWN_SECONDS: float = float(
        os.getenv('LLM_QUOTA_MAX_COOLDOWN_SECONDS', '300')
    )
    LLM_VISION_MODEL: str = os.getenv('LLM_VISION_MODEL', LLM_MODEL)
    LLM_TEMPERATURE: float = float(os.getenv('LLM_TEMPERATURE', '0.3'))
    LLM_MAX_TOKENS: int = int(os.getenv('LLM_MAX_TOKENS', '1024'))

    # Speech-to-Text with Gemini audio understanding
    STT_MODEL: str = os.getenv('STT_MODEL', 'gemini-3.8-flash')
    STT_PROVIDER: str = os.getenv('STT_PROVIDER', 'gemini')
    STT_LANGUAGE: Optional[str] = os.getenv('STT_LANGUAGE') or None
    STT_PROMPT: Optional[str] = os.getenv('STT_PROMPT') or None
    STT_TEMPERATURE: float = float(os.getenv('STT_TEMPERATURE', '0'))

    # Text-to-Speech with Gemini TTS
    TTS_PROVIDER: str = os.getenv('TTS_PROVIDER', 'gemini')
    TTS_MODEL: str = os.getenv('TTS_MODEL', 'gemini-3.8-flash-tts')
    TTS_VOICE: str = os.getenv('TTS_VOICE', 'Aoede')
    TTS_SPEED: float = float(os.getenv('TTS_SPEED', '1'))

    # File upload extensions
    ALLOWED_IMAGE_EXTENSIONS: set = {'jpg', 'jpeg', 'png', 'gif', 'webp'}
    MAX_IMAGE_SIZE: int = 3 * 1024 * 1024

    # Redis (Session Memory)
    REDIS_URL: Optional[str] = os.getenv('REDIS_URL') or None
    REDIS_HOST: str = os.getenv('REDIS_HOST', 'localhost')
    REDIS_PORT: int = int(os.getenv('REDIS_PORT', '6379'))
    REDIS_USERNAME: Optional[str] = os.getenv('REDIS_USERNAME') or None
    REDIS_PASSWORD: Optional[str] = os.getenv('REDIS_PASSWORD') or None
    REDIS_SSL: bool = os.getenv('REDIS_SSL', 'true').lower() == 'true'
    REDIS_SESSION_TTL: int = int(os.getenv('REDIS_SESSION_TTL', '3600'))  # 1 hour
    REDIS_QUOTA_KEY_PREFIX: str = os.getenv(
        'REDIS_QUOTA_KEY_PREFIX', 'shiksha_sahayaka:model_quota:'
    )
    REDIS_QUOTA_RETENTION_SECONDS: int = int(
        os.getenv('REDIS_QUOTA_RETENTION_SECONDS', '3600')
    )

    # Session
    SESSION_TYPE: str = 'redis'
    SESSION_PERMANENT: bool = False
    SESSION_USE_SIGNER: bool = True
    SESSION_KEY_PREFIX: str = 'agri_bot:session:'

    # Logging
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')
