"""Application Configuration Module.

Centralizes all configuration from environment variables following
the principle of single responsibility and enabling easy testing.
"""

import os
import secrets
from types import SimpleNamespace
from typing import Optional


def _resolve_environment() -> str:
    """Resolve hosted platforms as production, even if FLASK_ENV is misconfigured."""
    # Deployment platform signals take precedence: allowing FLASK_ENV=development
    # on Vercel would silently select ephemeral local vector storage.
    if os.getenv('VERCEL') or os.getenv('RENDER') or os.getenv('RENDER_SERVICE_ID'):
        return 'production'
    explicit = os.getenv('FLASK_ENV')
    if explicit and explicit.strip():
        return explicit.strip().lower()
    return 'development'


def _build_env_values() -> dict:
    environment = _resolve_environment()
    is_prod = environment == 'production'
    is_hosted = bool(
        os.getenv('VERCEL') or os.getenv('RENDER') or os.getenv('RENDER_SERVICE_ID')
    )
    # Hosted serverless/container deployments must never honor a local vector
    # backend override: local files are ephemeral and invisible to other workers.
    vector_store_backend = (
        'redis' if is_hosted
        else (os.getenv('VECTOR_STORE_BACKEND') or ('redis' if is_prod else 'local')).strip().lower()
    )
    return {
        'ENVIRONMENT': environment,
        'SECRET_KEY': os.getenv('FLASK_SECRET_KEY') or (None if is_prod else secrets.token_urlsafe(32)),
        'DEBUG': False if is_prod else os.getenv('FLASK_DEBUG', 'false').strip().lower() in {'1', 'true', 'yes', 'on'},
        'MAX_PDF_SIZE': int(os.getenv('MAX_PDF_SIZE', str(16 * 1024 * 1024))),
        'PDF_OCR_ENABLED': os.getenv('PDF_OCR_ENABLED', 'true').strip().lower() in {'1', 'true', 'yes', 'on'},
        'PDF_OCR_MAX_PAGES': max(0, int(os.getenv('PDF_OCR_MAX_PAGES', '10'))),
        'VECTOR_STORE_BACKEND': vector_store_backend,
        'VECTOR_STORE_REDIS_KEY': os.getenv('VECTOR_STORE_REDIS_KEY', 'shiksha_sahayaka:vector_store:v1'),
        'VECTOR_STORE_MAX_BYTES': int(os.getenv('VECTOR_STORE_MAX_BYTES', str(8 * 1024 * 1024))),
        'VECTOR_STORE_REDIS_TTL': int(os.getenv('VECTOR_STORE_REDIS_TTL', '86400')),
        'REDIS_URL': os.getenv('REDIS_URL') or None,
        'REDIS_HOST': os.getenv('REDIS_HOST') or (None if is_prod else 'localhost'),
        'REDIS_PORT': int(os.getenv('REDIS_PORT', '6379')),
        'REDIS_USERNAME': os.getenv('REDIS_USERNAME') or None,
        'REDIS_PASSWORD': os.getenv('REDIS_PASSWORD') or None,
        'REDIS_SSL': os.getenv('REDIS_SSL', 'true').strip().lower() == 'true',
        'REDIS_SESSION_TTL': int(os.getenv('REDIS_SESSION_TTL', '3600')),
        'GEMINI_API_KEY': os.getenv('GEMINI_API_KEY'),
    }


_INITIAL_ENV = _build_env_values()


class AppConfig:
    """Application configuration loaded from environment variables.

    Follows the Singleton pattern conceptually - one configuration
    object is created at app startup and reused throughout.
    """

    # Flask
    ENVIRONMENT: str = _INITIAL_ENV['ENVIRONMENT']
    SECRET_KEY: Optional[str] = _INITIAL_ENV['SECRET_KEY']
    DEBUG: bool = _INITIAL_ENV['DEBUG']
    MAX_PDF_SIZE: int = _INITIAL_ENV['MAX_PDF_SIZE']
    PDF_OCR_ENABLED: bool = _INITIAL_ENV['PDF_OCR_ENABLED']
    PDF_OCR_MAX_PAGES: int = _INITIAL_ENV['PDF_OCR_MAX_PAGES']
    VECTOR_STORE_BACKEND: str = _INITIAL_ENV['VECTOR_STORE_BACKEND']
    VECTOR_STORE_REDIS_KEY: str = _INITIAL_ENV['VECTOR_STORE_REDIS_KEY']
    VECTOR_STORE_MAX_BYTES: int = _INITIAL_ENV['VECTOR_STORE_MAX_BYTES']
    VECTOR_STORE_REDIS_TTL: int = _INITIAL_ENV['VECTOR_STORE_REDIS_TTL']

    # File uploads: Vercel's deployed code directory is read-only; use its writable /tmp area.
    _VERCEL_TMP = os.path.join(os.getenv('TMPDIR', '/tmp'), 'shiksha-sahayaka')
    _DEFAULT_UPLOAD_FOLDER = os.path.join(_VERCEL_TMP, 'uploads') if os.getenv('VERCEL') else os.path.join(os.path.dirname(os.path.dirname(__file__)), 'uploads')
    _DEFAULT_AUDIO_FOLDER = os.path.join(_VERCEL_TMP, 'audio') if os.getenv('VERCEL') else os.path.join(os.path.dirname(os.path.dirname(__file__)), 'app', 'static', 'audio')
    UPLOAD_FOLDER: str = os.getenv('UPLOAD_FOLDER', _DEFAULT_UPLOAD_FOLDER)
    AUDIO_FOLDER: str = os.getenv('AUDIO_FOLDER', _DEFAULT_AUDIO_FOLDER)
    MAX_CONTENT_LENGTH: int = 16 * 1024 * 1024  # 16 MB
    ALLOWED_AUDIO_EXTENSIONS: set = {'webm', 'wav', 'mp3', 'ogg', 'm4a', 'mp4'}

    # Google Gemini
    GEMINI_API_KEY: Optional[str] = _INITIAL_ENV['GEMINI_API_KEY']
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
    REDIS_URL: Optional[str] = _INITIAL_ENV['REDIS_URL']
    REDIS_HOST: Optional[str] = _INITIAL_ENV['REDIS_HOST']
    REDIS_PORT: int = _INITIAL_ENV['REDIS_PORT']
    REDIS_USERNAME: Optional[str] = _INITIAL_ENV['REDIS_USERNAME']
    REDIS_PASSWORD: Optional[str] = _INITIAL_ENV['REDIS_PASSWORD']
    REDIS_SSL: bool = _INITIAL_ENV['REDIS_SSL']
    REDIS_SESSION_TTL: int = _INITIAL_ENV['REDIS_SESSION_TTL']  # 1 hour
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

    @classmethod
    def from_env(cls):
        """Return a fresh configuration snapshot from the current environment."""
        values = {
            name: getattr(cls, name)
            for name in dir(cls)
            if name.isupper() and not name.startswith('_')
        }
        values.update(_build_env_values())
        return SimpleNamespace(**values)
