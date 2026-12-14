"""LLM Agri Bot - Agricultural AI Assistant

A Flask-based async web application providing agricultural advisory
using LangChain, Redis-backed conversation memory, and speech capabilities.
"""

import os
import logging
from typing import Any

from flask import Flask
from dotenv import load_dotenv

# Load environment variables BEFORE importing config.
# The repository has a top-level wrapper, so resolve the inner project's .env
# explicitly instead of depending on the process working directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_ROOT, '.env'))

from app.config import AppConfig


def create_app(config_object: Any = None) -> Flask:
    """Application factory for LLM Agri Bot.

    Implements the Factory Method pattern for flexible app creation
    with different configurations (development, testing, production).

    Args:
        config_object: Optional configuration object or module.

    Returns:
        Configured Flask application instance.
    """
    app = Flask(
        __name__,
        static_folder='static',
        static_url_path='/static',
        template_folder='templates'
    )

    # Load configuration
    if config_object is None:
        app.config.from_object(AppConfig)
    else:
        app.config.from_object(config_object)

    # Production must never start with a missing or placeholder signing secret.
    if app.config.get('ENVIRONMENT') == 'production':
        secret = app.config.get('SECRET_KEY') or ''
        if len(secret) < 32 or secret in {'dev-secret-key-change-in-production', 'change-this-to-a-random-string'}:
            raise RuntimeError('FLASK_SECRET_KEY must be a strong random value of at least 32 characters in production.')
        app.config['DEBUG'] = False

    # Ensure upload directory exists
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['AUDIO_FOLDER'], exist_ok=True)

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, app.config.get('LOG_LEVEL', 'INFO')),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Register routes (blueprints)
    register_blueprints(app)

    # Initialize services
    initialize_services(app)

    return app


def register_blueprints(app: Flask) -> None:
    """Register all route blueprints."""
    from app.routes.chat import chat_bp
    from app.routes.main import main_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(chat_bp)


def initialize_services(app: Flask) -> None:
    """Initialize application services and attach to app instance.

    All core services are created eagerly at startup to detect
    configuration issues early.
    """
    from app.services.llm_service import LLMService
    from app.services.memory_service import MemoryService
    from app.services.stt_service import STTService
    from app.services.tts_service import TTSService
    from app.services.prompt_manager import PromptManager
    # RAG service ties retrieval (Chroma) with prompt augmentation
    try:
        from app.services.rag_service import RAGService
    except Exception:
        RAGService = None

    # Initialize Redis-backed memory first so quota tracking can reuse its client.
    app.memory_service = MemoryService()
    app.llm_service = LLMService(redis_client=app.memory_service.client)
    app.stt_service = STTService()
    app.tts_service = TTSService()
    app.prompt_manager = PromptManager()

    # Initialize RAG service if available — optional and may be heavy (loads embeddings)
    if RAGService is not None:
        try:
            app.rag_service = RAGService(redis_client=app.memory_service.client)
        except Exception:
            # If RAG initialization fails, continue without RAG but log a warning
            app.logger.warning("RAGService failed to initialize — continuing without retrieval augmentation.")

    app.logger.info("All services initialized successfully.")
