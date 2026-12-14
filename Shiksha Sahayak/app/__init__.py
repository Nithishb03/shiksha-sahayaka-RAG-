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

    # Production must fail closed on weak secrets, debug mode, or non-Redis persistence.
    if app.config.get('ENVIRONMENT') == 'production':
        secret = app.config.get('SECRET_KEY') or ''
        placeholder_secrets = {
            'dev-secret-key-change-in-production',
            'change-this-to-a-random-string',
            'replace-with-a-random-secret-at-least-32-characters',
        }
        if len(secret) < 32 or secret in placeholder_secrets:
            raise RuntimeError('FLASK_SECRET_KEY must be a strong random value of at least 32 characters in production.')
        app.config['DEBUG'] = False
        if app.config.get('VECTOR_STORE_BACKEND') != 'redis':
            raise RuntimeError('VECTOR_STORE_BACKEND must be set to "redis" in production.')
        if not (app.config.get('REDIS_URL') or app.config.get('REDIS_HOST')):
            raise RuntimeError('REDIS_URL or REDIS_HOST must be configured in production.')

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
    initialize_services(app, config_object=config_object)

    return app


def register_blueprints(app: Flask) -> None:
    """Register all route blueprints."""
    from app.routes.chat import chat_bp
    from app.routes.main import main_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(chat_bp)


def initialize_services(app: Flask, config_object: Any = None) -> None:
    """Initialize application services and attach to app instance.

    All core services are created eagerly at startup to detect
    configuration issues early.
    """
    from app.services.llm_service import LLMService
    from app.services.memory_service import MemoryService
    from app.services.stt_service import STTService
    from app.services.tts_service import TTSService
    from app.services.prompt_manager import PromptManager

    # Initialize Redis-backed memory first so quota tracking can reuse its client.
    app.memory_service = MemoryService(config=app.config)
    if app.config.get('ENVIRONMENT') == 'production' and app.memory_service.client is None:
        raise RuntimeError('Active Redis connection is required in production for persistent vector storage.')
    app.llm_service = LLMService(redis_client=app.memory_service.client, config=config_object)
    app.stt_service = STTService()
    app.tts_service = TTSService()
    app.prompt_manager = PromptManager()

    # RAG indexes are loaded per browser session in the request handler.
    # A process-global RAG service would allow users to overwrite each other's
    # active document context, so no shared RAG instance is attached here.
    app.logger.info("All services initialized successfully.")
