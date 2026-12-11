"""Flask application factory."""
import logging
import os
from typing import Any

from dotenv import load_dotenv
from flask import Flask
from werkzeug.middleware.proxy_fix import ProxyFix

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
from app.config import AppConfig  # noqa: E402  (load .env before reading configuration)


def create_app(config_object: Any = None) -> Flask:
    app = Flask(
        __name__, static_folder="static", static_url_path="/static",
        template_folder="templates",
    )
    app.config.from_object(AppConfig if config_object is None else config_object)
    AppConfig.validate(app.config)

    # Render terminates HTTPS at its proxy and forwards requests to Gunicorn over HTTP.
    if str(app.config.get("FLASK_ENV", "")).lower() == "production":
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["AUDIO_FOLDER"], exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, app.config.get("LOG_LEVEL", "INFO")),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    register_blueprints(app)
    initialize_services(app)
    return app


def register_blueprints(app: Flask) -> None:
    from app.routes.chat import chat_bp
    from app.routes.main import main_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(chat_bp)


def initialize_services(app: Flask) -> None:
    from app.services.llm_service import LLMService
    from app.services.memory_service import MemoryService
    from app.services.prompt_manager import PromptManager
    from app.services.stt_service import STTService
    from app.services.tts_service import TTSService

    try:
        from app.services.rag_service import RAGService
    except Exception:
        RAGService = None

    app.llm_service = LLMService()
    app.memory_service = MemoryService()
    app.stt_service = STTService()
    app.tts_service = TTSService()
    app.prompt_manager = PromptManager()
    if RAGService is not None:
        try:
            app.rag_service = RAGService()
        except Exception:
            app.logger.warning("RAGService failed to initialize; continuing without retrieval.")
    app.logger.info("Application services initialized.")
