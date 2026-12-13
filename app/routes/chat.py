"""Chat route blueprint.

Handles text, voice, and image chat interactions with session management,
best-effort in-process memory, and LLM processing.
"""

import base64
import logging
import os
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

from flask import (
    Blueprint, current_app, jsonify, request, session
)
from werkzeug.utils import secure_filename

from app.config import AppConfig
from app.utils.security import require_ingest_auth, temporary_upload, is_allowed_file

logger = logging.getLogger(__name__)

chat_bp = Blueprint('chat', __name__)


# --------------------------------------------------------------------------- #
#  Helper Functions                                                           #
# --------------------------------------------------------------------------- #

def _get_session_id() -> str:
    """Get or create a unique session ID for the current user.

    Uses Flask's built-in session object with a session ID.
    Falls back to a simple session.sid if available.

    Returns:
        A string session identifier.
    """
    if not session.get('user_id'):
        import uuid
        session['user_id'] = str(uuid.uuid4())
        session.permanent = True
    return session['user_id']


def _allowed_audio_file(filename: str) -> bool:
    """Check if the uploaded file has an allowed audio extension."""
    return (
        '.' in filename
        and filename.rsplit('.', 1)[1].lower()
        in AppConfig.ALLOWED_AUDIO_EXTENSIONS
    )


def _allowed_image_file(filename: str) -> bool:
    """Check if the uploaded file has an allowed image extension."""
    return (
        '.' in filename
        and filename.rsplit('.', 1)[1].lower()
        in AppConfig.ALLOWED_IMAGE_EXTENSIONS
    )


def _get_mime_type(filename: str) -> str:
    """Get MIME type from file extension."""
    ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
    mime_map = {
        'jpg': 'image/jpeg', 'jpeg': 'image/jpeg',
        'png': 'image/png', 'gif': 'image/gif', 'webp': 'image/webp',
    }
    return mime_map.get(ext, 'image/jpeg')


def _get_services():
    """Retrieve initialized services from the Flask app."""
    return (
        current_app.llm_service,
        current_app.memory_service,
        current_app.stt_service,
        current_app.tts_service,
    )


# --------------------------------------------------------------------------- #
#  Routes                                                                     #
# --------------------------------------------------------------------------- #

@chat_bp.route('/chat', methods=['POST'])
def chat():
    """Handle chat messages (text and audio).

    Accepts:
        - Text via form field 'text'
        - Audio via file upload field 'audio'

    Returns:
        JSON response with 'text' (response) and optionally 'voice' (audio URL).
    """
    session_id = _get_session_id()
    llm_service, memory_service, stt_service, tts_service = _get_services()

    # --- Handle Audio Input ---
    if 'audio' in request.files:
        audio_file = request.files['audio']
        if audio_file.filename and _allowed_audio_file(audio_file.filename):
            try:
                # Save uploaded audio
                filename = secure_filename(audio_file.filename)
                upload_path = os.path.join(
                    current_app.config['UPLOAD_FOLDER'], filename
                )
                audio_file.save(upload_path)

                # Transcribe audio to text
                transcription = stt_service.transcribe(upload_path)

                # Clean up uploaded file
                try:
                    os.remove(upload_path)
                except OSError:
                    pass

                if not transcription:
                    return jsonify({
                        'error': 'Could not transcribe audio. Please try again.'
                    }), 400

                # Process the transcribed text
                response_data = _process_text_query(
                    session_id, transcription,
                    llm_service, memory_service, tts_service,
                    generate_audio=True,
                )
                response_data['transcription'] = transcription
                return jsonify(response_data)

            except Exception as exc:
                logger.error("Audio processing error [%s]: %s", session_id, exc)
                return jsonify({'error': 'Audio processing failed.'}), 500

        return jsonify({'error': 'Invalid audio file format.'}), 400

    # --- Handle Image Input ---
    if 'image' in request.files:
        image_file = request.files['image']
        text = request.form.get('text', '').strip()

        if not text:
            return jsonify({
                'error': 'Add a question before sending an image.'
            }), 400

        if image_file.filename and _allowed_image_file(image_file.filename):
            try:
                # Read and encode image
                image_data = image_file.read()
                if not image_data:
                    return jsonify({'error': 'The uploaded image is empty.'}), 400
                if len(image_data) > AppConfig.MAX_IMAGE_SIZE:
                    return jsonify({
                        'error': 'Image too large. Max 3MB allowed for image analysis.'
                    }), 400

                image_b64 = base64.b64encode(image_data).decode('utf-8')
                mime_type = _get_mime_type(image_file.filename)

                # Image analysis is independent of document-grounded text chat.
                llm_result = llm_service.generate_with_image(
                    user_query=text,
                    image_base64=image_b64,
                    image_mime=mime_type,
                    session_id=session_id,
                )

                # Save to memory (text only, not the image)
                memory_service.add_to_conversation(session_id, 'user', f"[Image] {text}")
                memory_service.add_to_conversation(session_id, 'assistant', llm_result.text)

                # Generate audio
                voice_filename = tts_service.synthesize(llm_result.text)
                result: Dict = {
                    'text': llm_result.text,
                    'cache': {
                        'prompt_tokens': llm_result.prompt_tokens,
                        'cached_tokens': llm_result.cached_tokens,
                        'hit_rate': round(llm_result.cache_hit_rate, 1),
                        'completion_tokens': llm_result.completion_tokens,
                    },
                }
                if voice_filename:
                    result['voice'] = f'/audio/{voice_filename}'

                return jsonify(result)

            except Exception as exc:
                logger.error("Image processing error [%s]: %s", session_id, exc)
                return jsonify({'error': 'Image processing failed.'}), 500

        return jsonify({'error': 'Invalid image format. Use JPG, PNG, GIF, or WebP.'}), 400

    # --- Handle Text Input ---
    text = request.form.get('text')
    if not text and request.is_json:
        text = request.json.get('text') if request.json else None
    if not text:
        return jsonify({'error': 'No text provided.'}), 400

    response_data = _process_text_query(
        session_id, text, llm_service, memory_service, tts_service
    )
    return jsonify(response_data)


@chat_bp.route('/chat/clear', methods=['POST'])
def clear_conversation():
    """Clear the conversation history for the current session.

    Returns:
        JSON confirmation message.
    """
    session_id = _get_session_id()
    memory_service = current_app.memory_service
    memory_service.clear_conversation(session_id)
    logger.info("Conversation cleared for session %s", session_id)
    return jsonify({'status': 'ok', 'message': 'Conversation cleared.'})


@chat_bp.route('/api/admin/login', methods=['POST'])
def admin_login():
    import hmac
    expected = current_app.config.get('INGEST_API_KEY', '')
    supplied = (request.get_json(silent=True) or {}).get('api_key', '')
    if not expected or not isinstance(supplied, str) or not hmac.compare_digest(supplied.encode(), expected.encode()):
        return jsonify({'error': 'Invalid admin key.'}), 401
    session['is_admin'] = True
    return jsonify({'status': 'ok'})


@chat_bp.route('/api/admin/logout', methods=['POST'])
def admin_logout():
    session.pop('is_admin', None)
    return jsonify({'status': 'ok'})


@chat_bp.route('/ingest', methods=['POST'])
@require_ingest_auth
def ingest_documents():
    """Ingest a PDF into Weaviate Cloud with deterministic chunk IDs."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided.'}), 400
    uploaded = request.files['file']
    if not uploaded.filename:
        return jsonify({'error': 'Empty filename.'}), 400
    if not is_allowed_file(uploaded.filename):
        return jsonify({'error': 'Only PDF files are allowed.'}), 400

    try:
        with temporary_upload(uploaded) as (upload_path, filename):
            from app.services.document_loader import DocumentLoaderService
            from app.services.text_splitter_service import TextSplitterService
            from app.services.vector_store_service import WeaviateVectorStoreService

            pages = DocumentLoaderService.load_single_pdf(
                upload_path, source_name=filename
            )
            chunks = TextSplitterService.chunk_documents(pages)
            if not chunks:
                return jsonify({
                    'error': 'No readable text was found in this PDF. Scanned PDFs require OCR.'
                }), 400

            vector_store = WeaviateVectorStoreService()
            vector_store.create_and_save_db(chunks, document_name=filename)
            rag_service = getattr(current_app, 'rag_service', None)
            if rag_service:
                rag_service.update_vector_db(vector_store)
            else:
                from app.services.rag_service import RAGService
                current_app.rag_service = RAGService(vector_db=vector_store)

            current_app.memory_service.clear_conversation(_get_session_id())
            return jsonify({
                'status': 'ok',
                'count': len(chunks),
                'document': filename,
                'doc_id': chunks[0].metadata['doc_id'],
            })
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception as exc:
        from app.services.vector_store_service import GeminiEmbeddingRateLimitError
        if isinstance(exc, GeminiEmbeddingRateLimitError):
            current_app.logger.warning("PDF ingestion paused by Gemini embedding quota.")
            return jsonify({
                'error': (
                    'Gemini embedding free-tier rate limit reached. '
                    'Wait at least 60 seconds, then retry the upload once. '
                    'Do not repeatedly click Upload.'
                ),
                'code': 'GEMINI_EMBEDDING_RATE_LIMIT',
            }), 429
        current_app.logger.exception('Weaviate document ingestion failed')
        return jsonify({
            'error': 'Document ingestion failed. Check Weaviate credentials and Gemini embedding configuration.'
        }), 500


@chat_bp.route('/health', methods=['GET'])
def health_check():
    """Return dependency/configuration status without leaking internal details."""
    weaviate_healthy = False
    try:
        rag_service = getattr(current_app, 'rag_service', None)
        vector_service = getattr(rag_service, 'vector_service', None)
        weaviate_healthy = bool(vector_service and vector_service.health_check())
    except Exception:
        logger.warning("Weaviate health check failed.")

    required_config = (
        'SECRET_KEY', 'INGEST_API_KEY', 'GEMINI_API_KEY',
        'WEAVIATE_URL', 'WEAVIATE_API_KEY',
    )
    config_healthy = all(bool(current_app.config.get(key)) for key in required_config)
    healthy = weaviate_healthy and config_healthy
    return jsonify({
        'status': 'healthy' if healthy else 'degraded',
        'weaviate': 'connected' if weaviate_healthy else 'disconnected',
        'conversation_memory': 'ephemeral',
        'configuration': 'complete' if config_healthy else 'incomplete',
        'timestamp': datetime.now(timezone.utc).isoformat(),
    }), (200 if healthy else 503)


# --------------------------------------------------------------------------- #
#  Internal Processing                                                        #
# --------------------------------------------------------------------------- #

def _process_text_query(
    session_id: str,
    user_text: str,
    llm_service,
    memory_service,
    tts_service,
    generate_audio: bool = False,
) -> Dict:
    """Answer text/voice questions only from verified retrieved evidence."""
    rag_service = getattr(current_app, 'rag_service', None)
    if rag_service:
        answer, llm_result = rag_service.answer_query(
            user_query=user_text,
            llm_service=llm_service,
            session_id=session_id,
        )
    else:
        from app.services.rag_service import RAGService
        answer = RAGService.refusal("document_store_unavailable")
        llm_result = None

    response_text = answer.answer
    memory_service.add_to_conversation(session_id, 'user', user_text)
    memory_service.add_to_conversation(session_id, 'assistant', response_text)

    # Avoid a second Gemini call for ordinary text chat. Audio input can still
    # request a spoken response explicitly through this internal flag.
    voice_filename = tts_service.synthesize(response_text) if generate_audio and not os.getenv("VERCEL") else None
    result: Dict = {
        'text': response_text,
        'citations': [citation.model_dump() for citation in answer.citations],
        'grounded': answer.grounded,
        'refusal_reason': answer.refusal_reason,
        'conflicting_sources': answer.conflicting_sources,
        'cache': {
            'prompt_tokens': getattr(llm_result, 'prompt_tokens', 0),
            'cached_tokens': getattr(llm_result, 'cached_tokens', 0),
            'hit_rate': round(getattr(llm_result, 'cache_hit_rate', 0.0), 1),
            'completion_tokens': getattr(llm_result, 'completion_tokens', 0),
        },
    }
    if voice_filename:
        result['voice'] = f'/audio/{voice_filename}'
    return result
