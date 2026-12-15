"""Chat route blueprint.

Handles text, voice, and image chat interactions with session management,
Redis-backed memory, and LLM processing.
"""

import base64
import hashlib
import logging
import os
import tempfile
import time
from datetime import datetime
from typing import Dict, Optional, Tuple

from flask import (
    Blueprint, current_app, jsonify, request, session
)
from werkzeug.utils import secure_filename

from app.config import AppConfig
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)
RAG_REFUSAL = 'I could not verify an answer from the uploaded document.'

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
    existing = session.get('user_id')
    if not isinstance(existing, str) or not existing.strip():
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
                    llm_service, memory_service, tts_service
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

                # This multimodal path cannot validate document citations.
                # Refuse document-specific image questions instead of answering
                # them without grounding.
                if RAGService.is_document_query(text):
                    return jsonify({
                        'text': RAG_REFUSAL,
                        'citations': [],
                    }), 422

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
                    result['voice'] = f'/static/audio/{voice_filename}'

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


@chat_bp.route('/ingest', methods=['POST'])
def ingest_documents():
    """Validate and ingest a bounded PDF using a collision-safe temporary file."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided.'}), 400
    uploaded = request.files['file']
    original_name = secure_filename(uploaded.filename or '')
    if not original_name:
        return jsonify({'error': 'Empty filename.'}), 400
    if not original_name.lower().endswith('.pdf'):
        return jsonify({'error': 'Only PDF files are accepted.'}), 400

    upload_path = None
    try:
        upload_dir = current_app.config['UPLOAD_FOLDER']
        os.makedirs(upload_dir, exist_ok=True)
        max_size = int(current_app.config.get('MAX_PDF_SIZE', 16 * 1024 * 1024))
        prefix = uploaded.stream.read(5)
        uploaded.stream.seek(0)
        if prefix != b'%PDF-':
            return jsonify({'error': 'The uploaded file is not a valid PDF.'}), 400

        total = 0
        with tempfile.NamedTemporaryFile(
            mode='wb', suffix='.pdf', prefix='ingest-', dir=upload_dir, delete=False
        ) as temporary:
            upload_path = temporary.name
            while True:
                block = uploaded.stream.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > max_size:
                    return jsonify({'error': 'PDF exceeds the maximum allowed size.'}), 413
                temporary.write(block)

        from app.services.document_loader import DocumentLoaderService
        from app.services.text_splitter_service import TextSplitterService
        from app.services.vector_store_service import VectorStoreService

        session_id = _get_session_id()
        session_tag = hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:12]
        vector_service = VectorStoreService(
            redis_client=getattr(current_app.memory_service, 'client', None),
            session_id=session_id,
        )
        source_fingerprint = vector_service.fingerprint_file(upload_path)
        vector_db = vector_service.load_existing_source(
            source_fingerprint, document_name=original_name
        )
        if vector_db is None:
            ocr_enabled = bool(current_app.config.get('PDF_OCR_ENABLED', True))
            ocr_page_limit = int(current_app.config.get('PDF_OCR_MAX_PAGES', 10))
            llm_service = getattr(current_app, "llm_service", None)
            ocr_callback = (
                getattr(llm_service, "extract_text_from_pdf_page", None)
                if ocr_enabled and ocr_page_limit > 0 else None
            )
            docs = DocumentLoaderService.load_single_pdf(
                upload_path,
                ocr_callback=ocr_callback,
                max_ocr_pages=ocr_page_limit if ocr_callback else 0,
            )
            # The loader sees a random temporary path; citations must retain
            # the filename supplied by the user, never the internal temp name.
            for document in docs:
                metadata = dict(getattr(document, "metadata", {}) or {})
                metadata["source"] = original_name
                document.metadata = metadata
            extracted_pages = sum(
                1 for doc in docs if str(getattr(doc, "page_content", "")).strip()
            )
            total_pages = len(docs)
            chunks = TextSplitterService.chunk_documents(
                [doc for doc in docs if str(getattr(doc, "page_content", "")).strip()]
            )
            vector_db = vector_service.create_and_save_db(
                chunks, document_name=original_name,
                source_fingerprint=source_fingerprint,
            )
        if vector_db is None:
            current_app.logger.warning(
                "PDF index unavailable after ingest [session_tag=%s] redis_key_suffix=%s",
                session_tag, vector_service.redis_key[-12:],
            )
            return jsonify({
                'error': 'No readable text was found in this PDF. Scanned PDFs require OCR before upload.'
            }), 400

        current_app.logger.info(
            "PDF index persisted [session_tag=%s] redis_key_suffix=%s chunks=%d duplicate=%s",
            session_tag, vector_service.redis_key[-12:],
            len(vector_db.documents), vector_db.ingestion_skipped,
        )

        # The index is already persisted under this session's isolated key.
        # Do not attach a mutable, process-global RAG service to the Flask app.
        current_app.memory_service.clear_conversation(session_id)
        # Derive counts from persisted page metadata as well, so duplicate
        # uploads report page counts rather than incorrectly counting chunks.
        page_numbers = {
            int(item.get("metadata", {}).get("page"))
            for item in vector_db.documents
            if str(item.get("metadata", {}).get("page", "")).isdigit()
            and int(item.get("metadata", {}).get("page")) > 0
        }
        persisted_total_pages = max(
            [int(item.get("metadata", {}).get("total_pages", 0) or 0)
             for item in vector_db.documents] + [len(page_numbers)]
        )
        reported_total_pages = locals().get("total_pages", persisted_total_pages)
        reported_extracted_pages = locals().get("extracted_pages", len(page_numbers))
        return jsonify({
            'status': 'ok', 'count': len(vector_db.documents),
            'document': original_name, 'duplicate': vector_db.ingestion_skipped,
            'pages': reported_total_pages,
            'extracted_pages': reported_extracted_pages,
            'chunks': len(vector_db.documents),
            'ocr_pages': sum(1 for item in vector_db.documents if item.get('metadata', {}).get('extraction_status') == 'ocr'),
            'extraction_warning': (
                f"Text was extracted from {reported_extracted_pages} of {reported_total_pages} pages."
                if reported_extracted_pages < reported_total_pages else None
            ),
        })
    except ValueError as exc:
        current_app.logger.warning("PDF ingestion rejected: %s", exc)
        return jsonify({'error': str(exc)}), 400
    except Exception:
        current_app.logger.exception('PDF ingestion failed')
        return jsonify({'error': 'PDF ingestion failed. Check the file and persistent storage configuration.'}), 500
    finally:
        if upload_path and os.path.exists(upload_path):
            try:
                os.remove(upload_path)
            except OSError:
                current_app.logger.warning('Could not remove temporary upload file.')


@chat_bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint for monitoring.

    Returns:
        JSON with service health status.
    """
    memory_service = current_app.memory_service
    memory_healthy = memory_service.health_check()

    return jsonify({
        'status': 'healthy' if memory_healthy else 'degraded',
        'redis': 'connected' if memory_healthy else 'disconnected',
        'timestamp': datetime.utcnow().isoformat(),
    })


# --------------------------------------------------------------------------- #
#  Internal Processing                                                        #
# --------------------------------------------------------------------------- #

def _process_text_query(
    session_id: str,
    user_text: str,
    llm_service,
    memory_service,
    tts_service,
) -> Dict:
    """Use grounded generation for explicit document questions; fail closed."""
    history = memory_service.get_conversation_history(session_id)
    citations = []
    explicit_document_question = RAGService.is_document_query(user_text)
    rag_service = None
    chunks = []

    # Always inspect this browser session's active index. Users should not need
    # to repeat "PDF" or "document" in every follow-up question.
    try:
        rag_service = RAGService(
            redis_client=getattr(memory_service, 'client', None),
            session_id=session_id,
        )
        has_active_document = rag_service.vector_db is not None
    except Exception:
        current_app.logger.exception(
            "Could not inspect active document index for session %s", session_id
        )
        has_active_document = False

    should_try_document = explicit_document_question or has_active_document
    if should_try_document and rag_service is not None:
        session_tag = hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:12]
        current_app.logger.info(
            "Document retrieval candidate [session_tag=%s] explicit_intent=%s "
            "active_document=%s overview=%s",
            session_tag, explicit_document_question, has_active_document,
            RAGService.is_document_overview_query(user_text),
        )
        try:
            # Retrieval must remain local and fast. Calling Gemini to rewrite
            # every query added a full network round-trip before retrieval and
            # made document lookup appear to take ~20 seconds. Search the
            # original query directly; lexical normalization + BM25/TF-IDF
            # already run locally. Answer generation happens only after hits.
            retrieval_started = time.perf_counter()
            chunks = rag_service.retrieve(user_text)
            retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
            vector_key_suffix = rag_service.vector_service.redis_key[-12:]
            current_app.logger.info(
                "Document retrieval timing [session_tag=%s] redis_key_suffix=%s "
                "index_present=%s stored_chunks=%d retrieved_chunks=%d elapsed_ms=%.1f",
                session_tag, vector_key_suffix, has_active_document,
                len(getattr(rag_service.vector_db, 'documents', []) or []),
                len(chunks), retrieval_ms,
            )
        except Exception:
            current_app.logger.exception(
                "Document retrieval failed [session_tag=%s]", session_tag
            )
            chunks = []

    if chunks:
        generation_started = time.perf_counter()
        llm_result = llm_service.generate_rag(
            user_query=user_text, retrieved_chunks=chunks,
            session_id=session_id,
        )
        current_app.logger.info(
            "Document answer generation timing [session_tag=%s] elapsed_ms=%.1f",
            hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:12],
            (time.perf_counter() - generation_started) * 1000,
        )
        rag_answer = getattr(llm_result, 'rag_answer', None)
        current_app.logger.info(
            "RAG retrieval completed [session_tag=%s]: overview=%s chunk_count=%d "
            "chunk_ids=%s",
            hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:12],
            RAGService.is_document_overview_query(user_text),
            len(chunks),
            [chunk.get('chunk_id') for chunk in chunks[:10]],
        )
        if rag_answer and getattr(rag_answer, 'grounded', False):
            citations = [
                citation.model_dump() if hasattr(citation, 'model_dump') else dict(citation)
                for citation in rag_answer.citations
            ]
        else:
            llm_result.text = RAG_REFUSAL
    elif explicit_document_question:
        current_app.logger.warning(
            "Explicit document question returned no chunks [session_tag=%s]",
            hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:12],
        )
        llm_result = type("RefusalResult", (), {
            "text": RAG_REFUSAL,
            "prompt_tokens": 0, "cached_tokens": 0,
            "cache_hit_rate": 0.0, "completion_tokens": 0,
        })()
    else:
        # No evidence in the active PDF for a general question: preserve normal
        # assistant behavior instead of forcing an irrelevant document refusal.
        llm_result = llm_service.generate(
            user_query=user_text,
            conversation_history=history,
            session_id=session_id,
        )

    memory_service.add_to_conversation(session_id, 'user', user_text)
    memory_service.add_to_conversation(session_id, 'assistant', llm_result.text)
    voice_filename = tts_service.synthesize(llm_result.text)
    result: Dict = {'text': llm_result.text}
    if citations:
        result['citations'] = citations
    result['cache'] = {
        'prompt_tokens': llm_result.prompt_tokens,
        'cached_tokens': llm_result.cached_tokens,
        'hit_rate': round(llm_result.cache_hit_rate, 1),
        'completion_tokens': llm_result.completion_tokens,
    }
    if voice_filename:
        result['voice'] = f'/static/audio/{voice_filename}'
    return result
