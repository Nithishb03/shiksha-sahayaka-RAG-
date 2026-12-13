"""Gemini-backed LLM service for chat, image analysis, and grounded RAG."""

import base64
import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from google import genai
from google.genai import types

from app.config import AppConfig
from app.services.prompt_manager import PromptManager

try:
    from app.schemas.answer import RAGAnswer
except ImportError:  # RAG schemas are introduced in the later project phases.
    RAGAnswer = None

logger = logging.getLogger(__name__)


def strip_markdown(text: str) -> str:
    """Remove common Markdown formatting from model output."""
    if not text:
        return text
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)', r'\1', text)
    text = re.sub(r'__(.+?)__', r'\1', text)
    text = re.sub(r'(?<!_)_(?!_)(.+?)(?<!_)_(?!_)', r'\1', text)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'`([^`\n]+)`', r'\1', text)
    text = re.sub(r'```[\s\S]*?```', '', text)
    return text.strip()


@dataclass
class LLMResult:
    """Response text and token usage returned by Gemini."""
    text: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    rag_answer: Optional[object] = None

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens == 0:
            return 0.0
        return (self.cached_tokens / self.prompt_tokens) * 100


class LLMService:
    """Generate text and multimodal responses through the Google Gen AI SDK."""

    def __init__(self) -> None:
        self.config = AppConfig
        self.prompt_manager = PromptManager()
        self._client = self._create_client()
        logger.info("Gemini service initialized (model: %s)", self.config.LLM_MODEL)

    def _create_client(self):
        api_key = self.config.GEMINI_API_KEY
        if not api_key:
            logger.warning("GEMINI_API_KEY is not set. Gemini is unavailable.")
            return None
        return genai.Client(api_key=api_key)

    @staticmethod
    def _usage(response):
        usage = getattr(response, "usage_metadata", None)
        if not usage:
            return 0, 0, 0
        return (
            getattr(usage, "prompt_token_count", 0) or 0,
            getattr(usage, "cached_content_token_count", 0) or 0,
            getattr(usage, "candidates_token_count", 0) or 0,
        )

    def _generate_with_fallback(self, contents, config, primary_model=None):
        """Try the primary Gemini model, then configured quota-aware fallbacks."""
        primary = primary_model or self.config.LLM_MODEL
        models = (primary,) + tuple(
            model for model in getattr(self.config, "LLM_FALLBACK_MODELS", ()) if model != primary
        )
        last_error = None
        for index, model in enumerate(models):
            try:
                model_config = config
                if model.startswith("gemini-4-"):
                    # Gemini 4 models do not accept legacy temperature controls.
                    config_values = config.model_dump(exclude_none=True)
                    config_values.pop("temperature", None)
                    model_config = types.GenerateContentConfig(**config_values)
                response = self._client.models.generate_content(
                    model=model, contents=contents, config=model_config
                )
                if index:
                    logger.info("Gemini model fallback succeeded: %s", model)
                return response
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Gemini model %s failed (%s); %s",
                    model, type(exc).__name__,
                    "trying configured fallback" if index < len(models) - 1 else "no fallback remains",
                )
        raise last_error

    @staticmethod
    def _history_contents(messages):
        contents = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                continue
            if role not in {"user", "assistant", "model"}:
                continue
            gemini_role = "model" if role in {"assistant", "model"} else "user"
            contents.append(types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=str(message.get("content", "")))],
            ))
        return contents

    def generate(
        self,
        user_query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        session_id: Optional[str] = None,
    ) -> LLMResult:
        if self._client is None:
            return LLMResult(text="LLM not configured. Set GEMINI_API_KEY in .env.")
        try:
            messages = self.prompt_manager.build_messages(
                user_query=user_query, conversation_history=conversation_history
            )
            system_instruction = next(
                (m["content"] for m in messages if m.get("role") == "system"), None
            )
            response = self._generate_with_fallback(
                contents=self._history_contents(messages),
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=self.config.LLM_TEMPERATURE,
                    max_output_tokens=self.config.LLM_MAX_TOKENS,
                ),
            )
            prompt, cached, completion = self._usage(response)
            return LLMResult(
                text=strip_markdown(response.text or ""),
                prompt_tokens=prompt,
                cached_tokens=cached,
                completion_tokens=completion,
            )
        except Exception as exc:
            logger.error(
                "Gemini generation failed [session: %s] (%s): %s",
                session_id, type(exc).__name__, str(exc)[:1200],
            )
            return LLMResult(
                text="I apologize, but I'm experiencing a temporary issue. Please try again in a moment."
            )

    def generate_rag(
        self,
        user_query: str,
        retrieved_chunks: List[Dict],
        session_id: Optional[str] = None,
    ) -> LLMResult:
        """Generate JSON; validate all fields and citations locally before returning."""
        if RAGAnswer is None:
            return LLMResult(text="Document-grounded answers are not available in this version.")
        refusal = RAGAnswer(
            answer="I couldn't verify an answer from the uploaded documents.",
            citations=[], grounded=False, refusal_reason="model_unavailable",
        )
        if self._client is None:
            return LLMResult(text=refusal.answer, rag_answer=refusal)
        try:
            messages = self.prompt_manager.build_rag_messages(
                user_query=user_query, chunks=retrieved_chunks
            )
            system_instruction = next(
                (m["content"] for m in messages if m.get("role") == "system"), None
            )
            user_content = next(
                (m["content"] for m in messages if m.get("role") == "user"), ""
            )
            response = self._generate_with_fallback(
                contents=user_content,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0,
                    max_output_tokens=self.config.LLM_MAX_TOKENS,
                    # JSON mode is broadly supported. Pydantic validation below
                    # enforces the complete schema without sending unsupported
                    # JSON-Schema constraints to the Gemini API.
                    response_mime_type="application/json",
                ),
            )
            answer = RAGAnswer.model_validate_json(response.text or "")
            prompt, cached, completion = self._usage(response)
            return LLMResult(
                text=answer.answer,
                prompt_tokens=prompt,
                cached_tokens=cached,
                completion_tokens=completion,
                rag_answer=answer,
            )
        except Exception as exc:
            logger.warning(
                "Gemini RAG response rejected [session: %s] (%s): %s",
                session_id, type(exc).__name__, str(exc)[:1200],
            )
            return LLMResult(text=refusal.answer, rag_answer=refusal)

    @property
    def client(self):
        """Expose the configured Gemini client for health/evaluation checks."""
        return self._client

    def generate_with_image(
        self,
        user_query: str,
        image_base64: str,
        image_mime: str = "image/jpeg",
        session_id: Optional[str] = None,
    ) -> LLMResult:
        if self._client is None:
            return LLMResult(text="LLM not configured. Set GEMINI_API_KEY in .env.")
        try:
            image_bytes = base64.b64decode(image_base64, validate=True)
            response = self._generate_with_fallback(
                primary_model=self.config.LLM_VISION_MODEL,
                contents=[
                    types.Part.from_text(text=user_query),
                    types.Part.from_bytes(data=image_bytes, mime_type=image_mime),
                ],
                config=types.GenerateContentConfig(
                    system_instruction=self.prompt_manager.get_system_prompt(),
                    temperature=self.config.LLM_TEMPERATURE,
                    max_output_tokens=self.config.LLM_MAX_TOKENS,
                ),
            )
            prompt, cached, completion = self._usage(response)
            return LLMResult(
                text=strip_markdown(response.text or ""),
                prompt_tokens=prompt,
                cached_tokens=cached,
                completion_tokens=completion,
            )
        except Exception as exc:
            logger.error(
                "Gemini image analysis failed [session: %s] (%s): %s",
                session_id, type(exc).__name__, str(exc)[:1200],
            )
            return LLMResult(text="I could not analyze the image. Please try again.")
