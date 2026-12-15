"""Gemini-backed LLM service for chat, image analysis, and grounded RAG."""

import base64
import json
import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from google import genai
from google.genai import types

from app.config import AppConfig
from app.services.model_quota_manager import ModelQuotaManager
from app.services.prompt_manager import PromptManager

try:
    from app.schemas.answer import RAGAnswer, RAGCitation, RAGEvidence
except ImportError:  # RAG schemas are introduced in the later project phases.
    RAGAnswer = None
    RAGCitation = None
    RAGEvidence = None

logger = logging.getLogger(__name__)


def _evidence_terms(text: str):
    """Normalize content words for a conservative claim-to-quote support check."""
    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
        "do", "does", "did", "for", "from", "has", "have", "had", "in",
        "into", "is", "it", "its", "of", "on", "or", "the", "this", "that",
        "to", "was", "were", "what", "when", "where", "which", "who", "with",
    }
    terms = set()
    for token in re.findall(r"[a-z0-9]+", (text or "").casefold()):
        if len(token) <= 1 or token in stop_words:
            continue
        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "sis")):
            token = token[:-1]
        terms.add(token)
    return terms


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

    def __init__(self, redis_client=None, config=None) -> None:
        self.config = config if config is not None else AppConfig
        self.prompt_manager = PromptManager()
        self._client = self._create_client()
        self._quota_manager = ModelQuotaManager(
            base_cooldown_seconds=getattr(
                self.config, "LLM_QUOTA_COOLDOWN_SECONDS", 60
            ),
            max_cooldown_seconds=getattr(
                self.config, "LLM_QUOTA_MAX_COOLDOWN_SECONDS", 300
            ),
            redis_client=redis_client,
            key_prefix=getattr(
                self.config, "REDIS_QUOTA_KEY_PREFIX",
                "shiksha_sahayaka:model_quota:",
            ),
            redis_retention_seconds=getattr(
                self.config, "REDIS_QUOTA_RETENTION_SECONDS", 3600
            ),
        )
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

    @staticmethod
    def classify_generation_error(exc: Exception) -> str:
        """Classify provider errors so fallback is used only when it can help."""
        status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        message = str(exc).lower()
        error_name = type(exc).__name__.lower()
        status_text = str(status).lower() if status is not None else ""

        if status == 429 or status_text in {"429", "resource_exhausted", "too_many_requests"}:
            return "quota"
        if any(token in message for token in (
            "resource_exhausted", "quota exceeded", "rate limit", "too many requests",
            "http 429", "status 429",
        )):
            return "quota"

        try:
            numeric_status = int(status)
        except (TypeError, ValueError):
            numeric_status = None
        if numeric_status in {500, 502, 503, 504}:
            return "transient"
        if any(token in error_name for token in ("timeout", "connection", "unavailable")):
            return "transient"
        if any(token in message for token in (
            "deadline exceeded", "timed out", "timeout", "connection reset",
            "connection refused", "service unavailable", "temporarily unavailable",
            "internal server error", "bad gateway", "gateway timeout",
        )):
            return "transient"
        if any(token in status_text for token in ("unavailable", "internal", "deadline")):
            return "transient"
        return "non_retryable"

    def _generate_with_fallback(self, model: str, contents, config):
        """Skip cooling models, retry eligible alternatives, and record quota state."""
        fallback_models = tuple(
            candidate for candidate in getattr(self.config, "LLM_FALLBACK_MODELS", ())
            if candidate and candidate != model
        )
        configured_models = (model,) + fallback_models
        available_models = [
            candidate for candidate in configured_models
            if self._quota_manager.is_available(candidate)
        ]
        skipped_models = set(configured_models) - set(available_models)
        for skipped in sorted(skipped_models):
            remaining = self._quota_manager.remaining_seconds(skipped)
            logger.info(
                "Skipping model %s during quota cooldown (%.1fs remaining)",
                skipped, remaining,
            )

        if not available_models:
            raise RuntimeError(
                "All configured generation models are temporarily cooling down after quota errors"
            )

        last_error = None
        for index, candidate in enumerate(available_models):
            try:
                candidate_config = config
                if candidate.startswith("gemini-4-") and hasattr(config, "model_dump"):
                    # Gemini 4 models reject the legacy temperature parameter.
                    config_values = config.model_dump(exclude_none=True)
                    config_values.pop("temperature", None)
                    candidate_config = types.GenerateContentConfig(**config_values)
                response = self._client.models.generate_content(
                    model=candidate, contents=contents, config=candidate_config
                )
                self._quota_manager.record_success(candidate)
                if candidate != model:
                    logger.warning(
                        "Generation recovered using fallback model %s instead of %s",
                        candidate, model,
                    )
                return response
            except Exception as exc:
                last_error = exc
                category = self.classify_generation_error(exc)
                logger.warning(
                    "Generation model %s failed (%s; category=%s)",
                    candidate, type(exc).__name__, category,
                )
                if category == "quota":
                    status = self._quota_manager.record_quota_error(candidate, exc)
                    logger.warning(
                        "Model %s placed in quota cooldown for %.1fs (failure %s)",
                        candidate,
                        self._quota_manager.remaining_seconds(candidate),
                        status.quota_failures,
                    )
                if category == "non_retryable":
                    raise
                if index == len(available_models) - 1:
                    raise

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
                model=self.config.LLM_MODEL,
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
            logger.error("Gemini generation failed [session: %s]: %s", session_id, exc)
            return LLMResult(
                text="I apologize, but I'm experiencing a temporary issue. Please try again in a moment."
            )

    @staticmethod
    def _parse_rag_answer(response_text: str):
        """Normalize common Gemini JSON variants, then validate strictly.

        Gemini may return citation IDs as strings and add an auxiliary
        'thought' field even when JSON mode is requested. Only the known
        answer contract is retained; citation IDs are still checked against
        the actual retrieved chunks by generate_rag().
        """
        if RAGAnswer is None:
            raise ValueError("RAG answer schema is unavailable")
        payload = json.loads(response_text or "")
        if not isinstance(payload, dict):
            raise ValueError("Gemini RAG response must be a JSON object")

        allowed_keys = {"answer", "citations", "evidence", "grounded", "refusal_reason", "thought"}
        unexpected_keys = set(payload) - allowed_keys
        if unexpected_keys:
            raise ValueError(
                "Gemini returned unsupported fields: "
                + ", ".join(sorted(unexpected_keys))
            )

        citations = payload.get("citations", [])
        if not isinstance(citations, list):
            raise ValueError("Gemini citations must be a list")
        normalized_citations = []
        for citation in citations:
            if isinstance(citation, str):
                normalized_citations.append({"chunk_id": citation})
            elif isinstance(citation, dict):
                # Keep only supported citation fields; trusted page/source
                # values are rebuilt from retrieved chunks after ID checking.
                normalized_citations.append({
                    key: citation[key]
                    for key in ("chunk_id", "page", "source")
                    if key in citation
                })
            else:
                raise ValueError("Gemini returned an invalid citation item")

        evidence = payload.get("evidence", [])
        if not isinstance(evidence, list):
            raise ValueError("Gemini evidence must be a list")
        normalized_evidence = []
        for item in evidence:
            if not isinstance(item, dict):
                raise ValueError("Gemini returned an invalid evidence item")
            normalized_evidence.append({
                key: item[key] for key in ("claim", "quote", "chunk_id") if key in item
            })

        normalized = {
            "answer": payload.get("answer"),
            "citations": normalized_citations,
            "evidence": normalized_evidence,
            "grounded": payload.get("grounded"),
            "refusal_reason": payload.get("refusal_reason"),
        }
        return RAGAnswer.model_validate(normalized)

    @staticmethod
    def _build_extractive_rag_fallback(
        retrieved_chunks: List[Dict], user_query: str = ""
    ):
        """Build a concise, query-focused answer from retrieved source sentences.

        This fallback is used only for transient provider failures. It remains
        extractive: every displayed sentence is copied from a retrieved chunk
        and receives the same chunk citation/evidence record.
        """
        if RAGAnswer is None or RAGCitation is None or RAGEvidence is None:
            return None

        query_terms = _evidence_terms(user_query)
        overview_terms = {
            "about", "overview", "summarize", "summary", "document", "pdf",
            "file", "notes", "content",
        }
        is_overview = not query_terms or query_terms.issubset(overview_terms)
        selected = []
        seen_sentences = set()

        for chunk_index, chunk in enumerate(retrieved_chunks):
            source_text = str(chunk.get("page_content") or "").strip()
            chunk_id = str(chunk.get("chunk_id") or "").strip()
            if not source_text or not chunk_id:
                continue

            # Normalize common PDF extraction artifacts without changing words.
            source_text = source_text.replace("\x00", " ")
            source_text = re.sub(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f]", " ", source_text)
            source_text = re.sub(r"[\t ]+", " ", source_text)
            sentences = [
                re.sub(r"^[\s•▪◦]+", "", part).strip()
                for part in re.split(r"(?<=[.!?])\s+|\n+", source_text)
            ]
            scored = []
            for sentence_index, sentence in enumerate(sentences):
                sentence = sentence.strip(" -")
                if len(sentence) < 12:
                    continue
                normalized_key = re.sub(r"\s+", " ", sentence).casefold()
                if normalized_key in seen_sentences:
                    continue
                terms = _evidence_terms(sentence)
                overlap = len(query_terms.intersection(terms))
                if not is_overview and overlap == 0:
                    continue
                # Preserve source order for overview; for focused questions,
                # rank sentences by query-term coverage then source order.
                score = overlap / max(1, len(query_terms))
                scored.append((score, sentence_index, sentence, normalized_key))

            if is_overview:
                candidates = sorted(scored, key=lambda item: item[1])[:4]
            elif scored:
                candidates = sorted(scored, key=lambda item: (-item[0], item[1]))[:3]
            else:
                # Retrieved chunks have already passed document retrieval. Keep
                # one concise source excerpt from each chunk so outage fallback
                # does not silently drop supporting pages from the answer.
                candidates = sorted(
                    [
                        item for item in [
                            (0.0, index, sentence, re.sub(r"\\s+", " ", sentence).casefold())
                            for index, sentence in enumerate(sentences)
                            if len(sentence.strip()) >= 12
                        ]
                    ],
                    key=lambda item: item[1],
                )[:1]

            for _score, sentence_index, sentence, normalized_key in candidates:
                if normalized_key in seen_sentences:
                    continue
                selected.append((chunk_id, chunk, sentence, chunk_index, sentence_index))
                seen_sentences.add(normalized_key)

        if not selected:
            # Keep the evidence visible if sentence splitting or query wording
            # is unusual; this is still source text, not generated content.
            for chunk_index, chunk in enumerate(retrieved_chunks):
                text = re.sub(r"\\s+", " ", str(chunk.get("page_content") or "")).strip()
                chunk_id = str(chunk.get("chunk_id") or "").strip()
                if text and chunk_id:
                    selected.append((chunk_id, chunk, text[:900], chunk_index, 0))
                if len(selected) >= 2:
                    break

        if not selected:
            return None

        citations = []
        evidence = []
        answer_lines = []
        cited_ids = set()
        for chunk_id, chunk, sentence, _chunk_index, _sentence_index in selected[:8]:
            if chunk_id not in cited_ids:
                citations.append(RAGCitation(
                    chunk_id=chunk_id,
                    page=chunk.get("page"),
                    source=chunk.get("source"),
                ))
                cited_ids.add(chunk_id)
            answer_lines.append(f"• {sentence}")
            evidence.append(RAGEvidence(
                claim=sentence, quote=sentence, chunk_id=chunk_id,
            ))

        answer_text = (
            "AI answer generation is temporarily unavailable. "
            "Here are the most relevant passages I could verify from your document:\\n\\n"
            + "\\n".join(answer_lines)
        )
        answer = RAGAnswer(
            answer=answer_text,
            citations=citations,
            evidence=evidence,
            grounded=True,
            refusal_reason=None,
        )
        return LLMResult(text=answer_text, rag_answer=answer)

    def expand_retrieval_queries(self, user_query: str, max_variants: int = 3) -> List[str]:
        """Rewrite a natural-language question into source-friendly search variants.

        This is query understanding only; it never answers the user. If the
        provider is unavailable, retrieval safely falls back to the original
        question.
        """
        if self._client is None or not user_query.strip():
            return []
        prompt = (
            "Rewrite the user's question into at most three short, distinct "
            "search queries that may match wording in a source document. "
            "Preserve the user's intent. Include likely synonyms and alternate "
            "phrasing, but do not invent facts or answer the question. "
            "Return only a JSON array of strings.\nQuestion: " + user_query
        )
        try:
            response = self._generate_with_fallback(
                model=self.config.LLM_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    max_output_tokens=160,
                    response_mime_type="application/json",
                ),
            )
            payload = json.loads(response.text or "[]")
            if not isinstance(payload, list):
                return []
            variants = []
            for item in payload:
                if isinstance(item, str):
                    value = item.strip()
                    if value and value.casefold() != user_query.casefold():
                        variants.append(value[:240])
                if len(variants) >= max_variants:
                    break
            return variants
        except Exception as exc:
            logger.info(
                "RAG query expansion skipped (%s): %s",
                type(exc).__name__, str(exc)[:240],
            )
            return []

    def generate_rag(
        self,
        user_query: str,
        retrieved_chunks: List[Dict],
        session_id: Optional[str] = None,
    ) -> LLMResult:
        """Generate a grounded answer and reject unknown or missing citations."""
        refusal_text = "I couldn't verify an answer from the uploaded document. Please check that the relevant information is present in the document."
        if RAGAnswer is None or not retrieved_chunks:
            return LLMResult(text=refusal_text)
        refusal = RAGAnswer(
            answer=refusal_text, citations=[], grounded=False,
            refusal_reason="insufficient_context",
        )
        if self._client is None:
            return LLMResult(text=refusal_text, rag_answer=refusal)
        try:
            messages = self.prompt_manager.build_rag_messages(
                user_query=user_query, chunks=retrieved_chunks
            )
            system_instruction = messages[0]["content"]
            user_content = messages[1]["content"]
            response = self._generate_with_fallback(
                model=self.config.LLM_MODEL,
                contents=user_content,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0,
                    max_output_tokens=self.config.LLM_MAX_TOKENS,
                    # Gemini's schema-constrained output currently rejects parts
                    # of the generated Pydantic JSON schema (notably strict
                    # additionalProperties/field constraints) with HTTP 400.
                    # Keep JSON mode, then enforce the complete contract locally
                    # with RAGAnswer.model_validate_json below.
                    response_mime_type="application/json",
                ),
            )
            answer = self._parse_rag_answer(response.text or "")
            allowed = {chunk["chunk_id"]: chunk for chunk in retrieved_chunks}
            citation_ids = [citation.chunk_id for citation in answer.citations]
            unknown_citation_ids = [
                item for item in citation_ids if item not in allowed
            ]
            evidence = answer.evidence
            evidence_errors = []
            answer_sentences = [
                sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", answer.answer)
                if sentence.strip()
            ]
            evidence_chunk_ids = set()
            for item in evidence:
                source_chunk = allowed.get(item.chunk_id)
                if source_chunk is None:
                    evidence_errors.append("unknown_evidence_chunk")
                    continue
                source_text = re.sub(r"\s+", " ", str(source_chunk.get("page_content", ""))).strip().casefold()
                quote = re.sub(r"\s+", " ", item.quote).strip().casefold()
                if not quote or quote not in source_text:
                    evidence_errors.append("non_verbatim_evidence")
                if item.claim.casefold() not in strip_markdown(answer.answer).casefold():
                    evidence_errors.append("evidence_claim_not_in_answer")
                # Permit paraphrases and inferences, but require at least
                # one meaningful concept from the claim to be anchored in its
                # verbatim quote. This rejects unrelated claims attached to a
                # genuine but irrelevant quotation.
                claim_terms = _evidence_terms(item.claim)
                quote_terms = _evidence_terms(item.quote)
                if not claim_terms or not claim_terms.intersection(quote_terms):
                    evidence_errors.append("evidence_quote_has_no_claim_overlap")
                evidence_chunk_ids.add(item.chunk_id)
            if len(evidence) < len(answer_sentences):
                evidence_errors.append("answer_sentence_without_evidence")
            if not evidence or any(item not in citation_ids for item in evidence_chunk_ids):
                evidence_errors.append("evidence_not_cited")

            if (not answer.grounded or not citation_ids or unknown_citation_ids
                    or evidence_errors):
                rejection_reasons = []
                if not answer.grounded:
                    rejection_reasons.append("model_marked_ungrounded")
                if not citation_ids:
                    rejection_reasons.append("missing_citations")
                if unknown_citation_ids:
                    rejection_reasons.append("unknown_citation_ids")
                rejection_reasons.extend(evidence_errors)
                logger.warning(
                    "RAG answer refused [session: %s]: reasons=%s "
                    "model_grounded=%s refusal_reason=%s citation_ids=%s "
                    "unknown_citation_ids=%s retrieved_chunk_ids=%s",
                    session_id,
                    ",".join(rejection_reasons),
                    answer.grounded,
                    answer.refusal_reason,
                    citation_ids[:10],
                    unknown_citation_ids[:10],
                    list(allowed.keys())[:10],
                )
                return LLMResult(text=refusal_text, rag_answer=refusal)
            # Rebuild citation metadata from retrieved chunks; never trust model-
            # generated page numbers or source names.
            answer.citations = [
                type(answer.citations[0])(
                    chunk_id=chunk_id,
                    page=allowed[chunk_id].get("page"),
                    source=allowed[chunk_id].get("source"),
                )
                for chunk_id in dict.fromkeys(citation_ids)
            ]
            prompt, cached, completion = self._usage(response)
            return LLMResult(
                text=strip_markdown(answer.answer),
                prompt_tokens=prompt,
                cached_tokens=cached,
                completion_tokens=completion,
                rag_answer=answer,
            )
        except Exception as exc:
            category = self.classify_generation_error(exc)
            if category == "transient":
                extractive = self._build_extractive_rag_fallback(
                    retrieved_chunks, user_query=user_query
                )
                if extractive is not None:
                    logger.warning(
                        "Gemini temporarily unavailable [session: %s]; "
                        "returning retrieved excerpts with verified citations",
                        session_id,
                    )
                    return extractive
            logger.warning(
                "Gemini RAG response rejected [session: %s] (%s; category=%s): %s",
                session_id, type(exc).__name__, category, str(exc)[:600],
            )
            return LLMResult(text=refusal_text, rag_answer=refusal)

    @property
    def client(self):
        """Expose the configured Gemini client for health/evaluation checks."""
        return self._client

    def extract_text_from_pdf_page(self, image_bytes: bytes, page_number: int) -> str:
        """Extract selectable text from a rendered PDF page using Gemini vision.

        The caller controls which pages are sent and enforces a per-document
        OCR page budget. Returned text is used as source material, not as an
        answer to the user's question.
        """
        if self._client is None or not image_bytes:
            return ""
        prompt = (
            "Transcribe all readable text from this PDF page exactly as shown. "
            "Preserve headings, bullet points, numbers, dates, and table rows. "
            "Do not summarize, explain, infer missing text, or add commentary. "
            "If no readable text is present, return an empty string. "
            f"This is page {page_number}."
        )
        try:
            response = self._generate_with_fallback(
                model=self.config.LLM_VISION_MODEL,
                contents=[
                    types.Part.from_text(text=prompt),
                    types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                ],
                config=types.GenerateContentConfig(
                    temperature=0,
                    max_output_tokens=4096,
                ),
            )
            return (response.text or "").strip()
        except Exception as exc:
            logger.warning(
                "PDF OCR failed on page %s (%s): %s",
                page_number, type(exc).__name__, str(exc)[:240],
            )
            return ""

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
                model=self.config.LLM_VISION_MODEL,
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
            logger.error("Gemini image analysis failed [session: %s]: %s", session_id, exc)
            return LLMResult(text="I could not analyze the image. Please try again.")
