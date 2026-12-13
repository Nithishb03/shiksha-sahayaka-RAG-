"""Weaviate Cloud vector store with Gemini-generated embeddings."""
import logging
import re
import time
import uuid
from typing import List

import weaviate
from google import genai
from google.genai import types
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.init import Auth
from weaviate.classes.query import MetadataQuery

from app.config import AppConfig

logger = logging.getLogger(__name__)


class GeminiEmbeddingRateLimitError(RuntimeError):
    """Raised when Gemini's embedding quota remains exhausted after retries."""


class WeaviateVectorStoreService:
    """Store document chunks in Weaviate and retrieve them with cosine similarity."""

    def __init__(self, client=None, embedding_client=None):
        self.config = AppConfig
        self.document_name = None
        self.client = client
        self.embedding_client = embedding_client
        if self.embedding_client is None and self.config.GEMINI_API_KEY:
            self.embedding_client = genai.Client(api_key=self.config.GEMINI_API_KEY)
        if (
            self.client is None
            and self.config.WEAVIATE_URL
            and self.config.WEAVIATE_API_KEY
        ):
            self.client = weaviate.connect_to_weaviate_cloud(
                cluster_url=self.config.WEAVIATE_URL,
                auth_credentials=Auth.api_key(self.config.WEAVIATE_API_KEY),
            )

    @property
    def configured(self):
        return self.client is not None and self.embedding_client is not None

    def _embed(self, texts, task_type, model=None):
        if not self.embedding_client:
            raise RuntimeError("Gemini embeddings are not configured.")
        response = None
        for attempt in range(1):
            try:
                response = self.embedding_client.models.embed_content(
                    model=model or self.config.EMBEDDING_MODEL,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.config.EMBEDDING_DIMENSIONS,
                    ),
                )
                break
            except Exception as exc:
                message = str(exc)
                is_rate_limit = (
                    "429" in message
                    or "RESOURCE_EXHAUSTED" in message
                    or "rate limit" in message.lower()
                )
                logger.error(
                    "Embedding API request failed for %s (%s): %s",
                    model or self.config.EMBEDDING_MODEL,
                    type(exc).__name__,
                    message,
                )
                if not is_rate_limit:
                    raise
                if attempt == 0:
                    raise GeminiEmbeddingRateLimitError(
                        "Gemini embedding quota is temporarily exhausted for this model."
                    ) from exc

                # Honor Google's retry hint when present; otherwise use
                # bounded exponential backoff. Never log API credentials.
                match = re.search(r"retry in ([0-9.]+)s", message, re.IGNORECASE)
                delay = float(match.group(1)) if match else 2 ** (attempt + 1)
                delay = min(max(delay, 1.0), 30.0)
                logger.warning(
                    "Embedding rate limit reached for %s; retrying in %.1f seconds (attempt %d/2)",
                    model or self.config.EMBEDDING_MODEL,
                    delay,
                    attempt + 1,
                )
                time.sleep(delay)
        if response is None:
            raise RuntimeError("Gemini embedding request did not return a response.")
        embeddings = [
            list(item.values or []) for item in (response.embeddings or [])
        ]
        if len(embeddings) != len(texts) or any(
            len(vector) != self.config.EMBEDDING_DIMENSIONS for vector in embeddings
        ):
            raise RuntimeError("Gemini returned an unexpected embedding response.")
        return embeddings

    def _ensure_collection(self, collection_name=None):
        if not self.client:
            raise RuntimeError("Weaviate is not configured. Set WEAVIATE_URL and WEAVIATE_API_KEY.")
        name = collection_name or self.config.WEAVIATE_COLLECTION
        if not self.client.collections.exists(name):
            self.client.collections.create(
                name=name,
                vector_config=Configure.Vectors.self_provided(),
                properties=[
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="doc_id", data_type=DataType.TEXT),
                    Property(name="chunk_id", data_type=DataType.TEXT),
                    Property(name="source_name", data_type=DataType.TEXT),
                    Property(name="page_number", data_type=DataType.INT),
                    Property(name="doc_version", data_type=DataType.TEXT),
                ],
            )
        return self.client.collections.get(name)

    def _collection_name_for_model(self, model, base_collection=None):
        """Keep each embedding model in its own vector space/collection."""
        if model == self.config.EMBEDDING_MODEL:
            return base_collection or self.config.WEAVIATE_COLLECTION
        suffix = re.sub(r"[^A-Za-z0-9]", "", model)
        return f"{base_collection or self.config.WEAVIATE_COLLECTION}{suffix}"

    def _embedding_models(self):
        return (self.config.EMBEDDING_MODEL,) + tuple(
            model for model in self.config.EMBEDDING_FALLBACK_MODELS
            if model != self.config.EMBEDDING_MODEL
        )

    def health_check(self) -> bool:
        """Check Weaviate connectivity and required Gemini embedding configuration."""
        if not self.client or not self.embedding_client:
            return False
        try:
            return bool(self.client.is_ready())
        except Exception as exc:
            logger.warning("Weaviate health check failed (%s)", type(exc).__name__)
            return False

    def create_and_save_db(
        self,
        chunks: List,
        collection_name: str = None,
        document_name: str = None,
    ):
        if not chunks:
            raise ValueError("No readable text chunks were supplied.")
        prepared = []
        for chunk in chunks:
            text = getattr(chunk, "page_content", "") or ""
            if not text.strip():
                continue
            metadata = dict(getattr(chunk, "metadata", {}) or {})
            chunk_id = metadata.get("chunk_id")
            if not chunk_id:
                raise ValueError("Every chunk must have a deterministic chunk_id.")
            prepared.append((text, metadata, str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))))
        if not prepared:
            raise ValueError("No readable text was found in this PDF.")

        # Try each configured embedding model. A fallback gets its own
        # collection because vectors from different models are not comparable.
        last_rate_limit = None
        for model in self._embedding_models():
            model_collection = self._ensure_collection(
                self._collection_name_for_model(model, collection_name)
            )
            try:
                for start in range(0, len(prepared), 100):
                    batch = prepared[start : start + 100]
                    vectors = self._embed(
                        [item[0] for item in batch],
                        task_type="RETRIEVAL_DOCUMENT",
                        model=model,
                    )
                    with model_collection.batch.dynamic() as writer:
                        for (text, metadata, object_id), vector in zip(batch, vectors):
                            properties = {
                                "text": text,
                                "doc_id": str(metadata["doc_id"]),
                                "chunk_id": str(metadata["chunk_id"]),
                                "source_name": str(metadata.get("source_name", document_name or "uploaded.pdf")),
                                "page_number": int(metadata["page_number"]),
                                "doc_version": str(metadata.get("doc_version", metadata["doc_id"])),
                            }
                            writer.add_object(
                                properties=properties,
                                uuid=uuid.UUID(object_id),
                                vector=vector,
                            )
                        if writer.number_errors:
                            raise RuntimeError(
                                f"Weaviate batch write reported {writer.number_errors} failed objects."
                            )
                self.document_name = document_name
                logger.info(
                    "Stored %d chunks using embedding model %s in collection %s",
                    len(prepared), model, self._collection_name_for_model(model, collection_name),
                )
                return self
            except GeminiEmbeddingRateLimitError as exc:
                last_rate_limit = exc
                logger.warning("Embedding model %s quota exhausted; switching to fallback.", model)

        raise GeminiEmbeddingRateLimitError(
            "All configured Gemini embedding models have exhausted their available quota. "
            "Wait for quota reset or configure another embedding provider."
        ) from last_rate_limit

    def load_existing_db(self, collection_name: str = None):
        if not self.client:
            return None
        try:
            return self._ensure_collection(collection_name) and self
        except Exception as exc:
            logger.warning("Weaviate collection unavailable (%s)", type(exc).__name__)
            return None

    def similarity_search(self, query: str, k: int = 3, min_score: float = None):
        if not self.client or not self.embedding_client or not query or not query.strip():
            return []
        matches_by_chunk = {}
        for model in self._embedding_models():
            collection_name = self._collection_name_for_model(model)
            if not self.client.collections.exists(collection_name):
                continue
            try:
                vector = self._embed(
                    [query], task_type="RETRIEVAL_QUERY", model=model
                )[0]
                collection = self.client.collections.get(collection_name)
                result = collection.query.near_vector(
                    near_vector=vector,
                    limit=k,
                    return_metadata=MetadataQuery(distance=True),
                )
            except GeminiEmbeddingRateLimitError:
                logger.warning("Query embedding quota exhausted for %s; trying fallback.", model)
                continue
            model_matches = {}
            for obj in result.objects:
                properties = obj.properties or {}
                distance = getattr(obj.metadata, "distance", None)
                if distance is None:
                    continue
                score = 1.0 - float(distance)
                if min_score is not None and score < float(min_score):
                    continue
                item = {
                    "chunk_id": properties.get("chunk_id"),
                    "text": properties.get("text", ""),
                    "score": score,
                    "source_name": properties.get("source_name"),
                    "page_number": properties.get("page_number"),
                    "doc_id": properties.get("doc_id"),
                    "doc_version": properties.get("doc_version"),
                }
                key = item["chunk_id"] or str(uuid.uuid4())
                if key not in model_matches or score > model_matches[key]["score"]:
                    model_matches[key] = item
            if model_matches:
                logger.info("Retrieved using embedding model %s", model)
                return sorted(
                    model_matches.values(),
                    key=lambda item: item["score"],
                    reverse=True,
                )[:k]
        return []
