"""Local vector-store helpers for uploaded notes.

TF-IDF keeps retrieval local. Content fingerprints let repeated uploads reuse
an existing fitted index instead of rebuilding it.
"""

import base64
import hashlib
import logging
import json
import math
import re
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz
import os
import pickle
import threading
from io import BytesIO
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

# Per-worker cache of reconstructed session indexes. Redis metadata is checked
# on every load, so another worker's upload invalidates stale entries without
# transferring or decoding the full matrix payload.
_PROCESS_CACHE = OrderedDict()
_PROCESS_CACHE_LOCK = threading.RLock()
_PROCESS_CACHE_MAX_ENTRIES = max(1, int(os.getenv("VECTOR_STORE_PROCESS_CACHE_MAX_ENTRIES", "64")))
_PROCESS_CACHE_TTL_SECONDS = max(0.0, float(os.getenv("VECTOR_STORE_PROCESS_CACHE_TTL_SECONDS", "30")))


def _process_cache_get(key, revision):
    if not revision or _PROCESS_CACHE_TTL_SECONDS <= 0:
        return None
    now = time.monotonic()
    with _PROCESS_CACHE_LOCK:
        entry = _PROCESS_CACHE.get(key)
        if not entry:
            return None
        cached_revision, cached_at, vector_db = entry
        if cached_revision != revision or now - cached_at > _PROCESS_CACHE_TTL_SECONDS:
            _PROCESS_CACHE.pop(key, None)
            return None
        _PROCESS_CACHE.move_to_end(key)
        return vector_db


def _process_cache_put(key, revision, vector_db):
    if not revision or _PROCESS_CACHE_TTL_SECONDS <= 0:
        return
    with _PROCESS_CACHE_LOCK:
        _PROCESS_CACHE[key] = (revision, time.monotonic(), vector_db)
        _PROCESS_CACHE.move_to_end(key)
        while len(_PROCESS_CACHE) > _PROCESS_CACHE_MAX_ENTRIES:
            _PROCESS_CACHE.popitem(last=False)


def _process_cache_invalidate(key):
    with _PROCESS_CACHE_LOCK:
        _PROCESS_CACHE.pop(key, None)


def _content_fingerprint(documents) -> str:
    """Return a deterministic SHA-256 fingerprint of ordered document text.

    Metadata and filenames are intentionally excluded: uploading the same
    extracted content under a different filename is still a duplicate.
    Length-prefixing prevents ambiguous concatenations.
    """
    digest = hashlib.sha256()
    for document in documents:
        text = document.get("page_content", "")
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)
    return digest.hexdigest()


class LocalVectorDB:
    """Small persisted vector database with a Chroma-like search method."""

    def __init__(
        self,
        documents,
        vectorizer,
        matrix,
        document_name=None,
        query_cache_size=None,
        content_fingerprint=None,
        source_fingerprint=None,
        ingestion_skipped=False,
    ):
        self.documents = documents
        self.vectorizer = vectorizer
        self.matrix = matrix
        self.document_name = document_name
        self.content_fingerprint = content_fingerprint or _content_fingerprint(documents)
        self.source_fingerprint = source_fingerprint
        self.ingestion_skipped = ingestion_skipped
        configured_size = (
            os.getenv("QUERY_VECTOR_CACHE_SIZE", "256")
            if query_cache_size is None
            else query_cache_size
        )
        self.query_cache_size = max(0, int(configured_size))
        self._query_vector_cache = OrderedDict()
        self._query_cache_lock = threading.Lock()
        # Build BM25 statistics once per index, not on every user query.
        # The previous implementation re-tokenized every chunk and rebuilt
        # document frequencies for every request, making retrieval scale
        # unnecessarily with corpus size.
        self._document_tokens = [
            self._tokens(item.get("page_content", "")) for item in self.documents
        ]
        self._document_token_sets = [set(tokens) for tokens in self._document_tokens]
        self._document_term_frequencies = [
            Counter(tokens) for tokens in self._document_tokens
        ]
        self._document_lengths = [len(tokens) for tokens in self._document_tokens]
        self._average_document_length = (
            sum(self._document_lengths) / len(self._document_lengths)
            if self._document_lengths else 0.0
        )
        self._document_frequency = Counter()
        for terms in self._document_token_sets:
            self._document_frequency.update(terms)

    def _get_query_vector(self, query: str):
        """Transform a query once and reuse its vector for repeated searches."""
        if self.query_cache_size == 0:
            return self.vectorizer.transform([query])

        with self._query_cache_lock:
            cached = self._query_vector_cache.get(query)
            if cached is not None:
                self._query_vector_cache.move_to_end(query)
                return cached

            query_vector = self.vectorizer.transform([query])
            self._query_vector_cache[query] = query_vector
            if len(self._query_vector_cache) > self.query_cache_size:
                self._query_vector_cache.popitem(last=False)
            return query_vector

    @staticmethod
    def _tokens(text: str):
        """Normalize searchable terms and remove English stop words."""
        tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
        normalized = []
        domain_stop_words = {"pdf", "uploaded", "upload", "document", "documents", "file", "files", "notes", "note", "according", "say"}
        question_stop_words = {"what", "when", "where", "why", "how", "does", "did", "do", "is", "are", "was", "were", "there", "should", "could", "would", "can", "many", "much", "happens", "required", "topics", "covered", "please", "tell"}
        for token in tokens:
            if len(token) <= 1 or token in ENGLISH_STOP_WORDS or token in domain_stop_words or token in question_stop_words:
                continue
            # Small deterministic normalization handles common singular/plural
            # mismatches without introducing a heavyweight NLP dependency.
            if len(token) > 4 and token.endswith("ies"):
                token = token[:-3] + "y"
            elif len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "sis")):
                token = token[:-1]
            normalized.append(token)
        return normalized

    def _bm25_rank(self, query: str, limit: int):
        """Rank chunks using BM25 statistics precomputed when the index loads."""
        query_terms = set(self._tokens(query))
        if not query_terms or not self._average_document_length:
            return []

        total_documents = len(self._document_tokens)
        k1, b = 1.5, 0.75
        scored = []
        for index, frequencies in enumerate(self._document_term_frequencies):
            score = 0.0
            doc_length = self._document_lengths[index]
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                df = self._document_frequency[term]
                inverse_frequency = math.log(
                    1.0 + (total_documents - df + 0.5) / (df + 0.5)
                )
                denominator = frequency + k1 * (
                    1.0 - b + b * doc_length / self._average_document_length
                )
                score += inverse_frequency * (
                    frequency * (k1 + 1.0) / denominator
                )
            if score > 0:
                scored.append((index, score))
        return sorted(scored, key=lambda item: item[1], reverse=True)[:limit]

    def similarity_search(self, query: str, k: int = 3, min_score: float = 0.05):
        """Hybrid sparse retrieval: fuse TF-IDF and BM25 rankings with RRF.

        TF-IDF rewards informative phrase/term patterns; BM25 is more robust
        for exact keywords, names, dates, IDs, and short queries. Reciprocal
        Rank Fusion combines rank positions instead of incompatible raw scores.
        """
        if not self.documents or k <= 0:
            return []

        query_terms = list(dict.fromkeys(self._tokens(query)))
        if not query_terms:
            return []

        candidate_limit = min(len(self.documents), max(k * 5, 10))
        query_vector = self._get_query_vector(query)
        tfidf_scores = cosine_similarity(query_vector, self.matrix).ravel()
        tfidf_indexes = [
            int(index) for index in tfidf_scores.argsort()[::-1][:candidate_limit]
            if tfidf_scores[index] > min_score
        ]
        bm25_ranked = self._bm25_rank(query, candidate_limit)

        # Keep a small lexical anchor to prevent generic question words from
        # retrieving an entire unrelated page. Query expansion supplies
        # synonyms for paraphrases, so a candidate must match at least half of
        # the meaningful terms in at least one searched phrasing.
        eligible_indexes = set()
        required_coverage = 1.0 if len(query_terms) == 1 else 0.5
        query_term_set = set(query_terms)
        for index, document_terms in enumerate(self._document_token_sets):
            overlap = len(query_term_set.intersection(document_terms))
            if overlap and overlap / len(query_terms) >= required_coverage:
                eligible_indexes.add(index)

        tfidf_indexes = [index for index in tfidf_indexes if index in eligible_indexes]
        bm25_ranked = [
            (index, score) for index, score in bm25_ranked
            if index in eligible_indexes
        ]

        # RRF avoids adding raw cosine and BM25 scores, which use different scales.
        rrf_scores = {}
        for ranked_indexes in (
            tfidf_indexes,
            [index for index, _score in bm25_ranked],
        ):
            for rank, index in enumerate(ranked_indexes):
                rrf_scores[index] = rrf_scores.get(index, 0.0) + 1.0 / (60 + rank + 1)

        ranked = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:k]
        results = []
        for index, fused_score in ranked:
            doc = self.documents[index]
            results.append(
                SimpleNamespace(
                    page_content=doc["page_content"],
                    metadata={
                        **doc.get("metadata", {}),
                        "score": float(fused_score),
                        "retrieval_method": "tfidf_bm25_rrf",
                        "query_term_coverage": (
                            len(query_term_set.intersection(
                                self._document_token_sets[index]
                            )) / len(query_terms)
                        ),
                    },
                )
            )
        return results


class VectorStoreService:
    """Converts document chunks into local TF-IDF vectors and stores them."""

    _write_lock = threading.Lock()

    def __init__(self, redis_client=None, session_id=None, redis_ttl_seconds=None):
        from app.config import AppConfig
        self.backend = getattr(AppConfig, "VECTOR_STORE_BACKEND", "local")
        self.redis_client = redis_client
        # Every browser session receives an isolated index. Hash the opaque
        # session identifier so it is never exposed in Redis keys or file paths.
        # Empty or missing session IDs receive a unique ephemeral scope so they
        # never accidentally share a document index.
        normalized_session = (
            session_id.strip()
            if isinstance(session_id, str)
            else ("" if session_id is None else str(session_id).strip())
        )
        raw_scope = normalized_session or f"ephemeral:{uuid.uuid4().hex}"
        scope = hashlib.sha256(raw_scope.encode("utf-8")).hexdigest()
        base_key = getattr(AppConfig, "VECTOR_STORE_REDIS_KEY", "shiksha_sahayaka:vector_store:v1")
        self.redis_key = f"{base_key}:{scope}"
        self.max_payload_bytes = int(getattr(AppConfig, "VECTOR_STORE_MAX_BYTES", 8 * 1024 * 1024))
        configured_ttl = (
            getattr(AppConfig, "VECTOR_STORE_REDIS_TTL", 86400)
            if redis_ttl_seconds is None
            else redis_ttl_seconds
        )
        self.redis_ttl_seconds = int(configured_ttl)
        if self.redis_ttl_seconds <= 0:
            raise ValueError("VECTOR_STORE_REDIS_TTL must be a positive integer.")
        self.persist_directory = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
        self.store_path = Path(self.persist_directory) / f"tfidf_store-{scope}.pkl"
        if self.backend not in {"local", "redis"}:
            raise ValueError("VECTOR_STORE_BACKEND must be 'local' or 'redis'.")

    def clear_store(self) -> None:
        """Remove the persisted store so stale document context cannot be reused."""
        if self.backend == "redis":
            if self.redis_client is None:
                raise RuntimeError("Redis is required for persistent vector storage.")
            self.redis_client.delete(self.redis_key)
            self.redis_client.delete(f"{self.redis_key}:meta")
            _process_cache_invalidate(self.redis_key)
        elif self.store_path.exists():
            self.store_path.unlink()

    @staticmethod
    def _serialize_documents(chunks):
        return [
            {
                "page_content": getattr(chunk, "page_content", ""),
                "metadata": getattr(chunk, "metadata", {}),
            }
            for chunk in chunks
            if getattr(chunk, "page_content", "").strip()
        ]

    def _redis_payload(self, vector_db, collection_name):
        vectorizer = vector_db.vectorizer
        matrix_buffer = BytesIO()
        # Store a compressed CSR matrix in the JSON envelope to reduce Redis
        # payload size without rebuilding the matrix on each request.
        save_npz(matrix_buffer, vector_db.matrix.tocsr(), compressed=True)
        matrix_encoded = base64.b64encode(matrix_buffer.getvalue()).decode("ascii")
        payload = {
            "version": 3,
            "documents": vector_db.documents,
            "vocabulary": vectorizer.vocabulary_,
            "idf": vectorizer.idf_.tolist(),
            "matrix_npz_b64": matrix_encoded,
            "document_name": vector_db.document_name,
            "content_fingerprint": vector_db.content_fingerprint,
            "source_fingerprint": vector_db.source_fingerprint,
            "collection_name": collection_name,
            "vectorizer": {
                "stop_words": "english",
                "ngram_range": list(vectorizer.ngram_range),
                "lowercase": vectorizer.lowercase,
                "norm": vectorizer.norm,
                "use_idf": vectorizer.use_idf,
                "smooth_idf": vectorizer.smooth_idf,
                "sublinear_tf": vectorizer.sublinear_tf,
            },
        }
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if len(encoded.encode("utf-8")) > self.max_payload_bytes:
            raise ValueError("Vector index exceeds VECTOR_STORE_MAX_BYTES.")
        return encoded

    def _write_store(self, vector_db, collection_name):
        """Persist atomically locally or as one bounded, expiring Redis value."""
        if self.backend == "redis":
            if self.redis_client is None:
                raise RuntimeError("Redis is required for persistent vector storage.")
            payload = self._redis_payload(vector_db, collection_name)
            revision = uuid.uuid4().hex
            metadata_key = f"{self.redis_key}:meta"
            # Commit payload and revision together. Other workers can check the
            # tiny revision key before reusing their reconstructed in-memory DB.
            # Use a Redis transaction for the real redis-py client. Lightweight
            # test doubles and compatible clients use the sequential fallback.
            is_redis_py = type(self.redis_client).__module__.startswith("redis.")
            if is_redis_py:
                pipeline = self.redis_client.pipeline(transaction=True)
                pipeline.set(self.redis_key, payload, ex=self.redis_ttl_seconds)
                pipeline.set(metadata_key, revision, ex=self.redis_ttl_seconds)
                results = pipeline.execute()
                if not results or results[0] is False:
                    raise RuntimeError("Redis failed to persist vector storage.")
            else:
                written = self.redis_client.set(
                    self.redis_key, payload, ex=self.redis_ttl_seconds
                )
                if written is False:
                    raise RuntimeError("Redis failed to persist vector storage.")
                self.redis_client.set(
                    metadata_key, revision, ex=self.redis_ttl_seconds
                )
            # Cache only indexes reconstructed from Redis, not freshly fitted objects.
            return
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        temporary_path = self.store_path.with_suffix(self.store_path.suffix + ".tmp")
        payload = {
            "documents": vector_db.documents,
            "vectorizer": vector_db.vectorizer,
            "matrix": vector_db.matrix,
            "collection_name": collection_name,
            "document_name": vector_db.document_name,
            "content_fingerprint": vector_db.content_fingerprint,
            "source_fingerprint": vector_db.source_fingerprint,
        }
        with self._write_lock:
            try:
                with temporary_path.open("wb") as store_file:
                    pickle.dump(payload, store_file)
                    store_file.flush()
                    os.fsync(store_file.fileno())
                temporary_path.replace(self.store_path)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()

    @staticmethod
    def fingerprint_file(path: str, block_size: int = 1024 * 1024) -> str:
        """Return a streaming SHA-256 fingerprint for an uploaded source file."""
        digest = hashlib.sha256()
        with open(path, "rb") as source_file:
            for block in iter(lambda: source_file.read(block_size), b""):
                digest.update(block)
        return digest.hexdigest()

    def load_existing_source(
        self,
        source_fingerprint: str,
        document_name: str = None,
        collection_name: str = "shiksha_notes",
    ):
        """Reuse the active index when the exact same source file was ingested."""
        if not source_fingerprint:
            return None
        existing_db = self.load_existing_db(collection_name=collection_name)
        if not existing_db or existing_db.source_fingerprint != source_fingerprint:
            return None

        existing_db.document_name = document_name or existing_db.document_name
        # A byte-identical re-upload can use the fitted index, but citations
        # must display the filename from the current upload, not the first one.
        if document_name:
            for document in existing_db.documents:
                metadata = dict(document.get("metadata", {}) or {})
                metadata["source"] = document_name
                document["metadata"] = metadata
        existing_db.ingestion_skipped = True
        self._write_store(existing_db, collection_name)
        logger.info("Identical source PDF detected; skipped extraction and chunking (%s).", existing_db.document_name)
        return existing_db

    def create_and_save_db(
        self,
        chunks: List,
        collection_name: str = "shiksha_notes",
        document_name: str = None,
        source_fingerprint: str = None,
    ):
        """Reuse an identical index, otherwise fit and persist a fresh TF-IDF index."""
        documents = self._serialize_documents(chunks)
        if not documents:
            self.clear_store()
            logger.warning("No text found in uploaded document.")
            return None

        fingerprint = _content_fingerprint(documents)

        # Compare against the active persisted index before fitting TF-IDF.
        existing_db = self.load_existing_db(collection_name=collection_name)
        if existing_db and existing_db.content_fingerprint == fingerprint:
            existing_db.document_name = document_name or existing_db.document_name
            if source_fingerprint is not None:
                existing_db.source_fingerprint = source_fingerprint
            existing_db.ingestion_skipped = True
            # Keep the fitted vectorizer and matrix untouched; only refresh the
            # display name and fingerprint metadata in the existing pickle.
            self._write_store(existing_db, collection_name)
            logger.info(
                "Duplicate document content detected; reused existing TF-IDF index (%s).",
                existing_db.document_name,
            )
            return existing_db

        texts = [doc["page_content"] for doc in documents]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(texts)
        vector_db = LocalVectorDB(
            documents,
            vectorizer,
            matrix,
            document_name,
            content_fingerprint=fingerprint,
            source_fingerprint=source_fingerprint,
        )
        self._write_store(vector_db, collection_name)

        logger.info(
            "Persisted %d document chunks using the %s vector-store backend.",
            len(documents), self.backend,
        )
        logger.info("Active document set to %s", document_name)
        return vector_db

    def load_existing_db(self, collection_name: str = "shiksha_notes"):
        """Load a local legacy pickle or a safe JSON Redis representation.

        Emit stage timings so production logs can distinguish storage/network,
        deserialization, matrix reconstruction, and BM25 initialization costs.
        """
        total_started = time.perf_counter()
        read_ms = decode_ms = matrix_ms = 0.0
        if self.backend == "redis":
            if self.redis_client is None:
                logger.warning("Redis unavailable; persistent vector index cannot be loaded.")
                return None
            started = time.perf_counter()
            revision = self.redis_client.get(f"{self.redis_key}:meta")
            metadata_read_ms = (time.perf_counter() - started) * 1000
            cached_db = _process_cache_get(self.redis_key, revision)
            if cached_db is not None:
                logger.info(
                    "Vector index process-cache hit [backend=redis] metadata_get_ms=%.2f chunks=%d",
                    metadata_read_ms, len(cached_db.documents),
                )
                return cached_db
            started = time.perf_counter()
            raw = self.redis_client.get(self.redis_key)
            read_ms = (time.perf_counter() - started) * 1000
            if not raw:
                logger.info(
                    "Vector index load miss [backend=redis] redis_get_ms=%.2f",
                    read_ms,
                )
                return None
            started = time.perf_counter()
            data = json.loads(raw)
            version = data.get("version")
            if version not in {1, 2, 3}:
                raise ValueError("Unsupported Redis vector-store format.")
            params = dict(data["vectorizer"])
            params["ngram_range"] = tuple(params["ngram_range"])
            vectorizer = TfidfVectorizer(vocabulary=data["vocabulary"], **params)
            vectorizer.vocabulary_ = data["vocabulary"]
            vectorizer.fixed_vocabulary_ = True
            vectorizer.idf_ = np.asarray(data["idf"], dtype=float)
            documents = data["documents"]
            decode_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            if version == 3:
                encoded_matrix = base64.b64decode(
                    data["matrix_npz_b64"], validate=True
                )
                matrix = load_npz(BytesIO(encoded_matrix)).tocsr()
            elif version == 2:
                stored_matrix = data["matrix"]
                matrix = csr_matrix(
                    (
                        np.asarray(stored_matrix["data"], dtype=float),
                        np.asarray(stored_matrix["indices"], dtype=np.int32),
                        np.asarray(stored_matrix["indptr"], dtype=np.int32),
                    ),
                    shape=tuple(stored_matrix["shape"]),
                )
            else:
                matrix = vectorizer.transform(
                    [item["page_content"] for item in documents]
                )
            matrix_ms = (time.perf_counter() - started) * 1000
            if matrix.shape[0] != len(documents):
                raise ValueError("Persisted vector matrix does not match document count.")
            if matrix.shape[1] != len(vectorizer.vocabulary_):
                raise ValueError("Persisted vector matrix does not match vocabulary.")
        else:
            if not self.store_path.exists():
                logger.info("No existing local vector store found yet.")
                return None
            started = time.perf_counter()
            with self.store_path.open("rb") as store_file:
                data = pickle.load(store_file)
            read_ms = (time.perf_counter() - started) * 1000
            documents = data["documents"]
            vectorizer = data["vectorizer"]
            matrix = data["matrix"]

        started = time.perf_counter()
        fingerprint = data.get("content_fingerprint") or _content_fingerprint(documents)
        vector_db = LocalVectorDB(
            documents, vectorizer, matrix, data.get("document_name"),
            content_fingerprint=fingerprint,
            source_fingerprint=data.get("source_fingerprint"),
        )
        build_ms = (time.perf_counter() - started) * 1000
        if self.backend == "redis" and revision:
            _process_cache_put(self.redis_key, revision, vector_db)
        logger.info(
            "Vector index loaded [backend=%s] chunks=%d redis_get_or_file_read_ms=%.2f "
            "deserialize_ms=%.2f matrix_rebuild_ms=%.2f local_index_build_ms=%.2f "
            "total_load_ms=%.2f",
            self.backend, len(documents), read_ms, decode_ms, matrix_ms, build_ms,
            (time.perf_counter() - total_started) * 1000,
        )
        return vector_db
