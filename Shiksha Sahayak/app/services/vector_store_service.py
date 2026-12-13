"""Local vector-store helpers for uploaded notes.

This uses TF-IDF retrieval so PDF search works without downloading embedding
models from Hugging Face during app startup.
"""

import logging
import os
import pickle
import threading
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class LocalVectorDB:
    """Small persisted vector database with a Chroma-like search method."""

    def __init__(
        self,
        documents,
        vectorizer,
        matrix,
        document_name=None,
        query_cache_size=None,
    ):
        self.documents = documents
        self.vectorizer = vectorizer
        self.matrix = matrix
        self.document_name = document_name
        configured_size = (
            os.getenv("QUERY_VECTOR_CACHE_SIZE", "256")
            if query_cache_size is None
            else query_cache_size
        )
        self.query_cache_size = max(0, int(configured_size))
        self._query_vector_cache = OrderedDict()
        self._query_cache_lock = threading.Lock()

    def _get_query_vector(self, query: str):
        """Transform a query once and reuse its vector for repeated searches.

        The cache is bounded per LocalVectorDB instance. Setting
        QUERY_VECTOR_CACHE_SIZE=0 disables it. Cached vectors are process-local
        and are never persisted, so the stored index format remains unchanged.
        """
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

    def similarity_search(self, query: str, k: int = 3, min_score: float = 0.05):
        """Return the top matching documents using cosine similarity."""
        if not self.documents:
            return []

        query_vector = self._get_query_vector(query)
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        ranked_indexes = scores.argsort()[::-1][:k]

        results = []
        for index in ranked_indexes:
            if scores[index] <= min_score:
                continue
            doc = self.documents[index]
            results.append(
                SimpleNamespace(
                    page_content=doc["page_content"],
                    metadata={**doc.get("metadata", {}), "score": float(scores[index])},
                )
            )
        return results


class VectorStoreService:
    """Converts document chunks into local TF-IDF vectors and stores them."""

    def __init__(self):
        self.persist_directory = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
        self.store_path = Path(self.persist_directory) / "tfidf_store.pkl"

    def clear_store(self) -> None:
        """Remove the persisted store so stale document context cannot be reused."""
        if self.store_path.exists():
            self.store_path.unlink()

    def create_and_save_db(
        self,
        chunks: List,
        collection_name: str = "shiksha_notes",
        document_name: str = None,
    ):
        """Vectorize chunks and persist them to disk."""
        if not chunks:
            self.clear_store()
            logger.warning("No chunks provided to vectorize.")
            return None

        documents = [
            {
                "page_content": getattr(chunk, "page_content", ""),
                "metadata": getattr(chunk, "metadata", {}),
            }
            for chunk in chunks
            if getattr(chunk, "page_content", "").strip()
        ]
        if not documents:
            self.clear_store()
            logger.warning("No text found in uploaded document.")
            return None

        self.clear_store()
        texts = [doc["page_content"] for doc in documents]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(texts)
        vector_db = LocalVectorDB(documents, vectorizer, matrix, document_name)

        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        with self.store_path.open("wb") as store_file:
            pickle.dump(
                {
                    "documents": documents,
                    "vectorizer": vectorizer,
                    "matrix": matrix,
                    "collection_name": collection_name,
                    "document_name": document_name,
                },
                store_file,
            )

        logger.info("Saved %d chunks to local vector store.", len(documents))
        logger.info("Active document set to %s", document_name)
        return vector_db

    def load_existing_db(self, collection_name: str = "shiksha_notes"):
        """Load an existing local vector database, if one has been created."""
        if not self.store_path.exists():
            logger.info("No existing local vector store found yet.")
            return None

        with self.store_path.open("rb") as store_file:
            data = pickle.load(store_file)

        return LocalVectorDB(
            data["documents"],
            data["vectorizer"],
            data["matrix"],
            data.get("document_name"),
        )
