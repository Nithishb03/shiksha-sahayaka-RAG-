"""Local vector-store helpers for uploaded notes.

This uses TF-IDF retrieval so PDF search works without downloading embedding
models from Hugging Face during app startup.
"""

import logging
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class LocalVectorDB:
    """Small persisted vector database with a Chroma-like search method."""

    def __init__(self, documents, vectorizer, matrix, document_name=None):
        self.documents = documents
        self.vectorizer = vectorizer
        self.matrix = matrix
        self.document_name = document_name

    def similarity_search(self, query: str, k: int = 3, min_score: float = 0.05):
        """Performs a similarity search over the documents in the LocalVectorDB instance by comparing the TF-IDF vector of a query against the document matrix.

        Parameters:
        - query (str): The search string to compare against the stored documents.
        - k (int, optional): The maximum number of top matching documents to return. Defaults to 3.
        - min_score (float, optional): The minimum cosine similarity score threshold required for a document to be included. Defaults to 0.05.

        Returns:
        - list: A list of SimpleNamespace objects for documents meeting the threshold, ordered by descending similarity score. Each object contains page_content and metadata updated with the similarity score. Returns an empty list if there are no stored documents or if no document scores exceed min_score.

        Side Effects:
        - None.
        """
        if not self.documents:
            return []

        query_vector = self.vectorizer.transform([query])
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
