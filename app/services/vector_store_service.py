"""Qdrant Cloud hybrid vector store using server-side inference only."""
import logging
import uuid
from typing import List

from qdrant_client import QdrantClient, models

from app.config import AppConfig

logger = logging.getLogger(__name__)


class QdrantVectorStoreService:
    """Dense semantic + sparse BM25 retrieval fused with Reciprocal Rank Fusion."""

    def __init__(self, client=None):
        self.config = AppConfig
        self.document_name = None
        self.client = client
        if self.client is None and self.config.QDRANT_URL and self.config.QDRANT_API_KEY:
            self.client = QdrantClient(
                url=self.config.QDRANT_URL,
                api_key=self.config.QDRANT_API_KEY,
                cloud_inference=True,
                timeout=30,
            )

    @property
    def configured(self):
        return self.client is not None

    def _ensure_collection(self, collection_name=None):
        if not self.client:
            raise RuntimeError("Qdrant is not configured. Set QDRANT_URL and QDRANT_API_KEY.")
        name = collection_name or self.config.QDRANT_COLLECTION
        if not self.client.collection_exists(name):
            self.client.create_collection(
                collection_name=name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=384,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(
                        modifier=models.Modifier.IDF
                    )
                },
            )

    def health_check(self) -> bool:
        """Verify live Qdrant connectivity without exposing connection details."""
        if not self.client:
            return False
        try:
            self.client.get_collections()
            return True
        except Exception as exc:
            logger.warning("Qdrant health check failed (%s)", type(exc).__name__)
            return False

    def create_and_save_db(
        self,
        chunks: List,
        collection_name: str = None,
        document_name: str = None,
    ):
        if not chunks:
            raise ValueError("No readable text chunks were supplied.")
        collection = collection_name or self.config.QDRANT_COLLECTION
        self._ensure_collection(collection)
        points = []
        for chunk in chunks:
            text = getattr(chunk, "page_content", "") or ""
            if not text.strip():
                continue
            metadata = dict(getattr(chunk, "metadata", {}) or {})
            chunk_id = metadata.get("chunk_id")
            if not chunk_id:
                raise ValueError("Every chunk must have a deterministic chunk_id.")
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))
            payload = {
                "text": text,
                "doc_id": metadata["doc_id"],
                "chunk_id": chunk_id,
                "source_name": metadata.get("source_name", document_name or "uploaded.pdf"),
                "page_number": int(metadata["page_number"]),
                "doc_version": metadata.get("doc_version", metadata["doc_id"]),
            }
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": models.Document(
                            text=text, model=self.config.QDRANT_DENSE_MODEL
                        ),
                        "bm25": models.Document(
                            text=text, model=self.config.QDRANT_SPARSE_MODEL
                        ),
                    },
                    payload=payload,
                )
            )

        if not points:
            raise ValueError("No readable text was found in this PDF.")
        for start in range(0, len(points), 32):
            self.client.upsert(
                collection_name=collection,
                points=points[start : start + 32],
                wait=True,
            )
        self.document_name = document_name
        logger.info("Upserted %d deterministic chunks to Qdrant", len(points))
        return self

    def load_existing_db(self, collection_name: str = None):
        if not self.client:
            return None
        try:
            self._ensure_collection(collection_name)
            return self
        except Exception as exc:
            logger.warning("Qdrant collection unavailable (%s)", type(exc).__name__)
            return None

    def similarity_search(self, query: str, k: int = 3, min_score: float = None):
        if not self.client or not query or not query.strip():
            return []
        if min_score is None:
            min_score = self.config.RETRIEVAL_SCORE_THRESHOLD
        self._ensure_collection()
        result = self.client.query_points(
            collection_name=self.config.QDRANT_COLLECTION,
            prefetch=[
                models.Prefetch(
                    query=models.Document(
                        text=query, model=self.config.QDRANT_DENSE_MODEL
                    ),
                    using="dense",
                    limit=max(k * 3, 10),
                ),
                models.Prefetch(
                    query=models.Document(
                        text=query, model=self.config.QDRANT_SPARSE_MODEL
                    ),
                    using="bm25",
                    limit=max(k * 3, 10),
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k,
            with_payload=True,
        )
        matches = []
        for point in result.points:
            payload = point.payload or {}
            score = float(point.score or 0.0)
            if score < min_score:
                continue
            matches.append(
                {
                    "chunk_id": payload.get("chunk_id"),
                    "text": payload.get("text", ""),
                    "score": score,
                    "source_name": payload.get("source_name"),
                    "page_number": payload.get("page_number"),
                    "doc_id": payload.get("doc_id"),
                    "doc_version": payload.get("doc_version"),
                }
            )
        return matches


# Keep the old import name working for any external callers during migration.
VectorStoreService = QdrantVectorStoreService
