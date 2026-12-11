"""Deterministic, page-aware text chunking for document ingestion."""
import logging
import os
from collections import defaultdict
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class TextSplitterService:
    """Split pages while preserving source metadata and stable chunk IDs."""

    @staticmethod
    def chunk_documents(
        documents: List[Document],
        chunk_size: int = None,
        chunk_overlap: int = None,
    ) -> List[Document]:
        if not documents:
            logger.warning("No documents provided for splitting.")
            return []

        size = chunk_size or int(os.getenv("DEFAULT_CHUNK_SIZE", "1000"))
        overlap = chunk_overlap or int(os.getenv("DEFAULT_CHUNK_OVERLAP", "200"))
        if size <= 0 or overlap < 0 or overlap >= size:
            raise ValueError("chunk_size must be positive and chunk_overlap must be smaller than chunk_size")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            length_function=len,
            is_separator_regex=False,
        )
        split_docs = splitter.split_documents(documents)
        page_indexes = defaultdict(int)
        chunks = []

        for chunk in split_docs:
            metadata = dict(chunk.metadata or {})
            page = int(metadata.get("page_number", metadata.get("page", 1)))
            doc_id = metadata.get("doc_id")
            if not doc_id:
                raise ValueError("Document metadata is missing doc_id")
            page_key = (doc_id, page)
            index = page_indexes[page_key]
            page_indexes[page_key] += 1
            metadata["page_number"] = page
            metadata["chunk_id"] = f"{doc_id}_p{page}_c{index}"
            metadata["source_name"] = metadata.get("source_name", "uploaded.pdf")
            metadata["doc_version"] = metadata.get("doc_version", doc_id)
            chunks.append(Document(page_content=chunk.page_content, metadata=metadata))

        logger.info("Split %d pages into %d stable chunks", len(documents), len(chunks))
        return chunks
