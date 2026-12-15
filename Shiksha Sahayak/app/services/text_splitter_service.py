"""Page- and heading-aware document chunking helpers for RAG ingest."""

import logging
import os
import re
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# Prefer semantic boundaries before falling back to smaller line/character splits.
STRUCTURAL_SEPARATORS = [
    "\n#{1,6} ",
    "\n(?=[A-Z][^\n]{2,100}\n)",
    "\n\n",
    "\n",
    ". ",
    " ",
    "",
]


class TextSplitterService:
    """Break documents into chunks without losing page or source metadata."""

    @staticmethod
    def chunk_documents(
        documents: List[Document],
        chunk_size: int = None,
        chunk_overlap: int = None,
    ) -> List[Document]:
        """Split each page independently, preferring heading and paragraph boundaries."""
        if not documents:
            logger.warning("No documents provided for splitting.")
            return []

        final_chunk_size = chunk_size or int(os.getenv("DEFAULT_CHUNK_SIZE", 1000))
        final_overlap = chunk_overlap or int(os.getenv("DEFAULT_CHUNK_OVERLAP", 200))
        if final_chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if final_overlap < 0 or final_overlap >= final_chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=final_chunk_size,
            chunk_overlap=final_overlap,
            length_function=len,
            is_separator_regex=True,
            separators=STRUCTURAL_SEPARATORS,
            keep_separator=True,
        )

        chunked_documents = []
        for document in documents:
            content = str(getattr(document, "page_content", "") or "").strip()
            if not content:
                continue
            # Split one page at a time so a chunk never silently spans page numbers.
            page_chunks = splitter.split_documents([document])
            for chunk in page_chunks:
                chunk.page_content = chunk.page_content.strip()
                if chunk.page_content:
                    chunked_documents.append(chunk)

        logger.info(
            "Split %d source pages into %d page-preserving chunks "
            "(size=%d, overlap=%d).",
            len(documents), len(chunked_documents), final_chunk_size, final_overlap,
        )
        return chunked_documents
