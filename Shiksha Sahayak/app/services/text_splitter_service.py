"""Document chunking helpers for RAG ingest."""

import logging
import os
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class TextSplitterService:
    """Breaks uploaded documents into chunks for vector search."""

    @staticmethod
    def chunk_documents(
        documents: List[Document],
        chunk_size: int = None,
        chunk_overlap: int = None,
    ) -> List[Document]:
        if not documents:
            logger.warning("No documents provided for splitting.")
            return []

        final_chunk_size = chunk_size or int(os.getenv("DEFAULT_CHUNK_SIZE", 1000))
        final_overlap = chunk_overlap or int(os.getenv("DEFAULT_CHUNK_OVERLAP", 200))

        logger.info(
            "Splitting %d pages (size=%d, overlap=%d)",
            len(documents),
            final_chunk_size,
            final_overlap,
        )

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=final_chunk_size,
            chunk_overlap=final_overlap,
            length_function=len,
            is_separator_regex=False,
        )

        chunked_documents = text_splitter.split_documents(documents)
        logger.info("Successfully split into %d chunks.", len(chunked_documents))
        return chunked_documents
