"""PDF extraction that preserves stable document and page metadata."""
import hashlib
import os

from langchain_core.documents import Document
from werkzeug.utils import secure_filename


class DocumentLoaderService:
    """Extract PDF pages and attach content-derived document identifiers."""

    @staticmethod
    def load_single_pdf(path: str, source_name: str = None):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"PDF file not found: {path}")

        from PyPDF2 import PdfReader

        with open(path, "rb") as pdf_file:
            content_hash = hashlib.sha256(pdf_file.read()).hexdigest()

        source_name = secure_filename(source_name or os.path.basename(path)) or "uploaded.pdf"
        reader = PdfReader(path)
        documents = []
        for page_index, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "doc_id": content_hash,
                        "doc_version": content_hash,
                        "source_name": source_name,
                        "page_number": page_index,
                    },
                )
            )
        return documents
