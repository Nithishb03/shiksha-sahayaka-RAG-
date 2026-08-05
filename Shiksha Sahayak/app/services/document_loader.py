import os
from types import SimpleNamespace


class DocumentLoaderService:
    """Minimal document loader service used by tests.

    This implementation attempts to use PyPDF2 to extract text from PDF pages
    and returns a list of simple objects with `page_content` and `metadata`.
    If PyPDF2 is not installed, it raises an ImportError with instructions.
    """

    @staticmethod
    def load_single_pdf(path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"PDF file not found: {path}")

        try:
            from PyPDF2 import PdfReader
        except Exception:
            raise ImportError(
                "PyPDF2 is required to load PDFs. Install with: pip install PyPDF2"
            )

        reader = PdfReader(path)
        docs = []
        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            docs.append(SimpleNamespace(page_content=text, metadata={"source": path, "page": i}))

        return docs
