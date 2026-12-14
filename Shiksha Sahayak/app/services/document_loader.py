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
        """Loads and extracts text from a single PDF file for the DocumentLoaderService.

        Parameters:
        - path (str): The path to the PDF file to load.

        Returns:
        - list: A list of SimpleNamespace objects, each containing `page_content` with the extracted text (or empty string if extraction fails) and `metadata` with the source path and page number.

        Raises:
        - FileNotFoundError: If the specified file at `path` does not exist.
        - ImportError: If PyPDF2 cannot be imported.
        """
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
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            docs.append(SimpleNamespace(page_content=text, metadata={"source": path, "page": i}))

        return docs
