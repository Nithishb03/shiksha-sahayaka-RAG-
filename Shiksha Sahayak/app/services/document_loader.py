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
        if not reader.pages:
            raise ValueError("PDF contains no pages.")

        docs = []
        extracted_pages = 0
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = (page.extract_text() or "").strip()
            except Exception:
                text = ""
            if text:
                extracted_pages += 1
            docs.append(SimpleNamespace(
                page_content=text,
                metadata={
                    "source": os.path.basename(path),
                    "page": i,
                    "total_pages": len(reader.pages),
                    "extraction_status": "extracted" if text else "empty",
                },
            ))

        if extracted_pages == 0:
            raise ValueError(
                "No selectable text could be extracted from this PDF. "
                "It may be scanned or protected; OCR is required."
            )

        if extracted_pages < len(reader.pages):
            import logging
            logging.getLogger(__name__).warning(
                "Partial PDF extraction: %d/%d pages contain text",
                extracted_pages, len(reader.pages),
            )
        return docs
