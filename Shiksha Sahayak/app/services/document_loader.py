import logging
import os
from io import BytesIO
from types import SimpleNamespace


logger = logging.getLogger(__name__)


class DocumentLoaderService:
    """Extract text page-by-page, with an optional bounded OCR fallback."""

    @staticmethod
    def load_single_pdf(path: str, ocr_callback=None, max_ocr_pages: int = 0):
        """Load PDF pages and OCR only pages with no selectable text.

        Args:
            path: Uploaded PDF path.
            ocr_callback: Optional callable(image_png_bytes, page_number) -> text.
            max_ocr_pages: Maximum number of empty pages rendered and sent to OCR.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"PDF file not found: {path}")

        try:
            from PyPDF2 import PdfReader
        except Exception as exc:
            raise ImportError(
                "PyPDF2 is required to load PDFs. Install with: pip install PyPDF2"
            ) from exc

        reader = PdfReader(path)
        if not reader.pages:
            raise ValueError("PDF contains no pages.")

        docs = []
        extracted_pages = 0
        ocr_attempted = 0
        ocr_extracted = 0
        ocr_document = None

        for i, page in enumerate(reader.pages, start=1):
            try:
                text = (page.extract_text() or "").strip()
            except Exception as exc:
                logger.warning("Selectable PDF text extraction failed on page %d: %s", i, exc)
                text = ""

            extraction_status = "extracted" if text else "empty"
            if not text and callable(ocr_callback) and ocr_attempted < max(0, int(max_ocr_pages)):
                try:
                    if ocr_document is None:
                        import fitz
                        ocr_document = fitz.open(path)
                    pixmap = ocr_document[i - 1].get_pixmap(
                        matrix=fitz.Matrix(1.5, 1.5), alpha=False
                    )
                    ocr_text = (ocr_callback(pixmap.tobytes("png"), i) or "").strip()
                    ocr_attempted += 1
                    if ocr_text:
                        text = ocr_text
                        extraction_status = "ocr"
                        ocr_extracted += 1
                except Exception as exc:
                    # OCR is an enhancement; a failure must not discard text
                    # extracted successfully from other pages.
                    ocr_attempted += 1
                    logger.warning("OCR rendering failed on PDF page %d: %s", i, exc)

            if text:
                extracted_pages += 1
            docs.append(SimpleNamespace(
                page_content=text,
                metadata={
                    "source": os.path.basename(path),
                    "page": i,
                    "total_pages": len(reader.pages),
                    "extraction_status": extraction_status,
                },
            ))

        if ocr_document is not None:
            ocr_document.close()

        if extracted_pages == 0:
            raise ValueError(
                "No readable text could be extracted from this PDF. "
                "OCR may be disabled, unavailable, or unable to read these pages."
            )

        if extracted_pages < len(reader.pages):
            logger.warning(
                "Partial PDF extraction: %d/%d pages contain text; OCR recovered %d page(s)",
                extracted_pages, len(reader.pages), ocr_extracted,
            )
        return docs
