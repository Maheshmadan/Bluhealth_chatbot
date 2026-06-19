"""
Unified OCR pipeline for medical PDFs.
Detects selectable text per page; applies OCR only where needed.
Supports Tesseract, OpenAI Vision, and optional Azure Document Intelligence.
"""

import logging
import os
from io import BytesIO
from typing import Any, Dict, List, Optional

import PyPDF2
from PIL import Image

from tools.pdf_text_utils import has_meaningful_text, is_garbled_encoding, parse_tables_from_text

logger = logging.getLogger(__name__)

try:
    import fitz  # PyMuPDF — primary PDF page renderer for OCR (Windows-friendly)
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

try:
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    pytesseract = None  # type: ignore[assignment]
    TESSERACT_AVAILABLE = False


def _tesseract_binary_available() -> bool:
    """True only when the Tesseract executable is installed, not just the Python wrapper."""
    if not TESSERACT_AVAILABLE or pytesseract is None:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def resolve_ocr_engine(preferred: Optional[str] = None) -> str:
    """Pick the best available OCR engine (vision when Tesseract binary is missing)."""
    engine = (preferred or os.getenv("OCR_ENGINE", "")).strip().lower()
    if engine == "azure":
        if os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT") and os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY"):
            return "azure"
        logger.warning("OCR_ENGINE=azure requested but Azure credentials are not configured; using vision")
    if engine == "tesseract" and _tesseract_binary_available():
        return "tesseract"
    if engine == "vision" or (not engine and os.getenv("OPENAI_API_KEY")):
        return "vision"
    if _tesseract_binary_available():
        return "tesseract"
    if os.getenv("OPENAI_API_KEY"):
        return "vision"
    return "tesseract"


class OCRPipeline:
    """Page-aware extraction with hybrid text/OCR and medical structure preservation."""

    def __init__(
        self,
        pdf_path: str,
        dpi: int = 300,
        ocr_engine: Optional[str] = None,
        parse_tables: bool = True,
        max_tables: int = 50,
    ):
        self.pdf_path = pdf_path
        self.dpi = dpi
        self.ocr_engine = resolve_ocr_engine(ocr_engine)
        self.parse_tables = parse_tables
        self.max_tables = max_tables

    def extract(self) -> Dict[str, Any]:
        page_results = self._extract_pages()
        full_text = "\n".join(
            f"=== Page {p['page_number']} ===\n{p['text']}"
            for p in page_results
            if p.get("text")
        )
        tables = (
            parse_tables_from_text(full_text, max_tables=self.max_tables)
            if self.parse_tables
            else []
        )
        metadata = self._read_metadata()

        scanned_count = sum(1 for p in page_results if p.get("extraction_method") == "ocr")
        return {
            "pages": page_results,
            "full_text": full_text,
            "tables": tables,
            "metadata": metadata,
            "is_scanned": scanned_count > len(page_results) // 2,
            "ocr_pages": scanned_count,
            "ocr_engine": self.ocr_engine,
            "total_pages": len(page_results),
            "source_file": self.pdf_path,
        }

    def _extract_pages(self) -> List[Dict[str, Any]]:
        pages: List[Dict[str, Any]] = []
        images_by_page: Dict[int, Image.Image] = {}

        if PYMUPDF_AVAILABLE:
            images_by_page = self._render_pages_pymupdf()

        if not images_by_page and PDF2IMAGE_AVAILABLE:
            try:
                images = convert_from_path(self.pdf_path, dpi=self.dpi)
                images_by_page = {i + 1: img for i, img in enumerate(images)}
            except Exception as e:
                logger.warning("pdf2image warning: %s", e)

        with open(self.pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page_num, page in enumerate(reader.pages, 1):
                native_text = ""
                try:
                    native_text = (page.extract_text() or "").strip()
                except Exception:
                    pass

                method = "native"
                text = native_text

                if not has_meaningful_text(native_text) or is_garbled_encoding(native_text):
                    method = "ocr"
                    if page_num in images_by_page:
                        text = self._ocr_image(images_by_page[page_num], page_num)
                    else:
                        text = native_text or "[Scanned content — OCR unavailable; install pymupdf or set OPENAI_API_KEY]"

                pages.append({
                    "page_number": page_num,
                    "page": page_num,
                    "text": text,
                    "extraction_method": method,
                    "char_count": len(text),
                })

        return pages

    # Backward-compatible alias used by bluhealth_service heuristics.
    is_garbled_encoding = staticmethod(is_garbled_encoding)

    def _render_pages_pymupdf(self) -> Dict[int, Image.Image]:
        """Render PDF pages via PyMuPDF when poppler/pdf2image is unavailable."""
        images: Dict[int, Image.Image] = {}
        try:
            doc = fitz.open(self.pdf_path)
            zoom = self.dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)
            for i in range(len(doc)):
                page = doc.load_page(i)
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                images[i + 1] = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            doc.close()
            logger.info("Rendered %s pages via PyMuPDF", len(images))
        except Exception as e:
            logger.warning("PyMuPDF render warning: %s", e)
        return images

    def _ocr_image(self, image: Image.Image, page_num: int) -> str:
        engine = self.ocr_engine

        if engine == "vision" and os.getenv("OPENAI_API_KEY"):
            try:
                return self._ocr_openai_vision(image, page_num)
            except Exception as e:
                logger.warning("Vision OCR failed page %s: %s", page_num, e)

        if engine == "azure" and os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT"):
            try:
                return self._ocr_azure(image, page_num)
            except Exception as e:
                logger.warning("Azure OCR failed page %s: %s", page_num, e)

        if _tesseract_binary_available():
            try:
                config = "--psm 1 -c preserve_interword_spaces=1"
                return pytesseract.image_to_string(image, config=config)
            except Exception as e:
                logger.warning("Tesseract OCR failed page %s: %s", page_num, e)

        if os.getenv("OPENAI_API_KEY"):
            try:
                logger.info("Falling back to Vision OCR for page %s", page_num)
                return self._ocr_openai_vision(image, page_num)
            except Exception as e:
                logger.warning("Vision OCR fallback failed page %s: %s", page_num, e)

        return "[OCR engine not available — install Tesseract or set OPENAI_API_KEY for vision OCR]"

    def _ocr_openai_vision(self, image: Image.Image, page_num: int) -> str:
        import base64
        from openai import OpenAI

        buf = BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        model = os.getenv("OCR_VISION_MODEL", "gpt-4o")
        response = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Extract ALL text from this medical/lab document page exactly as printed. "
                            "Preserve layout: patient name, age, gender, lab numbers, dates, test names, "
                            "results, units, reference ranges, headers, and tables. "
                            "Output plain text only — no commentary or markdown fences."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
                ],
            }],
            max_tokens=4096,
        )
        return (response.choices[0].message.content or "").strip()

    def _ocr_azure(self, image: Image.Image, page_num: int) -> str:
        raise NotImplementedError("Set AZURE_DOCUMENT_INTELLIGENCE_KEY and install azure-ai-formrecognizer")

    def _read_metadata(self) -> Dict[str, Any]:
        try:
            with open(self.pdf_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                info = reader.metadata or {}
                return {
                    "pages": len(reader.pages),
                    "title": str(info.get("/Title", "") or ""),
                    "author": str(info.get("/Author", "") or ""),
                    "encrypted": reader.is_encrypted,
                }
        except Exception:
            return {"pages": 0}


def extract_with_ocr(
    pdf_path: str,
    ocr_engine: Optional[str] = None,
    parse_tables: bool = True,
) -> Dict[str, Any]:
    return OCRPipeline(pdf_path, ocr_engine=ocr_engine, parse_tables=parse_tables).extract()
