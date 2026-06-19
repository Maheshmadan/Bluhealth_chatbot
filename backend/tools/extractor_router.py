# Routes PDF extraction to native text or OCR based on document type

import logging
from typing import Any, Dict, List, Literal, Optional, Tuple

from tools.ocr_pipeline import OCRPipeline, resolve_ocr_engine
from tools.pdf_extractor import PDFExtractor
from tools.pdf_text_utils import build_full_text, parse_tables_from_text

logger = logging.getLogger(__name__)

PdfType = Literal["text", "scanned", "mixed"]


class ExtractorRouter:
    """Single entry point for PDF extraction — detects type and delegates to OCRPipeline or native extract."""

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
        self._pdf_type: PdfType = "scanned"

    @staticmethod
    def detect_pdf_type(pdf_path: str) -> Tuple[PdfType, List[Dict[str, Any]]]:
        page_infos = PDFExtractor.probe_pages(pdf_path)
        if not page_infos:
            return "scanned", []

        text_pages = sum(1 for p in page_infos if p["has_native_text"])
        total = len(page_infos)

        if text_pages == total:
            return "text", page_infos
        if text_pages == 0:
            return "scanned", page_infos
        return "mixed", page_infos

    def extract(self) -> Dict[str, Any]:
        self._pdf_type, _page_infos = self.detect_pdf_type(self.pdf_path)
        logger.info("PDF type detected: %s", self._pdf_type)

        if self._pdf_type == "text":
            raw = PDFExtractor(
                self.pdf_path,
                ocr_enabled=False,
                parse_tables=self.parse_tables,
                max_tables=self.max_tables,
            ).extract()
            raw["ocr_engine"] = ""
            raw["ocr_pages"] = 0
        else:
            raw = OCRPipeline(
                self.pdf_path,
                dpi=self.dpi,
                ocr_engine=self.ocr_engine,
                parse_tables=self.parse_tables,
                max_tables=self.max_tables,
            ).extract()

        raw["pdf_type"] = self._pdf_type
        raw["metadata"] = PDFExtractor(self.pdf_path).read_metadata(self._pdf_type)
        if self.parse_tables and not raw.get("tables"):
            raw["tables"] = parse_tables_from_text(
                raw.get("full_text", ""),
                max_tables=self.max_tables,
            )
        if not raw.get("full_text"):
            raw["full_text"] = build_full_text(raw.get("pages") or [])
        return raw
