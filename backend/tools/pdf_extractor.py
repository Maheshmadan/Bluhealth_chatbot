"""
PDF Extractor Module with OCR Support
Delegates to OCRPipeline for hybrid native-text + per-page OCR extraction.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from tools.ocr_pipeline import OCRPipeline, resolve_ocr_engine
from tools.pdf_text_utils import has_meaningful_text

logger = logging.getLogger(__name__)


class PDFExtractor:
    """Extracts content from PDF files with OCR support for scanned documents"""

    def __init__(
        self,
        pdf_path: str,
        ocr_enabled: bool = True,
        parse_tables: bool = True,
        max_tables: int = 15,
        ocr_engine: Optional[str] = None,
    ):
        self.pdf_path = pdf_path
        self.ocr_enabled = ocr_enabled
        self.parse_tables = parse_tables
        self.max_tables = max_tables
        self.ocr_engine = ocr_engine
        self.content: Dict[str, Any] = {
            "pages": [],
            "full_text": "",
            "tables": [],
            "images": [],
            "metadata": {},
            "is_scanned": False,
        }

    @staticmethod
    def probe_pages(pdf_path: str) -> List[Dict[str, Any]]:
        try:
            import fitz
            infos = []
            doc = fitz.open(pdf_path)
            for i in range(len(doc)):
                text = (doc.load_page(i).get_text() or "").strip()
                infos.append({
                    "page_number": i + 1,
                    "native_text": text,
                    "has_native_text": has_meaningful_text(text),
                })
            doc.close()
            return infos
        except Exception as e:
            print(f"  - PyMuPDF probe warning: {e}")

        import PyPDF2

        infos = []
        try:
            with open(pdf_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for num, page in enumerate(reader.pages, 1):
                    try:
                        text = (page.extract_text() or "").strip()
                    except Exception:
                        text = ""
                    infos.append({
                        "page_number": num,
                        "native_text": text,
                        "has_native_text": has_meaningful_text(text),
                    })
        except Exception as e:
            print(f"  - PDF probe warning: {e}")
        return infos

    def read_metadata(self, pdf_type: str = "text") -> Dict[str, Any]:
        try:
            import fitz
            doc = fitz.open(self.pdf_path)
            meta = doc.metadata or {}
            out = {
                "pages": len(doc),
                "title": str(meta.get("title") or ""),
                "author": str(meta.get("author") or ""),
                "encrypted": doc.is_encrypted,
                "pdf_type": pdf_type,
            }
            doc.close()
            return out
        except Exception:
            pass
        try:
            import PyPDF2
            with open(self.pdf_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                info = reader.metadata or {}
                return {
                    "pages": len(reader.pages),
                    "title": str(info.get("/Title", "") or ""),
                    "author": str(info.get("/Author", "") or ""),
                    "encrypted": reader.is_encrypted,
                    "pdf_type": pdf_type,
                }
        except Exception:
            return {"pages": 0, "pdf_type": pdf_type}

    def extract(self) -> Dict:
        """Main extraction method using unified OCR pipeline."""
        logger.info("Extracting content from PDF...")

        if self.ocr_enabled:
            pipeline = OCRPipeline(
                self.pdf_path,
                ocr_engine=self.ocr_engine,
                parse_tables=self.parse_tables,
                max_tables=self.max_tables,
            )
            raw = pipeline.extract()
        else:
            raw = self._extract_native_only()

        self.content["full_text"] = raw.get("full_text", "")
        self.content["is_scanned"] = raw.get("is_scanned", False)
        self.content["ocr_pages"] = raw.get("ocr_pages", 0)
        self.content["ocr_engine"] = raw.get("ocr_engine", "")
        self.content["tables"] = raw.get("tables", [])[: self.max_tables]
        self.content["metadata"] = raw.get("metadata", {})
        self.content["pages"] = [
            {
                "page": p.get("page_number", i + 1),
                "page_number": p.get("page_number", i + 1),
                "text": p.get("text", ""),
                "extraction_method": p.get("extraction_method", "native"),
            }
            for i, p in enumerate(raw.get("pages", []))
        ]

        logger.info("Extracted %s pages", len(self.content['pages']))
        logger.info("Extracted %s tables", len(self.content['tables']))
        logger.info("Is scanned: %s", self.content['is_scanned'])
        if raw.get("ocr_pages"):
            logger.info("OCR pages: %s", raw['ocr_pages'])

        return self.content

    def _extract_native_only(self) -> Dict[str, Any]:
        """Native text only (no OCR) for speed when user disables OCR."""
        import PyPDF2

        pages = []
        parts = []
        with open(self.pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page_num, page in enumerate(reader.pages, 1):
                text = (page.extract_text() or "").strip()
                pages.append({"page_number": page_num, "text": text, "extraction_method": "native"})
                parts.append(f"=== Page {page_num} ===\n{text}")
        return {
            "pages": pages,
            "full_text": "\n".join(parts),
            "tables": [],
            "metadata": {"pages": len(pages)},
            "is_scanned": False,
        }

    def save_extracted_content(self, output_path: str):
        """Save extracted content to JSON"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.content, f, indent=2, ensure_ascii=False)
        print(f"Extracted content saved to: {output_path}")


def extract_pdf_content(pdf_path: str, ocr_enabled: bool = True) -> Dict:
    """Main function to extract PDF content"""
    try:
        import config  # noqa: F401 — ensure .env (OCR_ENGINE, OPENAI_API_KEY) is loaded
    except ImportError:
        pass
    extractor = PDFExtractor(pdf_path, ocr_enabled)
    return extractor.extract()