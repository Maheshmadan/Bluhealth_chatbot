# PDF text extraction agent (non-LLM)

import re
from typing import Any, Dict, List, Tuple

from agents.base import BaseAgent
from tools.extractor_router import ExtractorRouter
from tools.pdf_extractor import PDFExtractor


class PDFContentExtractionAgent(BaseAgent):

    name = "PDFContentExtractionAgent"

    def _execute(self, input_data: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        pdf_path = input_data["pdf_path"]
        enable_ocr = input_data.get("enable_ocr", True)

        parse_tables = input_data.get("parse_tables", True)
        if enable_ocr:
            router = ExtractorRouter(
                pdf_path,
                ocr_engine=input_data.get("ocr_engine"),
                parse_tables=parse_tables,
                max_tables=15,
            )
            raw = router.extract()
        else:
            raw = PDFExtractor(
                pdf_path,
                parse_tables=parse_tables,
                max_tables=15,
            ).extract()

        pages = []
        for page in raw.get("pages", []):
            pages.append({
                "page_number": page.get("page", 0),
                "text": page.get("text", ""),
                "extraction_method": page.get("extraction_method", "native"),
            })

        if not pages and raw.get("full_text"):
            chunks = re.split(r"(?=== Page \d+ ===)", raw["full_text"])
            page_num = 1
            for chunk in chunks:
                if chunk.strip():
                    pages.append({"page_number": page_num, "text": chunk.strip()})
                    page_num = page_num + 1

        sections = self._detect_sections(raw.get("full_text", ""))
        headers = self._detect_headers(raw.get("full_text", ""))
        lists = self._detect_lists(raw.get("full_text", ""))

        tables = raw.get("tables", [])
        if len(tables) > 50:
            tables = tables[:50]

        output = {
            "pages": pages,
            "tables": tables,
            "sections": sections,
            "headers": headers,
            "footers": [],
            "lists": lists,
            "captions": [],
            "metadata": raw.get("metadata", {}),
            "full_text": raw.get("full_text", ""),
            "is_scanned": raw.get("is_scanned", False),
            "ocr_pages": raw.get("ocr_pages", 0),
            "ocr_engine": raw.get("ocr_engine", ""),
            "source_file": pdf_path,
        }
        return output, 0

    def _detect_sections(self, text: str) -> List[Dict[str, Any]]:
        sections = []
        lines = text.splitlines()
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            if len(stripped) > 120:
                continue
            if re.match(r"^\d+\.\s+", stripped):
                sections.append({"title": stripped, "line": i, "type": "numbered"})
            elif stripped.isupper() and len(stripped) > 5:
                sections.append({"title": stripped, "line": i, "type": "header"})
            elif re.match(r"^[A-Z][A-Za-z\s/&]+:$", stripped):
                sections.append({"title": stripped, "line": i, "type": "labeled"})
        if len(sections) > 40:
            sections = sections[:40]
        return sections

    def _detect_headers(self, text: str) -> List[str]:
        lines = text.splitlines()[:15]
        out = []
        for ln in lines:
            s = ln.strip()
            if s and len(s) < 100:
                out.append(s)
            if len(out) >= 5:
                break
        return out

    def _detect_lists(self, text: str) -> List[str]:
        items = []
        for line in text.splitlines():
            st = line.strip()
            if re.match(r"^[\-\*\u2022]\s+", st):
                items.append(st)
            elif re.match(r"^\d+[\.\)]\s+", st):
                items.append(st)
            if len(items) >= 30:
                break
        return items
