# Shared PDF text helpers (no OCR)

import re
from typing import Any, Dict, List


def is_garbled_encoding(text: str) -> bool:
    if not text or len(text.strip()) < 20:
        return False

    sample = text[:8000]
    length = len(sample)

    pua = sum(1 for c in sample if "\uf000" <= c <= "\uf0ff")
    if pua / max(length, 1) > 0.12:
        return True

    wide_pua = sum(1 for c in sample if "\ue000" <= c <= "\uf8ff")
    if wide_pua / max(length, 1) > 0.18:
        return True

    readable_words = len(re.findall(r"[A-Za-z]{4,}", sample))
    if length > 300 and readable_words < 8:
        return True
    return False


def has_meaningful_text(text: str, min_chars: int = 40) -> bool:
    if is_garbled_encoding(text):
        return False
    if not text or len(text.strip()) < min_chars:
        return False
    alpha = sum(1 for c in text if c.isalnum() and c.isascii())
    return alpha >= min_chars * 0.25


def build_full_text(pages: List[Dict[str, Any]]) -> str:
    parts = []
    for page in pages:
        text = page.get("text") or ""
        if text:
            page_num = page.get("page_number", page.get("page", "?"))
            parts.append(f"=== Page {page_num} ===\n{text}")
    return "\n".join(parts)


def page_result(page_num: int, text: str, method: str) -> Dict[str, Any]:
    return {
        "page_number": page_num,
        "page": page_num,
        "text": text,
        "extraction_method": method,
        "char_count": len(text),
    }


def parse_tables_from_text(full_text: str, max_tables: int = 50) -> List[Dict[str, Any]]:
    tables: List[Dict[str, Any]] = []
    for page_idx, block in enumerate(full_text.split("=== Page")):
        if not block.strip():
            continue
        lines = block.strip().split("\n")
        current: List[List[str]] = []
        for line in lines:
            is_table_line = "|" in line or "\t" in line or _looks_like_table_row(line)
            if is_table_line:
                cells = _split_row(line)
                if cells:
                    current.append(cells)
            elif current:
                tables.append({"page": page_idx, "data": current})
                current = []
                if len(tables) >= max_tables:
                    return tables
        if current:
            tables.append({"page": page_idx, "data": current})
    return tables


def _looks_like_table_row(line: str) -> bool:
    return line.count("  ") >= 2 and len(line) > 25


def _split_row(line: str) -> List[str]:
    if "|" in line:
        return [c.strip() for c in line.split("|") if c.strip()]
    if "\t" in line:
        return [c.strip() for c in line.split("\t") if c.strip()]
    parts = re.split(r"\s{2,}", line.strip())
    return [p.strip() for p in parts if p.strip()]
