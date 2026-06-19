"""Strip internal extraction placeholders from user-facing chat and report output."""

import copy
import re
from typing import Any, Dict, List, Optional, Tuple, Union

# Internal agent values — must never appear in user-facing text.
PLACEHOLDER_STRINGS = frozenset({
    "not found",
    "insufficient evidence",
    "unable to determine from document",
    "unable to determine",
    "missing information",
    "unknown",
    "n/a",
    "na",
    "null",
    "none",
    "not available",
    "not available in source document",
    "not found in document",
    "not found in document.",
    "-",
    "—",
    "?",
    "undefined",
    "nil",
})

PLACEHOLDER_RE = re.compile(
    r"^\s*(?:not\s+found|insufficient\s+evidence|missing\s+information|"
    r"unable\s+to\s+determine(?:\s+from\s+document)?|unknown|n/a|null|none)\s*\.?\s*$",
    re.I,
)

FIELD_LINE_RE = re.compile(
    r"^[\w\s/\-()]+:\s*(?:Insufficient Evidence|Not Found|Missing Information|"
    r"Unable to Determine(?: from Document)?|Unknown|N/A|null|None)\s*\.?\s*$",
    re.I,
)

MARKDOWN_FIELD_RE = re.compile(
    r"^\*\*([^*]+?)(?::\*\*|\*\*:)\s*(.*)$",
)

BULLET_RE = re.compile(r"^[-*•]\s+(.+)$")

BULLET_FIELD_RE = re.compile(
    r"^[-*•]\s+\*\*([^*]+?)(?::\*\*|\*\*:)\s*(.*)$",
)

TABLE_ROW_RE = re.compile(r"^\|(.+)\|$")

METADATA_KEYS = frozenset({
    "page", "chunk_id", "evidence_quote", "quote", "record_id", "table",
})

# Internal RAG / retrieval markers — must never appear in user-facing chat.
_RETRIEVAL_METADATA_PATTERNS = [
    re.compile(r"\(chunk_id=[^)\s]+(?:\s+page=\d+)?\)", re.I),
    re.compile(r"\[chunk_id=[^\]]+\]", re.I),
    re.compile(r"\bchunk_id=[A-Za-z0-9_\-]+\b", re.I),
    re.compile(r"\(page=\d+\)", re.I),
    re.compile(r"\bpage=\d+\b", re.I),
    re.compile(r"\[p\.\s*\d+\]", re.I),
    re.compile(r"\(p\.\s*\d+\)", re.I),
    re.compile(r"\bfile_key=[A-Za-z0-9_\-]+\b", re.I),
    re.compile(r"\bdocument_id=[0-9a-f\-]{36}\b", re.I),
    re.compile(r"\bvector_id=\S+\b", re.I),
    re.compile(r"\bsource_id=\S+\b", re.I),
    re.compile(r"\bembedding_id=\S+\b", re.I),
]

MEANINGFUL_KEYS = (
    "name", "title", "content", "event", "claim", "risk", "description",
    "role_or_description", "patient_name", "text", "item", "investigation",
    "key_finding", "significance", "amount", "category", "document_overview",
    "clinical_assessment", "prognosis", "most_significant_finding", "background",
    "central_management_tension", "age_sex", "review_date", "date",
)


def is_placeholder(value: Any) -> bool:
    """True when a value is an internal missing-data marker."""
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return False
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return True
        lowered = text.lower()
        if lowered in PLACEHOLDER_STRINGS:
            return True
        if PLACEHOLDER_RE.match(text):
            return True
    return False


def clean_string(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None if is_placeholder(value) else str(value)
    text = value.strip()
    if is_placeholder(text):
        return None
    return text


def _dict_has_meaningful_content(item: Dict[str, Any]) -> bool:
    for key in MEANINGFUL_KEYS:
        if key in item and not is_placeholder(item.get(key)):
            return True
    for key, val in item.items():
        if key in METADATA_KEYS:
            continue
        if isinstance(val, str) and not is_placeholder(val):
            return True
    return False


def _clean_dict(node: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}
    for key, value in node.items():
        if key == "missing_information":
            continue
        if isinstance(value, dict):
            nested = _clean_dict(value)
            if nested:
                cleaned[key] = nested
        elif isinstance(value, list):
            nested_list = _clean_list(value)
            if nested_list:
                cleaned[key] = nested_list
        elif isinstance(value, str):
            text = clean_string(value)
            if text is not None:
                cleaned[key] = text
        elif not is_placeholder(value):
            cleaned[key] = value
    return cleaned


def _clean_list(items: List[Any]) -> List[Any]:
    cleaned: List[Any] = []
    for item in items:
        if isinstance(item, dict):
            if not _dict_has_meaningful_content(item):
                continue
            nested = _clean_dict(item)
            if nested and _dict_has_meaningful_content(nested):
                cleaned.append(nested)
        elif isinstance(item, str):
            text = clean_string(item)
            if text is not None:
                cleaned.append(text)
        elif not is_placeholder(item):
            cleaned.append(item)
    return cleaned


def clean_report_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Remove placeholder fields from structured report JSON before formatting."""
    if not isinstance(data, dict):
        return {}
    return _clean_dict(copy.deepcopy(data))


def _format_optional_field(label: str, value: Any) -> Optional[str]:
    text = clean_string(value) if isinstance(value, str) else None
    if text is None and not is_placeholder(value) and value not in (None, ""):
        text = str(value).strip()
    if not text or is_placeholder(text):
        return None
    return f"**{label}:** {text}"


def _table_row_meaningful(cells: List[str]) -> bool:
    return any(not is_placeholder(c.strip()) for c in cells if c.strip())


def table_row_is_meaningful(cells: List[str]) -> bool:
    return _table_row_meaningful(cells)


def _line_has_meaningful_content(stripped: str) -> bool:
    """True when a markdown line carries user-visible content."""
    if not stripped:
        return False
    if is_placeholder(stripped):
        return False
    if FIELD_LINE_RE.match(stripped):
        return False

    md_field = MARKDOWN_FIELD_RE.match(stripped)
    if md_field and is_placeholder(md_field.group(2)):
        return False

    bullet_field = BULLET_FIELD_RE.match(stripped)
    if bullet_field and is_placeholder(bullet_field.group(2)):
        return False

    bullet = BULLET_RE.match(stripped)
    if bullet:
        body = bullet.group(1).strip()
        if is_placeholder(body):
            return False
        nested_field = MARKDOWN_FIELD_RE.match(body)
        if nested_field and is_placeholder(nested_field.group(2)):
            return False

    if TABLE_ROW_RE.match(stripped):
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if not cells or not _table_row_meaningful(cells):
            return False

    lowered = stripped.lower()
    if lowered in ("## missing information", "### missing information"):
        return False

    return True


def _remove_empty_markdown_sections(text: str) -> str:
    lines = text.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        heading = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
        if heading:
            level = len(heading.group(1))
            j = i + 1
            has_body = False
            while j < len(lines):
                nxt = lines[j].strip()
                if not nxt:
                    j += 1
                    continue
                nxt_heading = re.match(r"^(#{1,3})\s+", nxt)
                if nxt_heading and len(nxt_heading.group(1)) <= level:
                    break
                if _line_has_meaningful_content(nxt):
                    has_body = True
                    break
                j += 1
            if has_body:
                out.append(line)
            i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def clean_chunk_metadata(text: str) -> str:
    """Remove internal retrieval headers from chunk text before LLM or user display."""
    if not text:
        return text or ""
    cleaned = text
    for pattern in _RETRIEVAL_METADATA_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def strip_retrieval_metadata(text: str) -> str:
    """Final safety pass — strip RAG citations and internal IDs from user-visible answers."""
    if not text:
        return text or ""
    cleaned = clean_chunk_metadata(text)
    # Remove orphaned punctuation left after citation removal
    cleaned = re.sub(r"\s+([,.;])", r"\1", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\[\s*\]", "", cleaned)
    return cleaned.strip()


def sanitize_user_facing_text(text: str) -> str:
    """
    Final pass on chat/markdown shown to users.
    Removes placeholder lines, empty sections, and retrieval metadata.
    """
    if not text or not text.strip():
        return text or ""

    text = strip_retrieval_metadata(text)
    text = text.replace("Not Found in document.", "I could not find that information in the uploaded document.")

    cleaned_lines: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()

        if not stripped:
            cleaned_lines.append("")
            continue

        if not _line_has_meaningful_content(stripped):
            continue

        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    result = _remove_empty_markdown_sections(result)
    return strip_retrieval_metadata(result)


def finalize_user_response(text: str) -> str:
    """Validation-layer entry point for chat and report text."""
    return sanitize_user_facing_text(text)


def finalize_report_payload(data: Dict[str, Any]) -> Tuple[Dict[str, Any], str, str]:
    """
    Clean report JSON and produce sanitized markdown + chat summary hooks.
    Returns (cleaned_json, markdown, chat_summary) — caller may pass through formatters.
    """
    from tools.report_formatter import to_chat_summary, to_markdown

    cleaned = clean_report_data(data)
    markdown = sanitize_user_facing_text(to_markdown(cleaned))
    chat_summary = sanitize_user_facing_text(to_chat_summary(cleaned))
    return cleaned, markdown, chat_summary
