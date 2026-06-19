"""Split extracted documents into page-aware chunks for retrieval validation."""

from typing import Any, Dict, List
import re

from tools.response_sanitizer import clean_chunk_metadata

DEFAULT_CHUNK_SIZE = 2000
DEFAULT_OVERLAP = 200


def chunk_extraction(
    extraction: Dict[str, Any],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> List[Dict[str, Any]]:
    """Build ordered chunks from page text with stable IDs and page references."""
    chunks: List[Dict[str, Any]] = []
    chunk_index = 0

    pages = extraction.get("pages") or []
    if not pages and extraction.get("full_text"):
        pages = [{"page_number": 1, "text": extraction["full_text"]}]

    for page in pages:
        page_num = page.get("page_number", page.get("page", "?"))
        text = (page.get("text") or "").strip()
        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            piece = text[start:end].strip()
            if piece:
                chunks.append({
                    "id": f"c{chunk_index}",
                    "page": page_num,
                    "text": piece,
                    "char_start": start,
                })
                chunk_index += 1
            if end >= len(text):
                break
            start = max(0, end - overlap)

    # Include table text as separate chunks
    for i, table in enumerate(extraction.get("tables") or []):
        if not isinstance(table, dict):
            continue
        table_text = _table_to_text(table)
        if table_text:
            chunks.append({
                "id": f"t{i}",
                "page": table.get("page", "?"),
                "text": table_text,
                "char_start": 0,
                "type": "table",
            })

    return chunks


def chunk_coverage_pct(extraction: Dict[str, Any], chunks: List[Dict[str, Any]]) -> int:
    """Approximate percent of source text represented in chunk text (0–100)."""
    source = (extraction.get("full_text") or extraction.get("text") or "").strip()
    if not source:
        pages = extraction.get("pages") or []
        source = "\n".join(
            (p.get("text") or "").strip()
            for p in pages
            if (p.get("text") or "").strip()
        )
    source_len = len(source)
    if source_len == 0:
        return 0
    chunk_len = sum(len((c.get("text") or "").strip()) for c in chunks)
    return min(100, round(100 * chunk_len / source_len))


def build_llm_context(
    chunks: List[Dict[str, Any]],
    max_chars: int = 12000,
    user_focus: str = "",
) -> str:
    """Build LLM context from chunks, prioritizing relevance to user focus."""
    if not chunks:
        return ""

    ranked = list(chunks)
    if user_focus:
        focus_terms = _tokenize(user_focus)
        ranked.sort(
            key=lambda c: sum(1 for t in focus_terms if t in c["text"].lower()),
            reverse=True,
        )

    parts: List[str] = []
    used = 0
    for chunk in ranked:
        header = f"[chunk_id={chunk['id']} page={chunk.get('page', '?')}]"
        block = f"{header}\n{chunk['text']}"
        if used + len(block) > max_chars:
            remaining = max_chars - used
            if remaining > 300:
                parts.append(block[:remaining] + "...[truncated]")
            break
        parts.append(block)
        used += len(block) + 2

    return "\n\n".join(parts)


def _chat_chunk_header(chunk: Dict[str, Any]) -> str:
    """User-chat context uses page labels only — chunk IDs stay internal."""
    page = chunk.get("page", "?")
    return f"[Page {page}]"


def build_document_context(chunks: List[Dict[str, Any]], max_chars: int = 12000) -> str:
    """Compact context for chat Q&A — no chunk_id headers (internal metadata)."""
    if not chunks:
        return ""
    # Preserve document order for chat — do not re-rank by user focus
    parts: List[str] = []
    used = 0
    for chunk in chunks:
        body = clean_chunk_metadata(chunk.get("text") or "")
        header = _chat_chunk_header(chunk)
        block = f"{header}\n{body}"
        if used + len(block) > max_chars:
            remaining = max_chars - used
            if remaining > 300:
                parts.append(block[:remaining] + "...[truncated]")
            break
        parts.append(block)
        used += len(block) + 2
    return "\n\n".join(parts)


def split_chunks_for_passes(
    chunks: List[Dict[str, Any]],
    max_chars_per_pass: int = 10000,
) -> List[List[Dict[str, Any]]]:
    if not chunks:
        return []
    batches: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    current_size = 0

    for chunk in chunks:
        chunk_size = len(chunk.get("text", "")) + 80
        if current and current_size + chunk_size > max_chars_per_pass:
            batches.append(current)
            current = []
            current_size = 0
        current.append(chunk)
        current_size += chunk_size

    if current:
        batches.append(current)
    return batches


def tag_chunks_for_file(
    chunks: List[Dict[str, Any]],
    file_key: str,
    source_filename: str,
) -> List[Dict[str, Any]]:
    """Prefix chunk IDs and tag source file to keep multi-PDF contexts isolated."""
    tagged = []
    for chunk in chunks:
        tagged_chunk = dict(chunk)
        original_id = chunk.get("id", "c0")
        tagged_chunk["id"] = f"{file_key}_{original_id}"
        tagged_chunk["source_file"] = source_filename
        tagged_chunk["file_key"] = file_key
        tagged.append(tagged_chunk)
    return tagged


def build_multi_document_context(
    documents: List[Dict[str, Any]],
    max_chars: int = 16000,
) -> str:
    """Build chat context from multiple uploaded documents with clear boundaries."""
    if not documents:
        return ""
    if len(documents) == 1:
        chunks = documents[0].get("chunks") or []
        return build_document_context(chunks, max_chars=max_chars)

    parts: List[str] = []
    used = 0
    per_file_budget = max(max_chars // len(documents), 4000)

    for doc in documents:
        name = doc.get("name", "document.pdf")
        header = f"=== SOURCE FILE: {name} ==="
        body = build_document_context(doc.get("chunks") or [], max_chars=per_file_budget)
        block = f"{header}\n{body}"
        if used + len(block) > max_chars:
            remaining = max_chars - used
            if remaining > 400:
                parts.append(block[:remaining] + "...[truncated]")
            break
        parts.append(block)
        used += len(block) + 4

    return "\n\n".join(parts)


def _structured_report_block(session: Dict[str, Any]) -> str:
    """Patient demographics + BluHealth report summary — same fields as the downloaded DOCX."""
    last_result = session.get("last_result") or {}
    for doc in session.get("documents") or []:
        if doc.get("last_result") and not last_result:
            last_result = doc["last_result"]
            break

    parts: List[str] = []

    demo = (last_result.get("structured_extraction") or {}).get("patient_demographics") or {}
    demo_lines: List[str] = []
    for label, key in (("Patient name", "name"), ("Age", "age"), ("Sex", "sex"), ("Date of birth", "dob")):
        val = (demo.get(key) or "").strip()
        if val and val.lower() not in ("not found", "n/a", "unknown"):
            demo_lines.append(f"{label}: {val}")
    if demo_lines:
        parts.append("=== PATIENT DEMOGRAPHICS (structured extraction) ===\n" + "\n".join(demo_lines))

    summary = (last_result.get("chat_summary") or "").strip()
    if not summary:
        report_json = last_result.get("json")
        if isinstance(report_json, dict):
            from tools.report_formatter import to_chat_summary

            summary = to_chat_summary(report_json).strip()
    if summary:
        parts.append("=== BLUHEALTH REPORT SUMMARY (same as downloaded Word report) ===\n" + summary)

    return "\n\n".join(parts)


def build_chat_rag_context(session: Dict[str, Any], max_chars: int = 18000) -> str:
    """Context for document Q&A: structured report first, then raw PDF excerpts."""
    structured = _structured_report_block(session)
    raw = session.get("document_context") or ""
    if not structured and not raw:
        return ""

    if not raw:
        return structured[:max_chars]

    if not structured:
        return build_document_context_from_text(raw, max_chars)

    reserve = min(len(structured) + 4, max_chars // 2)
    raw_budget = max(4000, max_chars - reserve)
    if len(raw) > raw_budget:
        raw = raw[:raw_budget] + "...[truncated]"

    return f"{structured}\n\n=== SOURCE DOCUMENT EXCERPTS ===\n{raw}"


def build_document_context_from_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...[truncated]"


def _table_to_text(table: Dict[str, Any]) -> str:
    rows = table.get("rows") or table.get("data") or []
    lines = []
    for row in rows[:30]:
        if isinstance(row, list):
            lines.append(" | ".join(str(c) for c in row))
        elif isinstance(row, dict):
            lines.append(" | ".join(f"{k}: {v}" for k, v in row.items()))
    return "\n".join(lines)


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]{3,}", text.lower()) if len(t) >= 3]
