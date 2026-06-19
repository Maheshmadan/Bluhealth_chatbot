"""Programmatic merge of chunk extractions — preserves every lab result without LLM truncation."""

from typing import Any, Dict, List, Optional, Set, Tuple

from utils.list_utils import as_list


_LIST_FIELDS = (
    "patient_info",
    "diagnoses",
    "medications",
    "lab_results",
    "procedures",
    "clinical_findings",
    "abnormal_results",
    "dates_events",
    "recommendations",
    "key_entities",
)


def merge_chunk_extractions(chunk_summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge all chunk JSON extractions; dedupe exact duplicates, never drop unique facts."""
    merged: Dict[str, Any] = {
        "document_overview": "",
        "consolidated_summary": "",
        "missing_information": [],
        "inconsistencies": [],
    }
    for field in _LIST_FIELDS:
        merged[field] = []

    seen: Dict[str, Set[str]] = {f: set() for f in _LIST_FIELDS}
    narrative_parts: List[str] = []

    for chunk in chunk_summaries:
        if not isinstance(chunk, dict):
            continue
        summary = (chunk.get("summary") or "").strip()
        if summary:
            narrative_parts.append(summary)

        chunk_id = chunk.get("chunk_id") or (chunk.get("source_reference") or {}).get("chunk_id")
        page = chunk.get("page") or (chunk.get("source_reference") or {}).get("page")

        for field in _LIST_FIELDS:
            for item in as_list(chunk.get(field)):
                normalized = _normalize_item(field, item, chunk_id, page)
                if normalized is None:
                    continue
                key = _dedupe_key(field, normalized)
                if key in seen[field]:
                    continue
                seen[field].add(key)
                merged[field].append(normalized)

        for item in as_list(chunk.get("missing_information")):
            text = str(item).strip()
            if text and text not in merged["missing_information"]:
                merged["missing_information"].append(text)

    merged["timeline"] = _build_timeline_from_events(merged["dates_events"], merged.get("timeline"))
    merged["consolidated_summary"] = "\n\n".join(narrative_parts)
    merged["document_overview"] = _build_overview(merged, narrative_parts)
    merged["_merge_stats"] = {f: len(merged[f]) for f in _LIST_FIELDS}
    merged["_merge_stats"]["timeline"] = len(merged["timeline"])
    return merged


def _build_overview(merged: Dict[str, Any], narratives: List[str]) -> str:
    lab_count = len(merged.get("lab_results") or [])
    abnormal_count = len(merged.get("abnormal_results") or [])
    if lab_count:
        return (
            f"Laboratory report with {lab_count} test results extracted "
            f"({abnormal_count} flagged abnormal)."
        )
    if narratives:
        return narratives[0][:500]
    return ""


def _build_timeline_from_events(dates_events: List, existing: Any) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def add(row: Dict[str, Any]):
        key = "|".join(
            str(row.get(k, "")).lower()
            for k in ("date", "event", "significance")
        )
        if key in seen or key == "||":
            return
        seen.add(key)
        rows.append(row)

    for item in as_list(existing):
        if isinstance(item, dict):
            add({
                "date": item.get("date", ""),
                "event": item.get("event") or item.get("investigation", ""),
                "significance": item.get("significance") or item.get("key_finding", ""),
                "page": item.get("page"),
                "chunk_id": item.get("chunk_id"),
                "evidence_quote": item.get("evidence_quote", ""),
            })

    for item in dates_events:
        if not isinstance(item, dict):
            continue
        add({
            "date": item.get("date", ""),
            "event": item.get("event", ""),
            "significance": item.get("significance", ""),
            "page": item.get("page"),
            "chunk_id": item.get("chunk_id"),
            "evidence_quote": item.get("evidence_quote", ""),
        })

    return rows


def _normalize_item(
    field: str,
    item: Any,
    chunk_id: Any,
    page: Any,
) -> Optional[Dict[str, Any]]:
    if item is None:
        return None
    if not isinstance(item, dict):
        text = str(item).strip()
        if not text:
            return None
        return {"value": text, "chunk_id": chunk_id, "page": page}

    row = dict(item)
    if chunk_id and not row.get("chunk_id"):
        row["chunk_id"] = chunk_id
    if page is not None and row.get("page") in (None, ""):
        row["page"] = page
    if not _item_has_content(field, row):
        return None
    return row


def _item_has_content(field: str, item: Dict[str, Any]) -> bool:
    skip = {"chunk_id", "page", "char_start", "evidence_quote"}
    for key, val in item.items():
        if key in skip:
            continue
        if val not in (None, "", [], {}):
            return True
    return False


def _dedupe_key(field: str, item: Dict[str, Any]) -> str:
    if field == "lab_results":
        return "|".join(
            str(item.get(k, "")).lower().strip()
            for k in ("test_name", "value", "unit", "date")
        )
    if field == "recommendations":
        return str(item.get("recommendation") or item.get("text") or item).lower().strip()
    if field == "dates_events":
        return "|".join(
            str(item.get(k, "")).lower().strip()
            for k in ("date", "event")
        )
    if field == "patient_info":
        return "|".join(
            str(item.get(k, "")).lower().strip()
            for k in ("field", "value")
        )
    parts = []
    for key in sorted(item.keys()):
        if key in ("chunk_id", "page", "evidence_quote"):
            continue
        parts.append(f"{key}={item.get(key)}")
    return "|".join(parts).lower()
