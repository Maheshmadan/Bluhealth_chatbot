"""Regex fallback extraction when Sarvam chunk JSON truncates or fails."""

import re
from typing import Any, Dict, List


_DATE_RE = re.compile(
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b"
)
_DATE_EVENT_RE = re.compile(
    r"(sample collected|collected on|received on|reported on|report date|collection date)"
    r"\s*[:\-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
    re.I,
)
_LAB_LINE_RE = re.compile(
    r"^[\s•\-]*([A-Za-z0-9][A-Za-z0-9 \-/()%]{2,50}?)\s+"
    r"([\d.]+)\s*(mg/dL|mg/dl|g/dL|g/dl|mmol/L|ng/mL|ng/ml|U/L|u/l|mIU/L|miu/l|%|/hpf|/HPF|fL|pg|cells/cu\.mm)?",
    re.M,
)
_ADVISED_RE = re.compile(
    r"(?:advised|recommend(?:ed|ation)?|suggest(?:ed|ion)?|follow[- ]?up)[:\s]+(.{10,200})",
    re.I,
)


def extract_dates_from_text(text: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    seen = set()
    for match in _DATE_EVENT_RE.finditer(text):
        label = match.group(1).strip()
        date = match.group(2).strip()
        key = f"{date}|{label}".lower()
        if key in seen:
            continue
        seen.add(key)
        events.append({"date": date, "event": label, "evidence_quote": match.group(0)[:120]})
    return events


def extract_lab_lines_from_text(text: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    seen = set()
    for match in _LAB_LINE_RE.finditer(text):
        name = re.sub(r"\s+", " ", match.group(1)).strip(" :-")
        value = match.group(2).strip()
        unit = (match.group(3) or "").strip()
        if len(name) < 3 or not value:
            continue
        key = f"{name.lower()}|{value}"
        if key in seen:
            continue
        seen.add(key)
        results.append({
            "test_name": name,
            "value": value,
            "unit": unit,
            "reference_range": "",
            "flag": "",
            "evidence_quote": match.group(0).strip()[:120],
        })
    return results


def extract_recommendations_from_text(text: str) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    seen = set()
    for match in _ADVISED_RE.finditer(text):
        rec = match.group(1).strip().rstrip(".")
        if len(rec) < 10:
            continue
        key = rec.lower()
        if key in seen:
            continue
        seen.add(key)
        recs.append({"recommendation": rec, "evidence_quote": match.group(0)[:120]})
    return recs


def fallback_chunk_extraction(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Preserve chunk text as summary + regex-extracted structured fields."""
    text = (chunk.get("text") or "").strip()
    chunk_id = chunk.get("id")
    page = chunk.get("page")
    return {
        "chunk_id": chunk_id,
        "page": page,
        "summary": text[:4000],
        "patient_info": [],
        "diagnoses": [],
        "medications": [],
        "lab_results": extract_lab_lines_from_text(text),
        "procedures": [],
        "clinical_findings": [],
        "abnormal_results": [],
        "dates_events": extract_dates_from_text(text),
        "recommendations": extract_recommendations_from_text(text),
        "key_entities": [],
        "source_reference": {
            "chunk_id": chunk_id,
            "page": page,
            "char_start": chunk.get("char_start"),
        },
        "_fallback": True,
    }
