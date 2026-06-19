"""Healthcare document gate — block medical extraction for non-healthcare PDFs."""

import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from config import HEALTHCARE_CLASSIFICATION_CONFIDENCE_THRESHOLD

HEALTHCARE_DOCUMENT_TYPES = frozenset({
    "Medical Record",
    "Clinical Note",
    "Physician Report",
    "Hospital Discharge Summary",
    "Laboratory Report",
    "Radiology Report",
    "Prescription",
    "Insurance Medical Document",
    "Healthcare Claim",
    "Prior Authorization Document",
    "Interim Medical Report",
    "Medical Report",
    "Operative Report",
    "Pathology Report",
    "Emergency Department Report",
})

REJECTION_MESSAGE = (
    "This document has been classified as a non-healthcare document. "
    "Healthcare extraction and health record generation are only supported "
    "for medical and healthcare-related records."
)

# Instant reject from filename — skips full PDF extraction and LLM gate.
_FILENAME_NON_HEALTHCARE: Tuple[Tuple[str, str], ...] = (
    (r"\bresume\b", "Resume"),
    (r"\bcurriculum[\s_-]?vitae\b", "Resume"),
    (r"(?:^|[\s_-])cv(?:[\s_.-]|$)", "Resume"),
    (r"\binvoice\b", "Invoice"),
    (r"\bbank[\s_-]?statement\b", "Bank Statement"),
    (r"\bpayslip\b", "Payslip"),
    (r"\bcontract\b", "Contract"),
    (r"\bagreement\b", "Legal Agreement"),
    (r"\boffer[\s_-]?letter\b", "Offer Letter"),
    (r"\bsyllabus\b", "Syllabus"),
    (r"\btranscript\b", "Academic Transcript"),
    (r"\bpassport\b", "Passport"),
    (r"\bdriving[\s_-]?licen", "Driving Licence"),
)


def classify_by_filename(filename: str) -> Optional[Dict[str, Any]]:
    """Fast non-healthcare gate from filename alone (no OCR / LLM)."""
    stem = Path(filename).stem if filename else ""
    normalized = re.sub(r"[_\-]+", " ", stem.lower()).strip()
    if not normalized:
        return None
    for pattern, doc_type in _FILENAME_NON_HEALTHCARE:
        if re.search(pattern, normalized, re.I):
            return {
                "document_type": doc_type,
                "is_healthcare_related": False,
                "confidence": 0.98,
                "healthcare_evidence": [],
                "reasoning": f"Filename indicates a {doc_type.lower()}.",
            }
    return None


class HealthcareDocumentRejectedError(Exception):
    """Raised when report generation is blocked for a non-healthcare document."""

    def __init__(self, classification: Dict[str, Any], filename: str = ""):
        self.classification = classification or {}
        self.filename = filename
        self.message = format_rejection_message(classification, filename)
        super().__init__(self.message)


def _confidence_value(classification: Dict[str, Any]) -> float:
    if not isinstance(classification, dict):
        return 0.0
    raw = classification.get("confidence")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if value > 1.0:
        value = value / 100.0
    return max(0.0, min(1.0, value))


def normalize_classification(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not raw or not isinstance(raw, dict):
        return {"is_healthcare_related": False, "confidence": 0.0}

    is_healthcare = raw.get("is_healthcare_related")
    if isinstance(is_healthcare, str):
        is_healthcare = is_healthcare.strip().lower() in ("true", "yes", "1")
    else:
        is_healthcare = is_healthcare is True

    normalized = {
        "is_healthcare_related": is_healthcare,
        "confidence": _confidence_value(raw),
    }
    doc_type = raw.get("document_type")
    if doc_type:
        normalized["document_type"] = str(doc_type).strip()
    return normalized


def classification_confidence_pct(classification: Optional[Dict[str, Any]]) -> int:
    return int(round(_confidence_value(classification or {}) * 100))


def gate_healthcare_document(
    preloaded_classification: Optional[Dict[str, Any]],
    job_id: str,
    extraction: Dict[str, Any],
    filename: str,
) -> Optional[Dict[str, Any]]:
    if is_healthcare_eligible(preloaded_classification):
        return None
    return build_blocked_pipeline_result(
        preloaded_classification or {},
        job_id,
        extraction,
        filename,
    )


def is_healthcare_eligible(classification: Optional[Dict[str, Any]]) -> bool:
    """True only when document is healthcare-related with sufficient confidence."""
    if not classification:
        return False

    confidence = _confidence_value(classification)
    if confidence < HEALTHCARE_CLASSIFICATION_CONFIDENCE_THRESHOLD:
        return False

    if classification.get("is_healthcare_related") is True:
        return True

    doc_type = str(classification.get("document_type") or "").strip()
    return doc_type in HEALTHCARE_DOCUMENT_TYPES


def format_rejection_message(
    classification: Optional[Dict[str, Any]],
    filename: str = "",
) -> str:
    """User-facing rejection copy with optional classification details."""
    if not isinstance(classification, dict):
        classification = {}
    doc_type = str(classification.get("document_type") or "Unknown").strip()
    confidence = _confidence_value(classification)
    pct = int(round(confidence * 100))

    lines = [REJECTION_MESSAGE, "", f"Document Type: {doc_type}", f"Confidence: {pct}%"]
    if filename:
        lines.insert(1, f"File: {filename}")
    return "\n".join(lines)


def build_blocked_pipeline_result(
    classification: Dict[str, Any],
    job_id: str,
    extraction: Optional[Dict[str, Any]] = None,
    filename: str = "",
) -> Dict[str, Any]:
    """Minimal pipeline result when healthcare workflows are blocked."""
    message = format_rejection_message(classification, filename)
    pages = len((extraction or {}).get("pages") or [])
    return {
        "healthcare_rejected": True,
        "classification": classification,
        "content": message,
        "chat_summary": message,
        "json": {},
        "markdown": "",
        "database_records": [],
        "validation": {"blocked": True, "reason": "non_healthcare_document"},
        "grounding_validation": {},
        "job_id": job_id,
        "pages": pages,
        "mode": "blocked",
    }


def assert_healthcare_eligible(
    classification: Optional[Dict[str, Any]],
    filename: str = "",
) -> None:
    if not is_healthcare_eligible(classification):
        raise HealthcareDocumentRejectedError(classification or {}, filename)
