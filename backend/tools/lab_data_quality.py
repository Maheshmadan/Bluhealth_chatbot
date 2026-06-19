"""Filter junk lab rows, boilerplate text, and extract patient demographics from lab PDFs."""

import re
from typing import Any, Dict, List, Optional

from tools.response_sanitizer import is_placeholder

_JUNK_VALUES = frozenset({
    "ready", "pending import", "pending", "import", "not found", "n/a", "na",
    "unknown", "processing", "in progress", "awaited", "sample received",
})

_VALID_QUALITATIVE = frozenset({
    "normal", "negative", "non reactive", "non-reactive", "nonreactive",
    "non reactive.", "nil", "absent", "not detected", "not reactive",
})

_BOILERPLATE_FINDING_RE = re.compile(
    r"(values out of reference range|reconfirmation before starting|"
    r"retesting is needed if you suspect|accredited laboratories|"
    r"heterophilic antibodies|customersupport@|please correlate with clinical|"
    r"clinical significance of .+ is the primary cause|"
    r"reference range - means the range of values)",
    re.I,
)

_BOILERPLATE_REC_RE = re.compile(
    r"(heterophilic antibod|hemolyzed|icteric or lipemic|"
    r"customersupport@|022-3090|thyrocare\.com|"
    r"accredited laborator|reconfirmation before starting|"
    r"assay could be affected|differences in assay methods|"
    r"please correlate with clinical conditions\.?$|"
    r"all results should be interpreted in conjunction)",
    re.I,
)

_PATIENT_NAME_RE = re.compile(
    r"(?:patient\s*name|name\s*of\s*patient|name)\s*[:\-]\s*([A-Za-z][A-Za-z .'-]{1,60})",
    re.I,
)
_AGE_RE = re.compile(r"age\s*[:\-]\s*(\d{1,3})\s*(?:years?|yrs?)?", re.I)
_SEX_RE = re.compile(r"(?:gender|sex)\s*[:\-]\s*(male|female|m|f)\b", re.I)
_REPORT_DATE_RE = re.compile(
    r"(?:report(?:ed| generated)?(?: on| date)?|report generation time)"
    r"\s*[:\-]\s*(\d{1,2}[\-/][A-Za-z]{3}[\-/]\d{2,4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
    re.I,
)
_SAMPLE_DATE_RE = re.compile(
    r"(?:sample(?: collected)?(?: on| date)?|collection(?: on| date)?|collected on)"
    r"\s*[:\-]\s*(\d{1,2}[\-/][A-Za-z]{3}[\-/]\d{2,4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
    re.I,
)


def is_junk_lab_value(value: Any) -> bool:
    if value is None:
        return True
    text = str(value).strip().lower()
    if not text or is_placeholder(text):
        return True
    if text in _JUNK_VALUES:
        return True
    if "pending import" in text or text == "ready":
        return True
    return False


def is_valid_lab_result(item: Dict[str, Any]) -> bool:
    if not isinstance(item, dict):
        return False
    name = str(item.get("test_name") or item.get("test") or "").strip()
    value = str(item.get("value") or "").strip()
    if not name or is_junk_lab_value(value):
        return False
    lower_name = name.lower()
    if lower_name in ("reference range", "reference", "method", "unit"):
        return False
    if _BOILERPLATE_FINDING_RE.search(name):
        return False
    if re.search(r"\bready\b|\bpending import\b", value, re.I):
        return False
    if re.search(r"\d", value):
        return True
    qual = value.lower().rstrip(".")
    if qual in _VALID_QUALITATIVE:
        return True
    if any(q in qual for q in ("non reactive", "non-reactive", "nonreactive", "negative", "normal")):
        return True
    return False


def filter_lab_results(items: List[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        if not is_valid_lab_result(item):
            continue
        key = (
            str(item.get("test_name", "")).lower(),
            str(item.get("value", "")).lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def is_boilerplate_finding(text: str) -> bool:
    if not text or is_placeholder(text):
        return True
    return bool(_BOILERPLATE_FINDING_RE.search(text))


def is_boilerplate_recommendation(text: str) -> bool:
    if not text or is_placeholder(text):
        return True
    if len(text) > 350 and _BOILERPLATE_REC_RE.search(text):
        return True
    return bool(_BOILERPLATE_REC_RE.search(text))


def is_normal_or_negative_result(item: Dict[str, Any]) -> bool:
    flag = str(item.get("flag") or item.get("significance") or "").lower()
    value = str(item.get("value") or "").lower()
    combined = f"{flag} {value}"
    if any(x in combined for x in ("non reactive", "non-reactive", "nonreactive", "not reactive")):
        return True
    if any(x in combined for x in ("normal", "negative", "non reactive", "nil", "not detected")):
        if not any(x in combined for x in ("abnormal", "elevated", "high", "low", "positive", "reactive")):
            if "non reactive" in combined or "non-reactive" in combined:
                return True
            if "reactive" not in combined or "non reactive" in combined:
                if any(x in combined for x in ("normal", "negative", "non reactive", "nil")):
                    return True
    return False


def is_abnormal_lab_result(item: Dict[str, Any]) -> bool:
    if not is_valid_lab_result(item):
        return False
    if is_normal_or_negative_result(item):
        return False
    flag = str(item.get("flag") or item.get("significance") or "").lower()
    if flag:
        if any(x in flag for x in ("high", "low", "elevated", "decreased", "abnormal", "critical")):
            return True
        if "positive" in flag and "non" not in flag:
            return True
        if "reactive" in flag and "non" not in flag:
            return True
    value = str(item.get("value") or "").lower()
    if any(x in value for x in ("elevated", "decreased", "critical")):
        return True
    if "positive" in value and "non" not in value:
        return True
    return False


def is_borderline_result(item: Dict[str, Any]) -> bool:
    if not is_valid_lab_result(item):
        return False
    if is_abnormal_lab_result(item) or is_normal_or_negative_result(item):
        return False
    flag = str(item.get("flag") or item.get("significance") or "").lower()
    if any(x in flag for x in ("borderline", "low-normal", "low normal")):
        return True
    value_str = str(item.get("value") or "").strip().lower()
    if "borderline" in value_str:
        return True
    ref = str(item.get("reference_range") or "").strip()
    range_match = re.search(r"([\d.]+)\s*[-–]\s*([\d.]+)", ref)
    if not range_match:
        return False
    try:
        val = float(re.sub(r"[^\d.]", "", value_str.split()[0]))
        low, high = float(range_match.group(1)), float(range_match.group(2))
    except (ValueError, IndexError):
        return False
    span = high - low
    if span <= 0:
        return False
    margin = span * 0.1
    return low <= val <= low + margin or high - margin <= val <= high


def interpret_lab_result(item: Dict[str, Any]) -> str:
    if not isinstance(item, dict):
        return "Unknown"
    if is_normal_or_negative_result(item):
        return "Normal"
    if is_borderline_result(item):
        return "Borderline"
    flag = str(item.get("flag") or item.get("significance") or "").strip()
    if flag:
        return flag.title()
    if is_abnormal_lab_result(item):
        value = str(item.get("value") or "").lower()
        if "elevated" in value or "high" in value:
            return "Elevated"
        if "low" in value or "decreased" in value:
            return "Low"
        return "Abnormal"
    return "Within reference limits"


def is_educational_text(text: str) -> bool:
    if not text or is_placeholder(text):
        return True
    lower = text.lower()
    educational_markers = (
        "what is ",
        "definition of ",
        "learn more",
        "for more information",
        "this test measures",
        "reference range - means",
        "talk to your healthcare provider",
        "consult your physician",
    )
    return any(marker in lower for marker in educational_markers)


def extract_patient_demographics(text: str) -> Dict[str, str]:
    if not text:
        return {}
    demo: Dict[str, str] = {}
    name = _PATIENT_NAME_RE.search(text)
    if name:
        demo["name"] = name.group(1).strip()
    age = _AGE_RE.search(text)
    if age:
        demo["age"] = age.group(1)
    sex = _SEX_RE.search(text)
    if sex:
        raw = sex.group(1).lower()
        demo["sex"] = "Male" if raw in ("male", "m") else "Female"
    report_date = _REPORT_DATE_RE.search(text)
    if report_date:
        demo["review_date"] = report_date.group(1).strip()
    sample_date = _SAMPLE_DATE_RE.search(text)
    if sample_date:
        demo["sample_date"] = sample_date.group(1).strip()
    return demo


def format_age_sex(age: str = "", sex: str = "") -> str:
    parts = []
    if age:
        parts.append(f"{age} years" if age.isdigit() else age)
    if sex:
        parts.append(sex)
    return " / ".join(parts)


def is_garbage_clinical_assessment(text: str) -> bool:
    if not text:
        return True
    lower = text.lower()
    if "ready" in lower and "pending import" in lower:
        return True
    if lower.count("ready") >= 3:
        return True
    if "pending import" in lower:
        return True
    return False
