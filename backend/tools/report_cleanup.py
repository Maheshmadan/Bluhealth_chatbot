"""Validate and clean BluHealth report JSON for user-facing DOCX/markdown."""

import ast
import re
from typing import Any, Dict, List, Optional

from tools.response_sanitizer import clean_string, is_placeholder

_DICT_LIKE_RE = re.compile(r"^\s*\{.*['\"]?(recommendation|question|finding|term)['\"]?\s*:", re.DOTALL)

_TEXT_KEYS = (
    "recommendation", "question", "text", "content", "summary", "finding",
    "description", "title", "event", "diagnosis", "answer",
)

_GLOSSARY_TERM_KEYS = ("term", "name", "title", "word")
_GLOSSARY_DEF_KEYS = ("definition", "meaning", "description", "explanation")


def humanize_report_text(value: Any, preferred_keys: Optional[tuple] = None) -> str:
    """Convert strings, dicts, or dict-like strings to clean report prose."""
    keys = preferred_keys or _TEXT_KEYS
    if value is None or is_placeholder(value):
        return ""
    if isinstance(value, dict):
        for key in keys:
            if key in value:
                text = humanize_report_text(value.get(key), keys)
                if text:
                    return text
        return ""
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or is_placeholder(stripped):
            return ""
        if _DICT_LIKE_RE.match(stripped):
            try:
                parsed = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                parsed = None
            if isinstance(parsed, dict):
                return humanize_report_text(parsed, keys)
        text = clean_string(stripped)
        return text or ""
    text = clean_string(str(value))
    return text or ""


def format_recommendation(value: Any) -> str:
    text = humanize_report_text(value, ("recommendation", "text", "content", "summary"))
    if not text:
        return ""
    text = text.rstrip(".")
    if text.lower().startswith("advised:"):
        text = text[8:].strip()
    return _sentence(text)


def format_doctor_question(value: Any) -> str:
    text = humanize_report_text(value, ("question", "text", "content"))
    if not text:
        return ""
    text = text.rstrip("?.!")
    return text + "?"


def _sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    if text[0].islower():
        text = text[0].upper() + text[1:]
    if not text.endswith((".", "?", "!")):
        text += "."
    return text


def clean_string_list(items: Any, formatter=humanize_report_text) -> List[str]:
    result: List[str] = []
    seen = set()
    for item in _as_list(items):
        text = formatter(item)
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def clean_glossary(entries: Any) -> List[Dict[str, str]]:
    result: List[Dict[str, str]] = []
    seen = set()
    for item in _as_list(entries):
        if not isinstance(item, dict):
            term = humanize_report_text(item)
            if term:
                result.append({"term": term, "definition": ""})
            continue
        term = ""
        for key in _GLOSSARY_TERM_KEYS:
            term = humanize_report_text(item.get(key))
            if term:
                break
        definition = ""
        for key in _GLOSSARY_DEF_KEYS:
            definition = humanize_report_text(item.get(key))
            if definition:
                break
        if not term or is_placeholder(term):
            continue
        if not definition or is_placeholder(definition):
            continue
        if term.lower() == definition.lower():
            continue
        key = term.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append({"term": term, "definition": definition})
    return result


def clean_plain_language(plain: Any) -> Dict[str, str]:
    if not isinstance(plain, dict):
        text = humanize_report_text(plain)
        if text:
            return {"most_important": text}
        return {}
    cleaned: Dict[str, str] = {}
    for key in (
        "most_important", "going_well", "needs_attention",
        "hardest_decision", "additional_context",
    ):
        text = humanize_report_text(plain.get(key))
        if text:
            cleaned[key] = text
    return cleaned


def clean_timeline(entries: Any) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for item in _as_list(entries):
        if not isinstance(item, dict):
            continue
        date = humanize_report_text(item.get("date"))
        investigation = humanize_report_text(
            item.get("investigation") or item.get("event") or item.get("title")
        )
        key_finding = humanize_report_text(
            item.get("key_finding") or item.get("finding") or item.get("description")
        )
        if not any((date, investigation, key_finding)):
            continue
        rows.append({
            "date": date,
            "investigation": investigation,
            "key_finding": key_finding,
        })
    return rows


def clean_detailed_findings(entries: Any) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for item in _as_list(entries):
        if isinstance(item, dict):
            title = humanize_report_text(item.get("title") or item.get("category"))
            content = humanize_report_text(
                item.get("content") or item.get("finding") or item.get("description")
            )
        else:
            title = ""
            content = humanize_report_text(item)
        if not title and not content:
            continue
        rows.append({"title": title, "content": content})
    return rows


def clean_executive_summary(summary: Any) -> Dict[str, str]:
    if not isinstance(summary, dict):
        text = humanize_report_text(summary)
        if text:
            return {"most_significant_finding": text}
        return {}
    cleaned: Dict[str, str] = {}
    mapping = {
        "most_significant_finding": ("most_significant_finding", "finding"),
        "background": ("background",),
        "central_management_tension": ("central_management_tension", "tension"),
    }
    for out_key, src_keys in mapping.items():
        for src in src_keys:
            text = humanize_report_text(summary.get(src))
            if text:
                cleaned[out_key] = text
                break
    return cleaned


def clean_member_details(member: Any) -> Dict[str, str]:
    if not isinstance(member, dict):
        return {}
    cleaned: Dict[str, str] = {}
    mapping = {
        "patient_name": ("patient_name", "name"),
        "age_sex": ("age_sex", "age", "gender"),
        "review_date": ("review_date", "date"),
    }
    for out_key, src_keys in mapping.items():
        for src in src_keys:
            text = humanize_report_text(member.get(src))
            if text:
                cleaned[out_key] = text
                break
    return cleaned


def clean_report_for_display(data: Dict[str, Any]) -> Dict[str, Any]:
    """Remove placeholders and internal artifacts; keep only human-readable content."""
    if not isinstance(data, dict):
        return {}

    cleaned = dict(data)
    cleaned["member_details"] = clean_member_details(data.get("member_details"))
    cleaned["executive_summary"] = clean_executive_summary(data.get("executive_summary"))
    cleaned["timeline"] = clean_timeline(data.get("timeline"))
    cleaned["detailed_findings"] = clean_detailed_findings(data.get("detailed_findings"))

    assessment = humanize_report_text(data.get("clinical_assessment"))
    cleaned["clinical_assessment"] = assessment

    prognosis = humanize_report_text(data.get("prognosis"))
    cleaned["prognosis"] = prognosis

    cleaned["recommendations"] = clean_string_list(
        data.get("recommendations"), format_recommendation
    )
    cleaned["questions_for_doctors"] = clean_string_list(
        data.get("questions_for_doctors"), format_doctor_question
    )
    cleaned["glossary"] = clean_glossary(data.get("glossary"))
    cleaned["plain_language"] = clean_plain_language(data.get("plain_language"))

    return cleaned


def _as_list(value: Any) -> List:
    if isinstance(value, list):
        return value
    if value:
        return [value]
    return []
