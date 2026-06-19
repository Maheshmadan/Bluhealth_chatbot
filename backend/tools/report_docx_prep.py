"""Curate BluHealth report JSON for Word output and aligned chat summaries."""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional

from tools.lab_data_quality import (
    filter_lab_results,
    interpret_lab_result,
    is_abnormal_lab_result,
    is_educational_text,
    is_valid_lab_result,
)
from tools.report_cleanup import format_doctor_question, format_recommendation, humanize_report_text
from tools.report_enricher import _lab_line, _merge_questions
from tools.response_sanitizer import clean_string, is_placeholder
from utils.list_utils import as_list

_OCR_JUNK_EVENT_RE = re.compile(
    r"^(page|rated|trusted|available|download|sector|delhi|hyderabad|"
    r"ready|import|pending|less than|more than|children with|blood sugar is|"
    r"\d+\s+ready|manual test for syphilis phs)",
    re.I,
)

_MEDICAL_EVENT_HINTS = re.compile(
    r"(hemoglobin|glucose|cholesterol|triglyceride|thyroid|tsh|vitamin|"
    r"creatinine|bilirubin|platelet|wbc|rbc|mcv|mch|urine|culture|"
    r"specimen|collected|reported|laboratory|investigation|mg/dl|µiu|ng/dl|g/dl|%)",
    re.I,
)


def _lab_results_from_report(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    meta = report.get("metadata") or {}
    index = as_list(meta.get("evidence_index"))
    labs = [row for row in index if isinstance(row, dict) and is_valid_lab_result(row)]
    if labs:
        return filter_lab_results(labs)

    from tools.report_enricher import _collect_lab_results

    structured = meta.get("structured_extraction") or {}
    consolidated = meta.get("consolidated_summary") or {}
    return filter_lab_results(_collect_lab_results(structured, consolidated))


def is_displayable_key_event(event: Dict[str, Any]) -> bool:
    """Filter OCR noise from key_events shown to users."""
    if not isinstance(event, dict):
        return False
    name = humanize_report_text(event.get("event"))
    sig = humanize_report_text(event.get("significance"))
    if not name and not sig:
        return False
    if is_educational_text(name) or is_educational_text(sig):
        return False
    if name and _OCR_JUNK_EVENT_RE.search(name.strip()):
        return False
    if name and sig and name.lower() == sig.lower():
        if not re.search(r"\d", sig):
            return False
    combined = f"{name} {sig}"
    if re.search(r"\d", combined) or _MEDICAL_EVENT_HINTS.search(combined):
        return True
    if len(name) >= 8 and not _OCR_JUNK_EVENT_RE.search(name):
        return True
    return False


def filter_key_events(events: Any) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    seen: set = set()
    for item in as_list(events):
        if not isinstance(item, dict) or not is_displayable_key_event(item):
            continue
        key = (
            str(item.get("event") or "").lower(),
            str(item.get("significance") or "").lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        kept.append(item)
    return kept


def _format_lab_finding(item: Dict[str, Any]) -> Dict[str, str]:
    name = humanize_report_text(item.get("test_name") or item.get("test"))
    line = _lab_line(item)
    flag = interpret_lab_result(item)
    abnormal = is_abnormal_lab_result(item)
    if not name:
        return {}
    content = line if line else humanize_report_text(item.get("value"))
    if flag and flag not in ("Normal", "Within reference limits", "Unknown"):
        if flag.lower() not in content.lower():
            content = f"{content} — {flag}"
    return {
        "title": name,
        "content": content,
        "highlight": abnormal,
    }


def _backfill_executive_summary(report: Dict[str, Any], labs: List[Dict[str, Any]]) -> Dict[str, str]:
    es = dict(report.get("executive_summary") or {})
    overview = humanize_report_text(report.get("document_overview"))
    abnormal = [r for r in labs if is_abnormal_lab_result(r)]
    normal_count = len(labs) - len(abnormal)

    if not humanize_report_text(es.get("most_significant_finding")):
        if overview:
            es["most_significant_finding"] = overview
        elif abnormal:
            top = _lab_line(abnormal[0])
            es["most_significant_finding"] = (
                f"The most significant finding is an abnormal result: {top}."
            )

    if not humanize_report_text(es.get("background")):
        parts: List[str] = []
        if overview and overview != es.get("most_significant_finding"):
            parts.append(overview)
        elif labs:
            parts.append(
                f"The report includes {len(labs)} laboratory investigations"
                + (f", with {len(abnormal)} abnormal result(s)." if abnormal else ".")
            )
            if normal_count:
                parts.append(f"{normal_count} result(s) were within reference limits.")
        if parts:
            es["background"] = " ".join(parts)

    if not humanize_report_text(es.get("central_management_tension")):
        recs = report.get("recommendations") or []
        if recs:
            es["central_management_tension"] = format_recommendation(recs[0])
        elif abnormal:
            names = ", ".join(
                humanize_report_text(r.get("test_name")) for r in abnormal[:3] if r.get("test_name")
            )
            if names:
                es["central_management_tension"] = (
                    f"Clinical follow-up is needed for abnormal values including {names}."
                )

    return {k: v for k, v in es.items() if v and not is_placeholder(v)}


def _backfill_detailed_findings(
    report: Dict[str, Any],
    labs: List[Dict[str, Any]],
    limit: int = 4,
) -> List[Dict[str, Any]]:
    existing: List[Dict[str, Any]] = []
    seen: set = set()
    for item in as_list(report.get("detailed_findings")):
        if isinstance(item, dict):
            title = humanize_report_text(item.get("title"))
            content = humanize_report_text(item.get("content"))
            if title or content:
                key = (title or content).lower()
                if key not in seen:
                    seen.add(key)
                    existing.append(dict(item))
        elif isinstance(item, str) and not is_placeholder(item):
            existing.append({"title": "Finding", "content": humanize_report_text(item)})

    abnormal = [r for r in labs if is_abnormal_lab_result(r)]
    for item in abnormal:
        if len(existing) >= limit:
            break
        row = _format_lab_finding(item)
        if not row:
            continue
        key = row["title"].lower()
        if key in seen:
            continue
        seen.add(key)
        existing.append(row)

    if len(existing) < limit:
        for item in labs:
            if len(existing) >= limit:
                break
            if is_abnormal_lab_result(item):
                continue
            row = _format_lab_finding(item)
            if not row:
                continue
            key = row["title"].lower()
            if key in seen:
                continue
            seen.add(key)
            existing.append(row)

    return existing[:limit]


def _backfill_questions(report: Dict[str, Any], labs: List[Dict[str, Any]]) -> List[str]:
    existing = [
        format_doctor_question(q)
        for q in as_list(report.get("questions_for_doctors"))
        if format_doctor_question(q)
    ]
    if existing:
        return existing[:8]
    merged = _merge_questions([], labs, {}, {}, report)
    return merged[:8]


def report_has_meaningful_content(report: Dict[str, Any]) -> bool:
    """True when the report has at least one user-facing clinical section."""
    labs = _lab_results_from_report(report)
    if labs:
        return True
    es = report.get("executive_summary") or {}
    if isinstance(es, dict) and any(clean_string(es.get(k)) for k in es):
        return True
    for key in (
        "detailed_findings",
        "recommendations",
        "clinical_assessment",
        "prognosis",
        "questions_for_doctors",
        "timeline",
        "document_overview",
    ):
        val = report.get(key)
        if isinstance(val, list) and val:
            return True
        if isinstance(val, str) and clean_string(val):
            return True
    return bool(filter_key_events(report.get("key_events")))


def prepare_report_for_docx(report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Backfill empty Word sections from enriched lab data and filter OCR noise.
    Call after finalize_bluhealth_report on a deep copy used for DOCX/chat display.
    """
    if not isinstance(report, dict):
        return {}

    data = copy.deepcopy(report)
    labs = _lab_results_from_report(data)

    data["key_events"] = filter_key_events(data.get("key_events"))
    data["executive_summary"] = _backfill_executive_summary(data, labs)
    data["detailed_findings"] = _backfill_detailed_findings(data, labs)

    if not as_list(data.get("questions_for_doctors")):
        data["questions_for_doctors"] = _backfill_questions(data, labs)

    if not str(data.get("clinical_assessment") or "").strip() and labs:
        abnormal = [r for r in labs if is_abnormal_lab_result(r)]
        if abnormal:
            lines = [_lab_line(r) for r in abnormal[:8]]
            data["clinical_assessment"] = (
                "Laboratory review highlights the following abnormal results: "
                + "; ".join(lines)
                + "."
            )

    if not as_list(data.get("timeline")) and labs:
        from tools.report_enricher import _most_common_date

        panel_date = _most_common_date(labs)
        if panel_date:
            names = [
                humanize_report_text(r.get("test_name"))
                for r in labs[:6]
                if r.get("test_name")
            ]
            data["timeline"] = [{
                "date": panel_date,
                "investigation": "Laboratory panel",
                "key_finding": ", ".join(names) if names else "Multiple tests performed",
            }]

    return data
