"""
Standard Reference Document Schema
Predefined structure used when no reference template is supplied.
Maps generic sections to BluHealth Medical Review Report format.
"""

from typing import Any, Dict, List

from tools.report_cleanup import (
    clean_report_for_display,
    format_recommendation,
    humanize_report_text,
)
from tools.response_sanitizer import clean_string, is_placeholder
from utils.list_utils import as_list, as_mapping

USER_MISSING_TEXT = "No information available in the source document."

# Generic reference document sections (Agent 4 output)
STANDARD_REFERENCE_SECTIONS = [
    "Introduction",
    "Background",
    "Findings",
    "Evidence",
    "Timeline",
    "Entities",
    "Relationships",
    "Risk_Analysis",
    "Recommendations",
    "Conclusion",
]

MANDATORY_SECTIONS = [
    "Introduction",
    "Background",
    "Findings",
    "Timeline",
    "Recommendations",
    "Conclusion",
]

# BluHealth Consolidated Medical Review Report schema (final formatter output)
BLUHEALTH_REPORT_SCHEMA = {
    "member_details": {
        "patient_name": "",
        "age_sex": "",
        "review_date": "",
    },
    "executive_summary": {
        "most_significant_finding": "",
        "background": "",
        "central_management_tension": "",
    },
    "timeline": [],
    "detailed_findings": [],
    "clinical_assessment": "",
    "recommendations": [],
    "prognosis": "",
    "plain_language": {
        "most_important": "",
        "going_well": "",
        "needs_attention": "",
        "hardest_decision": "",
        "additional_context": "",
    },
    "questions_for_doctors": [],
    "glossary": [],
    "provider_details": {"hospital": "", "doctor": ""},
    "document_overview": "",
    "key_entities": [],
    "key_events": [],
    "financial_findings": [],
    "risk_indicators": [],
    "missing_information": [],
    "evidence_summary": [],
    "entities": [],
    "relationships": [],
    "evidence": [],
    "metadata": {},
}


def empty_standard_structure() -> Dict[str, Any]:
    """Return empty generic reference structure."""
    return {section: {} for section in STANDARD_REFERENCE_SECTIONS}


def empty_bluhealth_structure() -> Dict[str, Any]:
    """Return empty BluHealth report structure."""
    import copy
    return copy.deepcopy(BLUHEALTH_REPORT_SCHEMA)


def normalize_bluhealth_json(data: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce LLM output into the expected BluHealth report schema."""
    base = empty_bluhealth_structure()
    if not isinstance(data, dict):
        return base

    raw_member = data.get("member_details", {})
    if isinstance(raw_member, dict):
        base["member_details"].update({
            "patient_name": _text(raw_member.get("patient_name") or raw_member.get("name")),
            "age_sex": _text(raw_member.get("age_sex") or raw_member.get("age") or raw_member.get("gender")),
            "review_date": _text(raw_member.get("review_date") or raw_member.get("date")),
        })

    raw_exec = data.get("executive_summary", {})
    if isinstance(raw_exec, dict):
        base["executive_summary"].update({
            "most_significant_finding": _text(raw_exec.get("most_significant_finding") or raw_exec.get("finding")),
            "background": _text(raw_exec.get("background")),
            "central_management_tension": _text(raw_exec.get("central_management_tension") or raw_exec.get("tension")),
        })
    elif raw_exec:
        base["executive_summary"]["most_significant_finding"] = _text(raw_exec)

    base["timeline"] = _normalize_timeline(as_list(data.get("timeline")))
    base["detailed_findings"] = _normalize_findings(as_list(data.get("detailed_findings")))
    base["clinical_assessment"] = _format_clinical_assessment(data.get("clinical_assessment"))
    base["prognosis"] = _text(data.get("prognosis"))

    recs = data.get("recommendations", [])
    base["recommendations"] = [_text(r) for r in as_list(recs) if r]

    raw_plain = data.get("plain_language", {})
    if isinstance(raw_plain, dict):
        for key in base["plain_language"]:
            base["plain_language"][key] = _text(raw_plain.get(key, ""))
    elif raw_plain:
        base["plain_language"]["most_important"] = _text(raw_plain)

    base["questions_for_doctors"] = [_text(q) for q in as_list(data.get("questions_for_doctors")) if q]

    glossary = []
    for item in as_list(data.get("glossary")):
        if isinstance(item, dict):
            glossary.append({
                "term": _text(item.get("term")),
                "definition": _text(item.get("definition")),
            })
        elif item:
            glossary.append({"term": _text(item), "definition": ""})
    base["glossary"] = glossary

    raw_provider = data.get("provider_details", {})
    if isinstance(raw_provider, dict):
        base["provider_details"].update({
            "hospital": _text(raw_provider.get("hospital") or raw_provider.get("organization")),
            "doctor": _text(raw_provider.get("doctor") or raw_provider.get("physician")),
        })

    for key in ("entities", "relationships", "evidence", "metadata"):
        if key in data:
            base[key] = data[key]

    for key in (
        "document_overview", "key_entities", "key_events", "financial_findings",
        "risk_indicators", "missing_information", "evidence_summary",
    ):
        if key in data:
            val = data[key]
            if isinstance(val, list):
                base[key] = val
            elif isinstance(val, str):
                base[key] = val

    base["plain_language"] = _derive_plain_language(base)
    if not base.get("clinical_assessment"):
        base["clinical_assessment"] = _format_clinical_assessment(
            data.get("clinical_findings") or data.get("key_events") or []
        )

    return base


def map_standard_to_bluhealth(standard: Dict[str, Any]) -> Dict[str, Any]:
    """
    Map generic reference sections to BluHealth template schema.
    Used when formatter produces standard structure.
    """
    intro = standard.get("Introduction", {})
    background = standard.get("Background", {})
    findings = standard.get("Findings", {})
    evidence = standard.get("Evidence", {})
    timeline = standard.get("Timeline", {})
    entities = standard.get("Entities", {})
    relationships = standard.get("Relationships", {})
    risk = standard.get("Risk_Analysis", {})
    recommendations = standard.get("Recommendations", {})
    conclusion = standard.get("Conclusion", {})

    member = intro if isinstance(intro, dict) else {}
    if not member.get("patient_name") and isinstance(entities, dict):
        persons = entities.get("persons") or entities.get("people") or []
        if persons and isinstance(persons[0], dict):
            member["patient_name"] = persons[0].get("name", "")
        elif persons:
            member["patient_name"] = str(persons[0])

    timeline_list = []
    if isinstance(timeline, list):
        timeline_list = timeline
    elif isinstance(timeline, dict):
        events = timeline.get("events") or timeline.get("entries") or []
        timeline_list = events if isinstance(events, list) else []

    findings_list = []
    if isinstance(findings, list):
        findings_list = findings
    elif isinstance(findings, dict):
        items = findings.get("items") or findings.get("entries") or [findings]
        findings_list = items if isinstance(items, list) else [findings]

    recs = []
    if isinstance(recommendations, list):
        recs = recommendations
    elif isinstance(recommendations, dict):
        recs = recommendations.get("items") or recommendations.get("entries") or []
        if isinstance(recs, str):
            recs = [recs]

    return {
        "member_details": {
            "patient_name": _text(member.get("patient_name") or member.get("subject")),
            "age_sex": _text(member.get("age_sex") or member.get("demographics")),
            "review_date": _text(member.get("review_date") or member.get("date")),
        },
        "executive_summary": {
            "most_significant_finding": _text(findings.get("summary") if isinstance(findings, dict) else findings_list[0] if findings_list else ""),
            "background": _text(background.get("summary") if isinstance(background, dict) else background),
            "central_management_tension": _text(risk.get("summary") if isinstance(risk, dict) else risk),
        },
        "timeline": _normalize_timeline(timeline_list),
        "detailed_findings": _normalize_findings(findings_list),
        "clinical_assessment": _text(conclusion.get("assessment") if isinstance(conclusion, dict) else conclusion),
        "recommendations": [_text(r) for r in recs if r],
        "prognosis": _text(conclusion.get("prognosis") if isinstance(conclusion, dict) else ""),
        "plain_language": {
            "most_important": _text(intro.get("plain_summary") if isinstance(intro, dict) else ""),
            "going_well": _text(findings.get("positive") if isinstance(findings, dict) else ""),
            "needs_attention": _text(findings.get("concerns") if isinstance(findings, dict) else ""),
            "hardest_decision": _text(risk.get("key_decision") if isinstance(risk, dict) else ""),
            "additional_context": _text(background.get("context") if isinstance(background, dict) else ""),
        },
        "questions_for_doctors": as_list(conclusion.get("questions") if isinstance(conclusion, dict) else []),
        "glossary": as_list(conclusion.get("glossary") if isinstance(conclusion, dict) else []),
        "provider_details": {
            "hospital": _text(entities.get("organization") if isinstance(entities, dict) else ""),
            "doctor": _text(entities.get("physician") if isinstance(entities, dict) else ""),
        },
        "entities": entities if isinstance(entities, (list, dict)) else [],
        "relationships": relationships if isinstance(relationships, (list, dict)) else [],
        "evidence": evidence if isinstance(evidence, (list, dict)) else [],
    }


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return value.get("text") or value.get("summary") or value.get("content") or str(value)
    if isinstance(value, list):
        return "; ".join(_text(v) for v in value[:3])
    return str(value).strip()


def _normalize_timeline(entries: List) -> List[Dict[str, str]]:
    result = []
    for item in entries:
        if isinstance(item, dict):
            result.append({
                "date": _text(item.get("date")),
                "investigation": _text(item.get("investigation") or item.get("event") or item.get("title")),
                "key_finding": _text(item.get("key_finding") or item.get("finding") or item.get("description")),
            })
        elif item:
            result.append({"date": "", "investigation": _text(item), "key_finding": ""})
    return result


def _normalize_findings(entries: List) -> List[Dict[str, str]]:
    result = []
    for item in entries:
        if isinstance(item, dict):
            result.append({
                "title": _text(item.get("title") or item.get("category")),
                "content": _text(item.get("content") or item.get("finding") or item.get("description")),
            })
        elif item:
            result.append({"title": "Finding", "content": _text(item)})
    return result


def validate_bluhealth_output(data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate completeness of BluHealth structured output."""
    issues = []
    warnings = []

    member = as_mapping(data.get("member_details"))
    if not member.get("patient_name"):
        warnings.append("Missing patient/member name")

    if not data.get("timeline"):
        issues.append("Missing timeline entries")

    executive_summary = as_mapping(data.get("executive_summary"))
    if not data.get("detailed_findings") and not executive_summary.get("most_significant_finding"):
        issues.append("Missing findings")

    if not data.get("recommendations"):
        warnings.append("Missing recommendations")

    if not data.get("clinical_assessment") and not executive_summary.get("background"):
        warnings.append("Missing clinical assessment or background")

    mandatory_empty = []
    for section in MANDATORY_SECTIONS:
        mapped = _has_content(data, section)
        if not mapped:
            mandatory_empty.append(section)

    passed = len(issues) == 0
    grounding = as_mapping(data.get("_grounding_validation"))
    return {
        "passed": passed,
        "issues": issues,
        "warnings": warnings,
        "mandatory_empty": mandatory_empty,
        "score": max(0, 100 - len(issues) * 20 - len(warnings) * 5),
        "grounding": grounding,
    }


def _has_content(data: Dict, section: str) -> bool:
    mapping = {
        "Introduction": data.get("member_details"),
        "Background": as_mapping(data.get("executive_summary")).get("background"),
        "Findings": data.get("detailed_findings"),
        "Timeline": data.get("timeline"),
        "Recommendations": data.get("recommendations"),
        "Conclusion": data.get("clinical_assessment") or data.get("prognosis"),
    }
    val = mapping.get(section)
    if isinstance(val, list):
        return len(val) > 0
    if isinstance(val, dict):
        return any(v for v in val.values() if v)
    return bool(val)


def _format_clinical_assessment(value: Any) -> str:
    if value is None or is_placeholder(value):
        return ""
    if isinstance(value, str):
        text = humanize_report_text(
            value, ("assessment", "summary", "finding", "content", "text")
        )
        if text:
            return text
    if isinstance(value, list):
        lines = []
        for item in value:
            line = humanize_report_text(
                item,
                ("finding", "assessment", "content", "text", "description", "event"),
            )
            if line:
                lines.append(line)
        return "\n".join(lines)
    if isinstance(value, dict):
        return humanize_report_text(
            value, ("assessment", "summary", "finding", "content", "text")
        )
    return humanize_report_text(value)


def _derive_plain_language(data: Dict[str, Any]) -> Dict[str, str]:
    plain = dict(as_mapping(data.get("plain_language")))
    es = as_mapping(data.get("executive_summary"))
    if not plain.get("most_important") and es.get("most_significant_finding"):
        plain["most_important"] = humanize_report_text(es.get("most_significant_finding"))
    if not plain.get("additional_context") and es.get("background"):
        plain["additional_context"] = humanize_report_text(es.get("background"))
    if not plain.get("hardest_decision"):
        recs = data.get("recommendations") or []
        if recs:
            plain["hardest_decision"] = format_recommendation(recs[0])
        elif es.get("central_management_tension"):
            plain["hardest_decision"] = humanize_report_text(es.get("central_management_tension"))
    return {k: v for k, v in plain.items() if v}


def finalize_bluhealth_report(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize, enrich, and strip placeholders before DOCX/markdown output."""
    normalized = normalize_bluhealth_json(data)
    return clean_report_for_display(normalized)
