"""
Structured intermediate representation for generic DOCX rendering.

Content Generation → BluHealth JSON → TemplateDocxPopulator → DOCX
(Falls back to DocumentModel → GenericDocxRenderer when no template file exists.)

The renderer only understands block *types*, not medical semantics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from tools.lab_data_quality import interpret_lab_result, is_valid_lab_result
from tools.reference_schema import _format_clinical_assessment
from tools.report_formatter import build_document_intelligence_appendix
from tools.response_sanitizer import clean_report_data, clean_string, table_row_is_meaningful


def _paragraph(text: str) -> Dict[str, Any]:
    return {"type": "paragraph", "text": text}


def _labeled(label: str, text: str) -> Dict[str, Any]:
    return {"type": "labeled_paragraph", "label": label, "text": text}


def _bullets(items: List[str]) -> Dict[str, Any]:
    return {"type": "bullet_list", "items": [i for i in items if i]}


def _table(headers: List[str], rows: List[List[str]]) -> Dict[str, Any]:
    return {"type": "table", "headers": headers, "rows": rows}


def _timeline(headers: List[str], rows: List[List[str]]) -> Dict[str, Any]:
    return {"type": "timeline", "headers": headers, "rows": rows}


def _key_value(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    return {"type": "key_value", "rows": rows}


def _warning(text: str) -> Dict[str, Any]:
    return {"type": "warning", "text": text}


def _citation(text: str, page: Optional[str] = None, quote: Optional[str] = None) -> Dict[str, Any]:
    block: Dict[str, Any] = {"type": "citation", "text": text}
    if page:
        block["page"] = page
    if quote:
        block["quote"] = quote
    return block


def _section(title: str, content: List[Dict[str, Any]], level: int = 1) -> Optional[Dict[str, Any]]:
    blocks = [b for b in content if b]
    if not blocks:
        return None
    return {"title": title, "level": level, "content": blocks}


def _intro_text(report: Dict[str, Any]) -> str:
    doc_type = (report.get("metadata") or {}).get("document_type") or ""
    if doc_type == "laboratory_report":
        return (
            "This report summarizes laboratory investigations from the uploaded document. "
            "Values are interpreted against reference ranges where available."
        )
    if doc_type == "antenatal":
        return (
            "This report summarizes antenatal screening and related investigations "
            "from the uploaded document."
        )
    return (
        "This report consolidates clinical information extracted from the uploaded document "
        "for care coordination and physician review."
    )


def _patient_block(report: Dict[str, Any]) -> Dict[str, Any]:
    member = report.get("member_details") or {}
    rows = []
    for label, key in (
        ("Patient Name", "patient_name"),
        ("Age / Sex", "age_sex"),
        ("Review Date", "review_date"),
    ):
        value = clean_string(member.get(key))
        if value:
            rows.append({"label": label, "value": value})
    provider = report.get("provider_details") or {}
    for label, key in (("Hospital", "hospital"), ("Physician", "doctor")):
        value = clean_string(provider.get(key))
        if value:
            rows.append({"label": label, "value": value})
    return _key_value(rows)


def _executive_summary_section(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    es = report.get("executive_summary") or {}
    if not isinstance(es, dict):
        return None
    blocks = []
    for key, label in (
        ("most_significant_finding", "Clinical summary"),
        ("background", "Assessment"),
        ("central_management_tension", "Recommended follow-up"),
    ):
        text = clean_string(es.get(key))
        if text:
            blocks.append(_labeled(label, text))
    return _section("Executive Summary", blocks)


def _timeline_section(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    headers = ["Date", "Investigation", "Key Finding", "Page"]
    rows: List[List[str]] = []
    for row in report.get("timeline") or []:
        if not isinstance(row, dict):
            continue
        cells = [
            clean_string(row.get("date")) or "",
            clean_string(row.get("investigation")) or "",
            clean_string(row.get("key_finding")) or "",
            str(row.get("page") or ""),
        ]
        if table_row_is_meaningful(cells):
            rows.append(cells)
    if not rows:
        return None
    return _section("Timeline of Key Events", [_timeline(headers, rows)])


def _detailed_findings_section(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    for finding in report.get("detailed_findings") or []:
        if not isinstance(finding, dict):
            continue
        title = clean_string(finding.get("title"))
        content = clean_string(finding.get("content"))
        if not title and not content:
            continue
        if title:
            blocks.append({"type": "heading", "text": title, "level": 2})
        if content:
            for line in content.split("\n"):
                line = line.strip()
                if line:
                    blocks.append(_paragraph(line))
        quote = clean_string(finding.get("evidence_quote"))
        page = finding.get("page")
        if quote:
            blocks.append(_citation(quote, page=str(page) if page else None))
    return _section("Detailed Findings", blocks)


def _clinical_assessment_section(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    text = clean_string(_format_clinical_assessment(report.get("clinical_assessment")))
    if not text:
        return None
    blocks = [_paragraph(p) for p in text.split("\n") if p.strip()]
    return _section("Clinical Assessment", blocks)


def _plain_language_section(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    plain = report.get("plain_language") or {}
    if not isinstance(plain, dict):
        return None
    blocks = []
    for key, label in (
        ("most_important", "Key takeaway"),
        ("going_well", "Results within normal limits"),
        ("needs_attention", "Results requiring attention"),
        ("hardest_decision", "Follow-up plan"),
        ("additional_context", "Background"),
    ):
        text = clean_string(plain.get(key))
        if text:
            blocks.append(_labeled(label, text))
    return _section("In Plain Language (for the family)", blocks)


def _recommendations_section(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    items = [clean_string(r) for r in (report.get("recommendations") or []) if clean_string(r)]
    if not items:
        return None
    return _section("Recommendations", [_bullets(items)])


def _questions_section(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    items = [clean_string(q) for q in (report.get("questions_for_doctors") or []) if clean_string(q)]
    if not items:
        return None
    return _section("Questions to Ask the Doctors", [_bullets(items)])


def _glossary_section(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rows: List[List[str]] = []
    for item in report.get("glossary") or []:
        if not isinstance(item, dict):
            continue
        term = clean_string(item.get("term"))
        definition = clean_string(item.get("definition"))
        if term and definition:
            rows.append([term, definition])
    if not rows:
        return None
    return _section(
        "Plain-Language Glossary",
        [_table(["Term", "What it means in simple words"], rows)],
    )


def _prognosis_section(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    text = clean_string(report.get("prognosis"))
    if not text:
        return None
    return _section("Prognosis", [_paragraph(text)])


def _confidence_section(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    meta = report.get("metadata") or {}
    confidence = clean_string(meta.get("confidence"))
    coverage = clean_string(meta.get("source_coverage"))
    missing = meta.get("missing_data") or []
    blocks = []
    if confidence:
        blocks.append(_labeled("Confidence", confidence))
    if coverage:
        blocks.append(_labeled("Source coverage", coverage))
    if missing:
        missing_text = "None" if missing == ["None"] else ", ".join(str(m) for m in missing)
        blocks.append(_labeled("Missing data", missing_text))
    return _section("Report Confidence", blocks)


def _lab_results_table_block(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    headers = ["Test", "Result", "Reference Range", "Status", "Source Page"]
    rows: List[List[str]] = []
    seen: set = set()
    for item in (report.get("metadata") or {}).get("evidence_index") or []:
        if not isinstance(item, dict) or not is_valid_lab_result(item):
            continue
        test = clean_string(item.get("test_name"))
        value = clean_string(item.get("value"))
        unit = clean_string(item.get("unit"))
        ref = clean_string(item.get("reference_range")) or "—"
        page = str(item.get("page") or "—")
        if not test or not value:
            continue
        result = f"{value} {unit}".strip() if unit else value
        status = interpret_lab_result(item)
        key = f"{test}|{result}".lower()
        if key in seen:
            continue
        seen.add(key)
        rows.append([test, result, ref, status, page])
    if not rows:
        return None
    return _table(headers, rows)


def _appendix_sections(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    sections: List[Dict[str, Any]] = []
    lab_block = _lab_results_table_block(report)
    if lab_block:
        sec = _section("Laboratory Results (Complete)", [lab_block], level=2)
        if sec:
            sections.append(sec)

    for title, items in build_document_intelligence_appendix(report):
        if title == "Laboratory Results (Complete)":
            continue
        cleaned = [clean_string(i) for i in items if clean_string(i)]
        if not cleaned:
            continue
        sec = _section(title, [_bullets(cleaned)], level=2)
        if sec:
            sections.append(sec)
    return sections


def bluhealth_report_to_document_model(report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Transform finalized BluHealth JSON into a renderer-neutral document model.
    Section titles and ordering are defined here — the renderer only renders blocks.
    """
    report = clean_report_data(report)
    sections: List[Dict[str, Any]] = []

    intro = _intro_text(report)
    patient = _patient_block(report)
    intro_blocks = [_paragraph(intro)]
    if patient.get("rows"):
        intro_blocks.append(patient)
    intro_sec = _section("Report Overview", intro_blocks)
    if intro_sec:
        sections.append(intro_sec)

    builders = (
        _executive_summary_section,
        _timeline_section,
        _detailed_findings_section,
        _clinical_assessment_section,
        _plain_language_section,
        _recommendations_section,
        _prognosis_section,
        _questions_section,
        _glossary_section,
        _confidence_section,
    )
    for builder in builders:
        sec = builder(report)
        if sec:
            sections.append(sec)

    appendix = _appendix_sections(report)
    model: Dict[str, Any] = {
        "title": "Consolidated Medical Review Report",
        "brand": {
            "name": "BluHealth",
            "tagline": "Integrated Health Review & Care Coordination",
            "organization": "A healthcare initiative of Blue Cloud Softech Solutions Limited",
        },
        "patient": report.get("member_details") or {},
        "sections": sections,
    }
    if appendix:
        model["appendix"] = {
            "title": "Source Evidence Appendix",
            "sections": appendix,
        }
    return model


def render_docx_from_report(
    report: Dict[str, Any],
    output_path: str,
    style_template_path: Optional[str] = None,
) -> str:
    """BluHealth JSON → DOCX using the reference template when available."""
    from pathlib import Path

    from config import DEFAULT_TEMPLATE
    from tools.template_populator import TemplateDocxPopulator

    template_path = style_template_path
    if not template_path or not Path(template_path).exists():
        template_path = str(DEFAULT_TEMPLATE) if DEFAULT_TEMPLATE.exists() else None

    if template_path:
        from tools.report_docx_prep import prepare_report_for_docx

        prepared = prepare_report_for_docx(report)
        return TemplateDocxPopulator(template_path).populate(prepared, output_path)

    from tools.docx_renderer import GenericDocxRenderer

    model = bluhealth_report_to_document_model(report)
    renderer = GenericDocxRenderer(style_template_path=None)
    renderer.render(model, output_path)
    return output_path
