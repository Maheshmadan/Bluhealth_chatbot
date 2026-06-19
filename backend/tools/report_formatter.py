"""Shared BluHealth report formatting (markdown, chat summary, database records)."""

from typing import Any, Dict, List, Optional, Tuple

from tools.report_docx_prep import filter_key_events, prepare_report_for_docx
from tools.response_sanitizer import clean_report_data, clean_string, is_placeholder

_EMPTY_REPORT_MESSAGE = (
    "The document was processed, but no structured findings could be extracted with confidence."
)


def _curate_report(data: Dict[str, Any]) -> Dict[str, Any]:
    """Clean placeholders and backfill displayable content for user-facing output."""
    return prepare_report_for_docx(clean_report_data(data))


def _collapse_blank_lines(lines: List[str]) -> List[str]:
    """Remove consecutive blank lines and trailing whitespace."""
    collapsed: List[str] = []
    prev_blank = False
    for line in lines:
        is_blank = not line.strip()
        if is_blank:
            if not prev_blank and collapsed:
                collapsed.append("")
            prev_blank = True
            continue
        collapsed.append(line.rstrip())
        prev_blank = False
    while collapsed and not collapsed[-1].strip():
        collapsed.pop()
    return collapsed


def _section_heading(title: str, level: int = 2) -> str:
    return f"{'#' * level} {title}"


def _append_section(
    sections: List[List[str]],
    title: str,
    body_lines: List[str],
    *,
    level: int = 2,
) -> None:
    """Add a section only when it has non-empty body content."""
    body = _collapse_blank_lines([ln for ln in body_lines if ln is not None and ln.strip()])
    if not body:
        return
    sections.append([_section_heading(title, level), "", *body, ""])


def _format_patient_header(member: Dict[str, Any], *, compact: bool = False) -> List[str]:
    if not isinstance(member, dict):
        return []
    fields: List[Tuple[str, str]] = []
    for label, key in (
        ("Patient", "patient_name"),
        ("Age / Sex", "age_sex"),
        ("Review date", "review_date"),
    ):
        text = clean_string(member.get(key))
        if text:
            fields.append((label, text))
    if not fields:
        return []
    if compact:
        return [" · ".join(f"**{label}:** {value}" for label, value in fields), ""]
    return [f"**{label}:** {value}" for label, value in fields] + [""]


def _format_executive_summary(es: Any, *, style: str = "chat") -> List[str]:
    if not isinstance(es, dict):
        return []
    field_defs = (
        ("most_significant_finding", "Most significant finding", "Most Significant Finding"),
        ("background", "Background", "Background"),
        ("central_management_tension", "Central management tension", "Central Management Tension"),
    )
    lines: List[str] = []
    for key, chat_label, md_label in field_defs:
        text = clean_string(es.get(key))
        if not text:
            continue
        label = chat_label if style == "chat" else md_label
        if style == "chat":
            lines.append(f"- **{label}:** {text}")
        else:
            lines.append(f"**{label}:** {text}")
    return lines


def _format_findings(
    findings: Any,
    *,
    limit: Optional[int] = 6,
    style: str = "chat",
) -> List[str]:
    lines: List[str] = []
    items = findings or []
    if limit is not None:
        items = items[:limit]
    for finding in items:
        if isinstance(finding, dict):
            title = clean_string(finding.get("title")) or "Finding"
            content = clean_string(finding.get("content"))
            if not content:
                continue
            if style == "chat":
                prefix = f"**{title}:** " if finding.get("highlight") else f"{title}: "
                lines.append(f"- {prefix}{content}")
            else:
                page = finding.get("page")
                page_suffix = f" (p.{page})" if page not in (None, "", "?") else ""
                lines.append(f"### {title}{page_suffix}")
                lines.append(content)
                quote = clean_string(finding.get("evidence_quote"))
                if quote:
                    lines.append(f"> \"{quote}\"")
                lines.append("")
        elif isinstance(finding, str) and not is_placeholder(finding):
            text = clean_string(finding)
            if text:
                lines.append(f"- {text}" if style == "chat" else text)
    return _collapse_blank_lines(lines)


def _format_timeline_rows(timeline: Any) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for row in timeline or []:
        if not isinstance(row, dict):
            continue
        date = clean_string(row.get("date")) or ""
        investigation = clean_string(row.get("investigation")) or ""
        key_finding = clean_string(row.get("key_finding")) or ""
        page = str(row.get("page") or "")
        cells = [date, investigation, key_finding, page]
        if _table_row_meaningful(cells):
            rows.append({
                "date": date,
                "investigation": investigation,
                "key_finding": key_finding,
                "page": page,
            })
    return rows


def _format_timeline(timeline: Any, *, style: str = "chat") -> List[str]:
    rows = _format_timeline_rows(timeline)
    if not rows:
        return []
    if style == "chat":
        lines: List[str] = []
        for row in rows:
            parts = [p for p in (row["date"], row["investigation"], row["key_finding"]) if p]
            if parts:
                lines.append(f"- {' — '.join(parts)}")
        return lines
    md_rows = [
        f"| {row['date']} | {row['investigation']} | {row['key_finding']} | {row['page']} |"
        for row in rows
    ]
    return [
        "| Date | Investigation | Key Finding | Page |",
        "|---|---|---|---|",
        *md_rows,
    ]


def _format_plain_language(plain: Any, *, compact: bool = True) -> List[str]:
    if not isinstance(plain, dict):
        return []
    field_defs = (
        ("most_important", "Key takeaway"),
        ("going_well", "Results within normal limits"),
        ("needs_attention", "Needs attention"),
        ("hardest_decision", "Follow-up plan"),
        ("additional_context", "Background"),
    )
    lines: List[str] = []
    for key, label in field_defs:
        text = clean_string(plain.get(key))
        if not text:
            continue
        if compact:
            lines.append(f"- **{label}:** {text}")
        else:
            lines.append(f"**{label}:** {text}")
    return lines


def _format_bullet_list(items: Any) -> List[str]:
    lines: List[str] = []
    for item in items or []:
        text = clean_string(item) if isinstance(item, str) else None
        if text:
            lines.append(f"- {text}")
    return lines


def _format_numbered_list(items: Any) -> List[str]:
    lines: List[str] = []
    for idx, item in enumerate(items or [], start=1):
        text = clean_string(item) if isinstance(item, str) else None
        if text:
            lines.append(f"{idx}. {text}")
    return lines


def _assemble_report(sections: List[List[str]], *, fallback: str = _EMPTY_REPORT_MESSAGE) -> str:
    if not sections:
        return fallback
    lines = _collapse_blank_lines([line for section in sections for line in section])
    return "\n".join(lines).strip() if lines else fallback


def _format_appendix_entities(entities: List) -> List[str]:
    lines = []
    for e in entities:
        if not isinstance(e, dict):
            if e and not is_placeholder(e):
                lines.append(str(e))
            continue
        name = clean_string(e.get("name")) or clean_string(e.get("title"))
        role = clean_string(e.get("role_or_description") or e.get("description"))
        entity_type = clean_string(e.get("type"))
        page = e.get("page", "?")
        if not name and not role:
            continue
        label = name or "Entity"
        detail_parts = [p for p in (entity_type, role) if p]
        detail = ": ".join(detail_parts) if detail_parts else (role or "")
        if detail:
            lines.append(f"{label} ({detail}) [p.{page}]")
        else:
            lines.append(f"{label} [p.{page}]")
    return lines


def _format_appendix_events(events: List) -> List[str]:
    lines = []
    for e in events:
        if not isinstance(e, dict):
            continue
        date = clean_string(e.get("date"))
        event = clean_string(e.get("event"))
        significance = clean_string(e.get("significance"))
        if not event and not significance:
            continue
        parts = [p for p in (date, event) if p]
        headline = ": ".join(parts) if parts else (event or "")
        if significance:
            lines.append(f"{headline} — {significance}")
        else:
            lines.append(headline)
    return lines


def _format_appendix_financial(items: List) -> List[str]:
    lines = []
    for f in items:
        if not isinstance(f, dict):
            continue
        category = clean_string(f.get("category"))
        amount = clean_string(f.get("amount"))
        currency = clean_string(f.get("currency"))
        description = clean_string(f.get("description"))
        if not any((category, amount, description)):
            continue
        amount_part = " ".join(p for p in (amount, currency) if p)
        headline = category or "Financial item"
        if amount_part and description:
            lines.append(f"{headline}: {amount_part} — {description}")
        elif amount_part:
            lines.append(f"{headline}: {amount_part}")
        else:
            lines.append(f"{headline}: {description}")
    return lines


def _format_appendix_relationships(items: List) -> List[str]:
    lines = []
    for r in items:
        if not isinstance(r, dict):
            continue
        entity_a = clean_string(r.get("entity_a"))
        entity_b = clean_string(r.get("entity_b"))
        rel = clean_string(r.get("relationship_type"))
        if not entity_a and not entity_b:
            continue
        if rel:
            lines.append(f"{entity_a or 'Entity A'} ↔ {entity_b or 'Entity B'}: {rel}")
        else:
            lines.append(f"{entity_a or 'Entity A'} ↔ {entity_b or 'Entity B'}")
    return lines


def _format_appendix_evidence(items: List) -> List[str]:
    lines = []
    for e in items:
        if not isinstance(e, dict):
            continue
        claim = clean_string(e.get("claim"))
        if not claim:
            continue
        quote = clean_string(e.get("quote"))
        page = e.get("page", "?")
        suffix = f' — "{quote}"' if quote else ""
        lines.append(f"{claim} [p.{page}]{suffix}")
    return lines


def _format_appendix_risks(items: List) -> List[str]:
    lines = []
    for r in items:
        if isinstance(r, dict):
            risk = clean_string(r.get("risk"))
            severity = clean_string(r.get("severity"))
            if not risk:
                continue
            label = severity or "Risk"
            lines.append(f"[{label}] {risk}")
        elif r and not is_placeholder(r):
            lines.append(str(r))
    return lines


def build_document_intelligence_appendix(data: Dict[str, Any]) -> List[Tuple[str, List[str]]]:
    """
    Build Document Intelligence Appendix sections for final reports (DOCX, markdown, chat).
    Only includes sections with verified content — no placeholder fields.
    """
    sections: List[Tuple[str, List[str]]] = []

    overview = clean_string(data.get("document_overview"))
    if overview:
        sections.append(("Document Overview", [overview]))

    entities = _format_appendix_entities(data.get("key_entities") or data.get("entities") or [])
    if entities:
        sections.append(("Key Entities", entities))

    events = _format_appendix_events(filter_key_events(data.get("key_events") or []))
    if events:
        sections.append(("Key Events", events))

    financial = _format_appendix_financial(data.get("financial_findings") or [])
    if financial:
        sections.append(("Financial Findings", financial))

    relationships = _format_appendix_relationships(data.get("relationships") or [])
    if relationships:
        sections.append(("Relationships", relationships))

    evidence = _format_appendix_evidence(data.get("evidence_summary") or [])
    if evidence:
        sections.append(("Evidence Summary", evidence))

    risks = _format_appendix_risks(data.get("risk_indicators") or [])
    if risks:
        sections.append(("Risk Indicators", risks))

    return sections


def appendix_to_markdown(data: Dict[str, Any]) -> str:
    """Render Document Intelligence Appendix as markdown."""
    sections = build_document_intelligence_appendix(data)
    if not sections:
        return ""

    lines = ["## Document Intelligence Appendix", ""]
    for title, items in sections:
        lines.append(f"### {title}")
        for item in items:
            lines.append(f"- {item}")
        lines.append("")
    return "\n".join(lines).strip()


def to_chat_summary(data: Dict[str, Any]) -> str:
    """Format structured report as chat-friendly markdown aligned with the Word report."""
    curated = _curate_report(data)
    sections: List[List[str]] = []

    header = _format_patient_header(curated.get("member_details") or {}, compact=True)
    if header:
        sections.append(header)

    exec_lines = _format_executive_summary(curated.get("executive_summary"), style="chat")
    _append_section(sections, "Executive Summary", exec_lines)

    finding_lines = _format_findings(curated.get("detailed_findings"), limit=6, style="chat")
    _append_section(sections, "Key Findings", finding_lines)

    timeline_lines = _format_timeline(curated.get("timeline"), style="chat")
    _append_section(sections, "Timeline", timeline_lines)

    plain_lines = _format_plain_language(curated.get("plain_language"), compact=True)
    _append_section(sections, "In Plain Language", plain_lines)

    rec_lines = _format_numbered_list(curated.get("recommendations"))
    _append_section(sections, "Recommendations", rec_lines)

    question_lines = _format_bullet_list(curated.get("questions_for_doctors"))
    _append_section(sections, "Questions for Your Doctor", question_lines)

    assessment = clean_string(curated.get("clinical_assessment"))
    if assessment:
        _append_section(sections, "Clinical Assessment", [assessment])

    prognosis = clean_string(curated.get("prognosis"))
    if prognosis:
        _append_section(sections, "Prognosis", [prognosis])

    return _assemble_report(sections)


def to_markdown(data: Dict[str, Any]) -> str:
    """Render the full BluHealth report as structured markdown."""
    curated = _curate_report(data)
    sections: List[List[str]] = [["# BluHealth Medical Review Report", ""]]

    header = _format_patient_header(curated.get("member_details") or {})
    if header:
        sections.append(header)

    exec_lines = _format_executive_summary(curated.get("executive_summary"), style="markdown")
    _append_section(sections, "Executive Summary", exec_lines)

    timeline_lines = _format_timeline(curated.get("timeline"), style="markdown")
    _append_section(sections, "Timeline", timeline_lines)

    finding_lines = _format_findings(curated.get("detailed_findings"), limit=None, style="markdown")
    _append_section(sections, "Detailed Findings", finding_lines)

    assessment = clean_string(curated.get("clinical_assessment"))
    if assessment:
        _append_section(sections, "Clinical Assessment", [assessment])

    plain_lines = _format_plain_language(curated.get("plain_language"), compact=False)
    _append_section(sections, "In Plain Language", plain_lines)

    rec_lines = _format_numbered_list(curated.get("recommendations"))
    _append_section(sections, "Recommendations", rec_lines)

    prognosis = clean_string(curated.get("prognosis"))
    if prognosis:
        _append_section(sections, "Prognosis", [prognosis])

    question_lines = _format_bullet_list(curated.get("questions_for_doctors"))
    _append_section(sections, "Questions for Your Doctor", question_lines)

    glossary_rows: List[str] = []
    for item in curated.get("glossary") or []:
        if not isinstance(item, dict):
            continue
        term = clean_string(item.get("term"))
        definition = clean_string(item.get("definition"))
        if term and definition:
            glossary_rows.append(f"| {term} | {definition} |")
    if glossary_rows:
        _append_section(
            sections,
            "Glossary",
            ["| Term | Definition |", "|---|---|", *glossary_rows],
        )

    appendix = appendix_to_markdown(curated)
    if appendix:
        sections.append(appendix.splitlines())

    if len(sections) <= 1:
        return "# BluHealth Medical Review Report\n\nNo verified findings could be extracted from this document."

    return _assemble_report(sections, fallback=(
        "# BluHealth Medical Review Report\n\nNo verified findings could be extracted from this document."
    ))


def _table_row_meaningful(cells: List[str]) -> bool:
    return any(cell.strip() for cell in cells if cell and not is_placeholder(cell))


def to_database_records(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    data = clean_report_data(data)
    records: List[Dict[str, Any]] = [{"table": "members", "fields": data.get("member_details", {})}]
    for i, row in enumerate(data.get("timeline", [])):
        records.append({"table": "timeline", "record_id": i + 1, "fields": row})
    for i, finding in enumerate(data.get("detailed_findings", [])):
        records.append({"table": "findings", "record_id": i + 1, "fields": finding})
    for i, rec in enumerate(data.get("recommendations", [])):
        records.append({"table": "recommendations", "record_id": i + 1, "fields": {"text": rec}})
    for table in ("key_entities", "key_events", "financial_findings", "evidence_summary", "risk_indicators"):
        for i, row in enumerate(data.get(table) or []):
            records.append({"table": table, "record_id": i + 1, "fields": row})
    records.append({
        "table": "report_metadata",
        "fields": {
            "document_overview": data.get("document_overview"),
            "clinical_assessment": data.get("clinical_assessment"),
            "prognosis": data.get("prognosis"),
            "provider": data.get("provider_details"),
        },
    })
    return records
