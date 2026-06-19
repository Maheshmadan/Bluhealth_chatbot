"""
Analyze reference BluHealth DOCX template structure for Agent 7 (Template Mapping).
Extracts section order, heading styles, table indices, and paragraph slot map.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from docx import Document


def analyze_reference_docx(docx_path: str) -> Dict[str, Any]:
    """Return structural metadata from a reference BluHealth DOCX."""
    path = Path(docx_path)
    if not path.exists():
        raise FileNotFoundError(f"Reference DOCX not found: {docx_path}")

    doc = Document(str(path))
    sections: List[Dict[str, Any]] = []
    current_section: Optional[str] = None

    for idx, para in enumerate(doc.paragraphs):
        text = (para.text or "").strip()
        if not text:
            continue
        style_name = para.style.name if para.style else ""
        is_heading = (
            style_name.startswith("Heading")
            or (len(text) < 80 and para.runs and any(r.bold for r in para.runs if r.text))
        )
        if is_heading and len(text) < 100:
            current_section = text
            sections.append({
                "index": idx,
                "title": text,
                "style": style_name,
                "type": "heading",
            })
        elif current_section:
            sections[-1].setdefault("content_paragraphs", []).append({
                "index": idx,
                "preview": text[:120],
                "style": style_name,
            })

    tables = []
    for t_idx, table in enumerate(doc.tables):
        headers = []
        if table.rows:
            headers = [c.text.strip() for c in table.rows[0].cells]
        tables.append({
            "table_index": t_idx,
            "rows": len(table.rows),
            "cols": len(table.columns) if table.rows else 0,
            "headers": headers,
        })

    structure = {
        "source_file": str(path.resolve()),
        "paragraph_count": len(doc.paragraphs),
        "table_count": len(doc.tables),
        "sections": sections,
        "tables": tables,
        "section_order": [s["title"] for s in sections if s.get("type") == "heading"],
        "heading_style": "bold_prefix",
        "brand_color": "006699",
        "writing_style": (
            "Professional medical review narrative; executive summary uses labeled prefixes; "
            "timeline in table format; plain-language section for patient understanding."
        ),
    }
    return structure


def save_template_schema(docx_path: str, output_json: Optional[str] = None) -> str:
    """Analyze DOCX and write JSON schema for template mapping agent."""
    schema = analyze_reference_docx(docx_path)
    out = Path(output_json) if output_json else Path(docx_path).with_suffix(".template_schema.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)
    return str(out)
