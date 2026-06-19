"""
Style-only DOCX template support.

Templates may define logo, fonts, margins, headers/footers, and style definitions.
They must NOT define content slot positions — body content is cleared before render.
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any, Dict, Optional

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches


DEFAULT_PAGE_SETUP = {
    "page_width": 8.5,
    "page_height": 11,
    "left_margin": 1.0,
    "right_margin": 1.0,
    "top_margin": 0.82,
    "bottom_margin": 0.82,
}


def _clear_document_body(doc: Document) -> None:
    """Remove all paragraphs and tables from the document body; preserve styles/headers."""
    body = doc.element.body
    for child in list(body):
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag in ("p", "tbl"):
            body.remove(child)


def _apply_page_setup(doc: Document, page_setup: Dict[str, Any]) -> None:
    if not doc.sections:
        return
    section = doc.sections[0]
    section.page_width = Inches(page_setup.get("page_width", 8.5))
    section.page_height = Inches(page_setup.get("page_height", 11))
    section.left_margin = Inches(page_setup.get("left_margin", 1.0))
    section.right_margin = Inches(page_setup.get("right_margin", 1.0))
    section.top_margin = Inches(page_setup.get("top_margin", 0.82))
    section.bottom_margin = Inches(page_setup.get("bottom_margin", 0.82))


def create_styled_document(style_template_path: Optional[str] = None) -> Document:
    """
    Return a Document ready for dynamic content.

    If a style template path is provided, open it and strip body content so only
    appearance (styles, header/footer, margins) remains.
    """
    if style_template_path and os.path.exists(style_template_path):
        doc = Document(style_template_path)
        _clear_document_body(doc)
        return doc

    doc = Document()
    _apply_page_setup(doc, DEFAULT_PAGE_SETUP)
    return doc


def default_style_info() -> Dict[str, Any]:
    return {
        "page_setup": deepcopy(DEFAULT_PAGE_SETUP),
        "colors": {"primary": "006699", "accent": "0099CC"},
        "fonts": {"title_pt": 16, "heading_pt": 12, "body_pt": 11},
    }
