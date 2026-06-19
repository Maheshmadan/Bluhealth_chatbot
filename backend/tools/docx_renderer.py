"""
Generic DOCX renderer — iterates document model sections and renders typed content blocks.

No paragraph indices, no template slot mapping, no hardcoded medical section logic.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

from tools.docx_style_template import create_styled_document, default_style_info


class GenericDocxRenderer:
    """Renders a structured document model to DOCX sequentially."""

    PRIMARY = RGBColor(0, 102, 153)
    DARK = RGBColor(51, 51, 51)
    MUTED = RGBColor(100, 100, 100)
    WARNING_BG = "FFF3CD"
    TABLE_HEADER_BG = "006699"
    TABLE_ALT_BG = "E6F0F5"

    def __init__(
        self,
        style_template_path: Optional[str] = None,
        style_info: Optional[Dict[str, Any]] = None,
    ):
        self.style_template_path = style_template_path
        self.style_info = style_info or default_style_info()
        self.doc: Optional[Document] = None

    @staticmethod
    def _sanitize(text: str) -> str:
        text = str(text or "").replace("\x00", "")
        return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)

    def render(self, document_model: Dict[str, Any], output_path: str) -> str:
        self.doc = create_styled_document(self.style_template_path)
        self._render_branding(document_model)
        self._render_title(document_model.get("title") or "Medical Review Report")

        for section in document_model.get("sections") or []:
            self._render_section(section)

        appendix = document_model.get("appendix")
        if appendix:
            self._render_page_break()
            self._render_title(appendix.get("title") or "Appendix", size=18)
            for section in appendix.get("sections") or []:
                self._render_section(section)

        self._render_disclaimer()
        self._ensure_page_numbers()
        self.doc.save(output_path)
        print(f"  - Generic DOCX renderer saved: {output_path}")
        return output_path

    def _fonts(self) -> Dict[str, int]:
        return self.style_info.get("fonts") or {}

    def _render_branding(self, model: Dict[str, Any]) -> None:
        brand = model.get("brand") or {}
        if not brand:
            return
        if self.style_template_path:
            return

        doc = self.doc
        assert doc is not None

        header = doc.sections[0].header
        if header.paragraphs:
            hp = header.paragraphs[0]
            hp.clear()
            hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r1 = hp.add_run(brand.get("name") or "BluHealth")
            r1.bold = True
            r1.font.size = Pt(14)
            r1.font.color.rgb = self.PRIMARY
            r2 = hp.add_run(" | Medical Review Report")
            r2.font.size = Pt(10)
            r2.font.color.rgb = self.DARK

        for text, size, bold, color in (
            (brand.get("name"), 28, True, self.PRIMARY),
            (brand.get("tagline"), 12, False, self.DARK),
            (brand.get("organization"), 9, False, self.MUTED),
        ):
            if not text:
                continue
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(self._sanitize(text))
            run.font.size = Pt(size)
            run.bold = bold
            if color == self.MUTED:
                run.italic = True
            run.font.color.rgb = color

        self._horizontal_rule()
        doc.add_paragraph()

    def _render_title(self, text: str, size: Optional[int] = None) -> None:
        doc = self.doc
        assert doc is not None
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(8)
        run = p.add_run(self._sanitize(text))
        run.bold = True
        run.font.size = Pt(size or self._fonts().get("title_pt", 16))
        run.font.color.rgb = self.PRIMARY

    def _render_section(self, section: Dict[str, Any]) -> None:
        title = section.get("title")
        if title:
            self._render_heading(title, level=section.get("level", 1))
        for block in section.get("content") or []:
            if isinstance(block, dict):
                self._render_block(block)

    def _render_heading(self, text: str, level: int = 1) -> None:
        doc = self.doc
        assert doc is not None
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(self._sanitize(text))
        run.bold = True
        sizes = {1: 12, 2: 11, 3: 10}
        run.font.size = Pt(sizes.get(level, 11))
        run.font.color.rgb = self.PRIMARY
        self._heading_underline(p)

    def _heading_underline(self, paragraph) -> None:
        p_pr = paragraph._p.get_or_add_pPr()
        p_bdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "4")
        bottom.set(qn("w:space"), "1")
        bottom.set(qn("w:color"), "006699")
        p_bdr.append(bottom)
        p_pr.append(p_bdr)

    def _horizontal_rule(self) -> None:
        doc = self.doc
        assert doc is not None
        p = doc.add_paragraph()
        self._heading_underline(p)

    def _render_block(self, block: Dict[str, Any]) -> None:
        block_type = block.get("type")
        handlers = {
            "paragraph": self._render_paragraph,
            "labeled_paragraph": self._render_labeled_paragraph,
            "bullet_list": self._render_bullet_list,
            "table": self._render_table,
            "timeline": self._render_table,
            "key_value": self._render_key_value,
            "warning": self._render_warning,
            "citation": self._render_citation,
            "heading": self._render_subheading,
            "page_break": lambda _b: self._render_page_break(),
        }
        handler = handlers.get(block_type)
        if handler:
            handler(block)

    def _render_paragraph(self, block: Dict[str, Any]) -> None:
        text = self._sanitize(block.get("text") or "")
        if not text:
            return
        doc = self.doc
        assert doc is not None
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
            p = doc.add_paragraph()
            run = p.add_run(line)
            run.font.size = Pt(self._fonts().get("body_pt", 11))
            p.paragraph_format.space_after = Pt(4)

    def _render_labeled_paragraph(self, block: Dict[str, Any]) -> None:
        label = self._sanitize(block.get("label") or "")
        text = self._sanitize(block.get("text") or "")
        if not text:
            return
        doc = self.doc
        assert doc is not None
        p = doc.add_paragraph()
        if label:
            lr = p.add_run(f"{label}: ")
            lr.bold = True
            lr.font.size = Pt(self._fonts().get("body_pt", 11))
            lr.font.color.rgb = self.DARK
        tr = p.add_run(text)
        tr.font.size = Pt(self._fonts().get("body_pt", 11))
        p.paragraph_format.space_after = Pt(6)

    def _render_bullet_list(self, block: Dict[str, Any]) -> None:
        for item in block.get("items") or []:
            text = self._sanitize(item)
            if not text:
                continue
            doc = self.doc
            assert doc is not None
            p = doc.add_paragraph()
            body_pt = Pt(self._fonts().get("body_pt", 11))
            bullet = p.add_run("• ")
            bullet.font.size = body_pt
            run = p.add_run(text)
            run.font.size = body_pt
            p.paragraph_format.space_after = Pt(3)

    def _render_subheading(self, block: Dict[str, Any]) -> None:
        text = block.get("text") or ""
        if text:
            self._render_heading(text, level=block.get("level", 2))

    def _render_table(self, block: Dict[str, Any]) -> None:
        headers = block.get("headers") or []
        rows = block.get("rows") or []
        if not headers and not rows:
            return
        doc = self.doc
        assert doc is not None
        col_count = len(headers) if headers else (len(rows[0]) if rows else 1)
        table = doc.add_table(rows=1 if headers else 0, cols=col_count)
        self._apply_table_style(table)

        if headers:
            for idx, label in enumerate(headers):
                cell = table.rows[0].cells[idx]
                cell.text = self._sanitize(label)
                self._style_header_cell(cell)

        for row_idx, row_data in enumerate(rows):
            row_cells = table.add_row().cells
            for idx, value in enumerate(row_data[:col_count]):
                row_cells[idx].text = self._sanitize(str(value))
                if row_idx % 2 == 1:
                    self._shade_cell(row_cells[idx], self.TABLE_ALT_BG)

        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(6)

    def _render_key_value(self, block: Dict[str, Any]) -> None:
        rows = block.get("rows") or []
        if not rows:
            return
        doc = self.doc
        assert doc is not None
        table = doc.add_table(rows=0, cols=2)
        self._apply_table_style(table)
        for item in rows:
            if not isinstance(item, dict):
                continue
            label = self._sanitize(item.get("label") or "")
            value = self._sanitize(item.get("value") or "")
            if not label and not value:
                continue
            cells = table.add_row().cells
            lr = cells[0].paragraphs[0].add_run(label)
            lr.bold = True
            lr.font.size = Pt(10)
            cells[1].paragraphs[0].add_run(value).font.size = Pt(10)

    def _render_warning(self, block: Dict[str, Any]) -> None:
        text = self._sanitize(block.get("text") or "")
        if not text:
            return
        doc = self.doc
        assert doc is not None
        table = doc.add_table(rows=1, cols=1)
        cell = table.rows[0].cells[0]
        self._shade_cell(cell, self.WARNING_BG)
        run = cell.paragraphs[0].add_run(text)
        run.font.size = Pt(10)
        run.bold = True

    def _render_citation(self, block: Dict[str, Any]) -> None:
        quote = self._sanitize(block.get("quote") or block.get("text") or "")
        if not quote:
            return
        page = block.get("page")
        prefix = f"[p.{page}] " if page else ""
        doc = self.doc
        assert doc is not None
        p = doc.add_paragraph()
        run = p.add_run(prefix + quote)
        run.italic = True
        run.font.size = Pt(9)
        run.font.color.rgb = self.MUTED

    def _render_page_break(self) -> None:
        doc = self.doc
        assert doc is not None
        p = doc.add_paragraph()
        run = p.add_run()
        run.add_break(WD_BREAK.PAGE)

    def _apply_table_style(self, table) -> None:
        for name in ("Table Grid", "Light Grid", "Medium Grid 1", "Table Normal"):
            try:
                table.style = name
                return
            except KeyError:
                continue

    def _style_header_cell(self, cell) -> None:
        para = cell.paragraphs[0]
        for run in para.runs:
            run.bold = True
            run.font.size = Pt(10)
            run.font.color.rgb = RGBColor(255, 255, 255)
        tc = cell._tc
        tc_pr = tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), self.TABLE_HEADER_BG)
        tc_pr.append(shd)

    def _shade_cell(self, cell, fill: str) -> None:
        tc = cell._tc
        tc_pr = tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill)
        tc_pr.append(shd)

    def _render_disclaimer(self) -> None:
        doc = self.doc
        assert doc is not None
        doc.add_paragraph()
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(18)
        run = p.add_run("DISCLAIMER")
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = self.DARK

        text = (
            "Prepared by BluHealth (a healthcare initiative of Blue Cloud Softech Solutions Limited) "
            "as a care-coordination summary. This is not a diagnosis or medical advice; "
            "all clinical decisions rest with the treating doctors."
        )
        p2 = doc.add_paragraph()
        r2 = p2.add_run(text)
        r2.font.size = Pt(9)
        r2.italic = True
        r2.font.color.rgb = self.MUTED

    def _ensure_page_numbers(self) -> None:
        if not self.doc or not self.doc.sections:
            return
        footer = self.doc.sections[0].footer
        para = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        if para.text.strip():
            return
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run("BluHealth Medical Review Report | Confidential | Page ")
        run.font.size = Pt(8)
        run.italic = True
        run.font.color.rgb = RGBColor(128, 128, 128)
        self._add_page_field(para, "PAGE")
        para.add_run(" of ").font.size = Pt(8)
        self._add_page_field(para, "NUMPAGES")

    @staticmethod
    def _add_page_field(paragraph, field_code: str) -> None:
        run = paragraph.add_run()
        fld_char_begin = OxmlElement("w:fldChar")
        fld_char_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = field_code
        fld_char_sep = OxmlElement("w:fldChar")
        fld_char_sep.set(qn("w:fldCharType"), "separate")
        fld_char_end = OxmlElement("w:fldChar")
        fld_char_end.set(qn("w:fldCharType"), "end")
        run._r.append(fld_char_begin)
        run._r.append(instr)
        run._r.append(fld_char_sep)
        run._r.append(fld_char_end)
