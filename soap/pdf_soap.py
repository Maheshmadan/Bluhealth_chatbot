from __future__ import annotations

import re
from datetime import datetime
from html import escape
from io import BytesIO
from pypdf import PdfReader
from xhtml2pdf import pisa
from stt import analyze_conversation

SECTION_PATTERNS = [
    ("subjective", re.compile(r"^S\s*[-–]\s*Subjective\s*$", re.I)),
    ("objective", re.compile(r"^O\s*[-–]\s*Objective\s*$", re.I)),
    ("assessment", re.compile(r"^A\s*[-–]\s*Assessment\s*$", re.I)),
    ("plan", re.compile(r"^P\s*[-–]\s*Plan\s*$", re.I)),
    ("summary", re.compile(r"^Conversation\s+Summary\s*$", re.I)),
]

FONT_CONFIGS = [
    {"body": "9pt", "title": "10pt", "banner": "20pt", "line": "1.35"},
    {"body": "8.5pt", "title": "9.5pt", "banner": "18pt", "line": "1.3"},
    {"body": "8pt", "title": "9pt", "banner": "17pt", "line": "1.25"},
    {"body": "7.5pt", "title": "8.5pt", "banner": "16pt", "line": "1.2"},
    {"body": "7pt", "title": "8pt", "banner": "15pt", "line": "1.15"},
    {"body": "6.5pt", "title": "7.5pt", "banner": "14pt", "line": "1.1"},
]


def _match_section(line: str) -> str | None:
    stripped = line.strip()
    for key, pattern in SECTION_PATTERNS:
        if pattern.match(stripped):
            return key
    return None


def parse_soap_note(soap_note: str) -> dict[str, str]:
    sections: dict[str, str] = {"subjective": "",
        "objective": "","assessment": "",
        "plan": "","summary": ""}
    current: str | None = None

    for line in soap_note.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper() == "SOAP NOTE":
            continue

        section = _match_section(stripped)
        if section:
            current = section
            continue

        if current:
            sections[current] += stripped + "\n"

    for key in sections:
        sections[key] = sections[key].strip()

    return sections


def _format_body(text: str) -> str:
    if not text:
        return '<span style="color:#95a5a6;font-style:italic;">—</span>'
    return escape(text).replace("\n", "<br/>")


def _build_html(sections: dict[str, str], fonts: dict[str, str]) -> str:
    date_str = datetime.now().strftime("%B %d, %Y")
    return f"""<!DOCTYPE html>
<html>
<head>
<style>
@page {{
    size: A4;
    margin: 10mm 12mm 14mm 12mm;
    @frame footer {{
        -pdf-frame-content: footerContent;
        bottom: 0mm;
        margin-left: 12mm;
        margin-right: 12mm;
        height: 8mm;
    }}
}}
body {{
    font-family: Helvetica, Arial, sans-serif;
    font-size: {fonts["body"]};
    color: #2c3e50;
    line-height: {fonts["line"]};
    margin: 0;
}}
.header {{
    background-color: #1e4e8a;
    color: #ffffff;
    padding: 12px 16px;
    margin-bottom: 8px;
}}
.header-accent {{
    height: 3px;
    background-color: #3498db;
    margin-bottom: 8px;
}}
.header h1 {{
    margin: 0;
    font-size: {fonts["banner"]};
    letter-spacing: 0.5px;
}}
.header .meta {{
    margin-top: 3px;
    font-size: 7.5pt;
    color: #c5d9f1;
}}
.grid {{
    width: 100%;
    border-collapse: separate;
    border-spacing: 6px 6px;
}}
.grid td {{
    width: 50%;
    vertical-align: top;
    border: 1px solid #d5dde8;
    padding: 8px 10px;
    background-color: #fafbfd;
}}
.section-title {{
    font-size: {fonts["title"]};
    font-weight: bold;
    margin-bottom: 5px;
    padding-bottom: 3px;
    border-bottom: 2px solid;
}}
.s {{ color: #2e7d32; border-color: #2e7d32; }}
.o {{ color: #1565c0; border-color: #1565c0; }}
.a {{ color: #e67e22; border-color: #e67e22; }}
.p {{ color: #8e44ad; border-color: #8e44ad; }}
.summary-box {{
    border: 1px solid #d5dde8;
    padding: 8px 10px;
    margin-top: 2px;
    background-color: #f4f6f8;
}}
.summary-title {{
    color: #607d8b;
    border-color: #607d8b;
}}
.footer {{
    text-align: center;
    font-size: 7pt;
    color: #95a5a6;
}}
</style>
</head>
<body>
<div class="header">
    <h1>SOAP NOTE</h1>
    <div class="meta">{date_str} &nbsp;|&nbsp; Clinical Documentation</div>
</div>
<div class="header-accent"></div>

<table class="grid">
<tr>
<td>
    <div class="section-title s">S &mdash; Subjective</div>
    <div>{_format_body(sections["subjective"])}</div>
</td>
<td>
    <div class="section-title o">O &mdash; Objective</div>
    <div>{_format_body(sections["objective"])}</div>
</td>
</tr>
<tr>
<td>
    <div class="section-title a">A &mdash; Assessment</div>
    <div>{_format_body(sections["assessment"])}</div>
</td>
<td>
    <div class="section-title p">P &mdash; Plan</div>
    <div>{_format_body(sections["plan"])}</div>
</td>
</tr>
</table>

<div class="summary-box">
    <div class="section-title summary-title">Conversation Summary</div>
    <div>{_format_body(sections["summary"])}</div>
</div>

<div id="footerContent">
    <div class="footer">Confidential Medical Record</div>
</div>
</body>
</html>"""


def _html_to_pdf(html: str) -> bytes:
    buffer = BytesIO()
    result = pisa.CreatePDF(html, dest=buffer, encoding="utf-8")
    if result.err:
        raise RuntimeError("PDF rendering failed")
    return buffer.getvalue()


def _page_count(pdf_bytes: bytes) -> int:
    return len(PdfReader(BytesIO(pdf_bytes)).pages)


def soap_text_to_pdf(soap_note: str) -> bytes:
    sections = parse_soap_note(soap_note)
    pdf_bytes: bytes | None = None
    for fonts in FONT_CONFIGS:
        html = _build_html(sections, fonts)
        pdf_bytes = _html_to_pdf(html)
        if _page_count(pdf_bytes) <= 2:
            break

    assert pdf_bytes is not None
    return pdf_bytes


def generate_soap_pdf(conversation: str) -> tuple[bytes | None, str | None]:
    soap_note = analyze_conversation(conversation)
    if soap_note.startswith("ERROR"):
        return None, soap_note
    try:
        pdf_bytes = soap_text_to_pdf(soap_note)
        return pdf_bytes, None
    except Exception as e:
        return None, f"ERROR_GENERATING_PDF: {e}"
