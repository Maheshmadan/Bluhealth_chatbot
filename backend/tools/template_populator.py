"""

Template-First DOCX Populator

Clones the reference BluHealth DOCX template and replaces content only,

preserving all formatting, colors, tables, headers, and layout.

"""



import logging

import re

import shutil

from copy import deepcopy

from pathlib import Path

from typing import Any, Dict, List, Optional



from docx import Document



from tools.reference_schema import _format_clinical_assessment

from tools.report_docx_prep import report_has_meaningful_content

from tools.response_sanitizer import is_placeholder



logger = logging.getLogger(__name__)



DISCLAIMER_TEXT = (

    "This document has been prepared by BluHealth as a care-coordination summary. "

    "It is not a diagnosis or medical advice; all clinical decisions rest with "

    "the patient's treating doctors."

)





class TemplateDocxPopulator:

    """

    Populates a BluHealth Medical Review Report template with extracted content.

    The reference DOCX structure, styling, and branding are preserved exactly.

    """



    # Paragraph indices in the reference template (BluHealth Medical Review Report)

    SLOT_DISCLAIMER = 7

    SLOT_EXEC_SUMMARY_HEADING = 8



    SLOT_PATIENT = 4

    SLOT_AGE_SEX = 5

    SLOT_REVIEW_DATE = 6



    SLOT_EXEC_SUMMARY = [9, 10, 11]  # most significant, background, central tension

    SLOT_EXEC_PREFIXES = [

        "Most significant current finding: ",

        "Background: ",

        "Central management tension: ",

    ]



    SLOT_TIMELINE_HEADING = 12

    SLOT_DETAILED_FINDINGS_HEADING = 13

    SLOT_DETAILED_FINDINGS_START = 14

    SLOT_DETAILED_FINDINGS_END = 17



    SLOT_CLINICAL_ASSESSMENT_HEADING = 18

    SLOT_CLINICAL_ASSESSMENT = 19



    SLOT_RECOMMENDATIONS_HEADING = 20

    SLOT_RECOMMENDATIONS_START = 21

    SLOT_RECOMMENDATIONS_END = 26



    SLOT_PROGNOSIS_HEADING = 27

    SLOT_PROGNOSIS = 28



    SLOT_PLAIN_LANGUAGE_HEADING = 29

    SLOT_PLAIN_LANGUAGE_START = 30

    SLOT_PLAIN_LANGUAGE_END = 34

    SLOT_PLAIN_PREFIXES = [

        "The most important point: ",

        "What is going well: ",

        "What needs attention: ",

        "The hardest decision: ",

        "Additional context: ",

    ]



    SLOT_QUESTIONS_HEADING = 35

    SLOT_QUESTIONS_START = 36

    SLOT_QUESTIONS_END = 40



    SLOT_GLOSSARY_HEADING = 41



    TABLE_TIMELINE = 0

    TABLE_GLOSSARY = 1



    @staticmethod

    def _sanitize_text(text: Any) -> str:

        """Ensure text is safe for DOCX XML (no control characters)."""

        if text is None:

            return ""

        cleaned = str(text)

        cleaned = cleaned.replace("\x00", "")

        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", cleaned)

        return cleaned.strip()



    def _display_text(self, value: Any) -> str:

        text = self._sanitize_text(value)

        return "" if is_placeholder(text) else text



    def __init__(self, reference_template_path: str):

        self.reference_template_path = reference_template_path

        self.doc: Optional[Document] = None



    def populate(self, extracted_data: Dict[str, Any], output_path: str) -> str:

        """

        Clone reference template and populate with extracted content.



        Args:

            extracted_data: Template-shaped content from MedicalContentExtractor

            output_path: Path for the generated DOCX file



        Returns:

            Path to the generated DOCX file

        """

        output_path = str(Path(output_path))

        shutil.copy2(self.reference_template_path, output_path)



        self.doc = Document(output_path)

        logger.info("Cloned reference template (formatting preserved)")



        self._populate_disclaimer(extracted_data)

        self._populate_member_details(extracted_data.get("member_details", {}))

        self._populate_executive_summary(extracted_data.get("executive_summary", {}))

        self._populate_timeline_table(extracted_data.get("timeline", []))

        self._populate_detailed_findings(extracted_data.get("detailed_findings", []))

        self._populate_clinical_assessment(extracted_data.get("clinical_assessment", ""))

        self._populate_recommendations(extracted_data.get("recommendations", []))

        self._populate_prognosis(extracted_data.get("prognosis", ""))

        self._populate_plain_language(extracted_data.get("plain_language", {}))

        self._populate_questions(extracted_data.get("questions_for_doctors", []))

        self._populate_glossary_table(extracted_data.get("glossary", []))



        self.doc.save(output_path)

        logger.info("Template populated and saved: %s", output_path)

        return output_path



    def _populate_disclaimer(self, data: Dict[str, Any]):

        if report_has_meaningful_content(data):

            self._replace_paragraph_text(self.SLOT_DISCLAIMER, DISCLAIMER_TEXT)

        else:

            self._replace_paragraph_text(self.SLOT_DISCLAIMER, "")



    def _populate_member_details(self, data: Dict[str, str]):

        fields = (

            (self.SLOT_PATIENT, "Patient: ", data.get("patient_name")),

            (self.SLOT_AGE_SEX, "Age / Sex: ", data.get("age_sex")),

            (self.SLOT_REVIEW_DATE, "Review date: ", data.get("review_date")),

        )

        for para_idx, label, value in fields:

            self._replace_labeled_paragraph(para_idx, label, self._display_text(value))



    def _populate_labeled_slots(
        self,
        slot_indices: List[int],
        prefixes: List[str],
        values: List[Any],
        heading_idx: Optional[int] = None,
    ):
        """Pack filled labeled values into consecutive slots; hide heading when empty."""
        filled_pairs = [
            (prefix, self._display_text(value))
            for prefix, value in zip(prefixes, values)
            if self._display_text(value)
        ]
        for para_idx in slot_indices:
            self._replace_paragraph_text(para_idx, "")
        if not filled_pairs:
            if heading_idx is not None:
                self._replace_paragraph_text(heading_idx, "")
            return
        for idx, (prefix, text) in enumerate(filled_pairs):
            if idx >= len(slot_indices):
                break
            self._replace_labeled_paragraph(slot_indices[idx], prefix, text)

    def _populate_executive_summary(self, data: Dict[str, str]):
        values = [
            data.get("most_significant_finding", ""),
            data.get("background", ""),
            data.get("central_management_tension", ""),
        ]
        self._populate_labeled_slots(
            self.SLOT_EXEC_SUMMARY,
            self.SLOT_EXEC_PREFIXES,
            values,
            heading_idx=self.SLOT_EXEC_SUMMARY_HEADING,
        )



    def _populate_timeline_table(self, timeline: List[Dict[str, str]]):

        table = self.doc.tables[self.TABLE_TIMELINE]

        rows_data = [

            [

                self._display_text(item.get("date", "")),

                self._display_text(item.get("investigation", "")),

                self._display_text(item.get("key_finding", "")),

            ]

            for item in timeline

            if isinstance(item, dict)

            and any(self._display_text(item.get(k)) for k in ("date", "investigation", "key_finding"))

        ]

        if not rows_data:

            self._clear_table_data_rows(table, header_rows=1)

            self._replace_paragraph_text(self.SLOT_TIMELINE_HEADING, "")

            return



        self._update_table_rows(table, rows_data, header_rows=1)

        logger.info("Timeline table: %s rows populated", len(rows_data))



    def _populate_detailed_findings(self, findings: List[Any]):

        formatted: List[Dict[str, Any]] = []

        for item in findings:

            if isinstance(item, dict):

                title = self._display_text(item.get("title", ""))

                content = self._display_text(item.get("content", ""))

                if not title and not content:

                    continue

                formatted.append({

                    "text": f"{title}: {content}" if title else content,

                    "highlight": bool(item.get("highlight")),

                })

            else:

                text = self._display_text(item)

                if text:

                    formatted.append({"text": text, "highlight": False})



        if not formatted:

            self._clear_paragraph_range(

                self.SLOT_DETAILED_FINDINGS_START,

                self.SLOT_DETAILED_FINDINGS_END,

            )

            self._replace_paragraph_text(self.SLOT_DETAILED_FINDINGS_HEADING, "")

            return



        slot_count = self.SLOT_DETAILED_FINDINGS_END - self.SLOT_DETAILED_FINDINGS_START + 1

        for i in range(slot_count):

            para_idx = self.SLOT_DETAILED_FINDINGS_START + i

            if i < len(formatted):

                row = formatted[i]

                self._replace_paragraph_text(para_idx, row["text"], bold=row.get("highlight"))

            else:

                self._replace_paragraph_text(para_idx, "")

        logger.info("Detailed findings: %s paragraphs populated", min(len(formatted), slot_count))



    def _populate_clinical_assessment(self, text: Any):

        formatted = _format_clinical_assessment(text) if text else ""

        formatted = self._display_text(formatted)

        if formatted:

            self._replace_paragraph_text(self.SLOT_CLINICAL_ASSESSMENT, formatted)

        else:

            self._replace_paragraph_text(self.SLOT_CLINICAL_ASSESSMENT, "")

            self._replace_paragraph_text(self.SLOT_CLINICAL_ASSESSMENT_HEADING, "")



    def _populate_recommendations(self, recommendations: List[str]):

        items = [self._display_text(r) for r in recommendations if self._display_text(r)]

        if not items:

            self._clear_paragraph_range(

                self.SLOT_RECOMMENDATIONS_START,

                self.SLOT_RECOMMENDATIONS_END,

            )

            self._replace_paragraph_text(self.SLOT_RECOMMENDATIONS_HEADING, "")

            return

        self._populate_paragraph_list(

            self.SLOT_RECOMMENDATIONS_START,

            self.SLOT_RECOMMENDATIONS_END,

            items,

        )

        logger.info("Recommendations: %s items populated", len(items))



    def _populate_prognosis(self, text: str):

        value = self._display_text(text)

        if value:

            self._replace_paragraph_text(self.SLOT_PROGNOSIS, value)

        else:

            self._replace_paragraph_text(self.SLOT_PROGNOSIS, "")

            self._replace_paragraph_text(self.SLOT_PROGNOSIS_HEADING, "")



    def _populate_plain_language(self, data: Dict[str, str]):
        values = [
            data.get("most_important", ""),
            data.get("going_well", ""),
            data.get("needs_attention", ""),
            data.get("hardest_decision", ""),
            data.get("additional_context", ""),
        ]
        slot_indices = list(range(
            self.SLOT_PLAIN_LANGUAGE_START,
            self.SLOT_PLAIN_LANGUAGE_END + 1,
        ))
        self._populate_labeled_slots(
            slot_indices,
            self.SLOT_PLAIN_PREFIXES,
            values,
            heading_idx=self.SLOT_PLAIN_LANGUAGE_HEADING,
        )



    def _populate_questions(self, questions: List[str]):

        items = [self._display_text(q) for q in questions if self._display_text(q)]

        if not items:

            self._clear_paragraph_range(self.SLOT_QUESTIONS_START, self.SLOT_QUESTIONS_END)

            self._replace_paragraph_text(self.SLOT_QUESTIONS_HEADING, "")

            return

        self._populate_paragraph_list(self.SLOT_QUESTIONS_START, self.SLOT_QUESTIONS_END, items)

        logger.info("Questions for doctors: %s items populated", len(items))



    def _populate_glossary_table(self, glossary: List[Dict[str, str]]):

        table = self.doc.tables[self.TABLE_GLOSSARY]

        rows_data = [

            [

                self._display_text(item.get("term", "")),

                self._display_text(item.get("definition", "")),

            ]

            for item in glossary

            if isinstance(item, dict)

            and (

                self._display_text(item.get("term", ""))

                or self._display_text(item.get("definition", ""))

            )

        ]

        if not rows_data:

            self._clear_table_data_rows(table, header_rows=1)

            self._replace_paragraph_text(self.SLOT_GLOSSARY_HEADING, "")

            return



        self._update_table_rows(table, rows_data, header_rows=1)

        logger.info("Glossary table: %s rows populated", len(rows_data))



    def _populate_paragraph_list(self, start_idx: int, end_idx: int, items: List[str]):

        """Fill a range of paragraphs with list items; clear unused slots."""

        slot_count = end_idx - start_idx + 1

        for i in range(slot_count):

            para_idx = start_idx + i

            text = items[i] if i < len(items) else ""

            self._replace_paragraph_text(para_idx, text)



    def _clear_paragraph_range(self, start_idx: int, end_idx: int):

        for para_idx in range(start_idx, end_idx + 1):

            self._replace_paragraph_text(para_idx, "")



    def _clear_table_data_rows(self, table, header_rows: int = 1):

        while len(table.rows) > header_rows:

            table._tbl.remove(table.rows[-1]._tr)



    def _replace_labeled_paragraph(self, para_idx: int, label: str, value: str):

        """Replace value portion of a labeled paragraph, preserving label formatting."""

        value = self._sanitize_text(value)

        label = self._sanitize_text(label)

        if not value or is_placeholder(value):

            self._replace_paragraph_text(para_idx, "")

            return



        para = self.doc.paragraphs[para_idx]

        if not para.runs:

            para.text = f"{label}{value}"

            return



        if len(para.runs) >= 2:

            para.runs[0].text = label

            para.runs[1].text = value

            for run in para.runs[2:]:

                run.text = ""

        elif len(para.runs) == 1:

            para.runs[0].text = label

            new_run = para.add_run(value)

            self._copy_run_format(para.runs[0], new_run, bold=False)



    def _replace_paragraph_text(self, para_idx: int, new_text: str, bold: Optional[bool] = None):

        """Replace entire paragraph text while preserving first run formatting."""

        new_text = self._sanitize_text(new_text)

        para = self.doc.paragraphs[para_idx]

        if para.runs:

            para.runs[0].text = new_text

            if bold is not None:

                para.runs[0].bold = bold

            for run in para.runs[1:]:

                run.text = ""

        else:

            run = para.add_run(new_text)

            if bold is not None:

                run.bold = bold



    def _update_table_rows(self, table, rows_data: List[List[str]], header_rows: int = 1):

        """Update table data rows while preserving header and cell formatting."""

        if not rows_data:

            self._clear_table_data_rows(table, header_rows=header_rows)

            return



        data_start = header_rows

        template_row_idx = data_start if len(table.rows) > data_start else header_rows - 1

        template_row = table.rows[template_row_idx]



        while len(table.rows) > data_start + len(rows_data):

            tbl = table._tbl

            tbl.remove(table.rows[-1]._tr)



        for i, row_values in enumerate(rows_data):

            row_idx = data_start + i

            if row_idx >= len(table.rows):

                new_tr = deepcopy(template_row._tr)

                table._tbl.append(new_tr)



            row = table.rows[row_idx]

            for col_idx, value in enumerate(row_values):

                if col_idx < len(row.cells):

                    self._set_cell_text(row.cells[col_idx], self._sanitize_text(value))



    def _set_cell_text(self, cell, text: str):

        """Set cell text preserving first paragraph/run formatting."""

        if cell.paragraphs:

            para = cell.paragraphs[0]

            if para.runs:

                para.runs[0].text = text

                for run in para.runs[1:]:

                    run.text = ""

            else:

                para.text = text

        else:

            cell.text = text



    def _copy_run_format(self, source, target, bold: Optional[bool] = None):

        """Copy basic run formatting from source to target."""

        if bold is not None:

            target.bold = bold

        elif source.bold is not None:

            target.bold = source.bold

        if source.italic is not None:

            target.italic = source.italic

        if source.font.name:

            target.font.name = source.font.name

        if source.font.size:

            target.font.size = source.font.size

        if source.font.color and source.font.color.rgb:

            target.font.color.rgb = source.font.color.rgb





def populate_template(

    reference_template_path: str,

    extracted_data: Dict[str, Any],

    output_path: str,

) -> str:

    """Convenience function to populate a template with extracted content."""

    populator = TemplateDocxPopulator(reference_template_path)

    return populator.populate(extracted_data, output_path)


