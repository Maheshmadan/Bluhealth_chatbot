"""
Template Validator Module
Validates generated DOCX against reference template
"""

from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from typing import Dict, List, Any, Tuple
import json
import re


class TemplateValidator:
    """Validates generated DOCX against reference template structure"""
    
    def __init__(self, reference_template_path: str):
        self.reference_template_path = reference_template_path
        self.reference_doc = Document(reference_template_path)
        self.validation_results = {
            'passed': [],
            'warnings': [],
            'errors': []
        }
        
    def validate(self, generated_doc_path: str) -> Dict:
        """Main validation method"""
        print("Validating generated document against reference template...")
        
        generated_doc = Document(generated_doc_path)
        
        self._validate_section_count(generated_doc)
        self._validate_section_order(generated_doc)
        self._validate_table_count(generated_doc)
        self._validate_table_layouts(generated_doc)
        self._validate_colors(generated_doc)
        self._validate_headers_footers(generated_doc)
        self._validate_fonts(generated_doc)
        self._validate_page_setup(generated_doc)
        
        print(f"  - Validation complete: {len(self.validation_results['passed'])} passed, "
              f"{len(self.validation_results['warnings'])} warnings, "
              f"{len(self.validation_results['errors'])} errors")
        
        return self.validation_results
    
    def _validate_section_order(self, generated_doc: Document):
        """Validate numbered section order matches template"""
        ref_headers = [p.text.strip() for p in self.reference_doc.paragraphs
                       if p.text.strip() and re.match(r'^\d+\.', p.text.strip())]
        gen_headers = [p.text.strip() for p in generated_doc.paragraphs
                       if p.text.strip() and re.match(r'^\d+\.', p.text.strip())]

        if ref_headers == gen_headers:
            self.validation_results['passed'].append(
                f"Section order matches template ({len(ref_headers)} numbered sections)"
            )
        elif len(ref_headers) == len(gen_headers):
            self.validation_results['warnings'].append(
                "Section order or titles differ from reference template"
            )
        else:
            self.validation_results['warnings'].append(
                f"Section order mismatch: {len(gen_headers)} vs {len(ref_headers)} numbered sections"
            )

    def _validate_table_layouts(self, generated_doc: Document):
        """Validate table column counts and header structure"""
        ref_tables = self.reference_doc.tables
        gen_tables = generated_doc.tables

        if not ref_tables:
            return

        for i, ref_table in enumerate(ref_tables):
            if i >= len(gen_tables):
                self.validation_results['warnings'].append(
                    f"Table {i + 1} missing in generated document"
                )
                continue

            gen_table = gen_tables[i]
            ref_cols = len(ref_table.columns)
            gen_cols = len(gen_table.columns)

            if ref_cols == gen_cols:
                self.validation_results['passed'].append(
                    f"Table {i + 1} column count matches ({ref_cols} columns)"
                )
            else:
                self.validation_results['warnings'].append(
                    f"Table {i + 1} column mismatch: generated {gen_cols}, expected {ref_cols}"
                )

            if ref_table.rows and gen_table.rows:
                ref_header = [c.text.strip() for c in ref_table.rows[0].cells]
                gen_header = [c.text.strip() for c in gen_table.rows[0].cells]
                if ref_header == gen_header:
                    self.validation_results['passed'].append(
                        f"Table {i + 1} header row matches template"
                    )
                else:
                    self.validation_results['warnings'].append(
                        f"Table {i + 1} header row differs from template"
                    )

    def _validate_section_count(self, generated_doc: Document):
        """Validate section count matches template"""
        ref_sections = len([p for p in self.reference_doc.paragraphs
                           if p.text.strip() and self._is_section_header(p)])
        gen_sections = len([p for p in generated_doc.paragraphs
                           if p.text.strip() and self._is_section_header(p)])

        if abs(ref_sections - gen_sections) <= 2:
            self.validation_results['passed'].append(
                f"Section count: {gen_sections} (reference: {ref_sections})"
            )
        else:
            self.validation_results['warnings'].append(
                f"Section count mismatch: generated {gen_sections}, expected ~{ref_sections}"
            )

    def _is_section_header(self, para) -> bool:
        """Check if paragraph is a section header"""
        if not para.text.strip():
            return False

        style_name = para.style.name.lower() if para.style else ''
        if 'heading' in style_name or 'title' in style_name:
            return True

        if para.runs:
            for run in para.runs:
                if run.bold and run.font.size and run.font.size.pt >= 11:
                    return True

        return False

    def _validate_table_count(self, generated_doc: Document):
        """Validate table count matches template"""
        ref_tables = len(self.reference_doc.tables)
        gen_tables = len(generated_doc.tables)

        if ref_tables > 0:
            if abs(ref_tables - gen_tables) <= 3:
                self.validation_results['passed'].append(
                    f"Table count: {gen_tables} (reference: {ref_tables})"
                )
            else:
                self.validation_results['warnings'].append(
                    f"Table count mismatch: generated {gen_tables}, expected ~{ref_tables}"
                )
        else:
            self.validation_results['passed'].append(
                "No tables to validate (or reference has no tables)"
            )

    def _validate_colors(self, generated_doc: Document):
        """Validate color scheme matches template"""
        # Extract colors from reference
        ref_colors = self._extract_colors(self.reference_doc)
        gen_colors = self._extract_colors(generated_doc)
        
        # Check for BluHealth blue (#006699)
        bluhealth_blue = '006699'
        
        if any(bluhealth_blue in c.lower() for c in gen_colors):
            self.validation_results['passed'].append(
                "BluHealth branding color (#006699) present"
            )
        else:
            self.validation_results['warnings'].append(
                "BluHealth branding color not found in generated document"
            )
    
    def _extract_colors(self, doc: Document) -> List[str]:
        """Extract all colors used in document"""
        colors = []
        
        for para in doc.paragraphs:
            for run in para.runs:
                if run.font.color and run.font.color.rgb:
                    colors.append(str(run.font.color.rgb))
        
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        for run in para.runs:
                            if run.font.color and run.font.color.rgb:
                                colors.append(str(run.font.color.rgb))
        
        return list(set(colors))
    
    def _validate_headers_footers(self, generated_doc: Document):
        """Validate headers and footers"""
        # Check if generated doc has header
        gen_has_header = any(section.header for section in generated_doc.sections 
                            if section.header.paragraphs and any(p.text.strip() for p in section.header.paragraphs))
        
        # Check if reference has header
        ref_has_header = any(section.header for section in self.reference_doc.sections 
                            if section.header.paragraphs and any(p.text.strip() for p in section.header.paragraphs))
        
        if ref_has_header and gen_has_header:
            self.validation_results['passed'].append("Header present in both documents")
        elif ref_has_header and not gen_has_header:
            self.validation_results['warnings'].append("Header missing in generated document")
        
        # Check for footer
        gen_has_footer = any(section.footer for section in generated_doc.sections 
                            if section.footer.paragraphs and any(p.text.strip() for p in section.footer.paragraphs))
        
        if gen_has_footer:
            self.validation_results['passed'].append("Footer present in generated document")
        else:
            self.validation_results['warnings'].append("Footer not found in generated document")
    
    def _validate_fonts(self, generated_doc: Document):
        """Validate font consistency"""
        fonts = set()
        
        for para in generated_doc.paragraphs:
            for run in para.runs:
                if run.font.name:
                    fonts.add(run.font.name)
        
        # Check for common fonts
        common_fonts = ['Arial', 'Calibri', 'Times New Roman']
        matched_fonts = [f for f in fonts if f in common_fonts]
        
        if matched_fonts:
            self.validation_results['passed'].append(
                f"Font validation passed: {', '.join(matched_fonts)}"
            )
        else:
            self.validation_results['warnings'].append(
                f"No standard fonts found: {fonts}"
            )
    
    def _validate_page_setup(self, generated_doc: Document):
        """Validate page setup"""
        gen_section = generated_doc.sections[0] if generated_doc.sections else None
        ref_section = self.reference_doc.sections[0] if self.reference_doc.sections else None
        
        if gen_section and ref_section:
            # Check margins
            margin_threshold = 0.5  # inches
            
            if abs(gen_section.left_margin.inches - ref_section.left_margin.inches) < margin_threshold:
                self.validation_results['passed'].append("Left margin matches template")
            else:
                self.validation_results['warnings'].append(
                    f"Left margin differs: {gen_section.left_margin.inches:.2f} vs {ref_section.left_margin.inches:.2f}"
                )
            
            if abs(gen_section.right_margin.inches - ref_section.right_margin.inches) < margin_threshold:
                self.validation_results['passed'].append("Right margin matches template")
            else:
                self.validation_results['warnings'].append(
                    f"Right margin differs: {gen_section.right_margin.inches:.2f} vs {ref_section.right_margin.inches:.2f}"
                )
    
    def get_validation_report(self) -> str:
        """Generate a text report of validation results"""
        report = []
        report.append("=" * 60)
        report.append("TEMPLATE VALIDATION REPORT")
        report.append("=" * 60)
        
        if self.validation_results['passed']:
            report.append("\nPASSED:")
            for item in self.validation_results['passed']:
                report.append(f"  - {item}")

        if self.validation_results['warnings']:
            report.append("\nWARNINGS:")
            for item in self.validation_results['warnings']:
                report.append(f"  - {item}")

        if self.validation_results['errors']:
            report.append("\nERRORS:")
            for item in self.validation_results['errors']:
                report.append(f"  - {item}")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)
    
    def is_valid(self) -> bool:
        """Check if validation passed (no critical errors)"""
        # Consider passed if no errors
        return len(self.validation_results['errors']) == 0


def validate_document(reference_template_path: str, generated_doc_path: str) -> Tuple[bool, Dict]:
    """Main function to validate document"""
    validator = TemplateValidator(reference_template_path)
    results = validator.validate(generated_doc_path)
    is_valid = validator.is_valid()
    return is_valid, results