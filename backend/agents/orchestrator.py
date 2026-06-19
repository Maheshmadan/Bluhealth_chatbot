# PDF upload → healthcare gate → LLM pipeline → Word document output

import os
from pathlib import Path
from typing import Any, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from utils.progress_emitter import ProgressEmitter

from agents.document_classification_agent import DocumentClassificationAgent
from agents.document_pipeline import DocumentPipeline
from agents.pipeline_agents import PDFContentExtractionAgent
from config import DEFAULT_TEMPLATE, OUTPUT_DIR
from tools.docx_document_model import render_docx_from_report
from tools.healthcare_document_gate import gate_healthcare_document, normalize_classification
from tools.ocr_pipeline import resolve_ocr_engine
from tools.reference_schema import finalize_bluhealth_report
from utils.async_helpers import run_blocking
from utils.execution_logger import ExecutionLogger


def _template_path(reference_template_path: Optional[str]) -> Optional[str]:
    if reference_template_path:
        return reference_template_path
    if DEFAULT_TEMPLATE.exists():
        return str(DEFAULT_TEMPLATE)
    return None


def _generate_docx(
    output_dir: Path,
    basename: str,
    structured_data: Dict[str, Any],
    template_path: Optional[str],
) -> str:
    output_path = str(output_dir / f"{basename}_BluHealth_Report.docx")
    report_data = finalize_bluhealth_report(structured_data)
    template = _template_path(template_path)
    render_docx_from_report(report_data, output_path, style_template_path=template)
    return output_path


def process_pdf_with_agents(
    pdf_path: str,
    reference_template_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    output_basename: Optional[str] = None,
    enable_ocr: bool = True,
    generate_docx: bool = True,
    model: Optional[str] = None,
    user_prompt: Optional[str] = None,
    preloaded_extraction: Optional[Dict[str, Any]] = None,
    preloaded_chunks: Optional[list] = None,
    preloaded_classification: Optional[Dict[str, Any]] = None,
    progress: Optional["ProgressEmitter"] = None,
    ocr_engine: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError("PDF not found: " + pdf_path)

    out_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    basename = output_basename or Path(pdf_path).stem
    template = _template_path(reference_template_path)
    ocr_engine = resolve_ocr_engine(ocr_engine)

    logger = ExecutionLogger()
    logger.start_pipeline()

    if preloaded_extraction:
        extraction = preloaded_extraction
    else:
        if progress:
            progress.step_start("extraction", detail=f"Reading {Path(pdf_path).name}")
        extraction = PDFContentExtractionAgent(logger=logger, model=model).run({
            "pdf_path": pdf_path,
            "enable_ocr": enable_ocr,
            "parse_tables": True,
            "ocr_engine": ocr_engine,
        })
        if progress:
            progress.step_complete(
                "extraction",
                detail=f"{len(extraction.get('pages', []))} pages extracted",
            )

    classification = preloaded_classification
    if classification is None:
        if progress:
            progress.step_start("classification", detail=f"Analyzing {Path(pdf_path).name}")
        raw_classification = DocumentClassificationAgent(logger=logger, model=model).run({
            "extraction": extraction,
            "filename": Path(pdf_path).name,
        })
        classification = normalize_classification(raw_classification)
        if progress:
            progress.step_complete("classification")

    blocked = gate_healthcare_document(
        classification,
        basename,
        extraction,
        Path(pdf_path).name,
    )
    if blocked:
        blocked["execution_trace"] = logger.get_summary()
        return blocked

    pipeline_output = DocumentPipeline(logger=logger, model=model).run(
        extraction,
        chunks=preloaded_chunks,
        user_prompt=user_prompt,
        progress=progress,
    )
    logger.end_pipeline()

    result = {
        "json": pipeline_output.get("json", {}),
        "markdown": pipeline_output.get("markdown", ""),
        "database_records": pipeline_output.get("database_records", []),
        "validation": pipeline_output.get("validation", {}),
        "grounding_validation": pipeline_output.get("grounding_validation", {}),
        "chat_summary": pipeline_output.get("chat_summary", ""),
        "chunk_summaries": pipeline_output.get("chunk_summaries", []),
        "consolidated_summary": pipeline_output.get("consolidated_summary", {}),
        "structured_extraction": pipeline_output.get("structured_extraction", {}),
        "execution_trace": logger.get_summary(),
        "mode": "seven_layer",
        "pages": len(extraction.get("pages", [])),
        "pipeline_elapsed_sec": pipeline_output.get("pipeline_elapsed_sec"),
    }

    if generate_docx:
        if progress:
            progress.step_start("report_generation", detail="Building BluHealth Word report")
        result["docx_path"] = _generate_docx(out_dir, basename, result["json"], template)
        if progress:
            progress.step_complete("report_generation", detail=Path(result["docx_path"]).name)

    result["job_id"] = basename
    return result


async def process_pdf_with_agents_async(*args, **kwargs) -> Dict[str, Any]:
    return await run_blocking(process_pdf_with_agents, *args, **kwargs)
