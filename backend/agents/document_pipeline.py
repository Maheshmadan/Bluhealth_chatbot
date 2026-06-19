# PDF → structured report: chunk extraction, review, validation, final report

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from utils.progress_emitter import ProgressEmitter

from agents.base import BaseAgent, FAST_MAX_TOKENS, REPORT_MAX_TOKENS
from agents.prompts import (
    CHUNK_SUMMARIZATION_PROMPT,
    FINAL_REPORT_PROMPT,
    REVIEW_NARRATIVE_PROMPT,
)
from tools.chunk_consolidator import merge_chunk_extractions
from tools.structured_builder import build_structured_from_consolidated
from tools.document_chunker import chunk_coverage_pct, chunk_extraction
from tools.evidence_validator import validate_grounding, validate_retrieval_layer
from tools.report_enricher import enrich_bluhealth_report, _build_evidence_summary, _merge_questions
from tools.clinical_synthesis import build_clinical_assessment_text
from tools.lab_data_quality import is_boilerplate_recommendation, is_valid_lab_result
from tools.reference_schema import finalize_bluhealth_report, validate_bluhealth_output
from utils.list_utils import as_mapping
from tools.report_formatter import to_chat_summary, to_database_records, to_markdown
from tools.response_sanitizer import sanitize_user_facing_text
from utils.execution_logger import ExecutionLogger
from utils.list_utils import as_list


def _repair_post_grounding_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuild user-facing sections corrupted by grounding passes."""
    trace_index = [
        row for row in (report.get("metadata") or {}).get("evidence_index") or []
        if isinstance(row, dict) and is_valid_lab_result(row)
    ]
    if trace_index:
        report["evidence_summary"] = _build_evidence_summary(trace_index, [])

    report["recommendations"] = [
        r for r in (report.get("recommendations") or [])
        if r
        and not is_boilerplate_recommendation(str(r))
        and str(r).strip().lower() not in ("insufficient evidence", "not found")
    ]
    report["evidence_summary"] = [
        row for row in (report.get("evidence_summary") or [])
        if isinstance(row, dict)
        and str(row.get("claim") or "").strip().lower() not in ("insufficient evidence", "not found", "")
    ]

    if not str(report.get("clinical_assessment") or "").strip() and trace_index:
        report["clinical_assessment"] = build_clinical_assessment_text(trace_index)

    if not as_list(report.get("questions_for_doctors")) and trace_index:
        report["questions_for_doctors"] = _merge_questions(
            [],
            trace_index,
            {},
            {},
            report,
        )
    return report


def _truncate_json(payload: str, limit: int) -> str:
    if len(payload) <= limit:
        return payload
    return payload[:limit] + "...[truncated]"


class _JsonAgent(BaseAgent):
    """Runs one JSON prompt/response step."""

    def __init__(self, name: str, system_prompt: str, **kwargs):
        self.name = name
        self.system_prompt = system_prompt
        kwargs.setdefault("use_fallback_models", False)
        kwargs.setdefault("max_tokens", FAST_MAX_TOKENS)
        super().__init__(**kwargs)

    def ask(
        self,
        user_content: str,
        max_user_chars: int = 24000,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        result, _ = self.invoke_llm_json(
            self.system_prompt,
            user_content,
            max_tokens=max_tokens or self.max_tokens,
            max_user_chars=max_user_chars,
            retry_policy="fast",
        )
        return result


def extract_chunk(chunk: Dict[str, Any], logger=None, model=None) -> Dict[str, Any]:
    from tools.lab_text_parser import fallback_chunk_extraction

    agent = _JsonAgent("ChunkExtractionAgent", CHUNK_SUMMARIZATION_PROMPT, logger=logger, model=model)
    header = f"[chunk_id={chunk.get('id', '?')} page={chunk.get('page', '?')}]\n"
    chunk_text = (chunk.get("text") or "").strip()
    try:
        result = agent.ask(header + chunk_text, max_user_chars=10000)
    except Exception as exc:
        print(f"    Chunk {chunk.get('id')} LLM failed ({exc}), using text fallback")
        result = fallback_chunk_extraction(chunk)
    result.setdefault("chunk_id", chunk.get("id"))
    result.setdefault("page", chunk.get("page"))
    if "source_reference" not in result:
        result["source_reference"] = {
            "chunk_id": chunk.get("id"),
            "page": chunk.get("page"),
            "char_start": chunk.get("char_start"),
        }
    if not result.get("summary") and chunk_text:
        result["summary"] = chunk_text[:4000]
    from tools.lab_data_quality import filter_lab_results

    fallback = fallback_chunk_extraction(chunk) if chunk_text else {}
    fb_labs = filter_lab_results(fallback.get("lab_results") or [])
    llm_labs = filter_lab_results(result.get("lab_results") or [])

    def _lab_row_score(row: Dict[str, Any]) -> int:
        score = 0
        if row.get("reference_range"):
            score += 3
        if row.get("flag"):
            score += 2
        if row.get("unit"):
            score += 1
        if row.get("evidence_quote"):
            score += 1
        return score

    merged_labs: List[Dict[str, Any]] = []
    best_by_key: Dict[str, Dict[str, Any]] = {}
    for row in llm_labs + fb_labs:
        key = "|".join(
            str(row.get(k, "")).lower().strip()
            for k in ("test_name", "value", "unit")
        )
        prev = best_by_key.get(key)
        if not prev or _lab_row_score(row) > _lab_row_score(prev):
            best_by_key[key] = row
    merged_labs = filter_lab_results(list(best_by_key.values()))
    if merged_labs:
        result["lab_results"] = merged_labs
    if not result.get("dates_events") and fallback.get("dates_events"):
        result["dates_events"] = fallback["dates_events"]
    if not result.get("recommendations") and fallback.get("recommendations"):
        result["recommendations"] = fallback["recommendations"]
    return result


def extract_chunks_parallel(
    chunks: List[Dict[str, Any]],
    logger=None,
    model=None,
    max_workers: Optional[int] = None,
    progress: Optional["ProgressEmitter"] = None,
) -> List[Dict[str, Any]]:
    if not chunks:
        return []

    workers = min(max_workers or int(os.getenv("CHUNK_SUMMARY_WORKERS", "12")), len(chunks))
    if progress:
        progress.step_start(
            "chunk_summarization",
            detail=f"Extracting {len(chunks)} sections ({workers} workers)",
        )

    summaries = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(extract_chunk, c, logger, model) for c in chunks]
        for i, future in enumerate(as_completed(futures), 1):
            summaries.append(future.result())
            if progress and len(chunks) > 1 and i % max(1, len(chunks) // 4) == 0:
                progress.emit(
                    "chunk_summarization",
                    "Chunk Extraction Agent",
                    "Processing document sections",
                    "in_progress",
                    detail=f"Section {i} of {len(chunks)}",
                )

    summaries.sort(key=lambda s: str(s.get("chunk_id", "")))
    if progress:
        progress.step_complete("chunk_summarization", detail=f"{len(summaries)} sections done")
    return summaries


def validate_structured_extraction(
    structured: Dict[str, Any],
    chunks: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cleaned, grounding = validate_grounding(structured, chunks)
    cleaned, retrieval = validate_retrieval_layer(cleaned, chunks)
    return cleaned, {
        "passed": grounding.get("passed", False),
        "grounding_stats": grounding,
        "retrieval_stats": retrieval,
    }


def _programmatic_report_skeleton(
    structured: Dict[str, Any],
    consolidated: Dict[str, Any],
) -> Dict[str, Any]:
    """Minimal BluHealth JSON when final LLM pass fails — enricher fills the rest."""
    demo = structured.get("patient_demographics") or {}
    provider = structured.get("provider_details") or {}
    return {
        "member_details": {
            "patient_name": demo.get("name") or "",
            "age_sex": " / ".join(p for p in (demo.get("age"), demo.get("sex")) if p),
            "review_date": "",
        },
        "provider_details": provider,
        "executive_summary": {
            "most_significant_finding": consolidated.get("document_overview") or "",
            "background": (consolidated.get("consolidated_summary") or "")[:1500],
            "central_management_tension": "",
        },
        "timeline": [],
        "detailed_findings": [],
        "clinical_assessment": consolidated.get("consolidated_summary") or "",
        "recommendations": structured.get("recommendations") or [],
        "prognosis": "",
        "plain_language": {},
        "questions_for_doctors": [],
        "glossary": [],
        "document_overview": consolidated.get("document_overview") or "",
        "metadata": {"built_from": "programmatic_fallback"},
    }


def build_final_report(
    structured: Dict[str, Any],
    consolidated: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    user_prompt: str = "",
    logger=None,
    model=None,
) -> Dict[str, Any]:
    agent = _JsonAgent("FinalReportAgent", FINAL_REPORT_PROMPT, logger=logger, model=model, max_tokens=REPORT_MAX_TOKENS)
    lab_count = len(structured.get("lab_results") or [])
    user_content = (
        f"Programmatic extraction preserved {lab_count} lab results with full traceability.\n"
        "Validated structured extraction:\n"
        + _truncate_json(json.dumps(structured, default=str), 20000)
        + "\n\nConsolidated understanding:\n"
        + _truncate_json(json.dumps(consolidated, default=str), 16000)
    )
    system_prompt = FINAL_REPORT_PROMPT
    if user_prompt:
        system_prompt += (
            "\n\nUSER REQUEST (emphasize in executive_summary and detailed_findings): "
            + user_prompt
        )

    try:
        result, _ = agent.invoke_llm_json(
            system_prompt,
            user_content,
            max_tokens=REPORT_MAX_TOKENS,
            max_user_chars=20000,
            retry_policy="fast",
        )
    except Exception as exc:
        print(f"  - Final report LLM failed ({exc}), building from structured extraction")
        result = _programmatic_report_skeleton(structured, consolidated)

    result = enrich_bluhealth_report(result, structured=structured, consolidated=consolidated)
    result, retrieval_stats = validate_retrieval_layer(result, chunks)
    result, grounding_stats = validate_grounding(result, chunks)
    result = _repair_post_grounding_report(result)
    result = finalize_bluhealth_report(result)
    grounding_stats["retrieval_validation"] = retrieval_stats

    validation = validate_bluhealth_output(result)
    validation["grounding"] = grounding_stats
    validation["retrieval"] = retrieval_stats

    return {
        "json": result,
        "markdown": sanitize_user_facing_text(to_markdown(result)),
        "chat_summary": sanitize_user_facing_text(to_chat_summary(result)),
        "database_records": to_database_records(result),
        "grounding_validation": grounding_stats,
        "validation": validation,
    }


class DocumentPipeline:
    """Runs the full LLM pipeline on already-extracted PDF text."""

    def __init__(self, logger: Optional[ExecutionLogger] = None, model: Optional[str] = None):
        self.logger = logger or ExecutionLogger()
        self.model = model
        self.review_agent = _JsonAgent(
            "ReviewNarrativeAgent",
            REVIEW_NARRATIVE_PROMPT,
            logger=self.logger,
            model=model,
            max_tokens=FAST_MAX_TOKENS,
        )

    def run(
        self,
        extraction: Dict[str, Any],
        chunks: Optional[List[Dict[str, Any]]] = None,
        user_prompt: Optional[str] = None,
        progress: Optional["ProgressEmitter"] = None,
    ) -> Dict[str, Any]:
        started = time.time()
        chunks = chunks or chunk_extraction(extraction)
        prompt = user_prompt or ""

        chunk_summaries = extract_chunks_parallel(
            chunks, self.logger, self.model, progress=progress
        )

        if progress:
            progress.step_start("review_consolidation", detail="Merging section extractions")

        consolidated = merge_chunk_extractions(chunk_summaries)
        consolidated["_full_source_text"] = extraction.get("full_text") or extraction.get("text") or ""
        stats = consolidated.get("_merge_stats") or {}
        coverage = chunk_coverage_pct(extraction, chunks)
        print(
            "  - Programmatic merge:"
            f" {stats.get('lab_results', 0)} lab results,"
            f" {stats.get('recommendations', 0)} recommendations,"
            f" {stats.get('dates_events', 0)} date events"
            f" (chunk text coverage {coverage}%)"
        )

        try:
            narrative_input = (
                "Merge statistics:\n"
                + json.dumps(stats, default=str)
                + "\n\nChunk narrative summaries:\n"
                + _truncate_json(consolidated.get("consolidated_summary") or "", 14000)
            )
            narrative = self.review_agent.ask(
                narrative_input,
                max_user_chars=16000,
                max_tokens=FAST_MAX_TOKENS,
            )
            if narrative.get("document_overview"):
                consolidated["document_overview"] = narrative["document_overview"]
            if narrative.get("consolidated_summary"):
                consolidated["consolidated_summary"] = narrative["consolidated_summary"]
            if narrative.get("inconsistencies"):
                consolidated["inconsistencies"] = narrative["inconsistencies"]
        except Exception as exc:
            print(f"  - Narrative review skipped (using programmatic merge only): {exc}")

        if progress:
            progress.step_complete("review_consolidation")
            progress.step_start("structured_extraction", detail="Building structured healthcare data")

        structured = build_structured_from_consolidated(consolidated)
        print(
            "  - Programmatic structured build:"
            f" {len(structured.get('lab_results') or [])} lab results preserved"
        )
        if progress:
            progress.step_complete("structured_extraction")
            progress.step_start("validation", detail="Validating extraction quality")

        validated, quality = validate_structured_extraction(structured, chunks)
        if progress:
            progress.step_complete("validation")
            progress.step_start("final_synthesis", detail="Generating final BluHealth report")

        final_output = build_final_report(
            validated, consolidated, chunks, user_prompt=prompt, logger=self.logger, model=self.model
        )

        elapsed = round(time.time() - started, 1)
        output = {
            **final_output,
            "chunk_summaries": chunk_summaries,
            "consolidated_summary": consolidated,
            "structured_extraction": validated,
            "quality_review": quality,
            "chunks": chunks,
            "pipeline_elapsed_sec": elapsed,
        }

        meta = as_mapping(output.get("json"))
        output["json"] = meta
        meta = meta.setdefault("metadata", {})
        meta["chunk_count"] = len(chunks)
        meta["pipeline"] = "map_reduce_optimized"
        meta["chunk_extractions"] = len(chunk_summaries)
        meta["pipeline_elapsed_sec"] = elapsed
        meta["llm_calls_after_chunks"] = 2
        meta["structured_extraction"] = validated
        meta["consolidated_summary"] = consolidated
        if prompt:
            meta["user_prompt"] = prompt

        if progress:
            grounding = as_mapping(output.get("grounding_validation"))
            accepted = grounding.get("accepted_fields", 0)
            progress.step_complete("final_synthesis")
            progress.emit(
                "complete",
                "Pipeline Coordinator",
                "Processing complete",
                "completed",
                detail=f"Report ready · {accepted} grounded · {elapsed}s total",
                progress_pct=100,
            )

        return output
