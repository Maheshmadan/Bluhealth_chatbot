"""BluHealth business logic — sessions, upload pipeline, chat, reports."""

import asyncio
import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from agents.chat_router import classify_intent_async
from agents.document_classification_agent import DocumentClassificationAgent
from agents.document_intelligence_agent import DocumentIntelligenceAgent
from agents.general_chat_agent import GeneralChatAgent
from agents.orchestrator import process_pdf_with_agents, process_pdf_with_agents_async
from agents.pipeline_agents import PDFContentExtractionAgent
from config import (
    DEFAULT_TEMPLATE,
    DEFAULT_WORKSPACE_USER,
    OPENAI_API_KEY,
    OUTPUT_DIR,
    SESSION_TTL_SECONDS,
    UPLOAD_DIR,
)
from schemas.requests import ChatRequest
from tools.document_chunker import (
    build_chat_rag_context,
    build_document_context,
    build_multi_document_context,
    chunk_extraction,
    tag_chunks_for_file,
)
from tools.ocr_pipeline import OCRPipeline, resolve_ocr_engine
from tools.report_formatter import to_chat_summary
from tools.healthcare_document_gate import (
    build_blocked_pipeline_result,
    classify_by_filename,
    format_rejection_message,
    is_healthcare_eligible,
    normalize_classification,
)
from tools.response_sanitizer import finalize_user_response, sanitize_user_facing_text
from tools.template_validator import TemplateValidator
from utils.async_helpers import run_blocking
from utils.progress_emitter import ProgressEmitter
from utils.session_store import (
    clear_workspace_session_id,
    load_session,
    resolve_workspace_session_id,
    save_session,
    set_workspace_session_id,
    touch_session,
)
from utils.sse import format_sse

_sessions: Dict[str, Dict[str, Any]] = {}
_workspaces: Dict[str, Dict[str, Any]] = {}


def _workspace_key(username: str) -> str:
    return (username or "").strip() or DEFAULT_WORKSPACE_USER


def _bind_workspace_session(key: str, session_id: str, session: Dict[str, Any]) -> Dict[str, Any]:
    session["session_id"] = session_id
    session["workspace_user"] = key
    _workspaces[key] = session
    _sessions[session_id] = session
    set_workspace_session_id(key, session_id)
    return session


def get_workspace(username: str) -> Dict[str, Any]:
    key = _workspace_key(username)
    if key in _workspaces:
        return _workspaces[key]

    existing_id = resolve_workspace_session_id(key)
    if existing_id:
        loaded = _load_session_into_memory(existing_id)
        if loaded:
            return _bind_workspace_session(key, existing_id, loaded)

    session_id = str(uuid.uuid4())
    session = _empty_session()
    session = _bind_workspace_session(key, session_id, session)
    _persist_session(session_id, session)
    return session


async def save_uploaded_files(
    username: str,
    workspace: Dict[str, Any],
    files: List[UploadFile],
) -> List[str]:
    session_id = workspace["session_id"]
    return await _save_uploaded_files_async(session_id, workspace, files)


def run_upload_pipeline(
    username: str,
    workspace: Dict[str, Any],
    uploaded: List[str],
    progress: Optional[ProgressEmitter] = None,
    **kwargs,
) -> Dict[str, Any]:
    session_id = workspace["session_id"]
    return _run_upload_pipeline(
        session_id,
        workspace,
        uploaded,
        progress=progress,
        enable_ocr=True,
        pipeline_mode="fast",
        **kwargs,
    )


def stream_pipeline_events(
    worker: Callable[[ProgressEmitter], Dict[str, Any]],
    file_count: int = 1,
):
    return _sse_event_generator(worker, file_count=file_count)


def _should_generate_report(user_msg: str, mode: str) -> bool:
    if mode == "process":
        return True
    lower = user_msg.lower()
    explicit_report_phrases = (
        "generate report",
        "create report",
        "generate bluhealth",
        "bluhealth report",
        "convert to docx",
        "process pdf",
        "build the report",
        "make a report",
        "produce a report",
        "download docx",
    )
    found = False
    for phrase in explicit_report_phrases:
        if phrase in lower:
            found = True
            break
    return found


def _has_loaded_documents(session: Dict[str, Any]) -> bool:
    if session.get("document_context"):
        return True
    documents = session.get("documents") or []
    if documents:
        for doc in documents:
            if doc.get("chunks") or doc.get("extraction"):
                return True
    if session.get("files") and session.get("chunks"):
        return True
    return False


def _session_allows_healthcare_reports(session: Dict[str, Any]) -> bool:
    documents = session.get("documents") or []
    if not documents:
        return True
    for doc in documents:
        classification = doc.get("classification")
        if is_healthcare_eligible(classification):
            return True
    return False


def _primary_classification(session: Dict[str, Any]) -> Dict[str, Any]:
    documents = session.get("documents") or []
    if documents:
        first_doc = documents[0]
        if first_doc.get("classification"):
            return first_doc["classification"]
    return {}


def _empty_session() -> Dict[str, Any]:
    now = time.time()
    return {
        "files": [],
        "history": [],
        "extraction": None,
        "document_context": None,
        "chunks": None,
        "last_result": None,
        "user_prompt": None,
        "job_id": None,
        "document_id": str(uuid.uuid4()),
        "documents": [],
        "created_at": now,
        "last_accessed": now,
    }


def _persist_session(session_id: str, session: Dict[str, Any]) -> None:
    try:
        save_session(session_id, session)
    except OSError:
        pass


def _load_session_into_memory(session_id: str) -> Optional[Dict[str, Any]]:
    loaded = load_session(session_id)
    if loaded:
        _sessions[session_id] = loaded
    return loaded


def _ensure_session(session_id: str) -> Dict[str, Any]:
    if session_id in _sessions:
        touch_session(session_id, _sessions[session_id])
        return _sessions[session_id]

    loaded = _load_session_into_memory(session_id)
    if loaded:
        return loaded

    new_session = _empty_session()
    _sessions[session_id] = new_session
    _persist_session(session_id, new_session)
    return new_session


def _get_session(session_id: str) -> Dict[str, Any]:
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return _sessions[session_id]


def _reset_document_state(session: Dict[str, Any]) -> None:
    session["files"] = []
    session["documents"] = []
    session["history"] = []
    session["extraction"] = None
    session["document_context"] = None
    session["chunks"] = None
    session["last_result"] = None
    session["user_prompt"] = None
    session["job_id"] = None
    session["document_id"] = str(uuid.uuid4())


def _needs_ocr(extraction: Dict[str, Any]) -> bool:
    if extraction.get("is_scanned"):
        return True
    if _is_garbled_extraction(extraction):
        return True
    pages = extraction.get("pages") or []
    if not pages:
        full_text = (extraction.get("full_text") or "").strip()
        text_len = len(full_text)
        if text_len < 200:
            return True
        return False
    low_text_pages = 0
    for p in pages:
        page_text = (p.get("text") or "").strip()
        if len(page_text) < 50:
            low_text_pages = low_text_pages + 1
    half_pages = len(pages) // 2
    if low_text_pages > half_pages:
        return True
    return False


def _is_garbled_extraction(extraction: Dict[str, Any]) -> bool:
    full_text = extraction.get("full_text") or ""
    if OCRPipeline.is_garbled_encoding(full_text):
        return True
    pages = extraction.get("pages") or []
    for page in pages:
        page_text = page.get("text") or ""
        if OCRPipeline.is_garbled_encoding(page_text):
            return True
    return False


def _sanitize_chat_history(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    sanitized = []
    recent = history[-4:]
    for msg in recent:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "assistant":
            if "Report generated" in content:
                continue
            if "Download your **DOCX" in content:
                continue
            content_len = len(content)
            if content_len > 600:
                content = content[:600] + "...[truncated]"
        sanitized.append({"role": role, "content": content})
    return sanitized


def _make_job_id(session_id: str, filename: str) -> str:
    stem = Path(filename).stem[:60]
    session_prefix = session_id[:8]
    return f"{session_prefix}_{stem}"


def _resolve_output_path(job_id: str, file_type: str) -> Path:
    paths = {
        "docx": OUTPUT_DIR / f"{job_id}_BluHealth_Report.docx",
        "json": OUTPUT_DIR / f"{job_id}_report.json",
        "markdown": OUTPUT_DIR / f"{job_id}_report.md",
    }
    path = paths.get(file_type)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return path


def read_docx_attachment(job_id: str) -> Optional[Dict[str, str]]:
    """Inline DOCX payload for frontend download (SSE upload / chat responses)."""
    import base64

    path = OUTPUT_DIR / f"{job_id}_BluHealth_Report.docx"
    if not path.is_file():
        return None
    return {
        "filename": path.name,
        "content_base64": base64.b64encode(path.read_bytes()).decode("ascii"),
        "media_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }


def _extract_pdf(
    pdf_path: str,
    progress: Optional[ProgressEmitter] = None,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    if filename:
        label = filename
    else:
        label = Path(pdf_path).name
    agent = PDFContentExtractionAgent()
    ocr_engine = resolve_ocr_engine()

    if progress:
        progress.step_start("extraction", detail=f"Reading {label}")

    extraction = agent.run({
        "pdf_path": pdf_path,
        "enable_ocr": False,
        "parse_tables": True,
    })

    if _needs_ocr(extraction):
        if _is_garbled_extraction(extraction):
            reason = "Symbol font / garbled text detected"
        else:
            reason = "Scanned or low-text pages"
        if progress:
            progress.step_start(
                "ocr",
                detail=f"{reason} — using {ocr_engine} OCR",
            )
        extraction = agent.run({
            "pdf_path": pdf_path,
            "enable_ocr": True,
            "parse_tables": True,
            "ocr_engine": ocr_engine,
        })
        if progress:
            ocr_pages = 0
            page_list = extraction.get("pages", [])
            for p in page_list:
                if p.get("extraction_method") == "ocr":
                    ocr_pages = ocr_pages + 1
                elif _needs_ocr({"pages": [p]}):
                    ocr_pages = ocr_pages + 1
            if ocr_pages:
                page_count = ocr_pages
            else:
                page_count = len(extraction.get("pages", []))
            progress.step_complete(
                "ocr",
                detail=f"{ocr_engine} OCR completed ({page_count} pages)",
            )
    elif progress:
        progress.step_complete("ocr", detail="Not required — native text sufficient")

    if progress:
        metadata = extraction.get("metadata", {})
        doc_type = metadata.get("document_type", "PDF document")
        if doc_type:
            detail_text = f"Detected: {doc_type}"
        else:
            detail_text = f"Detected: {label}"
        progress.step_start("metadata", detail=detail_text)
        progress.step_complete("metadata")
        pages = len(extraction.get("pages", []))
        progress.step_complete("extraction", detail=f"{pages} pages extracted from {label}")

    return extraction


def _extract_pdf_preview(pdf_path: str, max_pages: int = 3) -> Dict[str, Any]:
    """Lightweight native-text sample for healthcare gate — no OCR."""
    from tools.pdf_extractor import PDFExtractor

    probes = PDFExtractor.probe_pages(pdf_path)[:max_pages]
    pages: List[Dict[str, Any]] = []
    for probe in probes:
        text = (probe.get("native_text") or "").strip()
        pages.append({
            "page_number": probe.get("page_number", len(pages) + 1),
            "text": text,
            "extraction_method": "native_preview",
        })
    full_text = "\n\n".join(
        f"=== Page {page['page_number']} ===\n{page['text']}"
        for page in pages
        if page.get("text")
    )
    return {
        "pages": pages,
        "full_text": full_text,
        "tables": [],
        "metadata": {},
        "is_scanned": not any(page.get("text") for page in pages),
        "source_file": pdf_path,
    }


def _emit_classification_progress(
    classification: Dict[str, Any],
    filename: str,
    progress: Optional[ProgressEmitter],
) -> None:
    if not progress:
        return
    confidence = classification.get("confidence") or 0
    pct = int(round(float(confidence) * 100))
    doc_type = classification.get("document_type", "Unknown")
    if is_healthcare_eligible(classification):
        progress.step_complete(
            "classification",
            detail=f"Healthcare document — {doc_type} ({pct}%)",
        )
    else:
        progress.step_fail(
            "classification",
            detail=f"Non-healthcare — {doc_type} ({pct}%)",
        )


def _build_rejected_doc_entry(
    file_info: Dict[str, str],
    file_key: str,
    classification: Dict[str, Any],
    extraction: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "name": file_info["name"],
        "path": file_info["path"],
        "file_key": file_key,
        "document_id": str(uuid.uuid4()),
        "extraction": extraction,
        "classification": classification,
        "is_healthcare_document": False,
        "chunks": [],
        "document_context": "",
        "job_id": None,
        "last_result": None,
    }


def _coerce_classification(raw: Any) -> Dict[str, Any]:
    """Ensure classification payloads are always dicts for downstream .get() access."""
    if isinstance(raw, dict):
        return normalize_classification(raw)
    return normalize_classification(None)


def _classify_before_full_extract(
    file_info: Dict[str, str],
    progress: Optional[ProgressEmitter] = None,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Classify from filename and/or a short native-text preview — before full OCR."""
    filename = file_info["name"]
    path = file_info["path"]

    filename_hit = classify_by_filename(filename)
    if filename_hit:
        if progress:
            progress.step_start("classification", detail=f"Analyzing {filename}")
        preview = _extract_pdf_preview(path, max_pages=1)
        _emit_classification_progress(filename_hit, filename, progress)
        return filename_hit, preview

    if progress:
        progress.step_start("classification", detail=f"Analyzing {filename}")

    preview = _extract_pdf_preview(path, max_pages=3)
    if not OPENAI_API_KEY:
        classification = _fallback_classification("Classification requires OPENAI_API_KEY")
    else:
        agent = DocumentClassificationAgent(use_fallback_models=False)
        classification = _coerce_classification(
            agent.run({"extraction": preview, "filename": filename}),
        )

    _emit_classification_progress(classification, filename, progress)
    return classification, preview


async def _classify_before_full_extract_async(
    file_info: Dict[str, str],
    progress: Optional[ProgressEmitter] = None,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    return await run_blocking(_classify_before_full_extract, file_info, progress)


async def _extract_pdf_async(
    pdf_path: str,
    progress: Optional[ProgressEmitter] = None,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    if filename:
        label = filename
    else:
        label = Path(pdf_path).name
    agent = PDFContentExtractionAgent()
    ocr_engine = resolve_ocr_engine()

    if progress:
        progress.step_start("extraction", detail=f"Reading {label}")

    extraction = await agent.arun({
        "pdf_path": pdf_path,
        "enable_ocr": False,
        "parse_tables": True,
    })

    if _needs_ocr(extraction):
        if _is_garbled_extraction(extraction):
            reason = "Symbol font / garbled text detected"
        else:
            reason = "Scanned or low-text pages"
        if progress:
            progress.step_start(
                "ocr",
                detail=f"{reason} — using {ocr_engine} OCR",
            )
        extraction = await agent.arun({
            "pdf_path": pdf_path,
            "enable_ocr": True,
            "parse_tables": True,
            "ocr_engine": ocr_engine,
        })
        if progress:
            ocr_pages = 0
            page_list = extraction.get("pages", [])
            for p in page_list:
                if p.get("extraction_method") == "ocr":
                    ocr_pages = ocr_pages + 1
                elif _needs_ocr({"pages": [p]}):
                    ocr_pages = ocr_pages + 1
            if ocr_pages:
                page_count = ocr_pages
            else:
                page_count = len(extraction.get("pages", []))
            progress.step_complete(
                "ocr",
                detail=f"{ocr_engine} OCR completed ({page_count} pages)",
            )
    elif progress:
        progress.step_complete("ocr", detail="Not required — native text sufficient")

    if progress:
        metadata = extraction.get("metadata", {})
        doc_type = metadata.get("document_type", "PDF document")
        if doc_type:
            detail_text = f"Detected: {doc_type}"
        else:
            detail_text = f"Detected: {label}"
        progress.step_start("metadata", detail=detail_text)
        progress.step_complete("metadata")
        pages = len(extraction.get("pages", []))
        progress.step_complete("extraction", detail=f"{pages} pages extracted from {label}")

    return extraction


def _fallback_classification(reason: str = "") -> Dict[str, Any]:
    if reason:
        reasoning = reason
    else:
        reasoning = "Healthcare classification unavailable"
    return {
        "document_type": "Unknown",
        "is_healthcare_related": False,
        "confidence": 0.0,
        "healthcare_evidence": [],
        "reasoning": reasoning,
    }


def _classify_document(
    extraction: Dict[str, Any],
    filename: str,
    progress: Optional[ProgressEmitter] = None,
) -> Dict[str, Any]:
    if not OPENAI_API_KEY:
        return _fallback_classification("Classification requires OPENAI_API_KEY")

    if progress:
        progress.step_start("classification", detail=f"Analyzing {filename}")

    agent = DocumentClassificationAgent(use_fallback_models=False)
    classification = _coerce_classification(
        agent.run({"extraction": extraction, "filename": filename}),
    )
    confidence = classification.get("confidence") or 0
    pct = int(round(float(confidence) * 100))
    doc_type = classification.get("document_type", "Unknown")

    if progress:
        if is_healthcare_eligible(classification):
            progress.step_complete(
                "classification",
                detail=f"Healthcare document — {doc_type} ({pct}%)",
            )
        else:
            progress.step_fail(
                "classification",
                detail=f"Non-healthcare — {doc_type} ({pct}%)",
            )
    return classification


async def _classify_document_async(
    extraction: Dict[str, Any],
    filename: str,
    progress: Optional[ProgressEmitter] = None,
) -> Dict[str, Any]:
    if not OPENAI_API_KEY:
        return _fallback_classification("Classification requires OPENAI_API_KEY")

    if progress:
        progress.step_start("classification", detail=f"Analyzing {filename}")

    agent = DocumentClassificationAgent(use_fallback_models=False)
    classification = _coerce_classification(
        await run_blocking(
            agent.run,
            {"extraction": extraction, "filename": filename},
        ),
    )
    confidence = classification.get("confidence") or 0
    pct = int(round(float(confidence) * 100))
    doc_type = classification.get("document_type", "Unknown")

    if progress:
        if is_healthcare_eligible(classification):
            progress.step_complete(
                "classification",
                detail=f"Healthcare document — {doc_type} ({pct}%)",
            )
        else:
            progress.step_fail(
                "classification",
                detail=f"Non-healthcare — {doc_type} ({pct}%)",
            )
    return classification


def _prepare_document_entry(
    file_info: Dict[str, str],
    file_index: int,
    progress: Optional[ProgressEmitter] = None,
    file_count: int = 1,
) -> Dict[str, Any]:
    if progress:
        progress.file_context(file_info["name"], file_index)

    file_key = f"f{file_index}"
    classification, preview = _classify_before_full_extract(file_info, progress=progress)
    if not is_healthcare_eligible(classification):
        return _build_rejected_doc_entry(file_info, file_key, classification, preview)

    extraction = _extract_pdf(
        file_info["path"],
        progress=progress,
        filename=file_info["name"],
    )

    if progress:
        progress.step_start("chunking", detail=f"Building searchable sections for {file_info['name']}")

    raw_chunks = chunk_extraction(extraction)
    chunks = tag_chunks_for_file(
        raw_chunks,
        file_key=file_key,
        source_filename=file_info["name"],
    )

    if progress:
        chunk_count = len(chunks)
        progress.step_complete("chunking", detail=f"{chunk_count} sections indexed")

    doc_context = build_document_context(chunks, max_chars=12000)

    return {
        "name": file_info["name"],
        "path": file_info["path"],
        "file_key": file_key,
        "document_id": str(uuid.uuid4()),
        "extraction": extraction,
        "classification": classification,
        "is_healthcare_document": True,
        "chunks": chunks,
        "document_context": doc_context,
        "job_id": None,
        "last_result": None,
    }


async def _prepare_document_entry_async(
    file_info: Dict[str, str],
    file_index: int,
    progress: Optional[ProgressEmitter] = None,
    file_count: int = 1,
) -> Dict[str, Any]:
    if progress:
        progress.file_context(file_info["name"], file_index)

    file_key = f"f{file_index}"
    classification, preview = await _classify_before_full_extract_async(
        file_info,
        progress=progress,
    )
    if not is_healthcare_eligible(classification):
        return _build_rejected_doc_entry(file_info, file_key, classification, preview)

    extraction = await _extract_pdf_async(
        file_info["path"],
        progress=progress,
        filename=file_info["name"],
    )

    if progress:
        progress.step_start("chunking", detail=f"Building searchable sections for {file_info['name']}")

    raw_chunks = chunk_extraction(extraction)
    chunks = tag_chunks_for_file(
        raw_chunks,
        file_key=file_key,
        source_filename=file_info["name"],
    )

    if progress:
        chunk_count = len(chunks)
        progress.step_complete("chunking", detail=f"{chunk_count} sections indexed")

    doc_context = build_document_context(chunks, max_chars=12000)

    return {
        "name": file_info["name"],
        "path": file_info["path"],
        "file_key": file_key,
        "document_id": str(uuid.uuid4()),
        "extraction": extraction,
        "classification": classification,
        "is_healthcare_document": True,
        "chunks": chunks,
        "document_context": doc_context,
        "job_id": None,
        "last_result": None,
    }


def _sync_combined_session_state(session: Dict[str, Any]) -> None:
    documents = session.get("documents") or []
    if not documents:
        session["extraction"] = None
        session["chunks"] = None
        session["document_context"] = None
        return

    first_doc = documents[0]
    session["extraction"] = first_doc.get("extraction")
    session["chunks"] = []
    for doc in documents:
        doc_chunks = doc.get("chunks") or []
        session["chunks"].extend(doc_chunks)
        if doc.get("chunks"):
            doc["document_context"] = build_document_context(doc.get("chunks") or [], max_chars=12000)
    session["document_context"] = build_multi_document_context(documents, max_chars=16000)
    session["document_id"] = documents[0].get("document_id")
    if documents[0].get("job_id"):
        session["job_id"] = documents[0]["job_id"]
    if documents[0].get("last_result"):
        session["last_result"] = documents[0]["last_result"]


def _ensure_document_context(session: Dict[str, Any]) -> None:
    if session.get("document_context"):
        return
    if session.get("documents"):
        _sync_combined_session_state(session)
        return
    chunks = session.get("chunks") or []
    if chunks:
        session["document_context"] = build_document_context(chunks, max_chars=16000)


def _format_classification_rejection(
    filename: str,
    classification: Dict[str, Any],
    store_history: bool = True,
    session: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    message = format_rejection_message(classification, filename)
    content = f"**{filename}**\n\n{message}"
    if store_history and session is not None:
        history_entry = {
            "role": "assistant",
            "content": message[:800],
        }
        session["history"].append(history_entry)
    return {
        "filename": filename,
        "role": "assistant",
        "content": content,
        "type": "classification_rejected",
        "healthcare_rejected": True,
        "classification": classification,
        "chat_summary": message,
    }


def _format_file_report(
    filename: str,
    result: Dict[str, Any],
    store_history: bool = True,
    session: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if result.get("healthcare_rejected"):
        return _format_classification_rejection(
            filename,
            _coerce_classification(result.get("classification")),
            store_history=store_history,
            session=session,
        )
    job_id = result.get("job_id", "")
    json_data = result.get("json", {})
    if not isinstance(json_data, dict):
        json_data = {}
    chat_summary = result.get("chat_summary")
    if not chat_summary:
        chat_summary = to_chat_summary(json_data)
    chat_summary = sanitize_user_facing_text(chat_summary)
    grounding = result.get("grounding_validation", {})
    validation = result.get("validation", {})

    summary = f"### {filename}\n\n{chat_summary}"

    if store_history and session is not None:
        history_content = f"[{filename}] {chat_summary[:800]}"
        session["history"].append({
            "role": "assistant",
            "content": history_content,
        })

    docx_file = read_docx_attachment(job_id)

    return {
        "filename": filename,
        "role": "assistant",
        "content": summary,
        "type": "process",
        "job_id": job_id,
        "validation": validation,
        "grounding_validation": grounding,
        "docx_file": docx_file,
        "chat_summary": chat_summary,
    }


def _save_uploaded_files(
    session_id: str,
    session: Dict[str, Any],
    files: List[UploadFile],
) -> List[str]:
    _reset_document_state(session)
    uploaded: List[str] = []
    for f in files:
        filename_lower = f.filename.lower()
        if not filename_lower.endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Only PDF files supported: {f.filename}")
        dest = UPLOAD_DIR / f"{session_id}_{f.filename}"
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        file_entry = {"name": f.filename, "path": str(dest)}
        session["files"].append(file_entry)
        uploaded.append(f.filename)
    return uploaded


async def _save_uploaded_files_async(
    session_id: str,
    session: Dict[str, Any],
    files: List[UploadFile],
) -> List[str]:
    _reset_document_state(session)
    uploaded: List[str] = []
    for f in files:
        filename_lower = f.filename.lower()
        if not filename_lower.endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Only PDF files supported: {f.filename}")
        dest = UPLOAD_DIR / f"{session_id}_{f.filename}"
        content = await f.read()
        await run_blocking(dest.write_bytes, content)
        file_entry = {"name": f.filename, "path": str(dest)}
        session["files"].append(file_entry)
        uploaded.append(f.filename)
    return uploaded


def _run_upload_pipeline(
    session_id: str,
    session: Dict[str, Any],
    uploaded: List[str],
    user_prompt: Optional[str] = None,
    progress: Optional[ProgressEmitter] = None,
    fast_mode: bool = True,
    enable_ocr: bool = False,
    pipeline_mode: str = "fast",
) -> Dict[str, Any]:
    if progress:
        progress.upload_complete(uploaded)

    if not OPENAI_API_KEY:
        return {
            "session_id": session_id,
            "uploaded": uploaded,
            "auto_analyzed": False,
            "message": "File uploaded. Configure OPENAI_API_KEY to auto-analyze.",
            "pages": 0,
            "chunks": 0,
            "file_count": len(uploaded),
        }

    documents = []
    total_pages = 0
    total_chunks = 0
    file_count = len(session["files"])

    if progress:
        progress.file_count = file_count

    for idx, file_info in enumerate(session["files"]):
        doc_entry = _prepare_document_entry(
            file_info,
            idx,
            progress=progress,
            file_count=file_count,
        )
        documents.append(doc_entry)
        page_list = doc_entry["extraction"].get("pages", [])
        total_pages = total_pages + len(page_list)
        doc_chunks = doc_entry.get("chunks") or []
        total_chunks = total_chunks + len(doc_chunks)

    session["documents"] = documents
    _sync_combined_session_state(session)

    process_response = _process_all_reports(
        session,
        session_id,
        user_prompt=user_prompt,
        fast_mode=fast_mode,
        enable_ocr=enable_ocr,
        pipeline_mode=pipeline_mode,
        progress=progress,
        skip_extraction=True,
    )

    if progress:
        progress.pipeline_complete(
            detail=f"{len(uploaded)} file(s) processed",
        )

    response: Dict[str, Any] = {
        "session_id": session_id,
        "uploaded": uploaded,
        "pages": total_pages,
        "chunks": total_chunks,
        "file_count": len(documents),
        "auto_analyzed": True,
    }
    response.update(process_response)
    if process_response.get("healthcare_rejected"):
        response["auto_analyzed"] = False
    _finalize_session(session_id, session)
    return response


async def _run_upload_pipeline_async(
    session_id: str,
    session: Dict[str, Any],
    uploaded: List[str],
    user_prompt: Optional[str] = None,
    progress: Optional[ProgressEmitter] = None,
    fast_mode: bool = True,
    enable_ocr: bool = False,
    pipeline_mode: str = "fast",
) -> Dict[str, Any]:
    if progress:
        progress.upload_complete(uploaded)

    if not OPENAI_API_KEY:
        return {
            "session_id": session_id,
            "uploaded": uploaded,
            "auto_analyzed": False,
            "message": "File uploaded. Configure OPENAI_API_KEY to auto-analyze.",
            "pages": 0,
            "chunks": 0,
            "file_count": len(uploaded),
        }

    documents = []
    total_pages = 0
    total_chunks = 0
    file_count = len(session["files"])

    if progress:
        progress.file_count = file_count

    for idx, file_info in enumerate(session["files"]):
        doc_entry = await _prepare_document_entry_async(
            file_info,
            idx,
            progress=progress,
            file_count=file_count,
        )
        documents.append(doc_entry)
        page_list = doc_entry["extraction"].get("pages", [])
        total_pages = total_pages + len(page_list)
        doc_chunks = doc_entry.get("chunks") or []
        total_chunks = total_chunks + len(doc_chunks)

    session["documents"] = documents
    _sync_combined_session_state(session)

    process_response = await _process_all_reports_async(
        session,
        session_id,
        user_prompt=user_prompt,
        fast_mode=fast_mode,
        enable_ocr=enable_ocr,
        pipeline_mode=pipeline_mode,
        progress=progress,
        skip_extraction=True,
    )

    if progress:
        progress.pipeline_complete(
            detail=f"{len(uploaded)} file(s) processed",
        )

    response: Dict[str, Any] = {
        "session_id": session_id,
        "uploaded": uploaded,
        "pages": total_pages,
        "chunks": total_chunks,
        "file_count": len(documents),
        "auto_analyzed": True,
    }
    response.update(process_response)
    if process_response.get("healthcare_rejected"):
        response["auto_analyzed"] = False
    _finalize_session(session_id, session)
    return response


async def _sse_event_generator(
    worker: Callable[[ProgressEmitter], Dict[str, Any]],
    file_count: int = 1,
):
    import threading

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def thread_run() -> None:
        def emit(event: Dict[str, Any]) -> None:
            asyncio.run_coroutine_threadsafe(
                queue.put({"type": "progress", "event": event}),
                loop,
            )

        progress = ProgressEmitter(emit_fn=emit, file_count=file_count)
        try:
            result = worker(progress)
            asyncio.run_coroutine_threadsafe(
                queue.put({"type": "complete", "result": result}),
                loop,
            )
        except Exception as exc:
            progress.pipeline_error(str(exc))
            asyncio.run_coroutine_threadsafe(
                queue.put({"type": "error", "message": str(exc)}),
                loop,
            )
        finally:
            asyncio.run_coroutine_threadsafe(queue.put(None), loop)

    threading.Thread(target=thread_run, daemon=True).start()

    yield format_sse({
        "type": "progress",
        "event": {
            "step_id": "connect",
            "agent": "Pipeline Coordinator",
            "task": "Connected to processing stream",
            "status": "in_progress",
            "progress_pct": 1,
        },
    })

    while True:
        item = await queue.get()
        if item is None:
            break
        yield format_sse(item)


def _process_single_pdf(
    session_id: str,
    doc_entry: Dict[str, Any],
    fast_mode: bool = True,
    enable_ocr: bool = False,
    validate_template: bool = False,
    user_prompt: Optional[str] = None,
    pipeline_mode: str = "fast",
    progress: Optional[ProgressEmitter] = None,
) -> Dict[str, Any]:
    pdf_path = doc_entry["path"]
    filename = doc_entry["name"]
    job_id = _make_job_id(session_id, filename)

    if progress:
        progress.file_context(filename, progress.file_index)

    mode = pipeline_mode
    if mode == "fast" and not fast_mode:
        mode = "full"

    doc_extraction = doc_entry.get("extraction") or {}
    use_ocr = enable_ocr or _needs_ocr(doc_extraction)
    ocr_engine = resolve_ocr_engine()

    classification = doc_entry.get("classification")
    if classification and not is_healthcare_eligible(classification):
        result = build_blocked_pipeline_result(
            classification,
            job_id,
            doc_entry.get("extraction"),
            filename,
        )
        doc_entry["last_result"] = result
        return result

    if DEFAULT_TEMPLATE.exists():
        reference_template_path = str(DEFAULT_TEMPLATE)
    else:
        reference_template_path = None

    if use_ocr:
        ocr_engine_arg = ocr_engine
    else:
        ocr_engine_arg = None

    if mode != "medical_full":
        preloaded_extraction = doc_entry.get("extraction")
        preloaded_chunks = doc_entry.get("chunks")
    else:
        preloaded_extraction = None
        preloaded_chunks = None

    result = process_pdf_with_agents(
        pdf_path=pdf_path,
        reference_template_path=reference_template_path,
        output_dir=str(OUTPUT_DIR),
        output_basename=job_id,
        enable_ocr=use_ocr,
        ocr_engine=ocr_engine_arg,
        fast_mode=fast_mode,
        pipeline_mode=mode,
        user_prompt=user_prompt,
        preloaded_extraction=preloaded_extraction,
        preloaded_chunks=preloaded_chunks,
        preloaded_classification=classification,
        progress=progress,
    )

    if validate_template and result.get("docx_path") and DEFAULT_TEMPLATE.exists():
        validator = TemplateValidator(str(DEFAULT_TEMPLATE))
        validator.validate(result["docx_path"])

    doc_entry["job_id"] = job_id
    doc_entry["last_result"] = result
    return result


async def _process_single_pdf_async(
    session_id: str,
    doc_entry: Dict[str, Any],
    fast_mode: bool = True,
    enable_ocr: bool = False,
    validate_template: bool = False,
    user_prompt: Optional[str] = None,
    pipeline_mode: str = "fast",
    progress: Optional[ProgressEmitter] = None,
) -> Dict[str, Any]:
    pdf_path = doc_entry["path"]
    filename = doc_entry["name"]
    job_id = _make_job_id(session_id, filename)

    if progress:
        progress.file_context(filename, progress.file_index)

    mode = pipeline_mode
    if mode == "fast" and not fast_mode:
        mode = "full"

    doc_extraction = doc_entry.get("extraction") or {}
    use_ocr = enable_ocr or _needs_ocr(doc_extraction)
    ocr_engine = resolve_ocr_engine()

    classification = doc_entry.get("classification")
    if classification and not is_healthcare_eligible(classification):
        result = build_blocked_pipeline_result(
            classification,
            job_id,
            doc_entry.get("extraction"),
            filename,
        )
        doc_entry["last_result"] = result
        return result

    if DEFAULT_TEMPLATE.exists():
        reference_template_path = str(DEFAULT_TEMPLATE)
    else:
        reference_template_path = None

    if use_ocr:
        ocr_engine_arg = ocr_engine
    else:
        ocr_engine_arg = None

    if mode != "medical_full":
        preloaded_extraction = doc_entry.get("extraction")
        preloaded_chunks = doc_entry.get("chunks")
    else:
        preloaded_extraction = None
        preloaded_chunks = None

    result = await process_pdf_with_agents_async(
        pdf_path=pdf_path,
        reference_template_path=reference_template_path,
        output_dir=str(OUTPUT_DIR),
        output_basename=job_id,
        enable_ocr=use_ocr,
        ocr_engine=ocr_engine_arg,
        fast_mode=fast_mode,
        pipeline_mode=mode,
        user_prompt=user_prompt,
        preloaded_extraction=preloaded_extraction,
        preloaded_chunks=preloaded_chunks,
        preloaded_classification=classification,
        progress=progress,
    )

    if validate_template and result.get("docx_path") and DEFAULT_TEMPLATE.exists():
        validator = TemplateValidator(str(DEFAULT_TEMPLATE))
        await run_blocking(validator.validate, result["docx_path"])

    doc_entry["job_id"] = job_id
    doc_entry["last_result"] = result
    return result


def _process_all_reports(
    session: Dict[str, Any],
    session_id: str,
    fast_mode: bool = True,
    enable_ocr: bool = False,
    validate_template: bool = False,
    user_prompt: Optional[str] = None,
    pipeline_mode: str = "fast",
    progress: Optional[ProgressEmitter] = None,
    skip_extraction: bool = False,
) -> Dict[str, Any]:
    documents = session.get("documents") or []
    if not documents and session.get("files") and not skip_extraction:
        file_count = len(session["files"])
        if progress:
            progress.file_count = file_count
        documents = []
        for idx, file_info in enumerate(session["files"]):
            doc_entry = _prepare_document_entry(
                file_info,
                idx,
                progress=progress,
                file_count=file_count,
            )
            documents.append(doc_entry)
        session["documents"] = documents
        _sync_combined_session_state(session)
    elif not documents and session.get("files"):
        file_count = len(session["files"])
        if progress:
            progress.file_count = file_count
        documents = []
        for i, f in enumerate(session["files"]):
            doc_entry = _prepare_document_entry(f, i)
            documents.append(doc_entry)
        session["documents"] = documents
        _sync_combined_session_state(session)

    if not documents:
        raise HTTPException(status_code=400, detail="Upload a PDF first")
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")

    file_reports = []
    errors = []
    file_count = len(documents)

    for doc_idx, doc_entry in enumerate(documents):
        if progress:
            progress.file_context(doc_entry["name"], doc_idx)
            if file_count > 1:
                progress.emit(
                    "entity_extraction",
                    "Pipeline Coordinator",
                    f"Processing document {doc_idx + 1} of {file_count}",
                    "in_progress",
                    detail=doc_entry["name"],
                )
        try:
            result = _process_single_pdf(
                session_id,
                doc_entry,
                fast_mode=fast_mode,
                enable_ocr=enable_ocr,
                validate_template=validate_template,
                user_prompt=user_prompt,
                pipeline_mode=pipeline_mode,
                progress=progress,
            )
            if len(documents) == 1:
                store_history = True
                history_session = session
            else:
                store_history = False
                history_session = None
            formatted = _format_file_report(
                doc_entry["name"],
                result,
                store_history=store_history,
                session=history_session,
            )
            file_reports.append(formatted)
        except Exception as exc:
            errors.append({"filename": doc_entry["name"], "error": str(exc)})
            if progress:
                progress.step_fail("entity_extraction", detail=str(exc))

    if not file_reports:
        if errors:
            detail = errors[0]["error"]
        else:
            detail = "Report generation failed"
        raise HTTPException(status_code=500, detail=detail)

    _sync_combined_session_state(session)
    session["last_result"] = documents[0].get("last_result")

    if len(file_reports) == 1:
        report = file_reports[0]
        if report.get("healthcare_rejected"):
            return {
                "role": "assistant",
                "content": report["content"],
                "type": "classification_rejected",
                "healthcare_rejected": True,
                "classification": report.get("classification"),
                "filename": report.get("filename"),
            }
        report["content"] = sanitize_user_facing_text(report["chat_summary"])
        return report

    content_parts = []
    for r in file_reports:
        content_parts.append(r["content"])
    joined_content = "\n\n---\n\n".join(content_parts)
    combined_content = (
        f"**{len(file_reports)} documents analyzed** — each PDF processed independently.\n\n"
        + joined_content
    )
    if errors:
        error_lines = []
        for e in errors:
            error_lines.append(f"- {e['filename']}: {e['error']}")
        combined_content = combined_content + "\n\n**Errors:**\n" + "\n".join(error_lines)

    session["history"].append({
        "role": "assistant",
        "content": f"Generated {len(file_reports)} reports for uploaded PDFs.",
    })

    result = {
        "role": "assistant",
        "content": combined_content,
        "type": "process",
        "file_count": len(file_reports),
        "reports": file_reports,
        "job_id": file_reports[0]["job_id"],
        "docx_file": file_reports[0].get("docx_file"),
        "validation": file_reports[0]["validation"],
        "grounding_validation": file_reports[0]["grounding_validation"],
        "errors": errors,
    }
    _finalize_session(session_id, session)
    return result


async def _process_all_reports_async(
    session: Dict[str, Any],
    session_id: str,
    fast_mode: bool = True,
    enable_ocr: bool = False,
    validate_template: bool = False,
    user_prompt: Optional[str] = None,
    pipeline_mode: str = "fast",
    progress: Optional[ProgressEmitter] = None,
    skip_extraction: bool = False,
) -> Dict[str, Any]:
    documents = session.get("documents") or []
    if not documents and session.get("files") and not skip_extraction:
        file_count = len(session["files"])
        if progress:
            progress.file_count = file_count
        documents = []
        for idx, file_info in enumerate(session["files"]):
            doc_entry = await _prepare_document_entry_async(
                file_info,
                idx,
                progress=progress,
                file_count=file_count,
            )
            documents.append(doc_entry)
        session["documents"] = documents
        _sync_combined_session_state(session)
    elif not documents and session.get("files"):
        file_count = len(session["files"])
        if progress:
            progress.file_count = file_count
        documents = []
        for i, f in enumerate(session["files"]):
            doc_entry = await _prepare_document_entry_async(f, i, file_count=file_count)
            documents.append(doc_entry)
        session["documents"] = documents
        _sync_combined_session_state(session)

    if not documents:
        raise HTTPException(status_code=400, detail="Upload a PDF first")
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")

    file_reports = []
    errors = []
    file_count = len(documents)

    for doc_idx, doc_entry in enumerate(documents):
        if progress:
            progress.file_context(doc_entry["name"], doc_idx)
            if file_count > 1:
                progress.emit(
                    "entity_extraction",
                    "Pipeline Coordinator",
                    f"Processing document {doc_idx + 1} of {file_count}",
                    "in_progress",
                    detail=doc_entry["name"],
                )
        try:
            result = await _process_single_pdf_async(
                session_id,
                doc_entry,
                fast_mode=fast_mode,
                enable_ocr=enable_ocr,
                validate_template=validate_template,
                user_prompt=user_prompt,
                pipeline_mode=pipeline_mode,
                progress=progress,
            )
            if len(documents) == 1:
                store_history = True
                history_session = session
            else:
                store_history = False
                history_session = None
            formatted = _format_file_report(
                doc_entry["name"],
                result,
                store_history=store_history,
                session=history_session,
            )
            file_reports.append(formatted)
        except Exception as exc:
            errors.append({"filename": doc_entry["name"], "error": str(exc)})
            if progress:
                progress.step_fail("entity_extraction", detail=str(exc))

    if not file_reports:
        if errors:
            detail = errors[0]["error"]
        else:
            detail = "Report generation failed"
        raise HTTPException(status_code=500, detail=detail)

    _sync_combined_session_state(session)
    session["last_result"] = documents[0].get("last_result")

    if len(file_reports) == 1:
        report = file_reports[0]
        if report.get("healthcare_rejected"):
            return {
                "role": "assistant",
                "content": report["content"],
                "type": "classification_rejected",
                "healthcare_rejected": True,
                "classification": report.get("classification"),
                "filename": report.get("filename"),
            }
        report["content"] = sanitize_user_facing_text(report["chat_summary"])
        return report

    content_parts = []
    for r in file_reports:
        content_parts.append(r["content"])
    joined_content = "\n\n---\n\n".join(content_parts)
    combined_content = (
        f"**{len(file_reports)} documents analyzed** — each PDF processed independently.\n\n"
        + joined_content
    )
    if errors:
        error_lines = []
        for e in errors:
            error_lines.append(f"- {e['filename']}: {e['error']}")
        combined_content = combined_content + "\n\n**Errors:**\n" + "\n".join(error_lines)

    session["history"].append({
        "role": "assistant",
        "content": f"Generated {len(file_reports)} reports for uploaded PDFs.",
    })

    result = {
        "role": "assistant",
        "content": combined_content,
        "type": "process",
        "file_count": len(file_reports),
        "reports": file_reports,
        "job_id": file_reports[0]["job_id"],
        "docx_file": file_reports[0].get("docx_file"),
        "validation": file_reports[0]["validation"],
        "grounding_validation": file_reports[0]["grounding_validation"],
        "errors": errors,
    }
    _finalize_session(session_id, session)
    return result


def _process_report(
    session: Dict[str, Any],
    session_id: str,
    fast_mode: bool = True,
    enable_ocr: bool = False,
    validate_template: bool = False,
    user_prompt: Optional[str] = None,
    pipeline_mode: str = "fast",
    preloaded_extraction: Optional[Dict[str, Any]] = None,
    preloaded_chunks: Optional[list] = None,
) -> Dict[str, Any]:
    if preloaded_extraction and session.get("documents"):
        session["documents"][0]["extraction"] = preloaded_extraction
    if preloaded_chunks and session.get("documents"):
        session["documents"][0]["chunks"] = preloaded_chunks
    return _process_all_reports(
        session,
        session_id,
        fast_mode=fast_mode,
        enable_ocr=enable_ocr,
        validate_template=validate_template,
        user_prompt=user_prompt,
        pipeline_mode=pipeline_mode,
    )


# --- Public API used by server.py (HTTP layer only) ---


def health_status() -> Dict[str, Any]:
    return {
        "status": "ok",
        "openai_configured": bool(OPENAI_API_KEY),
        "template_available": DEFAULT_TEMPLATE.exists(),
    }


def create_new_session() -> Dict[str, str]:
    session_id = str(uuid.uuid4())
    session = _empty_session()
    _sessions[session_id] = session
    _persist_session(session_id, session)
    return {"session_id": session_id}


def get_session_info(session_id: str) -> Dict[str, Any]:
    if session_id in _sessions:
        session = _sessions[session_id]
    else:
        session = load_session(session_id)
        if session:
            _sessions[session_id] = session
        else:
            return {
                "session_id": session_id,
                "exists": False,
                "has_documents": False,
                "file_count": 0,
            }

    _ensure_document_context(session)
    has_docs = _has_loaded_documents(session)
    touch_session(session_id, session)
    files_or_docs = session.get("files") or session.get("documents") or []
    file_count = len(files_or_docs)
    if SESSION_TTL_SECONDS:
        last_accessed = session.get("last_accessed", 0)
        ttl = SESSION_TTL_SECONDS or 0
        expires_seconds = last_accessed + ttl - time.time()
        expires_in_hours = max(0, int(expires_seconds / 3600))
    else:
        expires_in_hours = None
    return {
        "session_id": session_id,
        "exists": True,
        "has_documents": has_docs,
        "file_count": file_count,
        "expires_in_hours": expires_in_hours,
    }


def get_session_history(session_id: str) -> Dict[str, Any]:
    session = _ensure_session(session_id)
    return {"history": session.get("history", [])}


async def handle_chat(req: ChatRequest, username: str) -> Dict[str, Any]:
    session = get_workspace(username)
    session_id = session["session_id"]

    user_msg = req.message.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    session["history"].append({"role": "user", "content": user_msg})
    session["user_prompt"] = user_msg

    has_docs = _has_loaded_documents(session)
    if has_docs:
        _ensure_document_context(session)

    document_context = session.get("document_context") or ""
    has_context = bool(document_context) or has_docs
    intent = await classify_intent_async(user_msg, session, has_context)
    if intent == "DOCUMENT_QUESTION":
        route = "document" if has_context else "needs_upload"
    else:
        route = "platform"

    if not OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")

    wants_report = req.generate_report or _should_generate_report(user_msg, req.mode)
    sanitized_history = _sanitize_chat_history(session.get("history", []))
    platform_agent = GeneralChatAgent()
    document_agent = DocumentIntelligenceAgent()

    session_context = None
    if route == "needs_upload":
        session_context = (
            "No documents are currently uploaded. The user requested document-specific analysis. "
            "Inform them professionally that a file must be uploaded before document analysis, "
            "search, summarization, or evidence review can proceed."
        )
        route = "platform"

    if route == "document":
        rag_context = build_chat_rag_context(session)
        answer = await document_agent.answer_async(
            user_msg,
            rag_context or document_context,
            sanitized_history,
            document_id=session.get("document_id"),
        )
        chat_type = "document_chat"
        chat_mode = "document"
    elif session_context:
        answer = (
            "No medical document is uploaded yet. Please use **Upload** to add a healthcare PDF "
            "before I can analyze, summarize, or answer questions about your document."
        )
        chat_type = "platform_chat"
        chat_mode = "platform"
    else:
        answer = await platform_agent.answer_async(
            user_msg,
            sanitized_history,
            has_documents=has_docs,
            intent=intent,
        )
        chat_type = "platform_chat"
        chat_mode = "platform"

    session["history"].append({"role": "assistant", "content": answer})

    if wants_report and session.get("files"):
        if not _session_allows_healthcare_reports(session):
            rejection = format_rejection_message(_primary_classification(session))
            answer = finalize_user_response(f"{answer}\n\n---\n\n{rejection}")
            session["history"][-1]["content"] = answer
            _finalize_session(session_id, session)
            return {
                "role": "assistant",
                "content": answer,
                "type": "classification_rejected",
                "healthcare_rejected": True,
                "classification": _primary_classification(session),
                "mode": chat_mode,
            }
        report_response = await _process_all_reports_async(
            session,
            session_id,
            user_prompt=user_msg,
        )
        combined = finalize_user_response(
            f"**Answer:**\n\n{answer}\n\n---\n\n{report_response['content']}"
        )
        report_response["content"] = combined
        report_response["type"] = "chat_and_report"
        report_response["chat_answer"] = answer
        report_response["mode"] = chat_mode
        _finalize_session(session_id, session)
        return report_response

    _finalize_session(session_id, session)
    return {"role": "assistant", "content": answer, "type": chat_type, "mode": chat_mode}


def _finalize_session(session_id: str, session: Dict[str, Any]) -> None:
    _persist_session(session_id, session)


def build_docx_file_response(result: Dict[str, Any]) -> FileResponse:
    """Return the generated DOCX as a direct download from a process result."""
    if not isinstance(result, dict):
        raise HTTPException(status_code=500, detail="Invalid process result")

    if result.get("healthcare_rejected"):
        classification = result.get("classification")
        if not isinstance(classification, dict):
            classification = {}
        filename = result.get("filename") or ""
        if isinstance(filename, str):
            pass
        else:
            filename = str(filename or "")
        raise HTTPException(
            status_code=422,
            detail=format_rejection_message(classification, filename),
        )

    job_id = result.get("job_id")
    docx_meta = result.get("docx_file")
    download_name = None
    if isinstance(docx_meta, dict):
        download_name = docx_meta.get("filename")

    if job_id:
        path = _resolve_output_path(str(job_id), "docx")
        return FileResponse(
            path,
            media_type=DOWNLOAD_MEDIA_TYPES["docx"],
            filename=download_name or path.name,
            headers={"Cache-Control": "no-store"},
        )

    docx_path = result.get("docx_path")
    if isinstance(docx_path, str):
        path = Path(docx_path)
        if path.is_file():
            return FileResponse(
                path,
                media_type=DOWNLOAD_MEDIA_TYPES["docx"],
                filename=download_name or path.name,
                headers={"Cache-Control": "no-store"},
            )

    if isinstance(docx_meta, dict) and docx_meta.get("content_base64"):
        import base64

        content = base64.b64decode(docx_meta["content_base64"])
        return Response(
            content=content,
            media_type=DOWNLOAD_MEDIA_TYPES["docx"],
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{docx_meta.get("filename", "BluHealth_Report.docx")}"'
                ),
                "Cache-Control": "no-store",
            },
        )

    raise HTTPException(status_code=404, detail="Report file not available")


async def process_uploaded_files(
    username: str,
    workspace: Dict[str, Any],
    uploaded: List[str],
    progress: Optional[ProgressEmitter] = None,
) -> Dict[str, Any]:
    """Run the full upload pipeline (used by /api/process blocking modes)."""
    return await run_blocking(
        run_upload_pipeline,
        username,
        workspace,
        uploaded,
        progress,
    )


DOWNLOAD_MEDIA_TYPES = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "json": "application/json",
    "markdown": "text/markdown",
}


def startup_purge_document_data() -> Dict[str, Any]:
    from utils.document_cleanup import purge_all_document_data

    return purge_all_document_data(clear_workspaces=False)


def cleanup_expired_sessions() -> Dict[str, Any]:
    from utils.session_store import delete_session

    now = time.time()
    expired = []
    for session_id, session in list(_sessions.items()):
        last = float(session.get("last_accessed") or session.get("created_at") or 0)
        if SESSION_TTL_SECONDS > 0 and last and (now - last) > SESSION_TTL_SECONDS:
            _sessions.pop(session_id, None)
            delete_session(session_id)
            expired.append(session_id)
    for key, workspace in list(_workspaces.items()):
        sid = workspace.get("session_id")
        if sid and sid not in _sessions:
            _workspaces.pop(key, None)
    return {"expired_sessions": expired, "count": len(expired)}
