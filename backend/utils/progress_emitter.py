from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

EmitFn = Callable[[Dict[str, Any]], None]

STEP_DEFINITIONS = [
    ("upload", "File Upload Agent", "Saving uploaded files to secure storage"),
    ("extraction", "Extraction Agent", "Analyzing uploaded documents"),
    ("metadata", "Metadata Extraction Agent", "Identifying document types and key attributes"),
    ("classification", "Document Classification Agent", "Verifying healthcare document eligibility"),
    ("ocr", "OCR Agent", "Processing scanned pages and low-text regions"),
    ("chunking", "Document Chunking Agent", "Building searchable document sections"),
    ("chunk_summarization", "Chunk Summarization Agent", "Summarizing document sections in parallel"),
    ("review_consolidation", "Review Consolidation Agent", "Merging and validating section summaries"),
    ("structured_extraction", "Structured Extraction Agent", "Building structured healthcare data"),
    ("final_synthesis", "Final Synthesis Agent", "Building unified BluHealth report"),
    ("entity_extraction", "Entity Extraction Agent", "Extracting names, dates, organizations, and entities"),
    ("normalization", "Normalization Agent", "Standardizing extracted data to report schema"),
    ("validation", "Validation Agent", "Checking data quality, grounding, and completeness"),
    ("report_generation", "Report Generation Agent", "Preparing final Word document"),
]


class ProgressEmitter:
    def __init__(
        self,
        emit_fn: Optional[EmitFn] = None,
        file_count: int = 1,
        filename: Optional[str] = None,
        file_index: int = 0,
    ):
        self.emit_fn = emit_fn
        if file_count < 1:
            self.file_count = 1
        else:
            self.file_count = file_count
        self.filename = filename
        self.file_index = file_index
        self.events: List[Dict[str, Any]] = []
        self._completed_steps = 0
        self._total_steps = 1 + (len(STEP_DEFINITIONS) - 1) * self.file_count

    def _progress_pct(self) -> int:
        if self._total_steps <= 0:
            return 0
        pct = self._completed_steps / self._total_steps * 100
        return min(100, int(round(pct)))

    def emit(
        self,
        step_id: str,
        agent: str,
        task: str,
        status: str,
        detail: Optional[str] = None,
        progress_pct: Optional[int] = None,
    ) -> Dict[str, Any]:
        if progress_pct is not None:
            pct_val = progress_pct
        else:
            pct_val = self._progress_pct()
        event = {
            "step_id": step_id,
            "agent": agent,
            "task": task,
            "status": status,
            "detail": detail,
            "filename": self.filename,
            "file_index": self.file_index,
            "file_count": self.file_count,
            "progress_pct": pct_val,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.events.append(event)
        if self.emit_fn:
            self.emit_fn(event)
        return event

    def start(self, step_id: str, agent: str, task: str, detail: Optional[str] = None):
        return self.emit(step_id, agent, task, "in_progress", detail=detail)

    def complete(self, step_id: str, agent: str, task: str, detail: Optional[str] = None):
        self._completed_steps += 1
        return self.emit(step_id, agent, task, "completed", detail=detail)

    def fail(self, step_id: str, agent: str, task: str, detail: Optional[str] = None):
        return self.emit(step_id, agent, task, "failed", detail=detail)

    def queue(self, step_id: str, agent: str, task: str, detail: Optional[str] = None):
        return self.emit(step_id, agent, task, "queued", detail=detail)

    def upload_complete(self, filenames: List[str]):
        self._completed_steps += 1
        names = ", ".join(filenames)
        return self.emit(
            "upload",
            "File Upload Agent",
            "Files uploaded successfully",
            "completed",
            detail=names,
        )

    def file_context(self, filename: str, file_index: int):
        self.filename = filename
        self.file_index = file_index

    def step_start(self, step_key: str, detail: Optional[str] = None):
        for key, agent, task in STEP_DEFINITIONS:
            if key == step_key:
                return self.start(key, agent, task, detail=detail)
        agent = step_key.replace("_", " ").title()
        task = detail or step_key
        return self.start(step_key, agent, task, detail=detail)

    def step_complete(self, step_key: str, detail: Optional[str] = None):
        for key, agent, task in STEP_DEFINITIONS:
            if key == step_key:
                return self.complete(key, agent, task, detail=detail)
        agent = step_key.replace("_", " ").title()
        task = detail or step_key
        return self.complete(step_key, agent, task, detail=detail)

    def step_fail(self, step_key: str, detail: Optional[str] = None):
        for key, agent, task in STEP_DEFINITIONS:
            if key == step_key:
                return self.fail(key, agent, task, detail=detail)
        agent = step_key.replace("_", " ").title()
        task = detail or step_key
        return self.fail(step_key, agent, task, detail=detail)

    def pipeline_complete(self, detail: Optional[str] = None):
        return self.emit(
            "complete",
            "Pipeline Coordinator",
            "All agents completed successfully",
            "completed",
            detail=detail,
            progress_pct=100,
        )

    def pipeline_error(self, message: str):
        return self.emit(
            "error",
            "Pipeline Coordinator",
            "Processing failed",
            "failed",
            detail=message,
        )
