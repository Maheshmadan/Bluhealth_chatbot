# Healthcare vs non-healthcare gate before extraction

from pathlib import Path
from typing import Any, Dict, Tuple
from agents.base import BaseAgent
from agents.prompts import DOCUMENT_CLASSIFICATION_PROMPT

class DocumentClassificationAgent(BaseAgent):

    name = "DocumentClassificationAgent"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("use_fallback_models", False)
        kwargs.setdefault("max_tokens", 256)
        super().__init__(*args, **kwargs)

    @staticmethod
    def _build_sample(extraction: Dict[str, Any], filename: str = "") -> str:
        pages = extraction.get("pages") or []
        page_samples = []
        for page in pages[:3]:
            text = (page.get("text") or "").strip()
            if text:
                page_num = page.get("page_number", "?")
                page_samples.append(f"[Page {page_num}]\n{text[:2500]}")

        src_name = filename or Path(extraction.get("source_file", "")).name or "unknown.pdf"
        parts = [f"Filename: {src_name}", f"Page count: {len(pages)}"]

        if page_samples:
            parts.append("Page samples:\n" + "\n\n".join(page_samples))
        else:
            full_text = (extraction.get("full_text") or "")[:6000]
            if full_text:
                parts.append("Document text sample:\n" + full_text)

        return "\n\n".join(parts)

    def _execute(self, input_data: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        extraction = input_data.get("extraction") or {}
        filename = input_data.get("filename") or ""
        sample = self._build_sample(extraction, filename)
        parsed, tokens = self.invoke_llm_json(
            system_prompt=DOCUMENT_CLASSIFICATION_PROMPT,
            user_content=(
                "Is this a healthcare document? Reply with JSON only.\n\n"
                + sample
            ),
        )
        from utils.mlflow_tracking import log_param
        log_param("document_classification", filename or "unknown")
        return parsed, tokens

