"""Helpers for normalizing LLM response text across providers."""

import json
import re
from typing import Any, Dict, Optional

_THINKING_PATTERNS = (
    re.compile(r"``", re.IGNORECASE),
    re.compile(r"<think(?:ing)?>[\s\S]*?</think(?:ing)?>", re.IGNORECASE),
    re.compile(r"<reasoning>[\s\S]*?</reasoning>", re.IGNORECASE),
)

COMPACT_JSON_SUFFIX = (
    "\n\nKeep JSON compact and COMPLETE: short evidence quotes (max 60 chars), "
    "include all lab values but omit empty arrays. Must end with valid closing braces."
)


def coerce_llm_text(response: Any) -> str:
    """Extract visible user-facing text from an LLM response object."""
    if response is None:
        return ""
    if hasattr(response, "content"):
        content = response.content
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str) and block.strip():
                    parts.append(block.strip())
                elif isinstance(block, dict):
                    text = block.get("text") or block.get("content")
                    if isinstance(text, str) and text.strip():
                        parts.append(text.strip())
            if parts:
                return "\n".join(parts)
    extra = getattr(response, "additional_kwargs", None) or {}
    for key in ("refusal", "reasoning_content"):
        val = extra.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    text = str(response).strip()
    if text in ("", "None"):
        return ""
    return text


def strip_thinking_blocks(text: str) -> str:
    cleaned = text
    for pattern in _THINKING_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return cleaned.strip()


def prepare_json_content(raw: Any) -> str:
    """Normalize LLM output before JSON parsing (Sarvam/OpenAI)."""
    if isinstance(raw, str):
        text = raw.strip()
    else:
        text = coerce_llm_text(raw)
    text = strip_thinking_blocks(text)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def is_likely_truncated_json(text: str) -> bool:
    """True when JSON starts but braces/strings are not closed."""
    if not text or "{" not in text:
        return False
    snippet = text[text.find("{") :]
    depth = 0
    in_string = False
    escape = False
    for ch in snippet:
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
    return depth != 0 or in_string


def response_finish_reason(response: Any) -> str:
    meta = getattr(response, "response_metadata", None) or {}
    reason = meta.get("finish_reason") or meta.get("stop_reason") or ""
    return str(reason).lower()


def is_length_truncated_response(response: Any) -> bool:
    reason = response_finish_reason(response)
    return reason in ("length", "max_tokens", "model_length", "token_limit")


def salvage_truncated_json(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort recovery when the model truncated mid-JSON."""
    cleaned = prepare_json_content(text)
    if not cleaned or "{" not in cleaned:
        return None

    out: Dict[str, Any] = {}
    chunk_id = re.search(r'"chunk_id"\s*:\s*"([^"]*)"', cleaned)
    if chunk_id:
        out["chunk_id"] = chunk_id.group(1)
    page = re.search(r'"page"\s*:\s*(\d+)', cleaned)
    if page:
        out["page"] = int(page.group(1))
    summary = re.search(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)', cleaned)
    if summary:
        out["summary"] = summary.group(1).encode().decode("unicode_escape", errors="ignore")

    if not out.get("summary") and not out.get("chunk_id"):
        return None

    for key in (
        "patient_info", "diagnoses", "medications", "lab_results", "procedures",
        "clinical_findings", "abnormal_results", "dates_events", "recommendations",
        "key_entities",
    ):
        out.setdefault(key, [])

    if out.get("chunk_id") or out.get("page") is not None:
        out.setdefault("source_reference", {
            "chunk_id": out.get("chunk_id"),
            "page": out.get("page"),
        })

    try:
        return json.loads(json.dumps(out))
    except (TypeError, ValueError):
        return out
