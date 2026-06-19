"""OpenAI LLM configuration."""

import os
from typing import List, Optional
from langchain_openai import ChatOpenAI

def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()

def _parse_csv(value: str) -> List[str]:
    items: List[str] = []
    for part in value.split(","):
        part = part.strip()
        if part:
            items.append(part)
    return items


def default_llm_model() -> str:
    """Primary pipeline model from LLM_MODEL or OPENAI_MODEL."""
    return _env("LLM_MODEL") or _env("OPENAI_MODEL", "gpt-4o-mini")


def resolve_llm_provider(model: Optional[str] = None) -> str:
    """Always OpenAI — kept for backward-compatible imports."""
    return "openai"


def llm_fallback_models(primary: Optional[str] = None) -> List[str]:
    """Fallback models for retries."""
    primary_model = primary or default_llm_model()
    raw = _env("LLM_FALLBACK_MODELS") or _env("OPENAI_FALLBACK_MODELS", "")
    if not raw:
        raw = "gpt-4o-mini"
    models = [primary_model]
    for model in _parse_csv(raw):
        if model != primary_model:
            models.append(model)
    return models


def provider_supports_json_mode(provider: Optional[str] = None) -> bool:
    return True


def llm_api_key(provider: Optional[str] = None) -> str:
    return _env("OPENAI_API_KEY")


def is_llm_configured() -> bool:
    return bool(llm_api_key())


def chat_llm_model() -> str:
    """Lighter/faster model for conversational chat (not the document pipeline)."""
    return (
        _env("CHAT_LLM_MODEL")
        or _env("OPENAI_CHAT_MODEL")
        or _env("OPENAI_MODEL", "gpt-4o-mini")
    )


def pipeline_fast_max_tokens() -> int:
    return int(_env("OPENAI_FAST_MAX_TOKENS", "4096"))


def pipeline_structured_max_tokens() -> int:
    return int(_env("OPENAI_STRUCTURED_MAX_TOKENS", "8192"))


def pipeline_report_max_tokens() -> int:
    return int(_env("OPENAI_REPORT_MAX_TOKENS", "16384"))

def pipeline_output_ceiling() -> int:
    """Highest max_tokens used for truncation retries."""
    return int(_env("OPENAI_REPORT_MAX_TOKENS", "16384"))


def create_chat_llm(
    model: str,
    *,
    temperature: float = 0.1,
    max_tokens: int = 4096,
    json_mode: bool = False,
    use_case: str = "pipeline",
) -> ChatOpenAI:
    """Build an OpenAI ChatOpenAI client."""
    api_key = llm_api_key()
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment")

    kwargs: dict = {
        "model": model,
        "api_key": api_key,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if json_mode:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}

    return ChatOpenAI(**kwargs)


LLM_PROVIDER = "openai"
LLM_MODEL = default_llm_model()
CHAT_LLM_MODEL = chat_llm_model()
