import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_ROOT.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BACKEND_ROOT / ".env")

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", BACKEND_ROOT / "uploads"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", BACKEND_ROOT / "outputs"))
SESSION_DIR = Path(os.getenv("SESSION_DIR", BACKEND_ROOT / "sessions"))
TEMPLATE_DIR = Path(os.getenv("TEMPLATE_DIR", BACKEND_ROOT / "templates"))
DEFAULT_TEMPLATE = TEMPLATE_DIR / "BluHealth_Medical_Review_Report.docx"

DEFAULT_WORKSPACE_USER = os.getenv("DEFAULT_WORKSPACE_USER", "default")

HEALTHCARE_CLASSIFICATION_CONFIDENCE_THRESHOLD = float(
    os.getenv("HEALTHCARE_CLASSIFICATION_CONFIDENCE_THRESHOLD", "0.75")
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_MAX_TOKENS = int(os.getenv("OPENAI_MAX_TOKENS", "4096"))
OPENAI_FAST_MAX_TOKENS = int(os.getenv("OPENAI_FAST_MAX_TOKENS", "4096"))
OPENAI_STRUCTURED_MAX_TOKENS = int(os.getenv("OPENAI_STRUCTURED_MAX_TOKENS", "8192"))
OPENAI_REPORT_MAX_TOKENS = int(os.getenv("OPENAI_REPORT_MAX_TOKENS", "16384"))

from llm_config import (  # noqa: E402
    CHAT_LLM_MODEL,
    LLM_MODEL,
    LLM_PROVIDER,
    chat_llm_model,
    create_chat_llm,
    default_llm_model,
    is_llm_configured,
    llm_fallback_models,
    provider_supports_json_mode,
    resolve_llm_provider,
)

LLM_CONFIGURED = is_llm_configured()

CHROMA_DIR = Path(os.getenv("CHROMA_DIR", BACKEND_ROOT / "chroma_db"))

DOCUMENT_SESSION_TTL_MINUTES = int(os.getenv("DOCUMENT_SESSION_TTL_MINUTES", "15"))
SESSION_TTL_SECONDS = DOCUMENT_SESSION_TTL_MINUTES * 60
CLEANUP_INTERVAL_SECONDS = int(os.getenv("CLEANUP_INTERVAL_SECONDS", "60"))

CORS_ENV = os.getenv("CORS_ORIGINS")
CORS_ORIGINS = ["*"]
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SESSION_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
