# Intent classification for chat — routes greetings, platform Q&A, document RAG, and out-of-scope

import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from langchain_core.messages import HumanMessage, SystemMessage
from agents.base import BaseAgent
from agents.prompts import CHAT_INTENT_PROMPT
from llm_config import chat_llm_model

ChatIntent = Literal[
    "GREETING",
    "SMALL_TALK",
    "PLATFORM_INFO",
    "DOCUMENT_QUESTION",
    "OUT_OF_SCOPE",
    "HELP",
]

_MEDICAL_KEYWORDS = (
    "patient", "diagnosis", "medication", "medications", "lab", "result", "results",
    "test", "finding", "findings", "hemoglobin", "glucose", "creatinine", "prognosis",
    "clinical", "abnormal", "prescription", "imaging", "discharge", "symptom",
)

_GREETING_PATTERNS = (
    r"^(hi|hello|hey|yo|hiya|howdy)(\s+there|\s+again)?[!.?\s]*$",
    r"^good (morning|afternoon|evening|night)(\s+there)?[!.?\s]*$",
)

_SMALL_TALK_PATTERNS = (
    r"^how are you\b",
    r"^how('s| is) it going\b",
    r"^how have you been\b",
    r"^what('s| is) up\b",
    r"^(thanks|thank you)\b",
    r"^nice to meet you\b",
)

_PLATFORM_PATTERNS = (
    r"\bwho (are you|owns|built|created|made) (you|this|the platform|bluhealth|this agent)\b",
    r"\bwhat (are you|is bluhealth|is this platform|services do you provide|can you do)\b",
    r"\bwhat (service|services) (do you|can you|you) (provide|offer)\b",
    r"\bwhat (service|services).*\b(provide|offer)\b",
    r"\bwhat (do you|can you) (provide|offer|do)\b",
    r"\bwhat can (you|this platform|bluhealth)\b",
    r"\btell me about (yourself|bluhealth|the platform|this platform|your services)\b",
    r"\bplatform (capabilities|features|services|workflows)\b",
    r"\bwhat (does|do) bluhealth\b",
    r"\bwhat kind of (documents|reports|services)\b",
    r"\b(list|describe) (your|the) services\b",
    r"\byour services\b",
)

_HELP_PATTERNS = (
    r"\bhow (do|can|should) i (upload|use|start|get started|begin)\b",
    r"\bhelp me (upload|use|get started|with)\b",
    r"\bhow does (this|the platform|bluhealth) work\b",
    r"\bwhat (do|should) i do (first|next)\b",
    r"\bhow to upload\b",
)

_OUT_OF_SCOPE_PATTERNS = (
    r"\b(resume|cv|curriculum vitae)\b",
    r"\b(write|debug|fix) (python|javascript|java|code)\b",
    r"\b(leetcode|hackerrank|coding interview)\b",
    r"\b(vacation|travel plan|flight|hotel)\b",
    r"\btell me a joke\b",
    r"\bjoke\b",
    r"\b(cricket|football|basketball|sports score)\b",
    r"\b(homework|essay|assignment)\b",
    r"\b(stock market|crypto|bitcoin)\b",
    r"\bwhat (is|are) (python|javascript|react|node\.js)\b",
)

_DOCUMENT_PATTERNS = (
    r"\b(document|pdf|uploaded file|uploaded document|this file|the file|"
    r"from the (file|document|report|pdf)|in the (file|document|report|pdf))\b",
    r"\b(report|medical record|lab report|test result|findings|diagnosis|"
    r"patient name|claim id|policy number|member id)\b",
    r"\b(summarize|summary|summarise)\b",
    r"\b(summarize (the|this|my)|summary of (the|this|my)|analyze (the|this|my))\b",
    r"\bwhat (is|are|was|were) the (diagnosis|result|finding|patient|claim|policy)\b",
    r"\b(suffering from|clinical condition|medical condition|health (issues|problems))\b",
    r"\bwhat (medications|meds|drugs) (is|are|was|were)\b",
    r"\bwhat (does|is) (this|the) (person|patient) (have|taking|on)\b",
    r"\b(according to|based on) (the|this|my) (document|report|file|pdf)\b",
    r"\bextract (patient|information|data|findings)\b",
    r"\babnormal (lab|result|test|value)\b",
    r"\bthe patient('s| is)\b",
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _uploaded_names(workspace: Dict[str, Any]) -> List[str]:
    names = []
    for item in workspace.get("files") or []:
        if isinstance(item, str):
            names.append(Path(item).name)
        elif isinstance(item, dict) and item.get("name"):
            names.append(item["name"])
    for doc in workspace.get("documents") or []:
        name = doc.get("name")
        if name and name not in names:
            names.append(name)
    return names


def classify_intent_heuristic(user_msg: str, workspace: Dict[str, Any]) -> Optional[ChatIntent]:
    text = _normalize(user_msg)
    if not text:
        return "GREETING"

    for pattern in _OUT_OF_SCOPE_PATTERNS:
        if re.search(pattern, text):
            return "OUT_OF_SCOPE"

    for pattern in _GREETING_PATTERNS:
        if re.match(pattern, text):
            return "GREETING"

    for pattern in _SMALL_TALK_PATTERNS:
        if re.search(pattern, text):
            return "SMALL_TALK"

    for pattern in _HELP_PATTERNS:
        if re.search(pattern, text):
            return "HELP"

    for pattern in _PLATFORM_PATTERNS:
        if re.search(pattern, text):
            return "PLATFORM_INFO"

    for pattern in _DOCUMENT_PATTERNS:
        if re.search(pattern, text):
            return "DOCUMENT_QUESTION"

    found_medical = any(kw in text for kw in _MEDICAL_KEYWORDS)
    if found_medical:
        if re.search(r"\b(the|this|my|uploaded|document|report|file|pdf|patient)\b", text):
            return "DOCUMENT_QUESTION"
        if _uploaded_names(workspace):
            return "DOCUMENT_QUESTION"

    for name in _uploaded_names(workspace):
        stem = Path(name).stem.lower()
        if stem and stem in text:
            return "DOCUMENT_QUESTION"

    if re.search(r"\b(the|this|these|my)\s+(patient|report|document|file|results?|findings?)\b", text):
        return "DOCUMENT_QUESTION"

    return None


class ChatRouter(BaseAgent):

    name = "ChatRouter"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("model", chat_llm_model())
        kwargs.setdefault("use_fallback_models", False)
        kwargs.setdefault("temperature", 0.0)
        kwargs.setdefault("max_tokens", 24)
        kwargs.setdefault("llm_use_case", "chat")
        super().__init__(*args, **kwargs)

    def classify_intent_llm(
        self,
        user_msg: str,
        workspace: Dict[str, Any],
        has_documents: bool,
    ) -> ChatIntent:
        filenames = _uploaded_names(workspace)
        names_str = ", ".join(filenames) if filenames else "(none)"
        doc_status = "yes" if has_documents else "no"
        prompt = CHAT_INTENT_PROMPT.format(
            filenames=names_str,
            has_documents=doc_status,
            question=user_msg.strip(),
        )
        llm = self._get_llm_plain(self.model)
        raw = self.invoke_messages(
            llm,
            [
                SystemMessage(
                    content=(
                        "Reply with exactly one label: GREETING, SMALL_TALK, PLATFORM_INFO, "
                        "DOCUMENT_QUESTION, OUT_OF_SCOPE, or HELP."
                    )
                ),
                HumanMessage(content=prompt),
            ],
        )
        label = (raw or "").strip().upper().replace(" ", "_")
        valid = {
            "GREETING", "SMALL_TALK", "PLATFORM_INFO",
            "DOCUMENT_QUESTION", "OUT_OF_SCOPE", "HELP",
        }
        for intent in valid:
            if label.startswith(intent):
                return intent  # type: ignore[return-value]
        return "PLATFORM_INFO"

    def classify_intent(
        self,
        user_msg: str,
        workspace: Dict[str, Any],
        has_documents: bool,
    ) -> ChatIntent:
        intent = classify_intent_heuristic(user_msg, workspace)
        if intent:
            return intent
        return self.classify_intent_llm(user_msg, workspace, has_documents)


def classify_intent(
    user_msg: str,
    workspace: Dict[str, Any],
    has_documents: bool,
) -> ChatIntent:
    intent = classify_intent_heuristic(user_msg, workspace)
    if intent:
        return intent
    return ChatRouter().classify_intent_llm(user_msg, workspace, has_documents)


async def classify_intent_async(
    user_msg: str,
    workspace: Dict[str, Any],
    has_documents: bool,
) -> ChatIntent:
    from utils.async_helpers import run_blocking
    return await run_blocking(classify_intent, user_msg, workspace, has_documents)


# Backward-compatible helpers
def is_document_related_heuristic(user_msg: str, workspace: Dict[str, Any]) -> Optional[bool]:
    intent = classify_intent_heuristic(user_msg, workspace)
    if intent == "DOCUMENT_QUESTION":
        return True
    if intent in ("GREETING", "SMALL_TALK", "PLATFORM_INFO", "HELP", "OUT_OF_SCOPE"):
        return False
    return None


def is_explicit_document_request(user_msg: str, workspace: Optional[Dict[str, Any]] = None) -> bool:
    intent = classify_intent_heuristic(user_msg, workspace or {})
    return intent == "DOCUMENT_QUESTION"


def resolve_chat_route(
    user_msg: str,
    workspace: Dict[str, Any],
    has_document_context: bool,
) -> str:
    intent = classify_intent(user_msg, workspace, has_document_context)
    if intent == "DOCUMENT_QUESTION":
        if has_document_context:
            return "document"
        return "needs_upload"
    return "platform"


async def resolve_chat_route_async(
    user_msg: str,
    workspace: Dict[str, Any],
    has_document_context: bool,
) -> str:
    from utils.async_helpers import run_blocking
    return await run_blocking(resolve_chat_route, user_msg, workspace, has_document_context)
