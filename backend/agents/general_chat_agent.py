# Conversational BluHealth platform assistant (no document RAG)

import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agents.base import BaseAgent
from agents.chat_router import ChatIntent
from agents.prompts import PLATFORM_ASSISTANT_SYSTEM_PROMPT
from llm_config import chat_llm_model
from tools.llm_response import coerce_llm_text
from tools.response_sanitizer import finalize_user_response

_INTENT_HINTS: Dict[str, str] = {
    "GREETING": (
        "The user sent a greeting. Respond warmly and briefly. Welcome them to BluHealth "
        "and offer to help with medical document analysis or platform questions."
    ),
    "SMALL_TALK": (
        "The user is making casual conversation (e.g. how are you, thanks). Respond naturally "
        "and briefly, then mention you can help with medical PDFs and BluHealth reports."
    ),
    "PLATFORM_INFO": (
        "Answer clearly about BluHealth capabilities: medical PDF upload, clinical extraction, "
        "BluHealth Medical Review Reports (DOCX/JSON/Markdown), and document Q&A after processing."
    ),
    "OUT_OF_SCOPE": (
        "The request is outside BluHealth's scope. Politely decline in one or two sentences. "
        "Explain you specialize in medical document analysis and BluHealth reporting — do not "
        "use a long generic boilerplate paragraph."
    ),
    "HELP": (
        "Explain the workflow: upload a medical PDF using the upload button, wait for processing, "
        "download the BluHealth report, then ask questions about the document."
    ),
}


def instant_platform_reply(
    intent: Optional[ChatIntent],
    has_documents: bool,
    question: str,
) -> Optional[str]:
    """Return a canned reply for simple intents — avoids LLM latency entirely."""
    if not intent:
        return None

    q = re.sub(r"\s+", " ", question.strip().lower())

    if intent == "GREETING":
        if has_documents:
            return (
                "Hello! Welcome back to BluHealth. Your medical document is ready — "
                "ask me about the results, or upload another PDF if you need to."
            )
        return (
            "Hello! I'm your BluHealth assistant. Upload a medical PDF and I'll extract "
            "the clinical data and generate a structured BluHealth report."
        )

    if intent == "SMALL_TALK":
        if re.search(r"^(thanks|thank you)\b", q):
            return (
                "You're welcome! Let me know if you'd like help with a medical PDF "
                "or your uploaded report."
            )
        return (
            "I'm doing well, thank you. I'm here to help with BluHealth medical document "
            "analysis — upload a PDF or ask about your report whenever you're ready."
        )

    if intent == "HELP":
        return (
            "Here's how to get started:\n"
            "1. Click **Upload** and select a medical PDF.\n"
            "2. Wait for processing to finish.\n"
            "3. Download the BluHealth report (DOCX, JSON, or Markdown).\n"
            "4. Ask questions about the document in this chat."
        )

    if intent == "OUT_OF_SCOPE":
        return (
            "I'm specialized in BluHealth medical document analysis — uploading healthcare PDFs, "
            "generating clinical review reports, and answering questions about your documents. "
            "I can't help with that request."
        )

    if intent == "PLATFORM_INFO":
        doc_note = (
            "You already have a document processed — ask me about its results anytime."
            if has_documents
            else "Upload a medical PDF to get started."
        )
        return (
            "I'm the **BluHealth Medical Review Assistant**. Here's what I can do:\n\n"
            "• **Upload & analyze** healthcare PDFs (lab reports, clinical notes, discharge summaries)\n"
            "• **Extract** clinical facts from every page with evidence grounding\n"
            "• **Generate** structured BluHealth Medical Review Reports (DOCX, JSON, Markdown)\n"
            "• **Answer questions** about your uploaded document after processing\n\n"
            + doc_note
        )

    return None


_PLATFORM_FALLBACK = (
    "I'm the BluHealth Medical Review Assistant. I help upload healthcare PDFs, "
    "extract clinical data, generate BluHealth reports (DOCX/JSON/Markdown), "
    "and answer questions about your documents."
)


def _coerce_llm_text(response: Any) -> str:
    return coerce_llm_text(response)


class GeneralChatAgent(BaseAgent):

    name = "GeneralChatAgent"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("model", chat_llm_model())
        kwargs.setdefault("use_fallback_models", False)
        kwargs.setdefault("temperature", 0.4)
        kwargs.setdefault("max_tokens", 512)
        kwargs.setdefault("llm_use_case", "chat")
        super().__init__(*args, **kwargs)

    def _history_messages(self, history: List[Dict[str, str]], limit: int = 10) -> List[Any]:
        messages = []
        start = max(0, len(history) - limit)
        for msg in history[start:]:
            role = msg.get("role", "user")
            content = (msg.get("content") or "")[:800]
            if not content:
                continue
            if role == "assistant":
                messages.append(AIMessage(content=content))
            else:
                messages.append(HumanMessage(content=content))
        return messages

    def _build_system_prompt(
        self,
        has_documents: bool = False,
        intent: Optional[ChatIntent] = None,
    ) -> str:
        system = PLATFORM_ASSISTANT_SYSTEM_PROMPT
        if has_documents:
            system += (
                "\n\nThe user has already uploaded and processed at least one medical document. "
                "You may mention they can ask questions about their uploaded report."
            )
        else:
            system += (
                "\n\nNo medical document has been uploaded yet in this session. "
                "If they ask about report content, remind them to upload a PDF first."
            )
        hint = _INTENT_HINTS.get(intent or "")
        if hint:
            system += "\n\nCurrent message guidance: " + hint
        return system

    async def answer_async(
        self,
        question: str,
        history: List[Dict[str, str]] | None = None,
        has_documents: bool = False,
        intent: Optional[ChatIntent] = None,
    ) -> str:
        instant = instant_platform_reply(intent, has_documents, question)
        if instant:
            return instant

        if history is None:
            history = []
        prior = self._history_messages(history[:-1]) if history else []
        messages = [SystemMessage(content=self._build_system_prompt(has_documents, intent))]
        messages.extend(prior)
        messages.append(HumanMessage(content=question.strip()))
        llm = self._get_llm_plain(self.model)
        raw = await self.ainvoke_messages(llm, messages)
        text = finalize_user_response((raw or "").strip())
        if text:
            return text
        return _PLATFORM_FALLBACK

    def answer(
        self,
        question: str,
        history: List[Dict[str, str]] | None = None,
        has_documents: bool = False,
        intent: Optional[ChatIntent] = None,
    ) -> str:
        instant = instant_platform_reply(intent, has_documents, question)
        if instant:
            return instant

        if history is None:
            history = []
        prior = self._history_messages(history[:-1]) if history else []
        messages = [SystemMessage(content=self._build_system_prompt(has_documents, intent))]
        messages.extend(prior)
        messages.append(HumanMessage(content=question.strip()))
        llm = self._get_llm_plain(self.model)
        response = llm.invoke(messages)
        raw = _coerce_llm_text(response)
        text = finalize_user_response(raw)
        if text:
            return text
        return _PLATFORM_FALLBACK

    def _execute(self, input_data: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        answer = self.answer(
            input_data["question"],
            input_data.get("history", []),
            input_data.get("has_documents", False),
            input_data.get("intent"),
        )
        return {"answer": answer}, self._estimate_tokens(answer)


PlatformAssistantAgent = GeneralChatAgent
