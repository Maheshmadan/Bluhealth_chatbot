# document Q&A using ChromaDB RAG — isolated LLM context per query

from typing import Any, Dict, Optional, Tuple

from agents.base import BaseAgent
from agents.prompts import CHAT_SYSTEM_PROMPT
from llm_config import chat_llm_model
from tools.response_sanitizer import finalize_user_response


class DocumentIntelligenceAgent(BaseAgent):

    name = "DocumentIntelligenceAgent"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("model", chat_llm_model())
        kwargs.setdefault("use_fallback_models", False)
        kwargs.setdefault("max_tokens", 2048)
        kwargs.setdefault("llm_use_case", "chat")
        super().__init__(*args, **kwargs)

    def _truncate(self, text: str, max_chars: int = 18000) -> str:
        if len(text) <= max_chars:
            return text
        half = max_chars // 2
        return text[:half] + "\n...[truncated]...\n" + text[-half:]

    def _build_user_content(self, question: str, rag_context: str) -> str:
        context_block = self._truncate(rag_context, 18000)
        return (
            "=== RETRIEVED DOCUMENT CONTEXT (sole source of truth) ===\n"
            "Answer ONLY from this retrieved context. Do not use prior conversation or outside knowledge.\n\n"
            + context_block
            + "\n\nUser question: "
            + question
            + "\n\nReply in clear, user-friendly prose. Never include chunk_id, page numbers, "
            "or other internal metadata."
        )

    async def answer_async(
        self,
        question: str,
        rag_context: str,
        history=None,
        document_id: Optional[str] = None,
    ) -> str:
        user_content = self._build_user_content(question, rag_context)
        llm = self._get_llm_plain(self.model)
        messages = self._isolated_messages(CHAT_SYSTEM_PROMPT, user_content)
        raw = await self.ainvoke_messages(llm, messages)
        return finalize_user_response((raw or "").strip())

    def answer(
        self,
        question: str,
        rag_context: str,
        history=None,
        document_id: Optional[str] = None,
    ) -> str:
        user_content = self._build_user_content(question, rag_context)
        text, _ = self.invoke_llm_text(CHAT_SYSTEM_PROMPT, user_content)
        return finalize_user_response(text)

    def _execute(self, input_data: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        answer = self.answer(
            input_data["question"],
            input_data.get("rag_context") or input_data.get("document_context", ""),
        )
        return {"answer": answer}, self._estimate_tokens(answer)
