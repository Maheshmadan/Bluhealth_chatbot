# agent package exports

from agents.base import BaseAgent
from agents.chat_router import (
    ChatRouter,
    classify_intent,
    classify_intent_async,
    is_document_related_heuristic,
    is_explicit_document_request,
    resolve_chat_route,
)
from agents.general_chat_agent import GeneralChatAgent, PlatformAssistantAgent
from agents.document_intelligence_agent import DocumentIntelligenceAgent

# Backward-compatible alias
from agents.general_chat_agent import GeneralChatAgent as ChatAgent

__all__ = [
    "BaseAgent",
    "ChatAgent",
    "ChatRouter",
    "classify_intent",
    "classify_intent_async",
    "is_document_related_heuristic",
    "is_explicit_document_request",
    "GeneralChatAgent",
    "PlatformAssistantAgent",
    "DocumentIntelligenceAgent",
    "resolve_chat_route",
]
