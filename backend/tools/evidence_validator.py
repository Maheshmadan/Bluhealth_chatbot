"""Validate extracted report fields against source document chunks."""

import os
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Tuple

NOT_FOUND = "Not Found"
INSUFFICIENT = "Insufficient Evidence"
UNABLE = "Unable to Determine from Document"

SKIP_VALUES = {
    "",
    NOT_FOUND.lower(),
    INSUFFICIENT.lower(),
    UNABLE.lower(),
    "not available in source document",
    "n/a",
    "none",
}

# Narrative sections may paraphrase; factual tokens (dates, numbers) must still match.
NARRATIVE_PATH_HINTS = (
    "executive_summary",
    "plain_language",
    "clinical_assessment",
    "prognosis",
    "document_overview",
    "background",
    "most_significant",
    "central_management",
    "most_important",
    "going_well",
    "needs_attention",
    "hardest_decision",
    "questions_for_doctors",
    "recommendations",
)

STRICT_GROUNDING = os.getenv("GROUNDING_STRICT", "false").lower() in ("1", "true", "yes")
FUZZY_THRESHOLD = float(os.getenv("GROUNDING_FUZZY_THRESHOLD", "0.52"))


def validate_grounding(
    report: Dict[str, Any],
    chunks: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    corpus = " ".join(c.get("text", "") for c in chunks).lower()
    chunk_map = {c["id"]: c.get("text", "").lower() for c in chunks if c.get("id")}
    rejected: List[str] = []
    accepted: List[str] = []

    cleaned = _deep_copy_report(report)
    _validate_node(cleaned, corpus, chunk_map, "root", rejected, accepted)

    stats = {
        "accepted_fields": len(accepted),
        "rejected_fields": len(rejected),
        "rejected_details": rejected[:50],
        "chunks_used": len(chunks),
        "passed": len(rejected) == 0,
        "strict_mode": STRICT_GROUNDING,
    }
    return cleaned, stats


def validate_retrieval_layer(
    report: Dict[str, Any],
    chunks: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Pre-report retrieval validation: verify extracted items exist in source chunks.
    Rejects unsupported findings using multiple chunk cross-checks.
    """
    corpus = " ".join(c.get("text", "") for c in chunks).lower()
    chunk_map = {c["id"]: c.get("text", "").lower() for c in chunks if c.get("id")}
    rejected: List[str] = []
    validated: List[str] = []

    cleaned = _deep_copy_report(report)

    for list_key in (
        "key_entities", "key_events", "financial_findings", "relationships",
        "timeline", "detailed_findings", "risk_indicators", "evidence_summary",
    ):
        items = cleaned.get(list_key)
        if not isinstance(items, list):
            continue
        kept = []
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                kept.append(item)
                continue
            chunk_id = str(item.get("chunk_id", ""))
            chunk_text = chunk_map.get(chunk_id, corpus)
            quote = str(item.get("evidence_quote") or item.get("quote") or "").strip()
            searchable = " ".join(
                str(item.get(k, ""))
                for k in (
                    "name", "event", "title", "content", "claim", "description",
                    "amount", "category", "risk", "investigation", "key_finding",
                    "significance", "finding", "date", "term", "definition",
                )
                if item.get(k)
            )
            grounded = False
            if quote and _quote_grounded(quote, chunk_text):
                grounded = True
            elif searchable and _is_grounded(searchable, chunk_text):
                grounded = True
            elif searchable and _is_grounded(searchable, corpus):
                grounded = True

            if grounded:
                kept.append(item)
                validated.append(f"{list_key}[{i}]")
            else:
                rejected.append(f"{list_key}[{i}]: not found in retrieved chunks")
        cleaned[list_key] = kept

    stats = {
        "validated_items": len(validated),
        "rejected_items": len(rejected),
        "rejected_details": rejected[:50],
        "chunks_checked": len(chunks),
        "passed": len(rejected) == 0,
    }
    return cleaned, stats


def _validate_node(
    node: Any,
    corpus: str,
    chunk_map: Dict[str, str],
    path: str,
    rejected: List[str],
    accepted: List[str],
) -> None:
    if isinstance(node, dict):
        if "quote" in node and "claim" in node:
            quote = str(node.get("quote", "")).strip()
            chunk_id = str(node.get("chunk_id", ""))
            chunk_text = chunk_map.get(chunk_id, corpus)
            if quote and _quote_grounded(quote, chunk_text):
                accepted.append(path)
            else:
                node["claim"] = INSUFFICIENT
                node["quote"] = ""
                rejected.append(f"{path}: evidence quote not found in source")
            return

        # Dict with explicit evidence_quote (timeline, findings, etc.)
        evidence_quote = node.get("evidence_quote") or node.get("quote")
        chunk_id = str(node.get("chunk_id", ""))
        chunk_text = chunk_map.get(chunk_id, corpus) if chunk_id else corpus

        for key, value in list(node.items()):
            if key in ("evidence_quote", "quote", "chunk_id", "page"):
                continue
            child_path = f"{path}.{key}"
            if isinstance(value, str):
                node[key] = _validate_string(
                    value,
                    corpus,
                    child_path,
                    rejected,
                    accepted,
                    evidence_quote=str(evidence_quote or ""),
                    chunk_text=chunk_text,
                )
            else:
                _validate_node(value, corpus, chunk_map, child_path, rejected, accepted)

        if evidence_quote and isinstance(evidence_quote, str):
            if _quote_grounded(evidence_quote, chunk_text):
                accepted.append(f"{path}.evidence_quote")
            elif not STRICT_GROUNDING:
                pass
        return

    if isinstance(node, list):
        new_list = []
        for i, item in enumerate(node):
            if isinstance(item, (dict, list)):
                _validate_node(item, corpus, chunk_map, f"{path}[{i}]", rejected, accepted)
                new_list.append(item)
            elif isinstance(item, str):
                validated = _validate_string(item, corpus, f"{path}[{i}]", rejected, accepted)
                if validated:
                    new_list.append(validated)
            else:
                new_list.append(item)
        node[:] = new_list
        return


def _validate_string(
    value: str,
    corpus: str,
    path: str,
    rejected: List[str],
    accepted: List[str],
    evidence_quote: str = "",
    chunk_text: str = "",
) -> str:
    text = value.strip()
    if not text or text.lower() in SKIP_VALUES:
        return text or NOT_FOUND

    check_corpus = chunk_text or corpus
    if evidence_quote and _quote_grounded(evidence_quote, check_corpus):
        accepted.append(path)
        return text

    if _is_grounded(text, check_corpus, path=path):
        accepted.append(path)
        return text

    if not STRICT_GROUNDING and _is_narrative_path(path):
        if _factual_tokens_grounded(text, check_corpus):
            accepted.append(f"{path} (narrative paraphrase)")
            return text

    rejected.append(f"{path}: '{text[:80]}' not found in document chunks")
    return INSUFFICIENT


def _is_narrative_path(path: str) -> bool:
    path_lower = path.lower()
    return any(hint in path_lower for hint in NARRATIVE_PATH_HINTS)


def _factual_tokens_grounded(text: str, corpus: str) -> bool:
    """Dates and numeric lab values in narrative must appear in source."""
    facts = _extract_factual_tokens(text)
    if not facts:
        return True
    return all(f in corpus for f in facts)


def _extract_factual_tokens(text: str) -> List[str]:
    tokens = []
    for m in re.finditer(
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b",
        text.lower(),
    ):
        tokens.append(m.group())
    for m in re.finditer(r"\b\d+(?:\.\d+)?\s*(?:mg/dl|mmol/l|g/dl|%|mm/hr|u/l|iu/l)\b", text.lower()):
        tokens.append(re.sub(r"\s+", " ", m.group()))
    for m in re.finditer(r"\b\d+(?:\.\d+)?\b", text):
        num = m.group()
        if len(num) >= 2:
            tokens.append(num)
    return tokens[:12]


def _is_grounded(text: str, corpus: str, path: str = "") -> bool:
    text_norm = re.sub(r"\s+", " ", text.lower().strip())
    corpus_norm = re.sub(r"\s+", " ", corpus.lower())

    if text_norm in corpus_norm:
        return True

    tokens = _significant_tokens(text)
    if not tokens:
        return False

    if len(tokens) <= 2:
        return all(t in corpus_norm for t in tokens)

    hits = sum(1 for t in tokens if t in corpus_norm)
    if hits / len(tokens) >= 0.55:
        return True

    if not STRICT_GROUNDING and _is_narrative_path(path):
        return _fuzzy_substring_match(text_norm, corpus_norm)

    return _fuzzy_substring_match(text_norm, corpus_norm, threshold=FUZZY_THRESHOLD + 0.12)


def _fuzzy_substring_match(text: str, corpus: str, threshold: float = FUZZY_THRESHOLD) -> bool:
    if len(text) < 20:
        return False
    window = min(80, len(text))
    sample = text[:window]
    if sample in corpus:
        return True
    # Slide a window over corpus for short narratives
    step = 40
    for i in range(0, max(1, len(corpus) - window), step):
        chunk = corpus[i : i + window + 40]
        if SequenceMatcher(None, sample, chunk[: len(sample) + 40]).ratio() >= threshold:
            return True
    return SequenceMatcher(None, sample, corpus[: min(2000, len(corpus))]).ratio() >= threshold


def _quote_grounded(quote: str, chunk_text: str) -> bool:
    quote_norm = re.sub(r"\s+", " ", quote.lower().strip())
    chunk_norm = re.sub(r"\s+", " ", chunk_text.lower())
    if len(quote_norm) < 8:
        return quote_norm in chunk_norm
    window = quote_norm[: min(120, len(quote_norm))]
    return window in chunk_norm


def _significant_tokens(text: str) -> List[str]:
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "have", "has", "was", "were",
        "not", "found", "patient", "report", "document", "medical", "review", "insufficient",
        "evidence", "unable", "determine",
    }
    tokens = re.findall(r"[a-z0-9]{2,}|\d+(?:\.\d+)?", text.lower())
    return [t for t in tokens if t not in stop and len(t) >= 2][:24]


def _deep_copy_report(report: Dict[str, Any]) -> Dict[str, Any]:
    import copy
    return copy.deepcopy(report)
