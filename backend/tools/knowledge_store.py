# ChromaDB vector store for RAG chat (batched embeddings)

import json
import logging
import os
import re
import shutil
import uuid
from typing import Any, Dict, List, Optional, Tuple

from config import CHROMA_DIR, OPENAI_API_KEY

logger = logging.getLogger(__name__)

_COLLECTION_PREFIX = "bluhealth_"
_SESSION_ID_RE = re.compile(r"^[0-9a-f\-]{36}$", re.I)
EMBED_BATCH_SIZE = int(os.getenv("CHROMA_EMBED_BATCH_SIZE", "50"))


def _sanitize_collection_name(session_id: str) -> str:
    sid = (session_id or "").strip().lower().replace("-", "")
    if not sid:
        sid = uuid.uuid4().hex
    name = _COLLECTION_PREFIX + sid
    if len(name) > 63:
        name = name[:63]
    return name


def _get_client():
    import chromadb
    from chromadb.config import Settings

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def _embedding_function():
    from chromadb.utils import embedding_functions

    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    return embedding_functions.OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY,
        model_name=model,
    )


class KnowledgeStore:

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.collection_name = _sanitize_collection_name(session_id)
        self._client = None
        self._collection = None
        self.last_batch_count = 0

    @property
    def client(self):
        if self._client is None:
            self._client = _get_client()
        return self._client

    @property
    def collection(self):
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=_embedding_function(),
                metadata={"session_id": self.session_id},
            )
        return self._collection

    @property
    def count(self) -> int:
        try:
            return self.collection.count()
        except Exception:
            return 0

    def clear(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = None
        self.last_batch_count = 0

    def _normalize_meta(self, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        meta = dict(metadata or {})
        meta["session_id"] = self.session_id
        for key, val in list(meta.items()):
            if val is None:
                meta[key] = ""
            elif not isinstance(val, (str, int, float, bool)):
                meta[key] = str(val)
        return meta

    def _add_entries_batch(
        self,
        entries: List[Tuple[str, str, Dict[str, Any]]],
    ) -> int:
        if not entries:
            return 0

        batch_size = EMBED_BATCH_SIZE
        indexed = 0
        batch_calls = 0

        for i in range(0, len(entries), batch_size):
            batch = entries[i : i + batch_size]
            ids = []
            docs = []
            metas = []
            for text, entry_type, metadata in batch:
                text = (text or "").strip()
                if len(text) < 15:
                    continue
                meta = self._normalize_meta(metadata)
                meta["entry_type"] = entry_type
                ids.append(f"{entry_type}_{uuid.uuid4().hex[:12]}")
                docs.append(text[:8000])
                metas.append(meta)

            if not ids:
                continue

            self.collection.add(ids=ids, documents=docs, metadatas=metas)
            indexed += len(ids)
            batch_calls += 1

        self.last_batch_count = batch_calls
        return indexed

    def _build_index_entries(
        self,
        chunk_summaries: Optional[List[Dict[str, Any]]] = None,
        consolidated_summary: Optional[Dict[str, Any]] = None,
        report_json: Optional[Dict[str, Any]] = None,
        filename: str = "",
        document_id: str = "",
    ) -> List[Tuple[str, str, Dict[str, Any]]]:
        entries: List[Tuple[str, str, Dict[str, Any]]] = []
        base_meta = {"filename": filename, "document_id": document_id}

        for summary in chunk_summaries or []:
            chunk_id = str(summary.get("chunk_id", ""))
            page = str(summary.get("page", ""))
            meta = {**base_meta, "chunk_id": chunk_id, "page": page}
            text = json.dumps(summary, default=str, ensure_ascii=False)
            if len(text) > 100:
                entries.append((text, "chunk_structured", meta))

        if consolidated_summary:
            overview = consolidated_summary.get("consolidated_summary") or consolidated_summary.get(
                "document_overview", ""
            )
            if overview:
                entries.append((overview, "consolidated_summary", base_meta))

            structured_blob = json.dumps(
                {
                    "lab_results": consolidated_summary.get("lab_results", [])[:30],
                    "diagnoses": consolidated_summary.get("diagnoses", [])[:20],
                    "medications": consolidated_summary.get("medications", [])[:20],
                    "clinical_findings": consolidated_summary.get("clinical_findings", [])[:20],
                    "abnormal_results": consolidated_summary.get("abnormal_results", [])[:20],
                    "timeline": consolidated_summary.get("timeline", [])[:20],
                },
                default=str,
                ensure_ascii=False,
            )
            if len(structured_blob) > 100:
                entries.append((structured_blob, "structured_entities", base_meta))

        if report_json:
            parts = []
            es = report_json.get("executive_summary") or {}
            if es.get("most_significant_finding"):
                parts.append(f"Key finding: {es['most_significant_finding']}")
            if es.get("background"):
                parts.append(str(es["background"]))
            for finding in (report_json.get("detailed_findings") or [])[:15]:
                if isinstance(finding, dict):
                    parts.append(f"{finding.get('title', '')}: {finding.get('content', '')}")
            pl = report_json.get("plain_language") or {}
            if pl.get("most_important"):
                parts.append(f"Summary: {pl['most_important']}")
            report_text = "\n".join(p for p in parts if p.strip())
            if report_text:
                entries.append((report_text, "final_report", base_meta))

        return entries

    def add_document_knowledge(
        self,
        chunk_summaries: Optional[List[Dict[str, Any]]] = None,
        consolidated_summary: Optional[Dict[str, Any]] = None,
        report_json: Optional[Dict[str, Any]] = None,
        chunks: Optional[List[Dict[str, Any]]] = None,
        filename: str = "",
        document_id: str = "",
    ) -> int:
        entries = self._build_index_entries(
            chunk_summaries=chunk_summaries,
            consolidated_summary=consolidated_summary,
            report_json=report_json,
            filename=filename,
            document_id=document_id,
        )
        return self._add_entries_batch(entries)

    def index_document_knowledge(self, **kwargs) -> int:
        self.clear()
        return self.add_document_knowledge(**kwargs)

    def retrieve(self, query: str, top_k: int = 6) -> List[Dict[str, Any]]:
        if not (query or "").strip() or self.count == 0:
            return []
        try:
            results = self.collection.query(
                query_texts=[query[:2000]],
                n_results=min(top_k, max(self.count, 1)),
            )
        except Exception:
            return []

        hits = []
        docs = results.get("documents") or [[]]
        metas = results.get("metadatas") or [[]]
        dists = results.get("distances") or [[]]

        for doc, meta, dist in zip(docs[0], metas[0], dists[0]):
            if not doc:
                continue
            hits.append({
                "text": doc,
                "metadata": meta or {},
                "score": 1.0 - float(dist or 0),
                "type": (meta or {}).get("entry_type", ""),
            })
        return hits

    def build_context(self, query: str, top_k: int = 6, max_chars: int = 12000) -> str:
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return ""

        parts = []
        total = 0
        for hit in hits:
            block = hit["text"]
            if total + len(block) > max_chars:
                remaining = max_chars - total
                if remaining > 100:
                    parts.append(block[:remaining])
                break
            parts.append(block)
            total += len(block)

        return "\n\n---\n\n".join(parts)


def delete_session_vectors(session_id: str) -> None:
    if not _SESSION_ID_RE.match((session_id or "").strip()):
        return
    store = KnowledgeStore(session_id)
    store.clear()


def delete_session_collection(username: str, session_id: str) -> bool:
    """Delete ChromaDB vectors for a workspace session (username reserved for future scoping)."""
    _ = username
    if not (session_id or "").strip():
        return False
    try:
        delete_session_vectors(session_id)
        return True
    except Exception:
        return False


def purge_all_chroma_collections() -> int:
    """Remove all BluHealth-prefixed ChromaDB collections (startup / full purge)."""
    removed = 0
    try:
        client = _get_client()
        for col in client.list_collections():
            name = getattr(col, "name", None) or str(col)
            if not name.startswith(_COLLECTION_PREFIX):
                continue
            try:
                client.delete_collection(name)
                removed += 1
            except Exception:
                pass
    except BaseException as exc:
        logger.warning("Chroma purge via client failed (%s); resetting chroma dir", exc)
        if CHROMA_DIR.exists():
            try:
                shutil.rmtree(CHROMA_DIR, ignore_errors=True)
                CHROMA_DIR.mkdir(parents=True, exist_ok=True)
                removed = 1
            except OSError:
                pass
    return removed


def get_knowledge_store(session_id: str) -> KnowledgeStore:
    return KnowledgeStore(session_id)


def rebuild_knowledge_store(session_id: str, session: Dict[str, Any]) -> KnowledgeStore:
    store = get_knowledge_store(session_id)
    if store.count > 0:
        return store

    for doc in session.get("documents") or []:
        last = doc.get("last_result") or {}
        store.add_document_knowledge(
            chunk_summaries=last.get("chunk_summaries") or doc.get("chunk_summaries"),
            consolidated_summary=last.get("consolidated_summary") or doc.get("consolidated_summary"),
            report_json=last.get("json"),
            filename=doc.get("name", ""),
            document_id=doc.get("document_id", ""),
        )
    return store
