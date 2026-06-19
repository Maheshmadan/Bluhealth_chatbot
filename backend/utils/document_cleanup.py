# Temporary document data cleanup — ChromaDB, uploads, outputs, in-memory workspaces

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import DOCUMENT_SESSION_TTL_MINUTES, OUTPUT_DIR, UPLOAD_DIR
from tools.knowledge_store import delete_session_collection, purge_all_chroma_collections


def session_ttl_seconds() -> float:
    return DOCUMENT_SESSION_TTL_MINUTES * 60


def upload_prefix(username: str) -> str:
    return re.sub(r"[^\w\-]", "_", (username or "user"))[:32]


def is_session_expired(workspace: Dict[str, Any], now: Optional[float] = None) -> bool:
    session_id = workspace.get("session_id")
    if not session_id:
        return False
    last = workspace.get("last_accessed_at") or workspace.get("session_created_at")
    if not last:
        return False
    ts = now if now is not None else time.time()
    return (ts - float(last)) > session_ttl_seconds()


def touch_workspace(workspace: Dict[str, Any]) -> None:
    workspace["last_accessed_at"] = time.time()


def collect_job_ids(workspace: Dict[str, Any]) -> List[str]:
    ids = set()
    if workspace.get("job_id"):
        ids.add(workspace["job_id"])
    for doc in workspace.get("documents") or []:
        if doc.get("job_id"):
            ids.add(doc["job_id"])
    return list(ids)


def delete_upload_files(username: str, session_id: Optional[str] = None) -> List[str]:
    removed = []
    prefix = upload_prefix(username)
    if not UPLOAD_DIR.exists():
        return removed
    session_tag = (session_id or "")[:8]
    for path in UPLOAD_DIR.iterdir():
        if not path.is_file():
            continue
        if not path.name.startswith(prefix + "_"):
            continue
        if session_tag and session_tag not in path.name:
            continue
        try:
            path.unlink(missing_ok=True)
            removed.append(str(path))
        except OSError:
            pass
    return removed


def delete_output_artifacts(job_ids: List[str]) -> List[str]:
    removed = []
    if not OUTPUT_DIR.exists():
        return removed
    for job_id in job_ids:
        if not job_id:
            continue
        for path in OUTPUT_DIR.glob(job_id + "*"):
            try:
                path.unlink(missing_ok=True)
                removed.append(str(path))
            except OSError:
                pass
    return removed


def cleanup_session_data(
    username: str,
    workspace: Dict[str, Any],
) -> Dict[str, Any]:
    """Remove ChromaDB collection, uploads, and outputs for one user session."""
    session_id = workspace.get("session_id")
    report = {
        "username": username,
        "session_id": session_id,
        "chroma_deleted": False,
        "uploads_removed": [],
        "outputs_removed": [],
    }
    if session_id:
        report["chroma_deleted"] = delete_session_collection(username, session_id)
    report["uploads_removed"] = delete_upload_files(username, session_id)
    report["outputs_removed"] = delete_output_artifacts(collect_job_ids(workspace))
    return report


def purge_all_document_data(clear_workspaces: bool = True) -> Dict[str, Any]:
    """Full wipe on server startup — clean ChromaDB, uploads, outputs, memory."""
    chroma_removed = purge_all_chroma_collections()
    uploads_removed = []
    outputs_removed = []

    if UPLOAD_DIR.exists():
        for path in UPLOAD_DIR.iterdir():
            if path.is_file():
                try:
                    path.unlink(missing_ok=True)
                    uploads_removed.append(str(path))
                except OSError:
                    pass

    if OUTPUT_DIR.exists():
        for path in OUTPUT_DIR.iterdir():
            if path.is_file():
                try:
                    path.unlink(missing_ok=True)
                    outputs_removed.append(str(path))
                except OSError:
                    pass

    workspaces_cleared = 0
    if clear_workspaces:
        try:
            from services import bluhealth_service as svc

            workspaces_cleared = len(svc._workspaces)
            svc._workspaces.clear()
        except Exception:
            pass

    return {
        "chroma_collections_removed": chroma_removed,
        "uploads_removed": len(uploads_removed),
        "outputs_removed": len(outputs_removed),
        "workspaces_cleared": workspaces_cleared,
        "timestamp": time.time(),
    }
