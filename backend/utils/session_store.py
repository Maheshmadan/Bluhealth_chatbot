import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional
from config import SESSION_DIR, SESSION_TTL_SECONDS

_SESSION_ID_RE = re.compile(r"^[0-9a-f\-]{36}$", re.I)

def _safe_session_id(session_id: str) -> Optional[str]:
    sid = (session_id or "").strip()
    if not sid:
        return None
    if not _SESSION_ID_RE.match(sid):
        return None
    return sid

def _session_path(session_id: str) -> Path:
    return SESSION_DIR / f"{session_id}.json"

def _is_expired(data: Dict[str, Any]) -> bool:
    if SESSION_TTL_SECONDS <= 0:
        return False
    last = float(data.get("last_accessed") or data.get("created_at") or 0)
    if not last:
        return False
    return (time.time() - last) > SESSION_TTL_SECONDS

def load_session(session_id: str) -> Optional[Dict[str, Any]]:
    sid = _safe_session_id(session_id)
    if not sid:
        return None
    path = _session_path(sid)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    if _is_expired(data):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    return data

def save_session(session_id: str, data: Dict[str, Any]) -> None:
    sid = _safe_session_id(session_id)
    if not sid:
        return
    now = time.time()
    payload = dict(data)
    if "created_at" not in payload:
        payload["created_at"] = now
    payload["last_accessed"] = now
    path = _session_path(sid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, default=str, ensure_ascii=False), encoding="utf-8")


def touch_session(session_id: str, data: Dict[str, Any]) -> None:
    data["last_accessed"] = time.time()
    save_session(session_id, data)

def delete_session(session_id: str) -> None:
    sid = _safe_session_id(session_id)
    if not sid:
        return
    try:
        _session_path(sid).unlink(missing_ok=True)
    except OSError:
        pass


def session_exists(session_id: str) -> bool:
    return load_session(session_id) is not None


_WORKSPACE_INDEX_NAME = "_workspace_index.json"


def _workspace_index_path() -> Path:
    return SESSION_DIR / _WORKSPACE_INDEX_NAME


def _load_workspace_index() -> Dict[str, str]:
    path = _workspace_index_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if k and v}


def _save_workspace_index(index: Dict[str, str]) -> None:
    path = _workspace_index_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")

def get_workspace_session_id(workspace_user: str) -> Optional[str]:
    key = (workspace_user or "").strip()
    if not key:
        return None
    return _load_workspace_index().get(key)


def set_workspace_session_id(workspace_user: str, session_id: str) -> None:
    key = (workspace_user or "").strip()
    sid = _safe_session_id(session_id)
    if not key or not sid:
        return
    index = _load_workspace_index()
    index[key] = sid
    _save_workspace_index(index)


def clear_workspace_session_id(workspace_user: str) -> None:
    key = (workspace_user or "").strip()
    if not key:
        return
    index = _load_workspace_index()
    if key in index:
        index.pop(key, None)
        _save_workspace_index(index)


def _session_has_documents(data: Dict[str, Any]) -> bool:
    if data.get("document_context"):
        return True
    for doc in data.get("documents") or []:
        if doc.get("chunks") or doc.get("extraction"):
            return True
    if data.get("files") and data.get("chunks"):
        return True
    if data.get("last_result"):
        return True
    return False


def find_latest_session_with_documents(
    workspace_user: Optional[str] = None,
) -> Optional[str]:
    """Fallback when workspace index is missing — pick newest session that has document data."""
    best_id: Optional[str] = None
    best_last = 0.0
    user_filter = (workspace_user or "").strip()

    for path in SESSION_DIR.glob("*.json"):
        if path.name.startswith("_"):
            continue
        sid = path.stem
        if not _safe_session_id(sid):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(data, dict) or _is_expired(data):
            continue
        if user_filter:
            stored_user = (data.get("workspace_user") or "").strip()
            if stored_user and stored_user != user_filter:
                continue
        if not _session_has_documents(data):
            continue
        last = float(data.get("last_accessed") or data.get("created_at") or 0)
        if last >= best_last:
            best_last = last
            best_id = sid
    return best_id


def resolve_workspace_session_id(workspace_user: str) -> Optional[str]:
    """Load mapped session id, preferring the newest session that still has document data."""
    key = (workspace_user or "").strip()
    indexed = get_workspace_session_id(key)
    indexed_data = load_session(indexed) if indexed else None

    if indexed_data and _session_has_documents(indexed_data):
        return indexed

    fallback = find_latest_session_with_documents(key)
    if fallback:
        set_workspace_session_id(key, fallback)
        return fallback

    if indexed_data:
        return indexed

    if indexed:
        clear_workspace_session_id(key)
    return None
