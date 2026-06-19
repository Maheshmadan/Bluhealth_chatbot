# Background TTL cleanup for expired document sessions (15-minute default)

import threading
import time
from typing import Optional

from config import CLEANUP_INTERVAL_SECONDS

_scheduler_thread: Optional[threading.Thread] = None
_stop_event = threading.Event()


def run_ttl_cleanup_cycle() -> dict:
    from services import bluhealth_service as svc

    return svc.cleanup_expired_sessions()


def _cleanup_loop() -> None:
    while not _stop_event.is_set():
        try:
            run_ttl_cleanup_cycle()
        except Exception:
            pass
        _stop_event.wait(CLEANUP_INTERVAL_SECONDS)


def start_document_cleanup_scheduler() -> None:
    global _scheduler_thread
    if _scheduler_thread and _scheduler_thread.is_alive():
        return
    _stop_event.clear()
    _scheduler_thread = threading.Thread(
        target=_cleanup_loop,
        name="document-session-cleanup",
        daemon=True,
    )
    _scheduler_thread.start()


def stop_document_cleanup_scheduler() -> None:
    _stop_event.set()
    global _scheduler_thread
    if _scheduler_thread:
        _scheduler_thread.join(timeout=5)
        _scheduler_thread = None
