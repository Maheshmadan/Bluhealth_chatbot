# optional MLflow — server starts even if tracking server is offline

import os
from contextlib import contextmanager
from typing import Any, Iterator, Optional

_mlflow = None
_init_attempted = False
_enabled = False


def init_mlflow() -> bool:
    global _mlflow, _enabled, _init_attempted
    if _enabled:
        return True
    if _init_attempted:
        return False
    _init_attempted = True

    if os.getenv("MLFLOW_ENABLED", "false").lower() not in ("1", "true", "yes"):
        return False

    try:
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
        import mlflow as mf

        uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        mf.set_tracking_uri(uri)
        mf.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "bluehealth_medical_review_report"))
        _mlflow = mf
        _enabled = True
        return True
    except Exception:
        _mlflow = None
        _enabled = False
        return False


def mlflow_enabled() -> bool:
    return _enabled


def log_param(key: str, value: Any) -> None:
    if _enabled and _mlflow:
        try:
            _mlflow.log_param(key, value)
        except Exception:
            pass


def log_metric(key: str, value: float) -> None:
    if _enabled and _mlflow:
        try:
            _mlflow.log_metric(key, value)
        except Exception:
            pass


@contextmanager
def start_run(run_name: str) -> Iterator[Optional[Any]]:
    init_mlflow()
    if not _enabled or not _mlflow:
        yield None
        return
    try:
        with _mlflow.start_run(run_name=run_name):
            yield _mlflow
    except Exception:
        yield None
