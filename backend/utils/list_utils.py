"""Shared list coercion helpers."""

from typing import Any, Dict, List


def as_list(value: Any) -> List:
    if isinstance(value, list):
        return value
    if value:
        return [value]
    return []


def as_mapping(value: Any) -> Dict[str, Any]:
    """Return value when it is a dict; otherwise an empty dict."""
    return value if isinstance(value, dict) else {}