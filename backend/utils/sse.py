import json
from typing import Any, Dict


def format_sse(event: Dict[str, Any]) -> str:
    json_str = json.dumps(event, ensure_ascii=False, default=str)
    return "data: " + json_str + "\n\n"


SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}
