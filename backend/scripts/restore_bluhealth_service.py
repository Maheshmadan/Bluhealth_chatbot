"""Restore chatbot bluhealth_service from agent transcript."""
import json
from pathlib import Path

TRANSCRIPT = Path(
    r"C:\Users\Mahesh A Madan\.cursor\projects"
    r"\c-Users-Mahesh-A-Madan-OneDrive-Lumiz-Management-Consultants-Limited"
    r"-Desktop-bluehealth-data-extraction-Copy\agent-transcripts"
    r"\28b64aa6-af89-4de0-a7c0-b19e8937e1fa\28b64aa6-af89-4de0-a7c0-b19e8937e1fa.jsonl"
)
DEST = Path(__file__).resolve().parent / "services" / "bluhealth_service.py"
MARKERS = ("read_docx_attachment", "DEFAULT_WORKSPACE_USER", "stream_pipeline_events")

best = None
for line in TRANSCRIPT.read_text(encoding="utf-8", errors="ignore").splitlines():
    if "bluhealth_service.py" not in line or "Write" not in line:
        continue
    if not all(m in line for m in MARKERS):
        continue
    obj = json.loads(line)
    for part in (obj.get("message") or {}).get("content") or []:
        if part.get("name") == "Write":
            content = (part.get("input") or {}).get("contents")
            if content and (best is None or len(content) > len(best)):
                best = content

if not best:
    raise SystemExit("Chatbot bluhealth_service not found in transcript")

DEST.write_text(best, encoding="utf-8")
print(f"Wrote {DEST} ({len(best)} chars)")
