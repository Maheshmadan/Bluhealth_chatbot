import json
from pathlib import Path

root = Path(
    r"C:\Users\Mahesh A Madan\.cursor\projects"
    r"\c-Users-Mahesh-A-Madan-OneDrive-Lumiz-Management-Consultants-Limited"
    r"-Desktop-bluehealth-data-extraction-Copy\agent-transcripts"
)
markers = [
    "read_docx_attachment",
    "classify_intent_async",
    "DEFAULT_WORKSPACE_USER",
    "stream_pipeline_events",
]
candidates = []
for jsonl in root.rglob("*.jsonl"):
    for line in jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "bluhealth_service.py" not in line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for part in (obj.get("message") or {}).get("content") or []:
            if part.get("name") != "Write":
                continue
            inp = part.get("input") or {}
            path = inp.get("path", "").replace("\\", "/")
            if not path.endswith("bluhealth_service.py"):
                continue
            content = inp.get("contents") or ""
            if not content.lstrip().startswith('"""BluHealth'):
                continue
            score = sum(1 for m in markers if m in content)
            candidates.append((score, len(content), jsonl.name, content))

if not candidates:
    raise SystemExit("No BluHealth bluhealth_service.py writes found")

candidates.sort(reverse=True)
score, length, name, content = candidates[0]
dest = Path(__file__).resolve().parent / "services" / "bluhealth_service.py"
dest.write_text(content, encoding="utf-8")
print(f"Restored from {name}: score={score} len={length}")
print(f"Wrote {dest}")
