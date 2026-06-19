"""One-off: restore deleted source files from Cursor agent transcripts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRANSCRIPTS = Path(
    r"C:\Users\Mahesh A Madan\.cursor\projects"
    r"\c-Users-Mahesh-A-Madan-OneDrive-Lumiz-Management-Consultants-Limited"
    r"-Desktop-bluehealth-data-extraction-Copy\agent-transcripts"
)

TARGETS = [
    "docx_document_model.py",
    "docx_renderer.py",
    "docx_style_template.py",
    "knowledge_store.py",
    "chunk_consolidator.py",
    "structured_builder.py",
    "report_enricher.py",
    "clinical_synthesis.py",
    "lab_data_quality.py",
    "lab_text_parser.py",
    "report_cleanup.py",
    "llm_response.py",
    "extractor_router.py",
    "bluhealth_service.py",
]

best: dict[str, str] = {}

for jsonl in TRANSCRIPTS.rglob("*.jsonl"):
    for line in jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "Write" not in line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = obj.get("message") or {}
        for part in msg.get("content") or []:
            if part.get("type") != "tool_use" or part.get("name") != "Write":
                continue
            inp = part.get("input") or {}
            path = inp.get("path") or ""
            content = inp.get("contents")
            if not content:
                continue
            for name in TARGETS:
                if path.replace("\\", "/").endswith(name):
                    if name not in best or len(content) > len(best[name]):
                        best[name] = content
                        print(f"found {name} ({len(content)} chars) in {jsonl.name}")

tools_dir = ROOT / "backend" / "tools"
services_dir = ROOT / "backend" / "services"
for name in TARGETS:
    content = best.get(name)
    if not content:
        print(f"MISSING {name}")
        continue
    dest = services_dir / name if name == "bluhealth_service.py" else tools_dir / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    print(f"WROTE {dest}")
