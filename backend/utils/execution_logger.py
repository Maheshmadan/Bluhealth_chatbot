import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class ExecutionLogger:
    def __init__(self, run_id: Optional[str] = None):
        if run_id:
            self.run_id = run_id
        else:
            self.run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.trace: List[Dict[str, Any]] = []
        self.pipeline_start: Optional[str] = None
        self.pipeline_end: Optional[str] = None

    def start_pipeline(self):
        self.pipeline_start = datetime.now(timezone.utc).isoformat()

    def end_pipeline(self):
        self.pipeline_end = datetime.now(timezone.utc).isoformat()

    def log_agent(
        self,
        agent_name: str,
        start_time: datetime,
        end_time: datetime,
        tokens_used: int = 0,
        status: str = "success",
        error: Optional[str] = None,
        retries: int = 0,
    ) -> Dict[str, Any]:
        entry = {
            "agent_name": agent_name,
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_seconds": round((end_time - start_time).total_seconds(), 3),
            "tokens_used": tokens_used,
            "status": status,
            "retries": retries,
        }
        if error:
            entry["error"] = error
        self.trace.append(entry)
        return entry

    def get_summary(self) -> Dict[str, Any]:
        total_duration = 0.0
        total_tokens = 0
        failed = []
        for e in self.trace:
            total_duration = total_duration + e["duration_seconds"]
            total_tokens = total_tokens + e.get("tokens_used", 0)
            if e["status"] != "success":
                failed.append(e)

        return {
            "run_id": self.run_id,
            "pipeline_start": self.pipeline_start,
            "pipeline_end": self.pipeline_end,
            "total_agents": len(self.trace),
            "total_duration_seconds": round(total_duration, 3),
            "total_tokens_used": total_tokens,
            "failed_agents": len(failed),
            "agent_trace": self.trace,
        }

    def print_summary(self):
        summary = self.get_summary()
        print("\n" + "=" * 70)
        print("PIPELINE EXECUTION SUMMARY")
        print("=" * 70)
        print(f"Run ID: {summary['run_id']}")
        print(f"Total Duration: {summary['total_duration_seconds']}s")
        print(f"Total Tokens: {summary['total_tokens_used']}")
        print(f"Agents Executed: {summary['total_agents']}")
        print("\nAgent Timing:")
        for entry in self.trace:
            if entry["status"] == "success":
                status_marker = "OK"
            else:
                status_marker = "FAIL"
            print(
                f"  [{status_marker}] {entry['agent_name']}: "
                f"{entry['duration_seconds']}s | tokens={entry['tokens_used']} | retries={entry['retries']}"
            )
        print("=" * 70)

    def save_trace(self, output_path: str):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        summary = self.get_summary()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
