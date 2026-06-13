"""Append-only privacy audit log.

Records every data access, PII-removal confirmation, and k-anonymity suppression
event as a JSON line. The log is the evidence trail that demonstrates the
platform's privacy guarantees were enforced on each run.

Timestamps are injected by the caller (the pipeline stamps a single run time) so
this module stays deterministic and side-effect-light.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import REPORTS_DIR


class AuditLogger:
    def __init__(self, path: Path | None = None, run_timestamp: str = "unknown"):
        self.path = path or (REPORTS_DIR / "privacy_audit.log")
        self.run_timestamp = run_timestamp
        self.events: list[dict] = []

    def log(self, action: str, detail: str, **fields) -> None:
        event = {
            "timestamp": self.run_timestamp,
            "action": action,
            "detail": detail,
            **fields,
        }
        self.events.append(event)

    def flush(self) -> Path:
        """Write all buffered events to the append-only log file."""
        with open(self.path, "a", encoding="utf-8") as fh:
            for event in self.events:
                fh.write(json.dumps(event) + "\n")
        return self.path

    def summary(self) -> dict:
        actions: dict[str, int] = {}
        for e in self.events:
            actions[e["action"]] = actions.get(e["action"], 0) + 1
        return {"total_events": len(self.events), "by_action": actions}
