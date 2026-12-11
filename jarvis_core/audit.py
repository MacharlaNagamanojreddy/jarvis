"""Append-only audit trail of everything JARVIS does on your computer."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class AuditLog:
    """One JSON object per line. Never records file contents or secrets."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.listeners: list = []  # callables given each entry (the dashboard's live feed)

    def record(self, action: str, outcome: str, **detail) -> None:
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "action": action,
            "outcome": outcome,
            **{k: (str(v) if isinstance(v, Path) else v) for k, v in detail.items()},
        }
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass  # auditing must never crash the assistant
        for listener in list(self.listeners):
            try:
                listener(entry)
            except Exception:  # noqa: BLE001
                pass

    def tail(self, n: int = 20) -> list[dict]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()[-n:]
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out
