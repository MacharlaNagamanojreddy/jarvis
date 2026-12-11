"""v1.0: a tiny in-process event bus. The assistant publishes; the dashboard subscribes."""

from __future__ import annotations

import collections
import queue
import threading
import time


class EventBus:
    """Keeps a short history (for late joiners) and fans events out to subscribers."""

    def __init__(self, history: int = 200):
        self._history: "collections.deque[dict]" = collections.deque(maxlen=history)
        self._subs: list["queue.Queue[dict]"] = []
        self._lock = threading.Lock()
        self._seq = 0
        self.state = "idle"       # idle | listening | thinking | speaking
        self.level = 0.0

    def publish(self, kind: str, **data) -> dict:
        with self._lock:
            self._seq += 1
            event = {"id": self._seq, "ts": round(time.time(), 3), "kind": kind, **data}
            if kind == "state":
                self.state = data.get("state", self.state)
            if kind != "level":  # levels are live-only, they would flood the history
                self._history.append(event)
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass  # a stalled browser tab must never slow the assistant down
        return event

    def set_state(self, state: str) -> None:
        if state != self.state:
            self.publish("state", state=state)

    def level_update(self, level: float) -> None:
        self.level = level
        self.publish("level", level=round(level, 3))

    def history(self, n: int = 100) -> list[dict]:
        with self._lock:
            return list(self._history)[-n:]

    def subscribe(self) -> "queue.Queue[dict]":
        q: "queue.Queue[dict]" = queue.Queue(maxsize=500)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    @property
    def subscribers(self) -> int:
        with self._lock:
            return len(self._subs)
