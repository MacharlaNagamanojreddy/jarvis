"""A small to-do list stored next to the memories."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path


class Tasks:
    def __init__(self, db_path: Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS tasks (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   text TEXT NOT NULL,
                   done INTEGER NOT NULL DEFAULT 0,
                   created_at REAL NOT NULL,
                   done_at REAL
               )"""
        )
        self._db.commit()

    def add(self, text: str) -> int:
        with self._lock:
            cur = self._db.execute("INSERT INTO tasks (text, created_at) VALUES (?, ?)", (text.strip(), time.time()))
            self._db.commit()
            return int(cur.lastrowid)

    def get(self, task_id: int) -> dict | None:
        row = self._db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        return dict(row) if row else None

    def open_tasks(self, limit: int = 20) -> list[dict]:
        rows = self._db.execute("SELECT * FROM tasks WHERE done=0 ORDER BY id LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def complete(self, task_id: int) -> bool:
        with self._lock:
            cur = self._db.execute(
                "UPDATE tasks SET done=1, done_at=? WHERE id=? AND done=0", (time.time(), task_id))
            self._db.commit()
            return cur.rowcount > 0

    def delete(self, task_id: int) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM tasks WHERE id=?", (task_id,))
            self._db.commit()
            return cur.rowcount > 0
