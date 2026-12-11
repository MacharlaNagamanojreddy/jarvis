"""Long-term memory in SQLite. Nothing is saved unless the user approves it."""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from pathlib import Path

_STOP = {
    "the", "and", "for", "that", "this", "with", "what", "did", "you", "your", "about",
    "was", "are", "were", "have", "has", "had", "our", "out", "from", "but", "not",
    "can", "will", "would", "should", "could", "who", "how", "when", "where", "why",
    "does", "any", "all", "its", "his", "her", "they", "them", "their", "there", "then",
    "than", "into", "some", "just", "like", "also", "remember", "decide", "decided",
    "know", "tell", "need", "want",
}


def tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) >= 3 and w not in _STOP}


class Memory:
    def __init__(self, db_path: Path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS memories (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   text TEXT NOT NULL,
                   project TEXT,
                   created_at REAL NOT NULL,
                   updated_at REAL NOT NULL
               )"""
        )
        self._db.commit()

    # --- write ---
    def add(self, text: str, project: str | None = None) -> int:
        now = time.time()
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO memories (text, project, created_at, updated_at) VALUES (?,?,?,?)",
                (text.strip(), (project or "").strip() or None, now, now),
            )
            self._db.commit()
            return int(cur.lastrowid)

    def update(self, memory_id: int, text: str) -> bool:
        with self._lock:
            cur = self._db.execute(
                "UPDATE memories SET text=?, updated_at=? WHERE id=?",
                (text.strip(), time.time(), memory_id),
            )
            self._db.commit()
            return cur.rowcount > 0

    def delete(self, memory_id: int) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
            self._db.commit()
            return cur.rowcount > 0

    def delete_all(self) -> int:
        with self._lock:
            cur = self._db.execute("DELETE FROM memories")
            self._db.commit()
            return cur.rowcount

    # --- read ---
    def get(self, memory_id: int) -> dict | None:
        row = self._db.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        return dict(row) if row else None

    def count(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    def list(self, limit: int = 50, project: str | None = None) -> list[dict]:
        if project:
            rows = self._db.execute(
                "SELECT * FROM memories WHERE lower(project)=lower(?) ORDER BY id DESC LIMIT ?",
                (project, limit),
            )
        else:
            rows = self._db.execute("SELECT * FROM memories ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Keyword relevance search (word overlap, project name boosted, newest wins ties)."""
        q = tokens(query)
        if not q:
            return []
        scored = []
        for row in self._db.execute("SELECT * FROM memories"):
            text_tokens = tokens(row["text"])
            proj_tokens = tokens(row["project"] or "")
            score = len(q & text_tokens) + 1.5 * len(q & proj_tokens)
            # allow simple plural/prefix matches ("pull request" vs "pull requests")
            if score == 0:
                score = 0.5 * sum(
                    1 for a in q for b in text_tokens
                    if len(a) >= 4 and (a.startswith(b) or b.startswith(a))
                )
            if score > 0:
                scored.append((score, row["id"], dict(row)))
        scored.sort(key=lambda s: (-s[0], -s[1]))
        return [item[2] for item in scored[:k]]
