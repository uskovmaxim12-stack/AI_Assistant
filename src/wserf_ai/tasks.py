"""Persistent task state machine and step audit metadata."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

TRANSITIONS = {
    "created": {"planned", "stopped", "failed"},
    "planned": {"running", "stopped", "failed"},
    "running": {"verifying", "stopped", "failed"},
    "verifying": {"completed", "failed", "stopped"},
    "completed": set(),
    "failed": set(),
    "stopped": set(),
}


class TaskStore:
    def __init__(self, database: str | Path):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            with db:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS tasks (
                        id TEXT PRIMARY KEY,
                        goal TEXT NOT NULL,
                        state TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        error TEXT
                    )
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS task_steps (
                        id INTEGER PRIMARY KEY,
                        task_id TEXT NOT NULL REFERENCES tasks(id),
                        ordinal INTEGER NOT NULL,
                        tool TEXT NOT NULL,
                        operation TEXT NOT NULL,
                        target TEXT NOT NULL,
                        state TEXT NOT NULL,
                        result_json TEXT,
                        UNIQUE(task_id, ordinal)
                    )
                """)

    def _connect(self):
        db = sqlite3.connect(self.database)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def create(self, goal: str) -> str:
        task_id = str(uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as db:
            with db:
                db.execute(
                    "INSERT INTO tasks(id, goal, state, created_at, updated_at) VALUES (?, ?, 'created', ?, ?)",
                    (task_id, goal[:2000], now, now),
                )
        return task_id

    def transition(self, task_id: str, new_state: str, error: str | None = None) -> None:
        if new_state not in TRANSITIONS:
            raise ValueError("Unknown task state.")
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as db:
            with db:
                row = db.execute("SELECT state FROM tasks WHERE id = ?", (task_id,)).fetchone()
                if row is None:
                    raise KeyError("Task not found.")
                current = row[0]
                if new_state not in TRANSITIONS[current]:
                    raise ValueError(f"Invalid task transition: {current} -> {new_state}.")
                db.execute(
                    "UPDATE tasks SET state = ?, updated_at = ?, error = ? WHERE id = ?",
                    (new_state, now, error, task_id),
                )

    def add_step(self, task_id: str, tool: str, operation: str, target: str) -> int:
        with closing(self._connect()) as db:
            with db:
                row = db.execute("SELECT state FROM tasks WHERE id = ?", (task_id,)).fetchone()
                if row is None:
                    raise KeyError("Task not found.")
                if row[0] != "planned":
                    raise ValueError("Steps can only be added to planned tasks.")
                ordinal = db.execute(
                    "SELECT COALESCE(MAX(ordinal), 0) + 1 FROM task_steps WHERE task_id = ?",
                    (task_id,),
                ).fetchone()[0]
                cursor = db.execute(
                    "INSERT INTO task_steps(task_id, ordinal, tool, operation, target, state) VALUES (?, ?, ?, ?, ?, 'pending')",
                    (task_id, ordinal, tool, operation, target),
                )
                return int(cursor.lastrowid)

    def finish_step(self, step_id: int, ok: bool, result: dict) -> None:
        state = "succeeded" if ok else "failed"
        safe_result = dict(result)
        data = safe_result.get("data")
        if isinstance(data, dict):
            data = dict(data)
            for key, value in data.items():
                if isinstance(value, str) and len(value) > 12000:
                    data[key] = value[:12000] + "\\n[Truncated in task history.]"
            safe_result["data"] = data
        payload = json.dumps(safe_result, ensure_ascii=False, default=str)
        if len(payload) > 16000:
            payload = json.dumps({"truncated": True, "message": str(safe_result.get("message", ""))[:1000]}, ensure_ascii=False)
        with closing(self._connect()) as db:
            with db:
                cursor = db.execute(
                    "UPDATE task_steps SET state = ?, result_json = ? WHERE id = ? AND state = 'pending'",
                    (state, payload, step_id),
                )
                if cursor.rowcount != 1:
                    raise ValueError("Step does not exist or is already finalized.")

    def recent(self, limit: int = 20) -> list[dict]:
        limit = max(1, min(int(limit), 100))
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT id, goal, state, created_at, updated_at, error FROM tasks ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"id": row[0], "goal": row[1], "state": row[2], "created_at": row[3], "updated_at": row[4], "error": row[5]}
            for row in rows
        ]
