"""Opt-in improvement queue. No raw chat capture and no automatic model training."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", re.IGNORECASE),
    re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,})\b"),
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
)


class FeedbackStore:
    def __init__(self, database: str | Path):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            with db:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS feedback (
                        id TEXT PRIMARY KEY,
                        prompt TEXT NOT NULL,
                        correction TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        reviewed_at TEXT
                    )
                """)

    def _connect(self):
        return sqlite3.connect(self.database)

    @staticmethod
    def _validate_text(value: str, field: str) -> str:
        value = value.strip()
        if not value or len(value) > 2000:
            raise ValueError(f"{field} must contain 1–2000 characters.")
        if any(pattern.search(value) for pattern in SECRET_PATTERNS):
            raise ValueError(f"{field} contains a secret or personal contact detail.")
        return value

    def add(self, prompt: str, correction: str, consent: bool = False) -> str:
        if consent is not True:
            raise PermissionError("Explicit consent is required to add an improvement example.")
        prompt = self._validate_text(prompt, "Prompt")
        correction = self._validate_text(correction, "Correction")
        item_id = str(uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as db:
            with db:
                db.execute(
                    "INSERT INTO feedback(id, prompt, correction, status, created_at) VALUES (?, ?, ?, 'pending', ?)",
                    (item_id, prompt, correction, now),
                )
        return item_id

    def list_items(self, status: str | None = None) -> list[dict]:
        query = "SELECT id, prompt, correction, status, created_at, reviewed_at FROM feedback"
        params = ()
        if status is not None:
            if status not in {"pending", "approved", "rejected"}:
                raise ValueError("Unknown feedback status.")
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY created_at DESC"
        with closing(self._connect()) as db:
            rows = db.execute(query, params).fetchall()
        return [
            {"id": row[0], "prompt": row[1], "correction": row[2], "status": row[3], "created_at": row[4], "reviewed_at": row[5]}
            for row in rows
        ]

    def review(self, item_id: str, approve: bool) -> None:
        status = "approved" if approve else "rejected"
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as db:
            with db:
                cursor = db.execute(
                    "UPDATE feedback SET status = ?, reviewed_at = ? WHERE id = ? AND status = 'pending'",
                    (status, now, item_id),
                )
                if cursor.rowcount != 1:
                    raise ValueError("Pending feedback item not found.")

    def export_approved(self, destination: str | Path) -> int:
        items = self.list_items("approved")
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for item in items:
                record = {
                    "id": item["id"],
                    "prompt": item["prompt"],
                    "correction": item["correction"],
                    "source": "explicit_user_feedback",
                    "created_at": item["created_at"],
                }
                encoded = json.dumps(record, ensure_ascii=False, sort_keys=True)
                record["sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return len(items)
