"""Explicit, local-only user profile. No automatic conversation capture."""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

FORBIDDEN_KEY = re.compile(r"(password|passwd|secret|token|api[_-]?key|credential)", re.IGNORECASE)
FORBIDDEN_VALUE_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", re.IGNORECASE),
    re.compile(r"\\b(?:sk-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,})\\b"),
    re.compile(r"\\b(?:password|passphrase|api key|secret token)\\s*[:=]\\s*\\S+", re.IGNORECASE),
)


class ProfileStore:
    def __init__(self, database: str | Path):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            with db:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS profile (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                """)

    def _connect(self):
        return sqlite3.connect(self.database)

    def set(self, key: str, value: str) -> None:
        key, value = key.strip(), value.strip()
        if not key or len(key) > 80:
            raise ValueError("Profile key must contain 1–80 characters.")
        if FORBIDDEN_KEY.search(key):
            raise ValueError("Credentials and secrets must never be stored in profile memory.")
        if not value or len(value) > 1000:
            raise ValueError("Profile value must contain 1–1000 characters.")
        if any(pattern.search(value) for pattern in FORBIDDEN_VALUE_PATTERNS):
            raise ValueError("The value looks like a credential or private key and cannot be saved.")
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as db:
            with db:
                db.execute(
                    "INSERT INTO profile(key, value, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                    (key, value, now),
                )

    def get_all(self) -> list[dict[str, str]]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT key, value, updated_at FROM profile ORDER BY key").fetchall()
        return [{"key": row[0], "value": row[1], "updated_at": row[2]} for row in rows]

    def delete(self, key: str) -> bool:
        with closing(self._connect()) as db:
            with db:
                cursor = db.execute("DELETE FROM profile WHERE key = ?", (key.strip(),))
                return cursor.rowcount > 0
