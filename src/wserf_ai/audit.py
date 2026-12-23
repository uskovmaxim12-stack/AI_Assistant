"""Append-only JSONL audit log."""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, event: str, **fields) -> str:
        record_id = str(uuid4())
        record = {"id": record_id, "timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        with self._lock:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, default=str) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        return record_id
