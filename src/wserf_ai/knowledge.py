"""Explicit local document ingestion and citation-preserving retrieval."""
from __future__ import annotations

from contextlib import closing
import hashlib
import sqlite3
from pathlib import Path


def split_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> list[str]:
    if chunk_size < 100 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunking parameters.")
    clean = " ".join(text.split())
    if not clean:
        return []
    chunks = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        if end < len(clean):
            boundary = clean.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return [chunk for chunk in chunks if chunk]


class KnowledgeStore:
    """SQLite-backed local knowledge store; documents are added only by explicit call."""

    def __init__(self, database: str | Path):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
    with db:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS chunks (
                        id INTEGER PRIMARY KEY,
                        source TEXT NOT NULL,
                        source_hash TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        UNIQUE(source_hash, chunk_index)
                    )
                """)
                db.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)")
    
    def _connect(self):
        return sqlite3.connect(self.database)

    def ingest_text(self, source: str, text: str) -> int:
        if not source.strip():
            raise ValueError("A source label is required.")
        chunks = split_text(text)
        if not chunks:
            return 0
        source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with closing(self._connect()) as db:
    with db:
                db.execute("DELETE FROM chunks WHERE source_hash = ?", (source_hash,))
                db.executemany(
                    "INSERT OR REPLACE INTO chunks(source, source_hash, chunk_index, content) VALUES (?, ?, ?, ?)",
                    [(source, source_hash, i, chunk) for i, chunk in enumerate(chunks)],
                )
            return len(chunks)
    
    def ingest_file(self, path: str | Path, allowed_roots: list[str | Path]) -> int:
        file_path = Path(path).resolve(strict=True)
        roots = [Path(root).resolve(strict=True) for root in allowed_roots]
        if not any(file_path == root or root in file_path.parents for root in roots):
            raise PermissionError("Knowledge source is outside the explicitly allowed roots.")
        if not file_path.is_file():
            raise ValueError("Knowledge source must be a regular file.")
        if file_path.stat().st_size > 5_000_000:
            raise ValueError("Knowledge source exceeds the 5 MB limit.")
        text = file_path.read_text(encoding="utf-8")
        return self.ingest_text(str(file_path), text)

    def search(self, query: str, limit: int = 5) -> list[dict]:
        terms = [term.casefold() for term in query.split() if len(term) > 1][:8]
        if not terms:
            return []
        limit = max(1, min(int(limit), 10))
        with closing(self._connect()) as db:
    with db:
                rows = db.execute("SELECT id, source, chunk_index, content FROM chunks").fetchall()
            ranked = []
            for row_id, source, chunk_index, content in rows:
                haystack = content.casefold()
                score = sum(haystack.count(term) for term in terms)
                if score:
                    ranked.append((score, row_id, source, chunk_index, content))
            ranked.sort(key=lambda item: (-item[0], item[2], item[3]))
            return [
                {"id": row_id, "source": source, "chunk": chunk_index, "content": content, "score": score}
                for score, row_id, source, chunk_index, content in ranked[:limit]
            ]
