# Implementation status

## Implemented

- Python package and CLI entry point.
- Local-only Ollama adapter and interactive chat mode.
- Deterministic deny-by-default policy gate with canonicalized paths.
- Explicit read-only root allowlist (Documents and Desktop when present).
- Read-only directory listing (200-entry cap) and UTF-8 text reading (1 MB cap).
- JSONL audit events for policy decisions and tool outcomes.
- Declarative skill manifest validation; executable skills are rejected.
- Explicit local document ingestion, chunking, SQLite storage, and source-labelled retrieval.
- Explicit local profile storage with list, update, and delete primitives; no automatic chat capture.
- Unit tests and GitHub Actions CI for Python 3.11–3.13.

## Not implemented yet

- Multi-step task planner and tool-calling loop.
- Windows UI automation.
- File writes, moves, deletion, or application control.
- Full document parsers for PDF, DOCX, XLSX, and web pages.
- Profile and memory management commands in the CLI.
- Skill sandbox and signed skill packages.
- Self-improvement data pipeline.
- Atomic desktop updater.

## Current safety boundary

The executor has no write operation and no shell execution. Active filesystem operations are list_dir and read_text, only under explicitly allowed roots. The conversational model cannot execute actions. Knowledge ingestion occurs only when explicitly invoked by the user; no folders are scanned automatically. Profile entries are written only through explicit API calls, not inferred from conversation.
