# Implementation status

## Implemented

- Python package and CLI entry point.
- Local-only Ollama adapter and interactive chat mode.
- Strict JSON planner for a narrow set of read-only tool requests.
- Persistent task state machine (created → planned → running → verifying → completed/failed) and task history.
- Independent policy-gated execution for directory listing, UTF-8 text reads, and visible-window enumeration on Windows.
- Deterministic deny-by-default policy with canonicalized paths and protected system locations.
- Explicit read-only root allowlist (Documents and Desktop when present).
- Read-only directory listing (200-entry cap) and UTF-8 text reading (1 MB cap).
- JSONL audit events for policy decisions and tool outcomes.
- Declarative skill manifest validation; executable skills are rejected.
- Explicit local document ingestion, chunking, SQLite storage, and source-labelled retrieval.
- Explicit local profile storage and CLI management; no automatic chat capture.
- Unit tests and GitHub Actions CI for Python 3.11–3.13.

## Not implemented yet

- Multi-step task planner with durable task state and recovery.
- Windows UI interaction (clicking, typing, focus) and application control.
- File writes, moves, deletion, or shell execution.
- Full document parsers for PDF, DOCX, XLSX, and web pages.
- Skill sandbox, signed skill packages, and dependency isolation.
- Self-improvement data pipeline with reviewed training candidates.
- Atomic desktop updater and release channel.
- Graphical user interface.

## Current safety boundary

The model can propose only one read-only filesystem operation per user turn. The deterministic policy checks the tool, operation, and canonicalized target before execution. Unknown tools, paths outside the explicit read roots, and protected system locations are denied. No write, delete, arbitrary shell, or UI automation is available. Knowledge ingestion is an explicit command restricted to selected files inside Documents or Desktop. Profile entries are stored only through explicit profile commands and are never inferred from raw conversations.
