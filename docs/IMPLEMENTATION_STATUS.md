# Implementation status

## Implemented

- Python package, CLI, and native Tkinter desktop interface.
- Local-only Ollama adapter and interactive chat mode.
- Strict JSON planner for a narrow set of read-only tool requests.
- Persistent task state machine (created → planned → running → verifying → completed/failed) and task history.
- Independent policy-gated execution for directory listing, UTF-8 text reads, and visible-window enumeration on Windows.
- Deterministic deny-by-default policy with canonicalized paths and protected system locations.
- Explicit read-only root allowlist (Documents and Desktop when present).
- Read-only directory listing (200-entry cap) and UTF-8 text reading (1 MB cap).
- JSONL audit events for policy decisions and tool outcomes.
- Packaged declarative skill registry and manifest validation; executable skills are rejected.
- Explicit local document ingestion, chunking, SQLite storage, and source-labelled retrieval.
- Explicit local profile storage and CLI/GUI management; no automatic chat capture.
- Opt-in feedback queue with secret/contact filtering, pending review, approval/rejection, and approved JSONL export; no automatic training.
- One-command user-space installer and versioned updater with atomic active-version pointer and rollback.
- Unit tests and GitHub Actions CI for Python 3.11–3.13.

## Not implemented yet

- Multi-step task planner with durable task state and recovery.
- Windows UI interaction (clicking, typing, focus) and application control.
- File writes, moves, deletion, or shell execution.
- Full document parsers for PDF, DOCX, XLSX, and web pages.
- Skill sandbox, signed skill packages, and dependency isolation.
- Automated staging training, held-out evaluation, and controlled model promotion (feedback collection and review queue exist; training is not implemented).
- Cryptographically signed release manifest and verified maintainer signature (current updater pins Git commit over HTTPS only).
- Graphical user interface.

## Current safety boundary

The model can propose one read-only filesystem operation or visible-window enumeration per user turn. The deterministic policy checks the tool, operation, and canonicalized target before execution. Unknown tools, paths outside the explicit read roots, and protected system locations are denied. No write, delete, arbitrary shell, or UI automation is available. Knowledge ingestion is an explicit command restricted to selected files inside Documents or Desktop. Profile entries are stored only through explicit profile commands and are never inferred from raw conversations.
