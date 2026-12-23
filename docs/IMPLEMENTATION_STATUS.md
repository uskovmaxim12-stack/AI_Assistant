# Implementation status

## Implemented in 0.1.0

- Python package and CLI entry point.
- Local-only Ollama adapter; non-loopback model endpoints are rejected.
- Basic conversational runtime with bounded in-session context.
- Deterministic deny-by-default policy gate.
- Explicit read-only root allowlist (Documents and Desktop when present).
- Protected Windows/system directory name checks.
- Read-only directory listing, capped at 200 entries.
- UTF-8 text reading, capped at 1 MB.
- JSONL audit events for policy decisions and tool outcomes.
- Declarative skill manifest validation; executable skills are rejected.
- Unit tests and GitHub Actions CI for Python 3.11–3.13.

## Not implemented yet

- Multi-step task planner and tool-calling loop.
- Windows UI automation.
- File writes, moves, deletion, or application control.
- RAG ingestion and citation-grounded retrieval.
- Persistent user profile and long-term memory UI.
- Skill sandbox and signed skill packages.
- Self-improvement data pipeline.
- Atomic desktop updater.

These are not represented as working features. Each will be added behind tests and the policy gate.

## Current safety boundary

The shipped executor has no write operation and no shell execution. Active filesystem operations are list_dir and read_text, only under explicitly allowed roots. The conversational model cannot execute actions. This is a conservative foundation, not yet a general-purpose desktop agent.
