# Implementation status

## Implemented in 0.1.0

- Python package and CLI entry point.
- Deterministic deny-by-default policy gate.
- Explicit read-only root allowlist (Documents and Desktop when present).
- Protected Windows/system directory name checks.
- Read-only directory listing, capped at 200 entries.
- UTF-8 text reading, capped at 1 MB.
- JSONL audit events for policy decisions and tool outcomes.
- Declarative skill manifest validation; executable skills are rejected.
- Unit tests and GitHub Actions CI for Python 3.11–3.13.

## Not implemented yet

- Language-model adapter and conversational UI.
- Task planner / multi-step orchestrator.
- Windows UI automation.
- File writes, moves, deletion, or application control.
- RAG ingestion and citation-grounded retrieval.
- User profile and long-term memory UI.
- Skill sandbox and signed skill packages.
- Self-improvement data pipeline.
- Atomic desktop updater.

These are not represented as working features. Each will be added behind tests and the policy gate.

## Current safety boundary

The executor has no write operation and no shell execution. Active filesystem operations are list_dir and read_text, only under explicitly allowed roots. The CLI currently uses Documents and Desktop folders when they exist. This is a conservative foundation, not yet a general-purpose desktop agent.
