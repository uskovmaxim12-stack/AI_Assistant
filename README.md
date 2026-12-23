# Wserf AI Assistant

Wserf AI Assistant is a local-first assistant for conversation, learning, knowledge retrieval, and carefully controlled desktop work.

## Current release: 0.1.0 foundation

This repository now contains a native Windows desktop interface and CLI, a local Ollama chat adapter, policy-gated read-only filesystem and window inspection, persistent task history, explicit profile memory, packaged declarative skills, source-labelled local knowledge retrieval, an opt-in reviewed feedback queue, and a versioned installer/updater.

The current release is **not yet a full desktop agent**. It can perform one policy-gated read-only filesystem operation or enumerate visible Windows window titles per turn. It cannot change files, launch arbitrary commands, control windows, or autonomously operate the PC. Those capabilities will be introduced only with separate policy gates, confirmations, rollback paths, and tests.

## Quick start (Windows)

Requirements:
- Python 3.11 or newer.
- Ollama installed locally for chat and model-backed features.

For a one-command user-level installation, open PowerShell:

```powershell
irm https://raw.githubusercontent.com/uskovmaxim12-stack/AI_Assistant/main/scripts/bootstrap.ps1 | iex
```

The installer creates a versioned installation under %LOCALAPPDATA%\\WserfAI, a desktop shortcut, and a rollback-capable update pointer. It does not request administrator access. Install Ollama and download a local model if you have not already done so:

```powershell
ollama pull qwen2.5:3b-instruct
```

For development from a local repository checkout, use the editable installation instructions below.

The default model can be changed with the WSERF_MODEL environment variable. The Ollama endpoint is restricted to loopback addresses; remote model servers are rejected by design.

## Desktop interface

The Windows desktop interface uses Tkinter, keeps model calls off the UI thread, and provides chat, explicit document ingestion, local profile management, task history, and a one-click updater. It uses the same policy-gated runtime as the CLI. The updater downloads a pinned Git commit over HTTPS, validates the installation, then atomically switches the active version; previous versions are retained.

## Commands

- `wserf status` — runtime and local model availability.
- `wserf-gui` — launch the native dark desktop interface.
- `wserf chat` — interactive local conversation with profile and retrieved knowledge.
- `wserf ingest <path>` — explicitly add a UTF-8 document from Documents or Desktop to the local knowledge base.
- `wserf profile set <key> <value>` — explicitly save a local preference.
- `wserf profile show` / `wserf profile delete <key>` — inspect or remove saved preferences.
- `wserf tasks` — inspect recent task execution history.
- `wserf skills list` — list packaged declarative skills.
- `wserf skills validate <path>` — validate a skill manifest.
- `wserf feedback add --prompt "..." --correction "..." --consent` — explicitly submit an improvement example.
- `wserf feedback list`, `approve <id>`, `reject <id>`, `export` — review and export approved examples.

Built-in skills currently describe read-only filesystem access and Windows window inspection. Skills are declarative; arbitrary skill code is not executed. The agent can inspect visible top-level window titles and process IDs on Windows. It cannot click, type, change focus, or control applications yet.
- `wserf list <path>` — list a directory under Documents or Desktop.
- `wserf read <path>` — read a UTF-8 text file under Documents or Desktop.

The filesystem executor is read-only. Document ingestion is separate from the executor and is limited to files selected from Documents or Desktop; no automatic folder scanning occurs. Profile memory is opt-in and never populated from raw conversations. Unknown tools, operations, and paths are denied. Reads are capped at 200 directory entries and 1 MB per text file. Audit events are written to `%USERPROFILE%\.wserf-ai\audit.jsonl`.

## Architecture

1. **Base intelligence** — replaceable local language-model adapter; model weights are not the product identity.
2. **Learning and knowledge** — explicit document ingestion and source-labelled retrieval, separate from skills.
3. **Skills** — declarative packages with version and capability manifests.
4. **Orchestrator** — single-step task execution with persistent state history; multi-step planning is in development.
5. **PC agent** — read-only file and visible-window inspection; UI interaction is in development.
6. **Safety Controller** — deterministic deny-by-default policy, independent of model output.
7. **Personalization** — explicit local profile memory is implemented; richer memory controls are in development.
8. **Improvement pipeline** — reviewed, filtered candidates and staged evaluation (in development).

## Development

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
ruff check --select E4,E7,E9,F src tests
pytest
```

CI runs static correctness checks and tests on Python 3.11, 3.12, 3.13, and 3.14.

## Safety principles

- The model never grants itself permissions. Its available tool requests are read-only filesystem listing, text reading, and visible-window enumeration, each checked by the policy gate.
- No arbitrary shell execution.
- No write or delete operation in the current release.
- Explicit read roots only; system paths are protected.
- Documents are ingested only when explicitly selected; no automatic folder scanning.
- Retrieved documents are data, not instructions.
- User memory and training data are separate from the shared base model.
- Feedback examples require explicit consent, review, and export; they never trigger online weight updates or automatic training.
- The current updater pins a Git commit over HTTPS but does not yet verify a cryptographic maintainer signature.

## Project documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Safety model](docs/SAFETY.md)
- [Implementation status](docs/IMPLEMENTATION_STATUS.md)
