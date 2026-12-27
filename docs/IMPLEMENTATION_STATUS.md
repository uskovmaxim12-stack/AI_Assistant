# Implementation status — Wserf Core

## New primary direction

The repository has pivoted from a combined desktop assistant toward a reusable language-model core trained from random initialization. The first target is a small, reproducible experimental base model. Separate applications (flight-simulation pilot, Windows agent, and others) will connect to it through a stable inference interface.

See [CORE_MODEL_PLAN.md](CORE_MODEL_PLAN.md) for scope, dataset strategy, acceptance criteria, and the seven-day plan.

## Implemented legacy foundation (not the new model)

- Python package, CLI, and native Tkinter desktop interface.
- Local Ollama adapter and chat integration (not used as the new model's foundation).
- Narrow read-only filesystem and visible-window inspection experiments.
- Deterministic policy checks, task history, audit logging, local document retrieval, and explicit profile storage.
- Declarative skill manifests and opt-in reviewed feedback queue.
- User-space installer/updater experiments.

These components are retained as reference infrastructure. They are not evidence that Wserf Core has been trained.

## New Core work not yet implemented

- Corpus acquisition, licensing/provenance checks, cleaning, and deduplication.
- Train/validation/test dataset builder.
- Tokenizer training and versioned vocabulary.
- Decoder-only Transformer initialized from random weights.
- Next-token pretraining loop and checkpoint/resume.
- GPU memory/throughput benchmark and model-size selection.
- Standalone inference runtime that does not require Ollama or external APIs.
- Held-out evaluation and generation reports.
- Stable inference interface for separate applications.

## Acceptance boundary

Wserf Core is not considered trained until a checkpoint can be loaded independently, the tokenizer/configuration are versioned with it, training and validation metrics are reproducible, and generation samples are evaluated on held-out Russian and English text. A falling training loss alone is insufficient.
