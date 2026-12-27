# Implementation status — Wserf Core

## New primary direction

The repository's primary objective is a reusable language-model core trained
from random initialization. Separate applications (flight-simulation pilot,
Windows agent, and others) will connect to it through a stable inference
interface. See [CORE_MODEL_PLAN.md](CORE_MODEL_PLAN.md).

## Implemented in the new Core package

- Isolated `wserf_core` package; legacy `wserf_ai` remains separate.
- Randomly initialized causal decoder-only Transformer with configurable depth,
  width, context length, and attention heads.
- Deterministic UTF-8 byte tokenizer, versioned as `wserf-byte-v1`.
- Provenance-aware corpus preparation: license metadata, human approval flag,
  path safety, UTF-8 validation, normalization, deduplication, and document-level
  train/validation/test splits.
- Optional bounded FineWiki importer that saves Russian/English Wikipedia
  candidates with article provenance and keeps all candidates unapproved.
- Next-token pretraining loop with validation loss, AdamW, gradient accumulation,
  gradient clipping, checkpoints, and resume.
- Standalone inference/generation, held-out test evaluation, and hardware
  benchmark commands.
- Unit tests for tokenizer, corpus pipeline, and model (model tests skip when
  optional PyTorch dependency is not installed).

## Not yet verified / not yet implemented

- No approved Russian/English training corpus has been supplied or assembled.
- FineWiki import support exists, but imported candidates still require human
  review of CC BY-SA 4.0/GFDL licensing and attribution before approval.
- No training run has been executed on the user's GPU; VRAM capacity and actual
  throughput have not yet been measured.
- No trained Wserf Core checkpoint or meaningful language-quality result exists.
- Byte-level tokenizer is a bootstrap version; learned BPE is a future upgrade.
- Instruction tuning, OpenFrontier-based post-training, preference tuning,
  and app-specific adapters remain future stages.
- Stable external inference API/server is not implemented yet.

## Legacy foundation (not the new model)

The repository still contains the earlier Python package, Tkinter desktop UI,
Ollama adapter, read-only filesystem/window experiments, policy checks, task
history, audit logging, retrieval, profile storage, declarative skills, and
other assistant-shell experiments. These components are reference/legacy
infrastructure. They are not used to initialize or train Wserf Core.

## Acceptance boundary

Wserf Core is not considered trained until a checkpoint can be loaded
independently, tokenizer/configuration are versioned with it, training and
validation metrics are reproducible, and generation samples are evaluated on
held-out Russian and English text. A falling training loss alone is insufficient.
