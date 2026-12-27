# Wserf Core

Wserf Core is a reusable language-model foundation being built from random
initialization. The same base model is intended to power separate applications
such as Wserf Pilot, Wserf Agent, and future projects. Application-specific
tools, permissions, memory, and safety controllers remain outside the base model.

## Current status

The repository now contains the first independent model-training engine:

- a randomly initialized causal decoder-only Transformer;
- a versioned UTF-8 byte tokenizer (`wserf-byte-v1`);
- a corpus pipeline with source/license metadata, filtering, deduplication,
  and document-level train/validation/test splits;
- next-token training with validation metrics, checkpoints, and resume;
- standalone local generation and a hardware benchmark.

**There is not yet a trained Wserf Core checkpoint or an approved training corpus.**
The byte tokenizer is a reliable bootstrap implementation, not the final
compression-efficient tokenizer. The first model is experimental and must not
be described as a general-purpose assistant.

## Quick start — train the Core

Use Python 3.14 (or another supported Python 3.11+ environment) and install the
optional PyTorch runtime:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[core,dev]"
```

If you already have a compatible PyTorch/CUDA build installed, pip should keep
it. Otherwise install the PyTorch build that matches the local driver from the
official PyTorch selector.

### 1. Import candidates and review licenses

Read [the dataset instructions](datasets/README.md). An optional bounded
Russian/English FineWiki sample can be imported with:

```powershell
python -m pip install -e ".[data]"
wserf-core-import-finewiki --data-root datasets --languages ru,en --max-docs-per-language 500
```

This creates a separate candidate manifest, not an approved training corpus.
FineWiki declares CC BY-SA 4.0 and GFDL; manually review the source card,
attribution and share-alike requirements. Only copy records you approve into
`datasets/sources.jsonl` and change their approval flag to `true`.
The actual training data is not created until you run:

```powershell
wserf-core-prepare --data-root datasets --seed 42
```

### 2. Benchmark the actual machine

```powershell
wserf-core-benchmark --device auto --batch-size 8 --block-size 256 --steps 10
```

Use the reported throughput and peak CUDA memory to choose model width, depth,
batch size, and context length. Leave memory headroom; do not choose a model
size from the GPU name alone.

### 3. Train from random weights

After a real corpus is prepared and the benchmark is reviewed:

```powershell
wserf-core-train --data-dir datasets/processed --out-dir checkpoints/wserf-core-v0 --steps 1000 --device auto
```

The training loop uses next-token prediction. It does not load Ollama,
Hugging Face model weights, or an external inference API.

### 4. Evaluate on held-out data, then generate

```powershell
wserf-core-evaluate --checkpoint checkpoints/wserf-core-v0/best.pt --data-dir datasets/processed --eval-batches 100
wserf-core-generate --checkpoint checkpoints/wserf-core-v0/best.pt --prompt "Привет! " --max-new-tokens 120
```

The evaluator reports test loss/perplexity without using the test split for
training or selecting checkpoints.

See [the full Core engine guide](docs/CORE_ENGINE.md) for training options,
resume, checkpoint contents, and limitations.

## Architecture

1. **Wserf Core** — shared base model, tokenizer, corpus pipeline, training,
   checkpoints, evaluation, and local inference.
2. **Applications** — separate projects such as Wserf Pilot and Wserf Agent
   connect through a stable interface; their tools and safety rules remain isolated.
3. **Post-training** — curated SFT/preference/RL stages only after the base model
   and evaluation harness are established.

See [the Core model plan](docs/CORE_MODEL_PLAN.md) and
[the architecture document](docs/ARCHITECTURE.md).

## Legacy assistant shell

The earlier `wserf_ai` package remains in the repository as a separate legacy
experiment: Tkinter desktop UI, CLI, optional Ollama adapter, read-only
filesystem/window inspection, policy checks, task history, local document
retrieval, explicit profile storage, declarative skills, and reviewed feedback.
It is not the foundation or a dependency of the new Wserf Core model.

Legacy commands remain available after installing the project:

- `wserf status`
- `wserf chat`
- `wserf-gui`
- `wserf ingest <path>`
- `wserf tasks`
- `wserf skills list`

## Development and tests

```powershell
python -m pip install -e ".[dev]"
ruff check --select E4,E7,E9,F src tests
pytest
```

Model and training integration tests run when the optional PyTorch dependency
is installed; otherwise they are skipped while tokenizer and data-pipeline
tests still run. CI checks the package on Python 3.11, 3.12, 3.13, and 3.14,
including Windows runtime smoke tests. A separate CPU-PyTorch job executes
the Transformer, training, checkpoint-resume, generation, and held-out
evaluation tests rather than skipping them.

## Safety and data principles

- Weights start from random initialization; no pretrained model is used as the
  hidden base of Wserf Core.
- User conversations and private personal data are not training data.
- Corpus sources require explicit license, attribution, and human approval.
- Raw datasets, processed token files, and checkpoints are excluded from Git.
- The model cannot grant itself access to tools or permissions; future
  applications must enforce independent policy and safety controls.

## Project documentation

- [Core engine guide](docs/CORE_ENGINE.md)
- [Core model training plan](docs/CORE_MODEL_PLAN.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Safety model](docs/SAFETY.md)
- [Implementation status](docs/IMPLEMENTATION_STATUS.md)
