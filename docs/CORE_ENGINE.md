# Wserf Core engine v0.1 — engineering notes

## Implemented in this commit

- An isolated `src/wserf_core` package; the legacy `wserf_ai` / Ollama
  application is not imported by the new runtime.
- A deterministic UTF-8 byte tokenizer (259 IDs including PAD/BOS/EOS).
  It supports all Unicode text. It is intentionally a first tokenizer, not a
  compression-efficient BPE tokenizer.
- A causal decoder-only Transformer with learned position embeddings, causal
  attention mask, pre-normalized blocks, GELU MLP, tied token/output embeddings,
  and random initialization.
- A corpus preparation pipeline with an explicit JSONL provenance manifest,
  license allowlist, path-containment checks, text normalization, exact
  normalized-document deduplication, document-level deterministic splits, and
  little-endian uint16 token files.
- A next-token cross-entropy training loop with AdamW, gradient accumulation,
  gradient clipping, validation loss, JSONL metrics, best/last checkpoints,
  and checkpoint resume, including saved random-generator states for reproducible
  continuation. Checkpoints are loaded with PyTorch's restricted `weights_only`
  loader rather than unrestricted pickle loading.
- A standalone checkpoint generation command, a held-out test evaluation
  command, and a model-size/throughput benchmark for the local machine.

## Install

Use a fresh virtual environment. Install the project and the optional model
runtime:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[core,dev]"
```

Install the PyTorch build suitable for the local CUDA driver from the official
PyTorch selector if pip does not choose the intended CUDA build. CPU mode works
for smoke tests but will be much slower for training.

## Dataset preparation

Create UTF-8 text files under `datasets/raw/`, then copy
`datasets/sources.example.jsonl` to `datasets/sources.jsonl` and replace its
example record with one verified record per document.

Required manifest fields:

- `source_id`: unique stable identifier;
- `path`: path relative to `datasets/`, for example `raw/lesson_ru.txt`;
- `source_url`, `license`, `license_url`, and `attribution`;
- `language`: `ru`, `en`, or `multilingual`;
- `allowed_for_training`: must be explicitly set to JSON `true` after a
  human has verified the source's terms.

Then run:

```powershell
wserf-core-prepare --data-root datasets --seed 42
```

The script writes `datasets/processed/{train,validation,test}.bin`,
`tokenizer.json`, and `metadata.json`. Splits happen by whole document.
Every document's source/license/attribution/hash/split is recorded in metadata.
Do not place private conversations or material with unclear rights in this data.

## Benchmark before selecting a model size

Run a short benchmark first:

```powershell
wserf-core-benchmark --device auto --batch-size 8 --block-size 256 --steps 10
```

Compare parameter count, tokens/second, and peak CUDA memory. The default
training configuration is a conservative starting point, not a measured
recommendation. Increase width/layers only after the actual GPU memory and
throughput results are known. Check the real VRAM capacity with the benchmark
output / `nvidia-smi`; do not assume it from the GPU name.

## First training run

After preparing a real corpus and benchmarking:

```powershell
wserf-core-train --data-dir datasets/processed --out-dir checkpoints/wserf-core-v0 --steps 1000 --device auto
```

The model starts with random weights. It learns only from the prepared token
files. No Ollama model, model hub weights, or external inference API is loaded.

To resume:

```powershell
wserf-core-train --data-dir datasets/processed --out-dir checkpoints/wserf-core-v0 --steps 2000 --resume checkpoints/wserf-core-v0/last.pt --device auto
```

The `--steps` value is the target total step number, not additional steps.

Evaluate the final checkpoint on the untouched test split:

```powershell
wserf-core-evaluate --checkpoint checkpoints/wserf-core-v0/best.pt --data-dir datasets/processed --eval-batches 100
```

This reports held-out cross-entropy and perplexity to
`checkpoints/wserf-core-v0/evaluation.json`. The test split is not used for
gradient updates or checkpoint selection.

Generate from the best checkpoint:

```powershell
wserf-core-generate --checkpoint checkpoints/wserf-core-v0/best.pt --prompt "Привет! " --max-new-tokens 120
```

## Important limitations

- Byte tokens are inefficient: Russian text uses multiple UTF-8 bytes per
  character. A learned BPE tokenizer is a later upgrade that requires its own
  versioned vocabulary and matching checkpoints.
- This is an experimental training foundation, not a capable assistant.
  The first outputs may be incoherent until enough clean text has been trained.
The CI pipeline includes a CPU-only PyTorch job that exercises forward passes,
causal masking, training, checkpoint loading/resume, generation, and held-out
test evaluation. This is a correctness smoke test, not a local GPU benchmark.
- The model does not yet include instruction tuning, preference tuning,
  retrieval, tools, or app-specific behavior.
- Training/evaluation scripts are implemented, but no real local GPU training
  run or corpus quality result is claimed by this commit.
- Only load checkpoints that you created or otherwise trust. The runtime uses
  PyTorch's restricted `weights_only` loader to reduce deserialization risk.

## Optional FineWiki candidate importer

The optional importer is not part of base training and never marks data as
approved automatically. Install `.[data]`, then run:

```powershell
python -m pip install -e ".[data]"
wserf-core-import-finewiki --data-root datasets --languages ru,en --max-docs-per-language 500
```

The importer streams a bounded sample at the pinned FineWiki revision and
preserves the article URL, title, page ID, revision/date fields, dataset
revision, and text hash. It writes the texts under `datasets/raw/finewiki/`
and a separate `datasets/sources.finewiki.candidates.jsonl` manifest.

Every candidate is saved with `allowed_for_training: false`. FineWiki declares
CC BY-SA 4.0 and GFDL; review those terms and attribution/share-alike duties
before copying selected records into `datasets/sources.jsonl` and explicitly
approving them. The sample is encyclopedic and is not sufficient by itself
for a balanced general-language corpus.
