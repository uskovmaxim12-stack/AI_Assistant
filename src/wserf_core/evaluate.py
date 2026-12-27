"""Evaluate a trained checkpoint on the untouched held-out test split."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from .generate import load_model
from .train import load_token_file


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    data_dir: str | Path = "datasets/processed",
    batch_size: int = 16,
    eval_batches: int = 100,
    seed: int = 42,
    device: str = "auto",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute test cross-entropy/perplexity without changing model weights."""
    if batch_size < 1 or eval_batches < 1:
        raise ValueError("batch_size and eval_batches must be positive")

    model, tokenizer, target_device = load_model(checkpoint_path, device)
    test_tokens = load_token_file(Path(data_dir) / "test.bin")
    block_size = model.config.block_size
    max_start = len(test_tokens) - block_size - 1
    if max_start < 0:
        raise ValueError(
            f"Test split has {len(test_tokens)} tokens; needs at least "
            f"{block_size + 1} for block_size={block_size}"
        )

    generator = torch.Generator(device="cpu").manual_seed(seed)
    losses: list[float] = []
    model.eval()
    for _ in range(eval_batches):
        starts = torch.randint(
            max_start + 1,
            (batch_size,),
            generator=generator,
        )
        x = torch.stack([
            test_tokens[int(start) : int(start) + block_size]
            for start in starts
        ]).to(target_device)
        y = torch.stack([
            test_tokens[int(start) + 1 : int(start) + block_size + 1]
            for start in starts
        ]).to(target_device)
        _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("Model did not return a test loss")
        losses.append(float(loss.item()))

    test_loss = sum(losses) / len(losses)
    report = {
        "model": "Wserf Core",
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "checkpoint_step": int(
            torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )["step"]
        ),
        "tokenizer_version": tokenizer.version,
        "device": str(target_device),
        "test_split": str((Path(data_dir) / "test.bin").resolve()),
        "seed": seed,
        "batch_size": batch_size,
        "eval_batches": eval_batches,
        "test_loss": test_loss,
        "test_perplexity": math.exp(test_loss) if test_loss < 80 else None,
        "evaluated_tokens": batch_size * eval_batches * block_size,
        "note": "Held-out test metrics; this split must not be used for training or checkpoint selection.",
    }

    destination = (
        Path(output_path)
        if output_path
        else Path(checkpoint_path).parent / "evaluation.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a Wserf Core checkpoint on the held-out test split"
    )
    parser.add_argument("--checkpoint", default="checkpoints/wserf-core-v0/best.pt")
    parser.add_argument("--data-dir", default="datasets/processed")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    report = evaluate_checkpoint(
        args.checkpoint,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        eval_batches=args.eval_batches,
        seed=args.seed,
        device=args.device,
        output_path=args.output,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
