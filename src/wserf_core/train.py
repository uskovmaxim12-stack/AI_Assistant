"""Next-token pretraining loop for Wserf Core (random initialization only)."""

from __future__ import annotations

import argparse
import json
import random
import time
from array import array
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig
from .model import WserfTransformer, count_parameters
from .tokenizer import ByteTokenizer, TOKENIZER_VERSION


def load_token_file(path: Path) -> torch.Tensor:
    values = array("H")
    with path.open("rb") as stream:
        values.frombytes(stream.read())
    if values.itemsize != 2:
        raise RuntimeError("Expected 16-bit token storage")
    import sys

    if sys.byteorder != "little":
        values.byteswap()
    if not values:
        raise ValueError(f"Token file is empty: {path}")
    return torch.frombuffer(values, dtype=torch.uint16).to(dtype=torch.long)


def get_batch(
    tokens: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(tokens) - block_size - 1
    if max_start < 0:
        raise ValueError(
            f"Dataset has {len(tokens)} tokens; needs at least {block_size + 1} "
            "for the selected block_size"
        )
    starts = torch.randint(max_start + 1, (batch_size,))
    x = torch.stack([tokens[int(start) : int(start) + block_size] for start in starts])
    y = torch.stack([
        tokens[int(start) + 1 : int(start) + block_size + 1] for start in starts
    ])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: WserfTransformer,
    train_tokens: torch.Tensor,
    validation_tokens: torch.Tensor,
    *,
    batch_size: int,
    block_size: int,
    device: torch.device,
    eval_batches: int = 10,
) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}
    for name, tokens in (("train", train_tokens), ("validation", validation_tokens)):
        losses = []
        for _ in range(eval_batches):
            x, y = get_batch(tokens, batch_size, block_size, device)
            _, loss = model(x, y)
            assert loss is not None
            losses.append(float(loss.item()))
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


def _save_checkpoint(
    path: Path,
    *,
    model: WserfTransformer,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_validation_loss: float,
    seed: int,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 1,
        "model_name": "Wserf Core",
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "best_validation_loss": best_validation_loss,
        "seed": seed,
        "tokenizer_version": TOKENIZER_VERSION,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        "metrics": metrics,
    }, path)


def train(args: argparse.Namespace) -> dict[str, Any]:
    if args.steps < 1 or args.batch_size < 1 or args.grad_accumulation < 1:
        raise ValueError("steps, batch_size, and grad_accumulation must be positive")
    if args.eval_interval < 1 or args.eval_batches < 1:
        raise ValueError("eval_interval and eval_batches must be positive")
    if args.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch install")

    data_dir = Path(args.data_dir)
    train_tokens = load_token_file(data_dir / "train.bin")
    validation_tokens = load_token_file(data_dir / "validation.bin")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = ByteTokenizer.load(data_dir / "tokenizer.json")
    if tokenizer.version != TOKENIZER_VERSION:
        raise ValueError("Prepared data uses an incompatible tokenizer")
    tokenizer.save(out_dir / "tokenizer.json")

    start_step = 0
    best_validation_loss = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        if checkpoint.get("format_version") != 1:
            raise ValueError("Unsupported Wserf Core checkpoint format")
        if checkpoint.get("tokenizer_version") != TOKENIZER_VERSION:
            raise ValueError("Checkpoint tokenizer does not match this Wserf Core runtime")
        config = ModelConfig.from_dict(checkpoint["model_config"])
    else:
        config = ModelConfig(
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
        )

    if len(train_tokens) <= config.block_size or len(validation_tokens) <= config.block_size:
        raise ValueError(
            f"Both train and validation splits must contain more than "
            f"{config.block_size} tokens"
        )

    model = WserfTransformer(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    if args.resume:
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_step = int(checkpoint["step"])
        if args.steps <= start_step:
            raise ValueError(
                f"--steps ({args.steps}) must be greater than the checkpoint step ({start_step})"
            )
        best_validation_loss = float(checkpoint.get("best_validation_loss", float("inf")))
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        cuda_rng_state = checkpoint.get("cuda_rng_state_all")
        if device.type == "cuda" and cuda_rng_state is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng_state])

    amp_enabled = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history_path = out_dir / "metrics.jsonl"
    history_mode = "a" if args.resume and history_path.exists() else "w"

    print(f"Device: {device}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Tokenizer: {TOKENIZER_VERSION} ({config.vocab_size} tokens)")
    print(f"Training steps: {start_step} -> {args.steps}")
    print(f"Mixed precision: {'FP16' if amp_enabled else 'off'}")

    started = time.perf_counter()
    last_metrics: dict[str, float] = {}
    with history_path.open(history_mode, encoding="utf-8") as history:
        for step in range(start_step + 1, args.steps + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.0

            for _ in range(args.grad_accumulation):
                x, y = get_batch(
                    train_tokens, args.batch_size, config.block_size, device
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    _, loss = model(x, y)
                    assert loss is not None
                    scaled_loss = loss / args.grad_accumulation
                scaler.scale(scaled_loss).backward()
                accumulated_loss += float(loss.detach().item())

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if step == 1 or step % args.eval_interval == 0 or step == args.steps:
                metrics = estimate_loss(
                    model,
                    train_tokens,
                    validation_tokens,
                    batch_size=args.batch_size,
                    block_size=config.block_size,
                    device=device,
                    eval_batches=args.eval_batches,
                )
                last_metrics = metrics
                record = {
                    "step": step,
                    "train_loss": metrics["train"],
                    "validation_loss": metrics["validation"],
                    "batch_loss": accumulated_loss / args.grad_accumulation,
                    "elapsed_seconds": round(time.perf_counter() - started, 2),
                }
                history.write(json.dumps(record) + "\n")
                history.flush()
                print(
                    f"step {step:>7} | train {metrics['train']:.4f} | "
                    f"validation {metrics['validation']:.4f}"
                )
                improved = metrics["validation"] < best_validation_loss
                if improved:
                    best_validation_loss = metrics["validation"]
                _save_checkpoint(
                    out_dir / "last.pt",
                    model=model,
                    optimizer=optimizer,
                    step=step,
                    best_validation_loss=best_validation_loss,
                    seed=args.seed,
                    metrics=metrics,
                )
                if improved:
                    _save_checkpoint(
                        out_dir / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        step=step,
                        best_validation_loss=best_validation_loss,
                        seed=args.seed,
                        metrics=metrics,
                    )

    return {
        "device": str(device),
        "parameters": count_parameters(model),
        "completed_steps": args.steps,
        "best_validation_loss": best_validation_loss,
        "last_metrics": last_metrics,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "checkpoint_dir": str(out_dir.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Wserf Core from random weights")
    parser.add_argument("--data-dir", default="datasets/processed")
    parser.add_argument("--out-dir", default="checkpoints/wserf-core-v0")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accumulation", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", default=None, help="Resume from an existing Wserf checkpoint")
    args = parser.parse_args()
    print(json.dumps(train(args), indent=2))


if __name__ == "__main__":
    main()
