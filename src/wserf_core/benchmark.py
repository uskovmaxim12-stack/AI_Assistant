"""Measure candidate model throughput and peak memory on the current machine."""

from __future__ import annotations

import argparse
import itertools
import json
import time

import torch

from .config import ModelConfig
from .model import WserfTransformer, count_parameters


def benchmark(
    *,
    device: torch.device,
    batch_size: int,
    block_size: int,
    widths: list[int],
    layers: list[int],
    steps: int,
) -> list[dict[str, int | float | str | None]]:
    results: list[dict[str, int | float | str | None]] = []
    for width, layer_count in itertools.product(widths, layers):
        heads = 4 if width % 4 == 0 else 2
        config = ModelConfig(
            block_size=block_size,
            n_layer=layer_count,
            n_head=heads,
            n_embd=width,
        )
        try:
            model = WserfTransformer(config).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            x = torch.randint(config.vocab_size, (batch_size, block_size), device=device)
            y = torch.randint(config.vocab_size, (batch_size, block_size), device=device)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                _, loss = model(x, y)
                assert loss is not None
                loss.backward()
                optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                _, loss = model(x, y)
                assert loss is not None
                loss.backward()
                optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
            else:
                peak_mb = None
            elapsed = time.perf_counter() - started
            results.append({
                "width": width,
                "layers": layer_count,
                "heads": heads,
                "parameters": count_parameters(model),
                "tokens_per_second": round(batch_size * block_size * steps / elapsed, 1),
                "step_ms": round(elapsed * 1000 / steps, 2),
                "peak_cuda_mb": round(peak_mb, 1) if peak_mb is not None else None,
                "status": "ok",
            })
            del model, optimizer, x, y
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            results.append({
                "width": width,
                "layers": layer_count,
                "heads": heads,
                "parameters": 0,
                "tokens_per_second": 0.0,
                "step_ms": 0.0,
                "peak_cuda_mb": None,
                "status": "out_of_memory",
            })
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Wserf Core model candidates")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--widths", default="128,192,256")
    parser.add_argument("--layers", default="2,4")
    args = parser.parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    results = benchmark(
        device=device,
        batch_size=args.batch_size,
        block_size=args.block_size,
        widths=[int(value) for value in args.widths.split(",")],
        layers=[int(value) for value in args.layers.split(",")],
        steps=args.steps,
    )
    print(json.dumps({"device": str(device), "results": results}, indent=2))


if __name__ == "__main__":
    main()
