"""Load a Wserf Core checkpoint and generate text without Ollama or APIs."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import ModelConfig
from .model import WserfTransformer
from .tokenizer import ByteTokenizer, TOKENIZER_VERSION


def load_model(checkpoint_path: str | Path, device: str = "auto") -> tuple[WserfTransformer, ByteTokenizer, torch.device]:
    checkpoint_path = Path(checkpoint_path)
    if device == "auto":
        target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    checkpoint = torch.load(checkpoint_path, map_location=target, weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported Wserf Core checkpoint format")
    if checkpoint.get("tokenizer_version") != TOKENIZER_VERSION:
        raise ValueError("Checkpoint and runtime tokenizer versions do not match")
    tokenizer_path = checkpoint_path.parent / "tokenizer.json"
    if tokenizer_path.exists():
        tokenizer = ByteTokenizer.load(tokenizer_path)
    else:
        raise FileNotFoundError(
            f"tokenizer.json is missing beside checkpoint: {checkpoint_path.parent}"
        )
    config = ModelConfig.from_dict(checkpoint["model_config"])
    model = WserfTransformer(config).to(target)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, tokenizer, target


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with a Wserf Core checkpoint")
    parser.add_argument("--checkpoint", default="checkpoints/wserf-core-v0/best.pt")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    model, tokenizer, device = load_model(args.checkpoint, args.device)
    prompt_ids = tokenizer.encode(args.prompt, add_bos=True, add_eos=False)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
    )
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
