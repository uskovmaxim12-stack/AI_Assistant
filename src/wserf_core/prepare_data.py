"""Build provenance-tracked train/validation/test token files from licensed text."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from array import array
from pathlib import Path
from typing import Any

from .tokenizer import ByteTokenizer, VOCAB_SIZE

ALLOWED_LICENSES = {
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "Apache-2.0",
    "MIT",
    "public-domain",
}


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        char for char in text
        if char in "\n\t" or unicodedata.category(char)[0] != "C"
    )
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_sources(manifest: Path) -> list[dict[str, Any]]:
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Source manifest not found: {manifest}. Copy datasets/sources.example.jsonl "
            "to datasets/sources.jsonl and add only verified sources."
        )
    sources = []
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {manifest}:{line_number}: {exc}") from exc
        required = (
            "source_id", "path", "source_url", "license", "license_url",
            "attribution", "language", "allowed_for_training",
        )
        missing = [key for key in required if key not in item or item[key] in ("", None)]
        if missing:
            raise ValueError(f"{manifest}:{line_number} is missing: {', '.join(missing)}")
        if item["allowed_for_training"] is not True:
            raise ValueError(
                f"Source {item['source_id']} is not explicitly approved for training"
            )
        if item["license"] not in ALLOWED_LICENSES:
            raise ValueError(
                f"License {item['license']!r} is not in the reviewed allowlist. "
                "Review it manually before changing the allowlist."
            )
        if item["language"] not in {"ru", "en", "multilingual"}:
            raise ValueError(
                f"Unsupported language label for {item['source_id']}: {item['language']!r}"
            )
        sources.append(item)
    if not sources:
        raise ValueError("The source manifest contains no approved entries")
    ids = [item["source_id"] for item in sources]
    if len(ids) != len(set(ids)):
        raise ValueError("source_id values must be unique")
    return sources


def _safe_source_path(root: Path, relative_path: str) -> Path:
    candidate = (root / relative_path).resolve()
    resolved_root = root.resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Source path escapes dataset directory: {relative_path}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"Source text file not found: {candidate}")
    return candidate


def write_token_file(path: Path, token_ids: list[int]) -> None:
    values = array("H", token_ids)
    if values.itemsize != 2:
        raise RuntimeError("This platform does not provide 16-bit unsigned array elements")
    if sys.byteorder != "little":
        values.byteswap()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        values.tofile(stream)


def prepare_dataset(
    data_root: str | Path = "datasets",
    *,
    manifest_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    seed: int = 42,
    min_chars: int = 200,
) -> dict[str, Any]:
    root = Path(data_root)
    manifest = Path(manifest_path) if manifest_path else root / "sources.jsonl"
    output = Path(output_dir) if output_dir else root / "processed"
    if min_chars < 1:
        raise ValueError("min_chars must be positive")

    sources = _load_sources(manifest)
    documents: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    skipped_short = 0
    duplicates = 0

    for source in sources:
        source_path = _safe_source_path(root, str(source["path"]))
        raw_text = source_path.read_text(encoding="utf-8", errors="strict")
        text = clean_text(raw_text)
        if len(text) < min_chars:
            skipped_short += 1
            continue
        digest = sha256_text(text.casefold())
        if digest in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(digest)
        documents.append({
            "source_id": source["source_id"],
            "path": str(source["path"]),
            "source_url": source["source_url"],
            "license": source["license"],
            "license_url": source["license_url"],
            "attribution": source["attribution"],
            "language": source["language"],
            "source_metadata": source.get("source_metadata", {}),
            "text": text,
            "text_sha256": sha256_text(text),
        })

    if len(documents) < 3:
        raise ValueError(
            f"At least 3 unique documents of {min_chars}+ characters are required "
            f"for document-level train/validation/test splits; found {len(documents)}."
        )

    rng = random.Random(seed)
    rng.shuffle(documents)
    test_count = max(1, round(len(documents) * 0.05))
    validation_count = max(1, round(len(documents) * 0.05))
    train_count = len(documents) - test_count - validation_count
    if train_count < 1:
        raise ValueError("Not enough unique documents to create non-empty splits")

    splits = {
        "train": documents[:train_count],
        "validation": documents[train_count : train_count + validation_count],
        "test": documents[train_count + validation_count :],
    }
    tokenizer = ByteTokenizer()
    counts: dict[str, int] = {}
    document_manifest: list[dict[str, Any]] = []

    for split_name, split_documents in splits.items():
        token_ids: list[int] = []
        for document in split_documents:
            encoded = tokenizer.encode(document["text"])
            token_ids.extend(encoded)
            document_manifest.append({
                key: value for key, value in document.items() if key != "text"
            } | {"split": split_name, "token_count": len(encoded)})
        write_token_file(output / f"{split_name}.bin", token_ids)
        counts[split_name] = len(token_ids)

    tokenizer.save(output / "tokenizer.json")
    metadata = {
        "format_version": 1,
        "tokenizer_version": tokenizer.version,
        "vocab_size": VOCAB_SIZE,
        "storage": "uint16_little_endian",
        "seed": seed,
        "documents": len(documents),
        "duplicates_removed": duplicates,
        "short_documents_skipped": skipped_short,
        "token_counts": counts,
        "splits": {
            name: len(items) for name, items in splits.items()
        },
        "documents_manifest": document_manifest,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare licensed Wserf Core text data")
    parser.add_argument("--data-root", default="datasets")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=200)
    args = parser.parse_args()
    metadata = prepare_dataset(
        args.data_root,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        seed=args.seed,
        min_chars=args.min_chars,
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
