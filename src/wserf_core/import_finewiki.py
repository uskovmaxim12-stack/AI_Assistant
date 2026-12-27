"""Import a small FineWiki sample as unapproved, provenance-tracked candidates.

FineWiki is a large CC BY-SA 4.0 / GFDL Wikipedia-derived corpus. This importer
never approves its documents for training. A human must review the source terms
and attribution requirements, then explicitly promote selected rows into
sources.jsonl before the normal dataset builder will accept them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .prepare_data import clean_text

DATASET_ID = "HuggingFaceFW/finewiki"
DATASET_REVISION = "8bd13e72e6a002407649b3e898535f42ceb1aeb9"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
LICENSE_LABEL = "CC-BY-SA-4.0"


def _get_loader() -> Callable[..., Any]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "FineWiki import needs the optional 'datasets' package. "
            'Install it with: python -m pip install -e ".[data]"'
        ) from exc
    return load_dataset


def _safe_language_url(url: str, language: str) -> bool:
    parsed = urlparse(url)
    return (
        parsed.scheme == "https"
        and parsed.hostname == f"{language}.wikipedia.org"
        and parsed.path.startswith("/wiki/")
    )


def import_finewiki(
    data_root: str | Path = "datasets",
    *,
    languages: tuple[str, ...] = ("ru", "en"),
    max_docs_per_language: int = 500,
    min_chars: int = 400,
    revision: str = DATASET_REVISION,
    max_scan_multiplier: int = 20,
    shuffle_seed: int = 42,
    shuffle_buffer_size: int = 10_000,
    force: bool = False,
    load_dataset_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Stream selected FineWiki subsets to disk without approving them for training."""
    if not languages or any(language not in {"ru", "en"} for language in languages):
        raise ValueError("languages must contain only 'ru' and/or 'en'")
    if (
        max_docs_per_language < 1
        or min_chars < 1
        or max_scan_multiplier < 1
        or shuffle_buffer_size < 1
    ):
        raise ValueError("document limits and shuffle buffer must be positive")
    loader = load_dataset_fn or _get_loader()
    root = Path(data_root)
    manifest_path = root / "sources.finewiki.candidates.jsonl"
    if manifest_path.exists() and not force:
        raise FileExistsError(
            f"{manifest_path} already exists. Review it or rerun with --force "
            "to replace this candidate manifest."
        )

    candidates: list[dict[str, Any]] = []
    summary: dict[str, dict[str, int]] = {}

    for language in languages:
        dataset = loader(
            DATASET_ID,
            name=language,
            split="train",
            streaming=True,
            revision=revision,
        )
        if hasattr(dataset, "shuffle"):
            dataset = dataset.shuffle(
                seed=shuffle_seed,
                buffer_size=shuffle_buffer_size,
            )
        saved = 0
        scanned = 0
        skipped = 0
        seen_urls: set[str] = set()
        max_scan = max_docs_per_language * max_scan_multiplier

        for row in dataset:
            scanned += 1
            if scanned > max_scan or saved >= max_docs_per_language:
                break
            if not isinstance(row, dict):
                skipped += 1
                continue

            text = clean_text(str(row.get("text") or ""))
            title = str(row.get("title") or "").strip()
            url = str(row.get("url") or "").strip()
            page_id = row.get("page_id")
            if (
                len(text) < min_chars
                or not title
                or not url
                or not str(page_id).isdigit()
                or not _safe_language_url(url, language)
                or url in seen_urls
            ):
                skipped += 1
                continue

            page_id_text = str(int(page_id))
            source_id = f"finewiki-{language}-{page_id_text}"
            relative_path = Path("raw") / "finewiki" / language / f"{page_id_text}.txt"
            target = root / relative_path
            if target.exists() and not force:
                seen_urls.add(url)
                skipped += 1
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text + "\n", encoding="utf-8")
            seen_urls.add(url)
            saved += 1

            source_metadata = {
                "dataset": DATASET_ID,
                "dataset_revision": revision,
                "dataset_config": language,
                "dataset_row_id": row.get("id"),
                "wikiname": row.get("wikiname"),
                "page_id": int(page_id_text),
                "wikidata_id": row.get("wikidata_id"),
                "date_modified": row.get("date_modified"),
                "version": row.get("version"),
                "in_language": row.get("in_language"),
                "dataset_license": "CC BY-SA 4.0 and GFDL",
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
            candidates.append({
                "source_id": source_id,
                "path": relative_path.as_posix(),
                "source_url": url,
                "license": LICENSE_LABEL,
                "license_url": LICENSE_URL,
                "attribution": (
                    f'Wikipedia contributors, "{title}" ({url}); '
                    f"dataset: {DATASET_ID} at revision {revision}."
                ),
                "language": language,
                "allowed_for_training": False,
                "source_metadata": source_metadata,
            })

        summary[language] = {
            "scanned": scanned,
            "saved_candidates": saved,
            "skipped": skipped,
        }

    if not candidates:
        raise ValueError(
            "No new candidate articles were saved. Check the dataset revision, "
            "streaming connection, document limits, and existing raw files."
        )

    root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in candidates),
        encoding="utf-8",
    )
    return {
        "dataset": DATASET_ID,
        "revision": revision,
        "shuffle_seed": shuffle_seed,
        "shuffle_buffer_size": shuffle_buffer_size,
        "license_notice": "CC BY-SA 4.0 and GFDL; manual review required",
        "approved_for_training": False,
        "candidate_manifest": str(manifest_path),
        "total_candidates": len(candidates),
        "languages": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream a FineWiki sample as unapproved training-data candidates"
    )
    parser.add_argument("--data-root", default="datasets")
    parser.add_argument("--languages", default="ru,en")
    parser.add_argument("--max-docs-per-language", type=int, default=500)
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--revision", default=DATASET_REVISION)
    parser.add_argument("--max-scan-multiplier", type=int, default=20)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--shuffle-buffer-size", type=int, default=10_000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = import_finewiki(
        args.data_root,
        languages=tuple(value.strip() for value in args.languages.split(",") if value.strip()),
        max_docs_per_language=args.max_docs_per_language,
        min_chars=args.min_chars,
        revision=args.revision,
        max_scan_multiplier=args.max_scan_multiplier,
        shuffle_seed=args.shuffle_seed,
        shuffle_buffer_size=args.shuffle_buffer_size,
        force=args.force,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
