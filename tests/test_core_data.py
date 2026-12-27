import json

import pytest

from wserf_core.prepare_data import clean_text, prepare_dataset


def test_clean_text_normalizes_spacing_and_control_characters():
    assert clean_text("  Привет  \r\n\x00мир \t ") == "Привет\nмир"


def test_prepare_dataset_creates_disjoint_document_splits(tmp_path):
    root = tmp_path / "datasets"
    raw = root / "raw"
    raw.mkdir(parents=True)
    texts = [
        "Русский учебный текст. " * 20,
        "English educational text. " * 20,
        "Ещё один русский материал. " * 20,
        "A second English source. " * 20,
        "Справочный материал для модели. " * 20,
        "A further English document. " * 20,
    ]
    rows = []
    for index, content in enumerate(texts):
        name = f"doc_{index}.txt"
        (raw / name).write_text(content, encoding="utf-8")
        rows.append({
            "source_id": f"src-{index}",
            "path": f"raw/{name}",
            "source_url": f"https://example.org/{index}",
            "license": "CC0-1.0",
            "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
            "attribution": f"Example source {index}",
            "language": "ru" if index % 2 == 0 else "en",
            "allowed_for_training": True,
            "source_metadata": {"dataset": "example", "page_id": index},
        })
    manifest = root / "sources.jsonl"
    manifest.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    metadata = prepare_dataset(root, min_chars=10)

    assert metadata["documents"] == 6
    assert set(metadata["splits"]) == {"train", "validation", "test"}
    assert all(value > 0 for value in metadata["token_counts"].values())
    assert (root / "processed" / "tokenizer.json").exists()
    assert all(
        "source_metadata" in item and item["source_metadata"]["dataset"] == "example"
        for item in metadata["documents_manifest"]
    )
    split_docs = {
        name: {
            item["source_id"]
            for item in metadata["documents_manifest"]
            if item["split"] == name
        }
        for name in ("train", "validation", "test")
    }
    assert split_docs["train"].isdisjoint(split_docs["validation"])
    assert split_docs["train"].isdisjoint(split_docs["test"])
    assert split_docs["validation"].isdisjoint(split_docs["test"])


def test_manifest_rejects_unapproved_license(tmp_path):
    root = tmp_path / "datasets"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / "doc.txt").write_text("Some text", encoding="utf-8")
    row = {
        "source_id": "unreviewed",
        "path": "raw/doc.txt",
        "source_url": "https://example.org/doc",
        "license": "UNKNOWN",
        "license_url": "https://example.org/license",
        "attribution": "Example",
        "language": "en",
        "allowed_for_training": True,
    }
    (root / "sources.jsonl").write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="not in the reviewed allowlist"):
        prepare_dataset(root, min_chars=1)


def test_manifest_blocks_path_traversal(tmp_path):
    root = tmp_path / "datasets"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    row = {
        "source_id": "outside",
        "path": "../outside.txt",
        "source_url": "https://example.org/doc",
        "license": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "attribution": "Example",
        "language": "en",
        "allowed_for_training": True,
    }
    (root / "sources.jsonl").write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes dataset directory"):
        prepare_dataset(root, min_chars=1)
