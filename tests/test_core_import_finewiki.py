import json

import pytest

from wserf_core.import_finewiki import (
    DATASET_ID,
    DATASET_REVISION,
    import_finewiki,
)


def test_finewiki_import_writes_unapproved_candidates_and_provenance(tmp_path):
    rows = {
        "ru": [
            {
                "text": "Русская статья для проверки. " * 30,
                "title": "Проверка",
                "url": "https://ru.wikipedia.org/wiki/Проверка",
                "page_id": 101,
                "id": "ruwiki/101",
                "wikiname": "ruwiki",
                "wikidata_id": "Q123",
                "date_modified": "2025-08-01T10:00:00Z",
                "version": 20250801,
                "in_language": "ru",
            }
        ],
        "en": [
            {
                "text": "An English article for the training corpus test. " * 30,
                "title": "Test article",
                "url": "https://en.wikipedia.org/wiki/Test_article",
                "page_id": 202,
                "id": "enwiki/202",
                "wikiname": "enwiki",
                "wikidata_id": "Q456",
                "date_modified": "2025-08-02T10:00:00Z",
                "version": 20250802,
                "in_language": "en",
            }
        ],
    }
    calls = []
    shuffle_calls = []

    class FakeStream:
        def __init__(self, items):
            self.items = items

        def shuffle(self, *, seed, buffer_size):
            shuffle_calls.append((seed, buffer_size))
            return self

        def __iter__(self):
            return iter(self.items)

    def fake_loader(dataset_id, **kwargs):
        calls.append((dataset_id, kwargs))
        return FakeStream(rows[kwargs["name"]])

    result = import_finewiki(
        tmp_path,
        languages=("ru", "en"),
        max_docs_per_language=1,
        min_chars=100,
        load_dataset_fn=fake_loader,
    )

    assert result["total_candidates"] == 2
    assert result["approved_for_training"] is False
    assert len(calls) == 2
    assert all(call[0] == DATASET_ID for call in calls)
    assert all(call[1]["streaming"] is True for call in calls)
    assert all(call[1]["revision"] == DATASET_REVISION for call in calls)
    assert shuffle_calls == [(42, 10_000), (42, 10_000)]

    manifest = tmp_path / "sources.finewiki.candidates.jsonl"
    candidates = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert len(candidates) == 2
    assert all(row["allowed_for_training"] is False for row in candidates)
    assert all(row["license"] == "CC-BY-SA-4.0" for row in candidates)
    assert all(row["source_metadata"]["dataset"] == DATASET_ID for row in candidates)
    assert candidates[0]["source_metadata"]["dataset_revision"] == DATASET_REVISION
    assert (tmp_path / "raw/finewiki/ru/101.txt").is_file()
    assert (tmp_path / "raw/finewiki/en/202.txt").is_file()

    from wserf_core.prepare_data import prepare_dataset

    with pytest.raises(ValueError, match="not explicitly approved"):
        prepare_dataset(
            tmp_path,
            manifest_path=manifest,
            min_chars=10,
        )


def test_finewiki_import_rejects_non_wikipedia_urls(tmp_path):
    bad_rows = {
        "ru": [{
            "text": "Достаточно длинный текст. " * 30,
            "title": "Поддельная ссылка",
            "url": "https://example.org/wiki/not-wikipedia",
            "page_id": 101,
        }]
    }

    def fake_loader(dataset_id, **kwargs):
        return iter(bad_rows[kwargs["name"]])

    with pytest.raises(ValueError, match="No new candidate articles"):
        import_finewiki(
            tmp_path,
            languages=("ru",),
            max_docs_per_language=1,
            min_chars=20,
            load_dataset_fn=fake_loader,
        )


def test_finewiki_import_does_not_replace_existing_candidate_manifest(tmp_path):
    manifest = tmp_path / "sources.finewiki.candidates.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError):
        import_finewiki(tmp_path, load_dataset_fn=lambda *args, **kwargs: iter(()))
