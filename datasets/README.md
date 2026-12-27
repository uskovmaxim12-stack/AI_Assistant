# Wserf Core datasets

This directory stores the source manifest and locally supplied text. Raw corpora
and generated token files are excluded from Git by default; do not commit large
corpora or model checkpoints.

## Add a source

1. Obtain the text from a source whose terms explicitly permit this use.
2. Save a UTF-8 plain-text document under `datasets/raw/`.
3. Copy `sources.example.jsonl` to `sources.jsonl`.
4. Add one JSON object per document. Record the exact source URL, license URL,
   attribution, language, and set `allowed_for_training` to `true` only after
   checking the terms yourself.
5. Run `wserf-core-prepare`.

The pipeline rejects undocumented/unapproved license labels, unapproved source
entries, duplicate documents, paths outside this directory, and non-UTF-8 files.
It creates document-level train/validation/test splits so fragments of one
document do not leak across splits.

The license allowlist in code is deliberately narrow. A label in that list is
not proof that a particular source is actually distributed under that license:
verify the source page and any upstream terms before approving it.

Do not put private conversations, personal data, copyrighted books, or data
with unclear permissions into the corpus.

## FineWiki candidate sample (optional)

A streaming importer is available for a small Russian/English sample from
[HuggingFaceFW/finewiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki).
It pins dataset revision `8bd13e72e6a002407649b3e898535f42ceb1aeb9`, stores
the source article URL and revision metadata, and writes text files under
`raw/finewiki/`.

Install the optional importer and request a modest sample:

```powershell
python -m pip install -e ".[data]"
wserf-core-import-finewiki --data-root datasets --languages ru,en --max-docs-per-language 500
```

This creates `sources.finewiki.candidates.jsonl`. Every row has
`allowed_for_training: false`; the normal corpus builder will reject it.
FineWiki declares CC BY-SA 4.0 and GFDL licensing. Review the dataset card and
the attribution/share-alike requirements before using any article. Copy only
reviewed rows into `sources.jsonl`, preserve attribution and source metadata,
and change the approval flag to `true` only after that review.

The sample is encyclopedic, not a balanced corpus of conversations, literature,
everyday language, or educational dialogue. It should be treated as one source
family among several, not as the complete language foundation.
