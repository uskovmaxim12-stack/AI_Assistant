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
