from wserf_ai.knowledge import KnowledgeStore, split_text

def test_split_text_has_overlap_and_no_empty_chunks():
    chunks = split_text("слово " * 800, chunk_size=300, overlap=40)
    assert len(chunks) > 1
    assert all(chunks)
    assert chunks[0][-20:] in chunks[1]

def test_ingest_and_search_returns_source_citation(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    count = store.ingest_text("biology-notes.txt", "Митохондрия участвует в клеточном дыхании. Клетка содержит органоиды.")
    assert count == 1
    result = store.search("митохондрия клеточное дыхание")
    assert result
    assert result[0]["source"] == "biology-notes.txt"
    assert "митохондрия" in result[0]["content"].casefold()

def test_empty_document_is_ignored(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    assert store.ingest_text("empty.txt", "  \n  ") == 0

def test_ingest_file_rejects_outside_allowed_roots(tmp_path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside.txt"
    allowed.mkdir()
    outside.write_text("private", encoding="utf-8")
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    import pytest
    with pytest.raises(PermissionError):
        store.ingest_file(outside, [allowed])

def test_ingest_file_accepts_selected_file_in_allowed_root(tmp_path):
    allowed = tmp_path / "Documents"
    allowed.mkdir()
    source = allowed / "notes.txt"
    source.write_text("История вычислительной техники.", encoding="utf-8")
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    assert store.ingest_file(source, [allowed]) == 1
