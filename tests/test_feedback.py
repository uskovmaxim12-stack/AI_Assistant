import json
import pytest

from wserf_ai.feedback import FeedbackStore


def test_feedback_requires_explicit_consent(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    with pytest.raises(PermissionError):
        store.add("question", "correct answer")


def test_only_approved_feedback_is_exported(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    approved = store.add("What is 2+2?", "4", consent=True)
    store.add("What is 3+3?", "6", consent=True)
    store.review(approved, approve=True)
    output = tmp_path / "staging" / "approved.jsonl"
    assert store.export_approved(output) == 1
    record = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert record["id"] == approved
    assert record["source"] == "explicit_user_feedback"
    assert record["sha256"]


def test_rejects_contact_details_and_secrets(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    with pytest.raises(ValueError):
        store.add("Email me at person@example.com", "Answer", consent=True)
    with pytest.raises(ValueError):
        store.add("Prompt", "ghp_abcdefghijklmnopqrstuvwxyz123456", consent=True)


def test_review_is_one_way_from_pending(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    item = store.add("Prompt", "Correction", consent=True)
    store.review(item, approve=False)
    with pytest.raises(ValueError):
        store.review(item, approve=True)
