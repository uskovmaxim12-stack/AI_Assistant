import pytest
from wserf_ai.profile import ProfileStore

def test_profile_is_explicit_and_persistent(tmp_path):
    db = tmp_path / "profile.sqlite3"
    profile = ProfileStore(db)
    profile.set("preferred_language", "Russian")
    assert ProfileStore(db).get_all()[0]["value"] == "Russian"

def test_profile_rejects_secret_keys(tmp_path):
    profile = ProfileStore(tmp_path / "profile.sqlite3")
    with pytest.raises(ValueError):
        profile.set("api_key", "do-not-store")

def test_profile_delete(tmp_path):
    profile = ProfileStore(tmp_path / "profile.sqlite3")
    profile.set("tone", "concise")
    assert profile.delete("tone")
    assert not profile.get_all()

def test_profile_rejects_common_token_values(tmp_path):
    profile = ProfileStore(tmp_path / "profile.sqlite3")
    with pytest.raises(ValueError):
        profile.set("integration", "ghp_abcdefghijklmnopqrstuvwxyz123456")
