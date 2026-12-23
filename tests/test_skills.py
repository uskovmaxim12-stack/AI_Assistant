import pytest
from wserf_ai.skills import SkillValidationError, validate_manifest

def manifest():
    return {"id": "filesystem_reader", "name": "Filesystem Reader", "version": "1.0.0", "description": "Read-only", "capabilities": ["filesystem.read_text"], "entrypoint": "declarative"}

def test_valid_manifest():
    assert validate_manifest(manifest())["id"] == "filesystem_reader"

def test_rejects_executable_entrypoint():
    data = manifest()
    data["entrypoint"] = "python:main"
    with pytest.raises(SkillValidationError):
        validate_manifest(data)

def test_rejects_unknown_capability():
    data = manifest()
    data["capabilities"] = ["filesystem.delete"]
    with pytest.raises(SkillValidationError):
        validate_manifest(data)
