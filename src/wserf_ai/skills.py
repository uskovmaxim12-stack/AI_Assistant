"""Declarative skill manifest validation. Executable skills are not enabled."""
import json
import re
from pathlib import Path

SKILL_ID = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
ALLOWED_CAPABILITIES = {"filesystem.list_dir", "filesystem.read_text", "app.inspect"}

class SkillValidationError(ValueError):
    pass

def validate_manifest(data: dict) -> dict:
    required = {"id", "name", "version", "description", "capabilities", "entrypoint"}
    missing = required - data.keys()
    if missing:
        raise SkillValidationError("Missing fields: " + ", ".join(sorted(missing)))
    if not isinstance(data["id"], str) or not SKILL_ID.fullmatch(data["id"]):
        raise SkillValidationError("Invalid skill id.")
    if not isinstance(data["version"], str) or not re.fullmatch(r"\d+\.\d+\.\d+", data["version"]):
        raise SkillValidationError("Version must use MAJOR.MINOR.PATCH.")
    if not isinstance(data["capabilities"], list):
        raise SkillValidationError("capabilities must be a list.")
    unknown = set(data["capabilities"]) - ALLOWED_CAPABILITIES
    if unknown:
        raise SkillValidationError("Unknown capabilities: " + ", ".join(sorted(unknown)))
    if data["entrypoint"] != "declarative":
        raise SkillValidationError("Executable skill entrypoints are disabled.")
    return data

def load_manifest(path: str | Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SkillValidationError("Manifest cannot be read as valid JSON.") from exc
    if not isinstance(data, dict):
        raise SkillValidationError("Manifest root must be an object.")
    return validate_manifest(data)
