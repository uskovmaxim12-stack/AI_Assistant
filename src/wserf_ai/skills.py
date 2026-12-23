"""Declarative skill manifest validation and registry. No skill code is executed."""
from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path
from typing import Any

SKILL_ID = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
ALLOWED_CAPABILITIES = {
    "filesystem.list_dir",
    "filesystem.read_text",
    "windows.list_windows",
}


class SkillValidationError(ValueError):
    pass


def validate_manifest(data: dict[str, Any]) -> dict[str, Any]:
    required = {"id", "name", "version", "description", "capabilities", "entrypoint"}
    missing = required - data.keys()
    if missing:
        raise SkillValidationError("Missing fields: " + ", ".join(sorted(missing)))
    if not isinstance(data["id"], str) or not SKILL_ID.fullmatch(data["id"]):
        raise SkillValidationError("Invalid skill id.")
    if not isinstance(data["name"], str) or not data["name"].strip():
        raise SkillValidationError("Skill name must be a non-empty string.")
    if not isinstance(data["description"], str) or not data["description"].strip():
        raise SkillValidationError("Skill description must be a non-empty string.")
    if not isinstance(data["version"], str) or not re.fullmatch(r"\d+\.\d+\.\d+", data["version"]):
        raise SkillValidationError("Version must use MAJOR.MINOR.PATCH.")
    if not isinstance(data["capabilities"], list) or not all(isinstance(item, str) for item in data["capabilities"]):
        raise SkillValidationError("capabilities must be a list of strings.")
    if len(set(data["capabilities"])) != len(data["capabilities"]):
        raise SkillValidationError("Duplicate capabilities are not allowed.")
    unknown = set(data["capabilities"]) - ALLOWED_CAPABILITIES
    if unknown:
        raise SkillValidationError("Unknown capabilities: " + ", ".join(sorted(unknown)))
    if data["entrypoint"] != "declarative":
        raise SkillValidationError("Executable skill entrypoints are disabled.")
    return data


def load_manifest(path: str | Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SkillValidationError("Manifest cannot be read as valid JSON.") from exc
    if not isinstance(data, dict):
        raise SkillValidationError("Manifest root must be an object.")
    return validate_manifest(data)


class SkillRegistry:
    """Read-only registry of packaged declarative skills."""

    def list_builtin(self) -> list[dict[str, Any]]:
        directory = files("wserf_ai").joinpath("builtin_skills")
        skills = []
        seen = set()
        for resource in sorted(directory.iterdir(), key=lambda item: item.name):
            if not resource.name.casefold().endswith(".json"):
                continue
            try:
                data = json.loads(resource.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SkillValidationError(f"Invalid built-in manifest: {resource.name}") from exc
            if not isinstance(data, dict):
                raise SkillValidationError(f"Invalid built-in manifest: {resource.name}")
            manifest = validate_manifest(data)
            if manifest["id"] in seen:
                raise SkillValidationError("Duplicate built-in skill id: " + manifest["id"])
            seen.add(manifest["id"])
            skills.append(manifest)
        return skills
