from dataclasses import dataclass, field
from enum import Enum
from typing import Any

class RiskLevel(str, Enum):
    READ_ONLY = "read_only"
    REVERSIBLE = "reversible"
    DESTRUCTIVE = "destructive"
    PRIVILEGED = "privileged"

class Decision(str, Enum):
    ALLOW = "allow"
    REQUIRE_CONFIRMATION = "require_confirmation"
    DENY = "deny"

@dataclass(frozen=True)
class ActionRequest:
    tool: str
    operation: str
    target: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    confirmation_token: str | None = None
    request_id: str | None = None

@dataclass(frozen=True)
class PolicyDecision:
    decision: Decision
    reason: str
    risk: RiskLevel
    normalized_target: str | None = None

@dataclass(frozen=True)
class ToolResult:
    ok: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)
