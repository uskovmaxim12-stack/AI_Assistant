"""Deterministic deny-by-default policy gate."""
import os
from pathlib import Path
from typing import Iterable
from .models import ActionRequest, Decision, PolicyDecision, RiskLevel

PROTECTED_NAMES = {"windows", "program files", "program files (x86)", "programdata", "$recycle.bin", "system volume information"}

def _canonical(path: str) -> Path:
    return Path(os.path.abspath(os.path.expandvars(os.path.expanduser(path)))).resolve(strict=False)

def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False

class SafetyController:
    """Only explicitly configured read-only operations and roots are allowed."""
    def __init__(self, allowed_read_roots: Iterable[str | Path] = (), denied_roots: Iterable[str | Path] = (), allowed_operations: Iterable[str] = ("list_dir", "read_text")):
        self.allowed_read_roots = tuple(_canonical(str(p)) for p in allowed_read_roots)
        self.denied_roots = tuple(_canonical(str(p)) for p in denied_roots)
        self.allowed_operations = frozenset(allowed_operations)

    def evaluate(self, request: ActionRequest) -> PolicyDecision:
        if request.tool == "windows":
            if request.operation == "list_windows" and request.target is None:
                return PolicyDecision(Decision.ALLOW, "Read-only visible-window enumeration is allowlisted.", RiskLevel.READ_ONLY)
            return self._deny("Unknown or invalid Windows inspection operation.")
        if request.tool != "filesystem":
            return self._deny("Unknown tool: deny by default.")
        if request.operation not in self.allowed_operations:
            return self._deny("Operation is not in the read-only allowlist.")
        if not request.target:
            return self._deny("A target path is required.")
        try:
            target = _canonical(request.target)
        except (OSError, RuntimeError, ValueError):
            return self._deny("Target path could not be normalized.")
        if any(part.casefold() in PROTECTED_NAMES for part in target.parts):
            return self._deny("Target is inside a protected system location.")
        if any(_within(target, root) for root in self.denied_roots):
            return self._deny("Target is inside an explicitly denied location.")
        if not any(_within(target, root) for root in self.allowed_read_roots):
            return self._deny("Target is outside all explicitly allowed read roots.")
        return PolicyDecision(Decision.ALLOW, "Read-only operation is allowlisted and target is within an allowed root.", RiskLevel.READ_ONLY, str(target))

    @staticmethod
    def _deny(reason: str) -> PolicyDecision:
        return PolicyDecision(Decision.DENY, reason, RiskLevel.PRIVILEGED)
