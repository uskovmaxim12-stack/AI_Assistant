"""Policy-gated read-only filesystem executor."""
from pathlib import Path
from .audit import AuditLog
from .models import ActionRequest, Decision, ToolResult
from .policy import SafetyController
from .windows import WindowsInspector

class ToolExecutor:
    def __init__(self, policy: SafetyController, audit: AuditLog):
        self.policy = policy
        self.audit = audit

    def execute(self, request: ActionRequest) -> ToolResult:
        decision = self.policy.evaluate(request)
        self.audit.write("policy_decision", tool=request.tool, operation=request.operation, target=request.target, decision=decision.decision.value, reason=decision.reason, risk=decision.risk.value)
        if decision.decision is not Decision.ALLOW:
            return ToolResult(False, "Blocked by safety policy: " + decision.reason)
        if request.tool == "windows":
            result = WindowsInspector().list_windows()
            self.audit.write("tool_result", tool=request.tool, operation=request.operation, ok=result.ok, message=result.message)
            return result

        target = Path(decision.normalized_target or "")
        try:
            if request.operation == "list_dir":
                if not target.is_dir():
                    return ToolResult(False, "Target is not a directory.")
                entries = [{"name": p.name[:180], "type": "directory" if p.is_dir() else "file"} for p in sorted(target.iterdir(), key=lambda p: p.name.casefold())[:100]]
                result = ToolResult(True, "Directory listed.", {"entries": entries})
            elif request.operation == "read_text":
                if not target.is_file():
                    return ToolResult(False, "Target is not a file.")
                if target.stat().st_size > 1_000_000:
                    return ToolResult(False, "File exceeds the 1 MB read limit.")
                result = ToolResult(True, "Text file read.", {"content": target.read_text(encoding="utf-8")})
            else:
                result = ToolResult(False, "Unsupported operation.")
        except (OSError, UnicodeError) as exc:
            result = ToolResult(False, "Filesystem operation failed: " + type(exc).__name__ + ".")
        self.audit.write("tool_result", tool=request.tool, operation=request.operation, target=str(target), ok=result.ok, message=result.message)
        return result
