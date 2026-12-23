import json

from wserf_ai.agent import AgentRuntime
from wserf_ai.audit import AuditLog
from wserf_ai.executor import ToolExecutor
from wserf_ai.policy import SafetyController


class FakeClient:
    def __init__(self, replies):
        self.replies = iter(replies)

    def chat(self, messages):
        return next(self.replies)


def test_model_tool_request_is_still_checked_by_policy(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    raw_call = json.dumps({
        "type": "tool_call",
        "tool": "filesystem",
        "operation": "list_dir",
        "target": str(outside),
    })
    client = FakeClient([raw_call, json.dumps({"type": "message", "content": "Доступ запрещён."})])
    executor = ToolExecutor(SafetyController([tmp_path / "allowed"]), AuditLog(tmp_path / "audit.jsonl"))
    runtime = AgentRuntime(client=client, executor=executor)
    answer = runtime.respond("Покажи эту папку")
    assert answer == "Доступ запрещён."


def test_model_cannot_request_shell_tool(tmp_path):
    raw = json.dumps({"type": "tool_call", "tool": "powershell", "operation": "run", "target": "whoami"})
    runtime = AgentRuntime(client=FakeClient([raw]))
    answer = runtime.respond("Выполни команду")
    assert answer == "Запрошенный инструмент или операция не поддерживаются."
