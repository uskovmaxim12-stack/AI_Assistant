import os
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
    answer = runtime.respond("Покажи папку outside")
    assert answer == "Доступ запрещён."


def test_model_cannot_request_shell_tool(tmp_path):
    raw = json.dumps({"type": "tool_call", "tool": "powershell", "operation": "run", "target": "whoami"})
    runtime = AgentRuntime(client=FakeClient([raw]))
    answer = runtime.respond("Выполни команду")
    assert answer == "Запрошенный инструмент или операция не поддерживаются."

def test_allowed_tool_creates_completed_task(tmp_path):
    from wserf_ai.tasks import TaskStore

    document = tmp_path / "note.txt"
    document.write_text("Test note", encoding="utf-8")
    raw_call = json.dumps({
        "type": "tool_call",
        "tool": "filesystem",
        "operation": "read_text",
        "target": str(document),
    })
    client = FakeClient([raw_call, json.dumps({"type": "message", "content": "В файле написано Test note."})])
    tasks = TaskStore(tmp_path / "tasks.sqlite3")
    executor = ToolExecutor(SafetyController([tmp_path]), AuditLog(tmp_path / "audit.jsonl"))
    runtime = AgentRuntime(client=client, executor=executor, tasks=tasks)
    assert "Test note" in runtime.respond("Прочитай файл note.txt")
    assert tasks.recent()[0]["state"] == "completed"

def test_targetless_window_task_is_recorded(tmp_path):
    from wserf_ai.tasks import TaskStore

    raw_call = json.dumps({
        "type": "tool_call",
        "tool": "windows",
        "operation": "list_windows",
        "target": None,
    })
    client = FakeClient([raw_call, json.dumps({"type": "message", "content": "Просмотр окон доступен только на Windows."})])
    tasks = TaskStore(tmp_path / "tasks.sqlite3")
    runtime = AgentRuntime(client=client, executor=ToolExecutor(SafetyController(), AuditLog(tmp_path / "audit.jsonl")), tasks=tasks)
    runtime.respond("Какие окна открыты?")
    assert tasks.recent()[0]["state"] == ("failed" if os.name != "nt" else "completed")

def test_model_cannot_read_unmentioned_file_from_allowed_root(tmp_path):
    from wserf_ai.tasks import TaskStore

    secret = tmp_path / "secret.txt"
    secret.write_text("not requested", encoding="utf-8")
    raw_call = json.dumps({
        "type": "tool_call",
        "tool": "filesystem",
        "operation": "read_text",
        "target": str(secret),
    })
    client = FakeClient([raw_call, json.dumps({"type": "message", "content": "Чтение остановлено."})])
    audit = AuditLog(tmp_path / "audit.jsonl")
    tasks = TaskStore(tmp_path / "tasks.sqlite3")
    runtime = AgentRuntime(
        client=client,
        executor=ToolExecutor(SafetyController([tmp_path]), audit),
        allowed_roots=[str(tmp_path)],
        tasks=tasks,
    )
    runtime.respond("Прочитай файл notes.txt")
    assert tasks.recent()[0]["state"] == "failed"
    events = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "request_scope_denied" in events
