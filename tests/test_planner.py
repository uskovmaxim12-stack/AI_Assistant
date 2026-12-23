import json
from wserf_ai.planner import parse_planner_output

def test_parses_valid_message():
    result = parse_planner_output(json.dumps({"type": "message", "content": "Привет"}))
    assert result.kind == "message" and result.content == "Привет"

def test_parses_allowlisted_read_tool_request():
    raw = json.dumps({"type": "tool_call", "tool": "filesystem", "operation": "list_dir", "target": "C:/Users/Example/Documents"})
    result = parse_planner_output(raw)
    assert result.kind == "tool_call"
    assert result.tool_call.operation == "list_dir"

def test_rejects_arbitrary_shell_tool():
    raw = json.dumps({"type": "tool_call", "tool": "powershell", "operation": "run", "target": "whoami"})
    assert parse_planner_output(raw).kind == "message"

def test_rejects_extra_fields():
    raw = json.dumps({"type": "tool_call", "tool": "filesystem", "operation": "read_text", "target": "x", "admin": True})
    assert "некорректный" in parse_planner_output(raw).content.casefold()

def test_plain_text_is_not_executed():
    assert parse_planner_output("delete all files").kind == "message"

def test_parses_read_only_window_inspection():
    raw = json.dumps({"type": "tool_call", "tool": "windows", "operation": "list_windows", "target": None})
    result = parse_planner_output(raw)
    assert result.kind == "tool_call"
    assert result.tool_call.tool == "windows"
