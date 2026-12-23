import json
from wserf_ai.audit import AuditLog
from wserf_ai.executor import ToolExecutor
from wserf_ai.models import ActionRequest
from wserf_ai.policy import SafetyController

def test_reads_utf8_text_and_audits(tmp_path):
    source = tmp_path / "hello.txt"
    source.write_text("Привет, Wserf!", encoding="utf-8")
    executor = ToolExecutor(SafetyController([tmp_path]), AuditLog(tmp_path / "logs" / "audit.jsonl"))
    result = executor.execute(ActionRequest("filesystem", "read_text", str(source)))
    assert result.ok and result.data["content"] == "Привет, Wserf!"
    lines = (tmp_path / "logs" / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["event"] == "policy_decision"
    assert json.loads(lines[1])["event"] == "tool_result"

def test_rejects_large_file(tmp_path):
    source = tmp_path / "large.txt"
    source.write_text("x" * 1_000_001, encoding="utf-8")
    result = ToolExecutor(SafetyController([tmp_path]), AuditLog(tmp_path / "audit.jsonl")).execute(ActionRequest("filesystem", "read_text", str(source)))
    assert not result.ok
