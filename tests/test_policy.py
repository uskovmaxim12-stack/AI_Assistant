from wserf_ai.models import ActionRequest, Decision
from wserf_ai.policy import SafetyController

def test_allows_list_inside_allowed_root(tmp_path):
    assert SafetyController([tmp_path]).evaluate(ActionRequest("filesystem", "list_dir", str(tmp_path))).decision is Decision.ALLOW

def test_denies_unknown_tool(tmp_path):
    assert SafetyController([tmp_path]).evaluate(ActionRequest("powershell", "run", str(tmp_path))).decision is Decision.DENY

def test_denies_write_operation(tmp_path):
    assert SafetyController([tmp_path]).evaluate(ActionRequest("filesystem", "delete", str(tmp_path / "x"))).decision is Decision.DENY

def test_denies_outside_root(tmp_path):
    allowed, other = tmp_path / "allowed", tmp_path / "other"
    allowed.mkdir()
    other.mkdir()
    assert SafetyController([allowed]).evaluate(ActionRequest("filesystem", "list_dir", str(other))).decision is Decision.DENY

def test_denies_protected_windows_directory(tmp_path):
    assert SafetyController([tmp_path]).evaluate(ActionRequest("filesystem", "read_text", str(tmp_path / "Windows" / "win.ini"))).decision is Decision.DENY

def test_denies_missing_target(tmp_path):
    assert SafetyController([tmp_path]).evaluate(ActionRequest("filesystem", "list_dir", None)).decision is Decision.DENY

def test_allows_only_window_listing():
    policy = SafetyController()
    request = ActionRequest("windows", "list_windows", None)
    assert policy.evaluate(request).decision is Decision.ALLOW

def test_denies_window_control():
    policy = SafetyController()
    request = ActionRequest("windows", "click", None)
    assert policy.evaluate(request).decision is Decision.DENY
