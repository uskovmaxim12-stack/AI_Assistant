import os
import pytest
from wserf_ai.windows import WindowsInspector

@pytest.mark.skipif(os.name == "nt", reason="Non-Windows behavior only")
def test_window_inspection_is_platform_guarded():
    result = WindowsInspector().list_windows()
    assert not result.ok
    assert "only on Windows" in result.message
