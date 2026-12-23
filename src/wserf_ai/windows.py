"""Read-only Windows desktop inspection. No input injection or window control."""
from __future__ import annotations

import os
from typing import Any

from .models import ToolResult


class WindowsInspector:
    def list_windows(self) -> ToolResult:
        if os.name != "nt":
            return ToolResult(False, "Window inspection is available only on Windows.")
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.WinDLL("user32", use_last_error=True)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            enum_callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            windows: list[dict[str, Any]] = []

            def collect(hwnd, _):
                if not user32.IsWindowVisible(hwnd):
                    return True
                length = user32.GetWindowTextLengthW(hwnd)
                if length <= 0:
                    return True
                buffer = ctypes.create_unicode_buffer(min(length + 1, 2048))
                user32.GetWindowTextW(hwnd, buffer, len(buffer))
                if not buffer.value.strip():
                    return True
                process_id = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
                windows.append({
                    "handle": int(hwnd),
                    "title": buffer.value,
                    "process_id": int(process_id.value),
                })
                return len(windows) < 100

            callback = enum_callback(collect)
            user32.EnumWindows(callback, 0)
            return ToolResult(True, "Visible top-level windows inspected.", {"windows": windows})
        except (OSError, AttributeError, TypeError) as exc:
            return ToolResult(False, "Windows inspection failed: " + type(exc).__name__ + ".")
