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
            enum_callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            user32.IsWindowVisible.argtypes = [wintypes.HWND]
            user32.IsWindowVisible.restype = wintypes.BOOL
            user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
            user32.GetWindowTextLengthW.restype = ctypes.c_int
            user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
            user32.GetWindowTextW.restype = ctypes.c_int
            user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            user32.GetWindowThreadProcessId.restype = wintypes.DWORD
            user32.EnumWindows.argtypes = [enum_callback, wintypes.LPARAM]
            user32.EnumWindows.restype = wintypes.BOOL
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
                    "title": buffer.value[:250],
                    "process_id": int(process_id.value),
                })
                return len(windows) < 60

            callback = enum_callback(collect)
            if not user32.EnumWindows(callback, 0):
                raise OSError(ctypes.get_last_error(), "EnumWindows failed")
            return ToolResult(True, "Visible top-level windows inspected.", {"windows": windows})
        except (OSError, AttributeError, TypeError) as exc:
            return ToolResult(False, "Windows inspection failed: " + type(exc).__name__ + ".")
