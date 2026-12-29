"""Small local Ollama client implemented with the Python standard library."""
from __future__ import annotations

import json
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    """Ollama connection or inference transport failure."""


class AgentResponseError(OllamaError):
    """The model answered, but its structured decision was incomplete or invalid."""


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: int = 180) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.last_call_ms = 0
        self.last_error: str | None = None

    def list_models(self) -> list[str]:
        request = Request(self.base_url + "/api/tags", headers={"Accept": "application/json"})
        try:
            with urlopen(request, timeout=4) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (OSError, URLError, HTTPError, json.JSONDecodeError) as exc:
            raise OllamaError(f"Ollama недоступна: {exc}") from exc
        return sorted(item.get("name", "") for item in payload.get("models", []) if item.get("name"))

    def chat_json(
        self,
        model: str,
        system: str,
        user_payload: dict[str, Any],
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        self.last_call_ms = 0
        self.last_error = None
        body = json.dumps({
            "model": model,
            "stream": False,
            "format": "json",
            "messages": (
                [{"role": "system", "content": system}]
                + [
                    item for item in (history or [])[-16:]
                    if isinstance(item, dict)
                    and item.get("role") in {"user", "assistant"}
                    and isinstance(item.get("content"), str)
                ]
                + [{"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)}]
            ),
            "options": {"temperature": 0.2},
        }).encode("utf-8")
        request = Request(
            self.base_url + "/api/chat", data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
            parsed = json.loads(result.get("message", {}).get("content", ""))
            if not isinstance(parsed, dict):
                raise OllamaError("Модель вернула JSON не в виде объекта.")
            return parsed
        except (OSError, URLError, HTTPError, json.JSONDecodeError, AttributeError, OllamaError) as exc:
            self.last_error = str(exc)
            raise OllamaError(f"Ошибка ответа Ollama: {exc}") from exc
        finally:
            self.last_call_ms = round((time.perf_counter() - started) * 1000)
