"""Small local Ollama client implemented with the Python standard library."""
from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: int = 90) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def list_models(self) -> list[str]:
        request = Request(
            self.base_url + "/api/tags",
            headers={"Accept": "application/json"},
        )
        try:
            with urlopen(request, timeout=4) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (OSError, URLError, HTTPError, json.JSONDecodeError) as exc:
            raise OllamaError(f"Ollama недоступна: {exc}") from exc

        return sorted(
            item.get("name", "")
            for item in payload.get("models", [])
            if item.get("name")
        )

    def chat_json(
        self,
        model: str,
        system: str,
        user_payload: dict[str, Any],
    ) -> dict[str, Any]:
        body = json.dumps({
            "model": model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": json.dumps(user_payload, ensure_ascii=False),
                },
            ],
            "options": {"temperature": 0.2},
        }).encode("utf-8")

        request = Request(
            self.base_url + "/api/chat",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
            content = result.get("message", {}).get("content", "")
            parsed = json.loads(content)
        except (OSError, URLError, HTTPError, json.JSONDecodeError, AttributeError) as exc:
            raise OllamaError(f"Ошибка ответа Ollama: {exc}") from exc

        if not isinstance(parsed, dict):
            raise OllamaError("Модель вернула JSON не в виде объекта.")
        return parsed
