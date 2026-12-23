"""Local-only Ollama chat adapter using the Python standard library."""
import json
import os
from urllib.error import URLError, HTTPError
from urllib.request import Request, build_opener, ProxyHandler
from urllib.parse import urlsplit

class ModelConnectionError(RuntimeError):
    pass

class OllamaClient:
    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: int = 120):
        self.base_url = (base_url or os.environ.get("WSERF_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.model = model or os.environ.get("WSERF_MODEL", "qwen2.5:3b-instruct")
        parsed = urlsplit(self.base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.username or parsed.password:
            raise ValueError("Only an unauthenticated loopback HTTP Ollama endpoint is permitted.")
        self.timeout = timeout
        self._opener = build_opener(ProxyHandler({}))

    def chat(self, messages: list[dict[str, str]]) -> str:
        payload = json.dumps({"model": self.model, "messages": messages, "stream": False, "format": "json"}).encode("utf-8")
        request = Request(self.base_url + "/api/chat", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (URLError, HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise ModelConnectionError("Cannot reach local Ollama or parse its response.") from exc
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ModelConnectionError("Ollama response has an unexpected format.") from exc
        if not isinstance(content, str):
            raise ModelConnectionError("Model returned non-text content.")
        return content

    def is_available(self) -> bool:
        request = Request(self.base_url + "/api/tags", method="GET")
        try:
            with self._opener.open(request, timeout=5) as response:
                return response.status == 200
        except (URLError, HTTPError, TimeoutError, OSError):
            return False
