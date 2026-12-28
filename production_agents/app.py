"""Local-only HTTP server for the production multi-agent simulator."""
from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .engine import ProductionEngine
from .ollama import AgentResponseError, OllamaError


ENGINE = ProductionEngine()
WEB_ROOT = Path(__file__).with_name("web")


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "ProductionAgents/0.1"

    def _send(self, status: int, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, status: int, data: dict) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send(status, payload, "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 1 or length > 65536:
            raise ValueError("Некорректный размер запроса.")
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(body, dict):
            raise ValueError("Ожидался JSON-объект.")
        return body

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            content = (WEB_ROOT / "index.html").read_bytes()
            self._send(200, content, "text/html; charset=utf-8")
            return
        if path == "/api/state":
            self._json(200, {
                "title": ENGINE.base_scenario["title"],
                "production": ENGINE.base_scenario["production"],
                "materials": ENGINE.base_scenario["materials"],
            })
            return
        if path == "/api/models":
            try:
                models = ENGINE.ollama.list_models()
                available = bool(models)
                self._json(200, {
                    "available": available,
                    "models": models,
                    "error": None if available else "Ollama подключена, но установленных моделей не найдено.",
                })
            except OllamaError as exc:
                self._json(200, {"available": False, "models": [], "error": str(exc)})
            return
        if path == "/api/health":
            self._json(200, {"status": "ok", "service": "Production Agents"})
            return
        self._json(404, {"error": "Маршрут не найден."})

    def do_POST(self) -> None:
        try:
            payload = self._read_json()
            path = urlparse(self.path).path
            if path == "/api/run":
                result = ENGINE.run(
                    payload.get("inputs", {}),
                    payload.get("model") or None,
                )
                self._json(200, result)
                return
            if path == "/api/approve":
                approval = ENGINE.approve(str(payload.get("run_id", "")))
                self._json(200, {"approval": approval, "run": ENGINE.latest_run})
                return
            if path == "/api/feedback":
                result = ENGINE.add_feedback(
                    str(payload.get("run_id", "")),
                    str(payload.get("rating", "")),
                    str(payload.get("comment", "")),
                )
                self._json(200, {"saved": True, "created_at": result["created_at"]})
                return
            self._json(404, {"error": "Маршрут не найден."})
        except AgentResponseError as exc:
            self._json(502, {"error": str(exc), "code": "AGENT_RESPONSE_INVALID"})
        except OllamaError as exc:
            self._json(503, {"error": str(exc), "code": "OLLAMA_REQUIRED"})
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": f"Внутренняя ошибка: {exc}"})

    def log_message(self, fmt: str, *args: object) -> None:
        print("[Production Agents] " + fmt % args)


def main() -> None:
    host = "127.0.0.1"
    port = 8765
    server = ThreadingHTTPServer((host, port), RequestHandler)
    server.daemon_threads = True
    print("Production Agents запущен.")
    print(f"Откройте http://{host}:{port}")
    print("Сервер доступен только на этом компьютере. Для остановки нажмите Ctrl+C.")
    try:
        webbrowser.open(f"http://{host}:{port}")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nЗавершение работы.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
