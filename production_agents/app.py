"""Local-only HTTP API for the company-neutral procurement workspace."""
from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .engine import ProductionEngine
from .ollama import AgentResponseError, OllamaError
from .workspace import WorkspaceStore, import_csv


STORE = WorkspaceStore()
ENGINE = ProductionEngine(workspace_store=STORE)
WEB_ROOT = Path(__file__).with_name("web")


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "ProductionAgents/0.2"

    def _send(self, status: int, payload: bytes, content_type: str, extra_headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, status: int, data: dict) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send(status, payload, "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 1 or length > 2_000_000:
            raise ValueError("Размер запроса должен быть от 1 байта до 2 МБ.")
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
        if path == "/api/workspace":
            try:
                self._json(200, {"workspace": STORE.load()})
            except ValueError as exc:
                self._json(500, {"error": str(exc)})
            return
        if path == "/api/models":
            try:
                models = ENGINE.ollama.list_models()
                self._json(200, {
                    "available": bool(models),
                    "models": models,
                    "error": None if models else "В Ollama пока нет установленных моделей.",
                })
            except OllamaError as exc:
                self._json(200, {"available": False, "models": [], "error": str(exc)})
            return
        if path == "/api/export":
            try:
                payload = json.dumps(STORE.load(), ensure_ascii=False, indent=2).encode("utf-8")
                self._send(
                    200,
                    payload,
                    "application/json; charset=utf-8",
                    {"Content-Disposition": 'attachment; filename="production-workspace.json"'},
                )
            except ValueError as exc:
                self._json(500, {"error": str(exc)})
            return
        if path == "/api/health":
            self._json(200, {
                "status": "ok",
                "service": "Production Agents",
                "storage": "local",
            })
            return
        self._json(404, {"error": "Маршрут не найден."})

    def do_PUT(self) -> None:
        try:
            path = urlparse(self.path).path
            if path != "/api/workspace":
                self._json(404, {"error": "Маршрут не найден."})
                return
            workspace = ENGINE.save_workspace(self._read_json())
            self._json(200, {"saved": True, "workspace": workspace})
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": f"Не удалось сохранить данные: {exc}"})

    def do_POST(self) -> None:
        try:
            payload = self._read_json()
            path = urlparse(self.path).path
            if path == "/api/run":
                result = ENGINE.run(payload.get("model") or None)
                self._json(200, result)
                return
            if path == "/api/import/csv":
                entity = str(payload.get("entity", ""))
                csv_text = payload.get("text")
                if not isinstance(csv_text, str) or not csv_text.strip():
                    raise ValueError("CSV-файл пустой.")
                imported, count = import_csv(STORE.load(), entity, csv_text)
                ENGINE.save_workspace(imported)
                self._json(200, {
                    "saved": True,
                    "imported": count,
                    "entity": entity,
                    "workspace": imported,
                })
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
            self._json(400, {"error": str(exc), "code": "INVALID_INPUT"})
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
    print("Рабочие данные хранятся локально в профиле пользователя.")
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
