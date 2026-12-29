"""Local-only HTTP API for the company-neutral procurement workspace."""
from __future__ import annotations

import copy
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4
from urllib.parse import urlparse

from .engine import ProductionEngine
from .ollama import AgentResponseError, OllamaError
from .workspace import WorkspaceStore, import_csv


STORE = WorkspaceStore()
ENGINE = ProductionEngine(workspace_store=STORE)
WEB_ROOT = Path(__file__).with_name("web")
RUNS: dict[str, dict] = {}
RUNS_LOCK = Lock()


def _start_agent_run(payload: dict) -> dict:
    available = ENGINE.ollama.list_models()
    if not available:
        raise OllamaError("В Ollama не установлены модели. Запуск агентов невозможен.")
    requested_models = payload.get("models")
    requested_model = payload.get("model")
    if requested_models is not None and not isinstance(requested_models, dict):
        raise ValueError("Поле models должно содержать отдельную модель для каждого агента.")
    if requested_model is not None and not isinstance(requested_model, str):
        raise ValueError("Поле model должно быть строкой.")

    run_id = str(uuid4())
    with RUNS_LOCK:
        for previous in RUNS.values():
            if previous.get("status") == "running":
                raise RuntimeError("Агенты уже выполняют другую задачу.")
        RUNS[run_id] = {
            "run_id": run_id,
            "status": "running",
            "round": 0,
            "agents": {
                "analyst": {"name": "Аналитик", "status": "waiting", "task": "Ожидает запуска", "calls": 0},
                "procurement": {"name": "Снабженец", "status": "waiting", "task": "Ожидает отчёт аналитика", "calls": 0},
                "coordinator": {"name": "Координатор", "status": "waiting", "task": "Ожидает проект закупки", "calls": 0},
            },
            "messages": [],
            "result": None,
            "error": None,
        }

    def report(progress: dict) -> None:
        with RUNS_LOCK:
            if run_id in RUNS:
                RUNS[run_id].update(progress)

    def work() -> None:
        try:
            result = ENGINE.run(
                requested_models if requested_models is not None else requested_model,
                progress_callback=report,
                run_id=run_id,
            )
            with RUNS_LOCK:
                RUNS[run_id].update({
                    "status": "completed",
                    "result": result,
                    "agents": result.get("agent_monitor", RUNS[run_id]["agents"]),
                    "messages": result.get("messages", []),
                })
        except Exception as exc:
            with RUNS_LOCK:
                RUNS[run_id].update({
                    "status": "error",
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                })

    Thread(target=work, name=f"agent-run-{run_id[:8]}", daemon=True).start()
    return {"run_id": run_id, "status": "running"}


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "ProductionAgents/0.2"

    def _send(self, status: int, payload: bytes, content_type: str, extra_headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; connect-src 'self'; "
            "img-src 'self' data:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
        )
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, status: int, data: dict) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send(status, payload, "application/json; charset=utf-8")

    def _check_local_mutation(self) -> None:
        """Reject cross-origin and non-loopback mutations to the localhost service."""
        port = self.server.server_address[1]
        host = (self.headers.get("Host") or "").lower()
        allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if host not in allowed_hosts:
            raise PermissionError("Запрос отклонён: сервер принимает изменения только с localhost.")
        origin = self.headers.get("Origin")
        if origin:
            parsed = urlparse(origin)
            if parsed.scheme != "http" or parsed.netloc.lower() != host:
                raise PermissionError("Запрос отклонён: недопустимый источник.")
        if self.headers.get("Sec-Fetch-Site", "").lower() == "cross-site":
            raise PermissionError("Запрос отклонён: межсайтовые изменения запрещены.")

    def _read_json(self) -> dict:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise ValueError("Ожидается Content-Type: application/json.")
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
        if path.startswith("/api/runs/"):
            run_id = path.rsplit("/", 1)[-1]
            with RUNS_LOCK:
                current = RUNS.get(run_id)
                snapshot = copy.deepcopy(current) if current else None
            if snapshot is None:
                self._json(404, {"error": "Запуск не найден."})
            else:
                self._json(200, snapshot)
            return
        self._json(404, {"error": "Маршрут не найден."})

    def do_PUT(self) -> None:
        try:
            self._check_local_mutation()
            path = urlparse(self.path).path
            if path != "/api/workspace":
                self._json(404, {"error": "Маршрут не найден."})
                return
            workspace = ENGINE.save_workspace(self._read_json())
            self._json(200, {"saved": True, "workspace": workspace})
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc), "code": "INVALID_INPUT"})
        except PermissionError as exc:
            self._json(403, {"error": str(exc), "code": "REQUEST_FORBIDDEN"})
        except Exception as exc:
            self._json(500, {"error": f"Не удалось сохранить данные: {exc}"})

    def do_POST(self) -> None:
        try:
            self._check_local_mutation()
            payload = self._read_json()
            path = urlparse(self.path).path
            if path == "/api/run":
                job = _start_agent_run(payload)
                self._json(202, job)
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
        except RuntimeError as exc:
            self._json(409, {"error": str(exc), "code": "RUN_ALREADY_ACTIVE"})
        except OllamaError as exc:
            self._json(503, {"error": str(exc), "code": "OLLAMA_REQUIRED"})
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc), "code": "INVALID_INPUT"})
        except PermissionError as exc:
            self._json(403, {"error": str(exc), "code": "REQUEST_FORBIDDEN"})
        except Exception as exc:
            self._json(500, {"error": f"Внутренняя ошибка: {exc}"})

    def log_message(self, fmt: str, *args: object) -> None:
        print("[Production Agents] " + fmt % args)


def main() -> None:
    host = os.environ.get("PRODUCTION_AGENTS_HOST", "127.0.0.1")
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("Production Agents разрешено запускать только на loopback-интерфейсе.")
    port = int(os.environ.get("PRODUCTION_AGENTS_PORT", "8765"))
    if not 1 <= port <= 65535:
        raise ValueError("Порт должен быть в диапазоне 1–65535.")
    server = ThreadingHTTPServer((host, port), RequestHandler)
    server.daemon_threads = True
    print("Production Agents запущен.")
    print(f"Откройте http://{host}:{port}")
    print("Рабочие данные хранятся локально в профиле пользователя.")
    print("Сервер доступен только на этом компьютере. Для остановки нажмите Ctrl+C.")
    try:
        if os.environ.get("PRODUCTION_AGENTS_OPEN_BROWSER", "1") != "0":
            webbrowser.open(f"http://{host}:{port}")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nЗавершение работы.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
