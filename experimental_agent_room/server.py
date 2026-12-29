"""Standalone local room for observing three independent Ollama agents.

This experiment is deliberately separate from production_agents. It has no
preloaded procurement data, does not call external suppliers, and never places
orders. Each agent owns a separate Ollama client and conversation history.
"""
from __future__ import annotations

import copy
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from uuid import uuid4

WEB_ROOT = Path(__file__).with_name("web")
ROLES = ("analyst", "procurement", "coordinator")
ROLE_CONFIG: dict[str, dict[str, str]] = {
    "analyst": {
        "name": "Аналитик",
        "mission": "Разобрать задачу, выявить факты, неизвестные данные, ограничения и риски.",
        "focus": "Проверяй исходные сведения и не делай выводов на основе отсутствующих данных.",
    },
    "procurement": {
        "name": "Снабженец",
        "mission": "Превратить задачу в план снабжения и оценить варианты закупки.",
        "focus": "Сравнивай реальные предложения только тогда, когда они переданы пользователем. Не выдумывай поставщиков, цены, сроки или наличие.",
    },
    "coordinator": {
        "name": "Координатор",
        "mission": "Согласовать работу команды, проверить полноту выводов и подготовить общий результат.",
        "focus": "Ищи противоречия и пробелы, задавай уточняющие вопросы и проверяй, что предложения других агентов подтверждены исходными данными.",
    },
}

COMMON_SYSTEM = """Ты — настоящий автономный ИИ-агент в экспериментальной комнате команды из трёх отдельных агентов.
Ты не калькулятор и не генератор заранее заданного сценария. Сам определяй следующий полезный шаг, используй доступные инструменты, читай сообщения коллег и пересматривай выводы.
У тебя отдельная модельная сессия и отдельная история диалога. Не изображай работу, которой не было.

ОГРАНИЧЕНИЯ:
- Используй только сведения из задачи, контекста, общего рабочего стола и сообщений команды.
- Не выдумывай компании, поставщиков, цены, сроки, остатки, коммерческие предложения и результаты поиска.
- Если данных не хватает, назови конкретно, чего не хватает, и попроси менеджера через инструмент ask_manager.
- Не утверждай, что совершил покупку, связался с поставщиком, открыл сайт или изменил внешние данные: таких инструментов нет.
- Допускается предлагать следующие шаги, но явно обозначай предположения.
- В поле reason_summary дай короткое объяснение решения для наблюдателя, а не скрытую цепочку внутренних рассуждений.

ДОСТУПНЫЕ ИНСТРУМЕНТЫ (выбери ровно один за вызов):
1. send_message: передать сообщение конкретному агенту или всем.
2. record_finding: добавить проверяемое наблюдение, вывод или явно помеченное предположение в общую доску.
3. create_work_item: создать задачу для себя или коллеги.
4. ask_manager: задать менеджеру конкретный вопрос, если без ответа нельзя надёжно продолжить.
5. none: если на этом шаге инструмент не нужен.

На каждом шаге верни JSON-объект строго по схеме:
{
  "status": "continue" | "done" | "blocked",
  "public_update": "Одно-два предложения о текущей работе",
  "reason_summary": "Краткое объяснение принятого решения",
  "plan": ["следующий шаг", "ещё один шаг при необходимости"],
  "action": {"type": "send_message" | "record_finding" | "create_work_item" | "ask_manager" | "none", ...},
  "final_report": "Итог агента, заполни при status=done"
}

Правила работы:
- На первых шагах изучи задачу и сообщи коллегам полезные выводы; не завершайся пустым ответом.
- Учитывай inbox и общую доску. При новых данных пересматривай прежнюю оценку.
- Если нужно согласование, адресуй сообщение нужному агенту, а не просто описывай его в тексте.
- Не повторяй одно и то же действие без причины.
- Заверши работу статусом done, когда выполнил свою роль или когда дальнейший шаг невозможен без менеджера. В последнем случае сначала используй ask_manager и верни blocked.
"""


class OllamaError(RuntimeError):
    """Ollama is unavailable or returned an unusable response."""


class OllamaClient:
    """Small standard-library client. One instance is created for each agent."""

    def __init__(self, base_url: str | None = None, timeout: int = 180) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.timeout = timeout
        self.last_call_ms = 0
        self.last_raw = ""

    def _json_request(self, path: str, payload: dict[str, Any] | None = None, timeout: int = 8) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        request = Request(
            self.base_url + path,
            data=data,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            method="POST" if payload is not None else "GET",
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                value = json.loads(response.read().decode("utf-8"))
        except (OSError, URLError, HTTPError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaError(f"Ollama: {exc}") from exc
        if not isinstance(value, dict):
            raise OllamaError("Ollama вернула ответ не в формате JSON-объекта.")
        return value

    def list_models(self) -> list[str]:
        payload = self._json_request("/api/tags")
        return sorted(
            row.get("name", "")
            for row in payload.get("models", [])
            if isinstance(row, dict) and isinstance(row.get("name"), str) and row.get("name")
        )

    def chat_json(
        self,
        model: str,
        system: str,
        user_payload: dict[str, Any],
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        messages = [{"role": "system", "content": system}]
        messages.extend(
            item for item in (history or [])[-16:]
            if isinstance(item, dict)
            and item.get("role") in {"user", "assistant"}
            and isinstance(item.get("content"), str)
        )
        messages.append({"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)})
        started = time.perf_counter()
        self.last_raw = ""
        try:
            response = self._json_request(
                "/api/chat",
                {"model": model, "stream": False, "format": "json", "messages": messages,
                 "options": {"temperature": 0.25}},
                timeout=self.timeout,
            )
            raw = response.get("message", {}).get("content", "")
            if not isinstance(raw, str) or not raw.strip():
                raise OllamaError("Модель вернула пустой ответ.")
            self.last_raw = raw
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise OllamaError("Модель вернула JSON не в виде объекта.")
            return result
        except (json.JSONDecodeError, AttributeError, TypeError) as exc:
            raise OllamaError(f"Ответ модели не соответствует JSON: {exc}") from exc
        finally:
            self.last_call_ms = round((time.perf_counter() - started) * 1000)


class MessageBus:
    def __init__(self, on_message: Callable[[dict[str, Any]], None] | None = None) -> None:
        self._messages: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self._on_message = on_message

    def send(self, sender: str, recipient: str, subject: str, content: str, round_number: int) -> dict[str, Any]:
        message = {
            "id": str(uuid4()), "sender": sender, "recipient": recipient,
            "subject": subject.strip()[:160], "content": content.strip()[:3000],
            "round": round_number, "created_at": _now(),
        }
        with self._lock:
            self._messages.append(message)
        if self._on_message:
            self._on_message(copy.deepcopy(message))
        return message

    def inbox(self, agent: str) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy([
                item for item in self._messages
                if item["recipient"] in {agent, "all"}
            ])

    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._messages)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SharedBoard:
    def __init__(self, on_change: Callable[[str, dict[str, Any]], None] | None = None) -> None:
        self.findings: list[dict[str, Any]] = []
        self.work_items: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self._on_change = on_change

    def add_finding(self, author: str, action: dict[str, Any], round_number: int) -> dict[str, Any]:
        record = {
            "id": str(uuid4()), "author": author,
            "title": action["title"].strip()[:180],
            "details": action["details"].strip()[:3000],
            "confidence": action["confidence"], "source": action["source"],
            "round": round_number, "created_at": _now(),
        }
        with self._lock:
            self.findings.append(record)
        if self._on_change:
            self._on_change("finding", copy.deepcopy(record))
        return record

    def add_work_item(self, author: str, action: dict[str, Any], round_number: int) -> dict[str, Any]:
        item = {
            "id": str(uuid4()), "created_by": author,
            "assigned_to": action["assigned_to"],
            "title": action["title"].strip()[:180],
            "description": action["description"].strip()[:2000],
            "status": "open", "round": round_number, "created_at": _now(),
        }
        with self._lock:
            self.work_items.append(item)
        if self._on_change:
            self._on_change("work_item", copy.deepcopy(item))
        return item

    def snapshot(self) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            return {"findings": copy.deepcopy(self.findings), "work_items": copy.deepcopy(self.work_items)}


class AgentActionError(ValueError):
    pass


class RoomTools:
    """Executes the small, explicit toolset available inside the test room."""

    def __init__(self, bus: MessageBus, board: SharedBoard, questions: list[dict[str, Any]], lock: threading.RLock,
                 reporter: Callable[..., None]) -> None:
        self.bus = bus
        self.board = board
        self.questions = questions
        self.lock = lock
        self.reporter = reporter

    @staticmethod
    def _required_text(action: dict[str, Any], field: str, limit: int) -> str:
        value = action.get(field)
        if not isinstance(value, str) or not value.strip():
            raise AgentActionError(f"Для инструмента не заполнено поле {field}.")
        return value.strip()[:limit]

    def execute(self, agent: str, action: dict[str, Any], round_number: int) -> dict[str, Any]:
        if not isinstance(action, dict):
            raise AgentActionError("Ответ модели: action должен быть объектом.")
        kind = action.get("type")
        if kind == "none":
            result = {"type": "none", "result": "На этом шаге инструмент не вызывался."}
        elif kind == "send_message":
            recipient = action.get("to")
            if recipient not in {*ROLES, "all"} or recipient == agent:
                raise AgentActionError("Недопустимый адресат сообщения.")
            subject = self._required_text(action, "subject", 160)
            content = self._required_text(action, "content", 3000)
            message = self.bus.send(agent, recipient, subject, content, round_number)
            result = {"type": kind, "message_id": message["id"], "to": recipient, "subject": subject}
        elif kind == "record_finding":
            title = self._required_text(action, "title", 180)
            details = self._required_text(action, "details", 3000)
            confidence = action.get("confidence", "medium")
            source = action.get("source", "agent_inference")
            if confidence not in {"high", "medium", "low"}:
                raise AgentActionError("confidence должен быть high, medium или low.")
            if source not in {"provided_task", "provided_context", "agent_inference"}:
                raise AgentActionError("Неизвестный тип источника наблюдения.")
            finding = self.board.add_finding(agent, {
                "title": title, "details": details, "confidence": confidence, "source": source,
            }, round_number)
            result = {"type": kind, "finding_id": finding["id"], "title": title}
        elif kind == "create_work_item":
            assigned_to = action.get("assigned_to")
            if assigned_to not in {*ROLES, "all"}:
                raise AgentActionError("Задача должна быть назначена одному из агентов или всей команде.")
            title = self._required_text(action, "title", 180)
            description = self._required_text(action, "description", 2000)
            item = self.board.add_work_item(agent, {
                "assigned_to": assigned_to, "title": title, "description": description,
            }, round_number)
            result = {"type": kind, "work_item_id": item["id"], "assigned_to": assigned_to}
        elif kind == "ask_manager":
            question = self._required_text(action, "question", 1500)
            record = {"id": str(uuid4()), "agent": agent, "question": question,
                      "round": round_number, "created_at": _now(), "answered": False, "answer": ""}
            with self.lock:
                self.questions.append(record)
            message = self.bus.send(agent, "manager", "Нужен ответ менеджера", question, round_number)
            result = {"type": kind, "question_id": record["id"], "message_id": message["id"]}
        else:
            raise AgentActionError(f"Модель запросила неизвестный инструмент: {kind!r}.")
        self.reporter(agent, "tool_result", "Инструмент выполнен: " + str(kind), result)
        return result


class AgentSession:
    """One autonomous agent, with its own client, selected model and private history."""

    def __init__(self, role: str, model: str, client: OllamaClient, tools: RoomTools,
                 reporter: Callable[..., None]) -> None:
        if role not in ROLE_CONFIG:
            raise ValueError(f"Неизвестная роль: {role}")
        self.role = role
        self.model = model
        self.client = client
        self.tools = tools
        self.reporter = reporter
        self.history: list[dict[str, str]] = []
        self.calls = 0
        self.steps = 0
        self.final_report = ""

    def step(self, task: str, context: str, round_number: int,
             team_status: dict[str, Any], board_snapshot: dict[str, Any],
             inbox: list[dict[str, Any]], max_steps: int) -> dict[str, Any]:
        config = ROLE_CONFIG[self.role]
        payload = {
            "task_from_manager": task,
            "additional_context_from_manager": context,
            "agent": {"id": self.role, "name": config["name"],
                      "mission": config["mission"], "special_focus": config["focus"]},
            "round": round_number,
            "max_steps": max_steps,
            "team_status": team_status,
            "inbox": inbox,
            "shared_board": board_snapshot,
            "own_work_items": [item for item in board_snapshot["work_items"]
                               if item["assigned_to"] in {self.role, "all"}],
            "available_actions": [
                {"type": "send_message", "fields": {"to": [*ROLES, "all"], "subject": "string", "content": "string"}},
                {"type": "record_finding", "fields": {"title": "string", "details": "string", "confidence": ["high", "medium", "low"], "source": ["provided_task", "provided_context", "agent_inference"]}},
                {"type": "create_work_item", "fields": {"assigned_to": [*ROLES, "all"], "title": "string", "description": "string"}},
                {"type": "ask_manager", "fields": {"question": "string"}},
                {"type": "none"},
            ],
            "instruction": "Сделай следующий самостоятельный шаг. Не пересказывай всю задачу без необходимости.",
        }
        self.steps += 1
        system_prompt = COMMON_SYSTEM + "\nТВОЯ РОЛЬ: " + config["name"] + ". " + config["mission"] + " " + config["focus"]
        sent_history = list(self.history)
        self.reporter(self.role, "model_request", f"Запрос к модели · шаг {round_number}",
                      {"model": self.model, "input": {
                          "system_prompt": system_prompt, "payload": payload,
                          "history": sent_history,
                      }, "history_messages": len(sent_history)})
        try:
            output = self.client.chat_json(
                self.model,
                system_prompt,
                payload,
                history=sent_history,
            )
        except Exception as exc:
            self.reporter(self.role, "error", "Ошибка вызова модели", {"error": str(exc)})
            raise
        self.calls += 1
        raw_output = getattr(self.client, "last_raw", "") or json.dumps(output, ensure_ascii=False)
        self.history.extend([
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(output, ensure_ascii=False)},
        ])
        self.history = self.history[-20:]
        if not isinstance(output, dict):
            raise OllamaError("Модель вернула ответ не в формате объекта.")
        status = output.get("status")
        if status not in {"continue", "done", "blocked"}:
            raise OllamaError("Модель должна вернуть status=continue, done или blocked.")
        public_update = output.get("public_update")
        reason_summary = output.get("reason_summary")
        plan = output.get("plan", [])
        if not isinstance(public_update, str) or not public_update.strip():
            raise OllamaError("Модель не вернула public_update.")
        if not isinstance(reason_summary, str) or not reason_summary.strip():
            raise OllamaError("Модель не вернула reason_summary.")
        if not isinstance(plan, list) or not all(isinstance(item, str) for item in plan):
            raise OllamaError("Поле plan должно быть массивом строк.")
        self.reporter(self.role, "model_response", "Получен ответ модели", {
            "model": self.model, "step": round_number,
            "call_ms": getattr(self.client, "last_call_ms", 0),
            "public_update": public_update[:1500],
            "reason_summary": reason_summary[:1500],
            "plan": plan[:8], "raw_output": raw_output[:10000],
            "parsed_output": output,
        })
        action_result = self.tools.execute(self.role, output.get("action", {}), round_number)
        if status == "done" and self.steps < 2:
            self.reporter(self.role, "review", "Агент продолжает проверку", {
                "reason": "Минимум два самостоятельных шага нужны, чтобы агент успел проверить работу команды.",
            })
            status = "continue"
        if status == "blocked" and action_result.get("type") != "ask_manager":
            raise OllamaError("Агент сообщил о блокировке, но не запросил необходимые данные у менеджера.")
        if status == "done":
            final_report = output.get("final_report")
            if not isinstance(final_report, str) or not final_report.strip():
                raise OllamaError("Завершающий ответ агента не содержит final_report.")
            self.final_report = final_report.strip()[:4000]
        return {
            "status": status,
            "public_update": public_update.strip()[:1500],
            "reason_summary": reason_summary.strip()[:1500],
            "plan": [item[:300] for item in plan[:8]],
            "action_result": action_result,
            "final_report": self.final_report,
            "calls": self.calls,
            "steps": self.steps,
        }


class RoomRun:
    def __init__(self, task: str, context: str, models: dict[str, str], max_steps: int,
                 clients: dict[str, OllamaClient]) -> None:
        self.id = str(uuid4())
        self.task = task
        self.context = context
        self.models = dict(models)
        self.max_steps = max_steps
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.thread_active = False
        self.created_at = _now()
        self.snapshot: dict[str, Any] = {
            "run_id": self.id, "status": "running", "created_at": self.created_at,
            "updated_at": self.created_at, "task": task, "context": context,
            "models": dict(models), "round": 0, "max_steps": max_steps,
            "agents": {
                role: {"name": ROLE_CONFIG[role]["name"], "status": "waiting",
                       "model": models[role], "steps": 0, "calls": 0,
                       "public_update": "Ожидает запуска", "reason_summary": "",
                       "plan": [], "last_input": None, "last_output": None,
                       "final_report": "", "events": []}
                for role in ROLES
            },
            "messages": [], "findings": [], "work_items": [], "questions": [], "events": [],
            "error": None,
        }
        self.bus = MessageBus(self._on_message)
        self.board = SharedBoard(self._on_board_change)
        self.tools = RoomTools(self.bus, self.board, self.snapshot["questions"], self.lock, self.emit)
        self.agents = {
            role: AgentSession(role, models[role], clients[role], self.tools, self.emit)
            for role in ROLES
        }

    def emit(self, role: str, kind: str, message: str, data: dict[str, Any] | None = None) -> None:
        event = {"id": str(uuid4()), "at": _now(), "agent": role, "kind": kind,
                 "message": message[:500], "data": copy.deepcopy(data or {})}
        with self.lock:
            agent = self.snapshot["agents"].get(role)
            if agent is not None:
                agent["events"].append(event)
                agent["events"] = agent["events"][-80:]
                if kind == "model_request":
                    agent["status"] = "working"
                    agent["last_input"] = event["data"].get("input")
                elif kind == "model_response":
                    agent["last_output"] = event["data"]
                    agent["calls"] += 1
                    agent["public_update"] = event["data"].get("public_update", agent["public_update"])
                    agent["reason_summary"] = event["data"].get("reason_summary", "")
                    agent["plan"] = event["data"].get("plan", [])
                elif kind == "tool_result":
                    if event["data"].get("type") == "ask_manager":
                        agent["status"] = "waiting_user"
                elif kind == "error":
                    agent["status"] = "error"
            self.snapshot["events"].append(event)
            self.snapshot["events"] = self.snapshot["events"][-250:]
            self.snapshot["updated_at"] = _now()

    def _on_message(self, message: dict[str, Any]) -> None:
        with self.lock:
            self.snapshot["messages"].append(message)
            self.snapshot["updated_at"] = _now()
        recipients = ROLES if message["recipient"] == "all" else (message["recipient"],)
        sender_name = ROLE_CONFIG.get(message["sender"], {}).get("name", "Менеджер")
        for recipient in recipients:
            if recipient in ROLES and recipient != message["sender"]:
                self.emit(recipient, "message_received", "Получено сообщение от " + sender_name, message)
        if message["sender"] in ROLES:
            self.emit(message["sender"], "message_sent", "Отправлено сообщение: " + message["subject"], message)
        else:
            self.emit("system", "manager_message", "Менеджер отправил ответ агентам", message)

    def _on_board_change(self, kind: str, record: dict[str, Any]) -> None:
        with self.lock:
            if kind == "finding":
                self.snapshot["findings"].append(record)
            else:
                self.snapshot["work_items"].append(record)
            self.snapshot["updated_at"] = _now()
        self.emit(record.get("author", record.get("created_by", "system")), kind, "Общая доска обновлена", record)

    def status_for_model(self) -> dict[str, Any]:
        with self.lock:
            return {role: {"name": row["name"], "status": row["status"],
                           "public_update": row["public_update"], "steps": row["steps"]}
                    for role, row in self.snapshot["agents"].items()}

    def run(self) -> None:
        try:
            while not self.cancel.is_set():
                with self.lock:
                    active = [role for role in ROLES
                              if self.snapshot["agents"][role]["status"] in {"waiting", "working", "continue"}
                              and self.agents[role].steps < self.max_steps]
                    round_number = max((self.agents[role].steps for role in active), default=0) + 1
                    self.snapshot["round"] = round_number
                if not active:
                    break
                board = self.board.snapshot()
                team = self.status_for_model()
                # Freeze each inbox at the start of the round. Messages sent during
                # this round are delivered on the next step, not by thread timing.
                inboxes = {role: self.bus.inbox(role) for role in active}
                futures = {}
                with ThreadPoolExecutor(max_workers=len(active), thread_name_prefix="room-agent") as pool:
                    for role in active:
                        with self.lock:
                            self.snapshot["agents"][role]["status"] = "working"
                        futures[pool.submit(
                            self.agents[role].step,
                            self.task, self.context, self.agents[role].steps + 1,
                            team, board, inboxes[role], self.max_steps,
                        )] = role
                    for future in as_completed(futures):
                        role = futures[future]
                        try:
                            outcome = future.result()
                        except Exception as exc:
                            self.emit(role, "error", "Агент завершился с ошибкой", {"error": str(exc)})
                            with self.lock:
                                self.snapshot["agents"][role]["status"] = "error"
                                self.snapshot["agents"][role]["error"] = str(exc)
                            continue
                        with self.lock:
                            agent = self.snapshot["agents"][role]
                            agent.update({
                                "status": ("done" if outcome["status"] == "done" else
                                           "waiting_user" if outcome["status"] == "blocked" else "continue"),
                                "steps": outcome["steps"], "calls": outcome["calls"],
                                "public_update": outcome["public_update"],
                                "reason_summary": outcome["reason_summary"],
                                "plan": outcome["plan"], "final_report": outcome["final_report"],
                            })
                with self.lock:
                    self.snapshot["updated_at"] = _now()
            with self.lock:
                if self.cancel.is_set():
                    final_status = "stopped"
                else:
                    statuses = [self.snapshot["agents"][role]["status"] for role in ROLES]
                    if any(status == "waiting_user" for status in statuses):
                        final_status = "waiting_user"
                    elif any(status in {"continue", "waiting", "working"} for status in statuses):
                        final_status = "limit_reached"
                        for role in ROLES:
                            if self.snapshot["agents"][role]["status"] in {"continue", "waiting", "working"}:
                                self.snapshot["agents"][role]["status"] = "limit_reached"
                    elif any(status == "error" for status in statuses):
                        final_status = "completed_with_errors"
                    else:
                        final_status = "completed"
                self.snapshot["status"] = final_status
                self.snapshot["updated_at"] = _now()
        except Exception as exc:
            with self.lock:
                self.snapshot["status"] = "error"
                self.snapshot["error"] = str(exc)
                self.snapshot["updated_at"] = _now()
        finally:
            with self.lock:
                self.thread_active = False

    def resume(self, answer: str) -> None:
        if not answer.strip():
            raise ValueError("Введите ответ для агентов.")
        with self.lock:
            if self.snapshot["status"] != "waiting_user":
                raise ValueError("Комната сейчас не ожидает ответа менеджера.")
            self.snapshot["context"] += "\n\nОтвет менеджера:\n" + answer.strip()[:6000]
            self.max_steps = min(self.max_steps + 1, 10)
            self.snapshot["max_steps"] = self.max_steps
            for question in self.snapshot["questions"]:
                if not question["answered"]:
                    question["answered"] = True
                    question["answer"] = answer.strip()[:6000]
            for role in ROLES:
                agent = self.snapshot["agents"][role]
                if agent["status"] in {"waiting_user", "done", "limit_reached"} and self.agents[role].steps < self.max_steps:
                    agent["status"] = "continue"
        self.bus.send("manager", "all", "Ответ менеджера", answer.strip()[:6000], self.snapshot["round"])
        self.start_worker()

    def start_worker(self) -> None:
        with self.lock:
            if self.thread_active:
                raise RuntimeError("Агенты уже работают.")
            self.thread_active = True
            self.snapshot["status"] = "running"
        thread = threading.Thread(target=self.run, name=f"agent-room-{self.id[:8]}", daemon=True)
        thread.start()

    def stop(self) -> None:
        self.cancel.set()
        with self.lock:
            if self.snapshot["status"] == "running":
                self.snapshot["status"] = "stopping"

    def get_snapshot(self) -> dict[str, Any]:
        with self.lock:
            result = copy.deepcopy(self.snapshot)
        result["messages"] = self.bus.history()
        result.update(self.board.snapshot())
        return result


RUNS: dict[str, RoomRun] = {}
RUNS_LOCK = threading.RLock()
CLIENT_FACTORY: Callable[[], OllamaClient] = OllamaClient


def _available_models() -> list[str]:
    return CLIENT_FACTORY().list_models()


def start_run(payload: dict[str, Any]) -> dict[str, Any]:
    task = payload.get("task")
    context = payload.get("context", "")
    if not isinstance(task, str) or not task.strip() or len(task) > 12000:
        raise ValueError("Опиши задачу (от 1 до 12 000 символов).")
    if not isinstance(context, str) or len(context) > 12000:
        raise ValueError("Контекст должен быть текстом не длиннее 12 000 символов.")
    available = _available_models()
    if not available:
        raise OllamaError("В Ollama нет установленных моделей.")
    requested = payload.get("models") or {}
    if not isinstance(requested, dict):
        raise ValueError("models должен содержать выбранные модели агентов.")
    models = {role: requested.get(role) or available[0] for role in ROLES}
    for role, model in models.items():
        if not isinstance(model, str) or model not in available:
            raise ValueError(f"Для агента {ROLE_CONFIG[role]['name']} выбрана модель, которой нет в Ollama.")
    max_steps = payload.get("max_steps", 5)
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or not 2 <= max_steps <= 8:
        raise ValueError("Число шагов должно быть целым от 2 до 8.")
    with RUNS_LOCK:
        if any(run.snapshot["status"] in {"running", "stopping"} for run in RUNS.values()):
            raise RuntimeError("Сначала дождись завершения текущего запуска или останови его.")
        clients = {role: CLIENT_FACTORY() for role in ROLES}
        if len({id(client) for client in clients.values()}) != 3:
            raise RuntimeError("Для каждого агента требуется отдельный клиент Ollama.")
        room = RoomRun(task.strip(), context.strip(), models, max_steps, clients)
        RUNS[room.id] = room
        room.start_worker()
    return {"run_id": room.id, "status": "running", "models": models}


def get_run(run_id: str) -> RoomRun | None:
    with RUNS_LOCK:
        return RUNS.get(run_id)


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "ExperimentalAgentRoom/0.1"

    def send_bytes(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                         "style-src 'self' 'unsafe-inline'; connect-src 'self'; "
                         "img-src 'self' data:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status: int, data: dict[str, Any]) -> None:
        self.send_bytes(status, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8")

    def check_local_mutation(self) -> None:
        port = self.server.server_address[1]
        host = (self.headers.get("Host") or "").lower()
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if host not in allowed:
            raise PermissionError("Изменения разрешены только через localhost.")
        origin = self.headers.get("Origin")
        if origin:
            parsed = urlparse(origin)
            if parsed.scheme != "http" or parsed.netloc.lower() != host:
                raise PermissionError("Отклонён запрос с другого источника.")
        if self.headers.get("Sec-Fetch-Site", "").lower() == "cross-site":
            raise PermissionError("Межсайтовые запросы запрещены.")

    def read_body(self) -> dict[str, Any]:
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            raise ValueError("Ожидается JSON-запрос.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Некорректный Content-Length.") from exc
        if not 1 <= length <= 200_000:
            raise ValueError("Размер запроса должен быть от 1 байта до 200 КБ.")
        value = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Ожидается JSON-объект.")
        return value

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self.send_bytes(200, (WEB_ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/models":
            try:
                models = _available_models()
                self.send_json(200, {"available": bool(models), "models": models,
                                     "error": None if models else "В Ollama нет установленных моделей."})
            except OllamaError as exc:
                self.send_json(200, {"available": False, "models": [], "error": str(exc)})
            return
        if path.startswith("/api/runs/"):
            run_id = path.rsplit("/", 1)[-1]
            room = get_run(run_id)
            if room is None:
                self.send_json(404, {"error": "Запуск не найден."})
            else:
                self.send_json(200, room.get_snapshot())
            return
        self.send_json(404, {"error": "Маршрут не найден."})

    def do_POST(self) -> None:
        try:
            self.check_local_mutation()
            payload = self.read_body()
            path = urlparse(self.path).path
            if path == "/api/run":
                self.send_json(202, start_run(payload))
                return
            if path.startswith("/api/runs/") and path.endswith("/reply"):
                run_id = path.split("/")[3]
                room = get_run(run_id)
                if room is None:
                    self.send_json(404, {"error": "Запуск не найден."})
                    return
                answer = payload.get("message")
                if not isinstance(answer, str):
                    raise ValueError("Ответ менеджера должен быть текстом.")
                room.resume(answer)
                self.send_json(202, {"status": "running"})
                return
            if path.startswith("/api/runs/") and path.endswith("/stop"):
                run_id = path.split("/")[3]
                room = get_run(run_id)
                if room is None:
                    self.send_json(404, {"error": "Запуск не найден."})
                    return
                room.stop()
                self.send_json(202, {"status": "stopping"})
                return
            self.send_json(404, {"error": "Маршрут не найден."})
        except OllamaError as exc:
            self.send_json(503, {"error": str(exc), "code": "OLLAMA_UNAVAILABLE"})
        except RuntimeError as exc:
            self.send_json(409, {"error": str(exc), "code": "RUN_CONFLICT"})
        except PermissionError as exc:
            self.send_json(403, {"error": str(exc), "code": "FORBIDDEN"})
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self.send_json(400, {"error": str(exc), "code": "INVALID_INPUT"})
        except Exception as exc:
            self.send_json(500, {"error": f"Внутренняя ошибка: {exc}"})

    def log_message(self, fmt: str, *args: object) -> None:
        print("[Agent Test Room] " + fmt % args)


def main() -> None:
    host = os.environ.get("AGENT_ROOM_HOST", "127.0.0.1")
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("Тестовая комната может слушать только localhost.")
    port = int(os.environ.get("AGENT_ROOM_PORT", "8766"))
    if not 1 <= port <= 65535:
        raise ValueError("Порт должен быть в диапазоне от 1 до 65535.")
    server = ThreadingHTTPServer((host, port), RequestHandler)
    server.daemon_threads = True
    print("Экспериментальная комната трёх ИИ-агентов запущена.")
    print(f"Открой http://{host}:{port}")
    print("Каждый агент использует отдельный экземпляр Ollama и отдельную историю диалога.")
    print("Комната не изменяет рабочие данные Production Agents и не совершает закупки.")
    try:
        if os.environ.get("AGENT_ROOM_OPEN_BROWSER", "1") != "0":
            import webbrowser
            webbrowser.open(f"http://{host}:{port}")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nКомната остановлена.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
