"""Autonomous multi-agent workflow using each enterprise's own workspace."""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from typing import Any
from uuid import uuid4

from .agents import AnalystAgent, CoordinatorAgent, SupplierAgent
from .domain import analyse_inventory, build_purchase_plan, validate_purchase_plan
from .messaging import MessageBus
from .ollama import OllamaClient, OllamaError
from .workspace import WorkspaceStore, validate_workspace


class FeedbackMemory:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = (
            Path(path) if path
            else Path.home() / ".production_agents" / "feedback.jsonl"
        )

    @staticmethod
    def tags_for(analysis: dict[str, Any], review: dict[str, Any]) -> list[str]:
        tags = []
        if any(item["needs_order"] for item in analysis["materials"]):
            tags.append("purchase_required")
        if any(not item["eligible_options"] and item["needs_order"] for item in analysis["materials"]):
            tags.append("supply_gap")
        if any(
            item["days_until_empty"] is not None and item["days_until_empty"] < 7
            for item in analysis["materials"]
        ):
            tags.append("low_stock_cover")
        if review.get("status") == "NEEDS_REVIEW":
            tags.append("requires_revision")
        return tags or ["no_purchase_required"]

    def add(self, run: dict[str, Any], rating: str, comment: str = "") -> dict[str, Any]:
        if rating not in {"good", "bad"}:
            raise ValueError("Оценка должна быть good или bad.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "run_id": run["run_id"],
            "rating": rating,
            "comment": comment.strip()[:500],
            "tags": self.tags_for(run["analysis"], run["coordination"]),
            "outcome": {
                "status": run["coordination"]["status"],
                "total_cost": run["proposal"]["total_cost"],
                "currency": run["proposal"]["currency"],
                "rounds": run["rounds"],
            },
            "agent_notes": {
                key: value["note"] for key, value in run["agents"].items()
            },
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def find_similar(self, tags: list[str], limit: int = 5) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    overlap = len(set(tags).intersection(record.get("tags", [])))
                    if overlap:
                        record["_overlap"] = overlap
                        rows.append(record)
        except OSError:
            return []
        rows.sort(key=lambda row: (row["_overlap"], row.get("created_at", "")), reverse=True)
        return [
            {key: value for key, value in row.items() if key != "_overlap"}
            for row in rows[:limit]
        ]


class ProductionEngine:
    def __init__(
        self,
        workspace_store: WorkspaceStore | None = None,
        ollama: OllamaClient | None = None,
        feedback: FeedbackMemory | None = None,
        max_rounds: int = 3,
        agent_clients: dict[str, Any] | None = None,
    ) -> None:
        self.workspace_store = workspace_store or WorkspaceStore()
        injected_client = ollama is not None
        self.ollama = ollama or OllamaClient()
        roles = ("analyst", "procurement", "coordinator")
        if agent_clients is not None:
            if set(agent_clients) != set(roles):
                raise ValueError("Для трёх агентов нужны отдельные клиенты analyst, procurement и coordinator.")
            self.agent_clients = dict(agent_clients)
        elif injected_client:
            # Injected clients are test doubles; production always builds three clients below.
            self.agent_clients = {role: self.ollama for role in roles}
        else:
            self.agent_clients = {
                role: OllamaClient(
                    base_url=self.ollama.base_url,
                    timeout=self.ollama.timeout,
                )
                for role in roles
            }
        self.feedback = feedback or FeedbackMemory()
        self.max_rounds = max(1, min(max_rounds, 3))
        self.latest_run: dict[str, Any] | None = None
        self.approved_orders: list[dict[str, Any]] = []
        self._lock = RLock()

    @property
    def workspace(self) -> dict[str, Any]:
        return self.workspace_store.load()

    def save_workspace(self, workspace: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.latest_run = None
            return self.workspace_store.save(workspace)

    def run(
        self,
        model: str | dict[str, str] | None = None,
        progress_callback=None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.latest_run = None
            available_models = self.ollama.list_models()
            if not available_models:
                raise OllamaError("В Ollama не установлены модели. Анализ не запущен.")

            roles = ("analyst", "procurement", "coordinator")
            if isinstance(model, dict):
                selected_models = {
                    role: (model.get(role) or available_models[0])
                    for role in roles
                }
            else:
                selected = model or available_models[0]
                selected_models = {role: selected for role in roles}
            for role, selected in selected_models.items():
                if selected not in available_models:
                    raise OllamaError(
                        f"Для агента {role} выбрана модель, которой нет в локальной Ollama: {selected}."
                    )

            workspace = validate_workspace(self.workspace_store.load())
            if not workspace["materials"]:
                raise ValueError("Сначала добавьте материалы на склад или импортируйте номенклатуру.")

            analysis = analyse_inventory(workspace)
            has_active_plan = analysis["active_production_orders"] > 0
            as_of = date.fromisoformat(analysis["as_of"])
            history_floor = as_of - timedelta(days=30)
            has_recent_history = any(
                movement["type"] == "consumption"
                and history_floor < date.fromisoformat(movement["date"]) <= as_of
                for movement in workspace["movements"]
            )
            if not has_active_plan and not has_recent_history:
                raise ValueError(
                    "Недостаточно исходных данных: добавьте активный план производства "
                    "или историю фактического расхода сырья за последние 30 дней."
                )
            if has_active_plan and (not workspace["products"] or not workspace["bom"]):
                raise ValueError(
                    "Для активного плана производства заполните изделия и нормы расхода "
                    "(BOM). Исторический расход сам по себе не заменяет спецификацию."
                )

            current_run_id = run_id or str(uuid4())
            workspace_fingerprint = self._fingerprint(workspace)
            initial_states = {
                "analyst": {
                    "name": "Аналитик", "status": "waiting",
                    "task": "Ожидает исходные данные",
                    "model": selected_models["analyst"], "calls": 0,
                    "context_messages": 0, "last_input": None,
                    "last_output": None, "events": [],
                },
                "procurement": {
                    "name": "Снабженец", "status": "waiting",
                    "task": "Ожидает отчёт аналитика",
                    "model": selected_models["procurement"], "calls": 0,
                    "context_messages": 0, "last_input": None,
                    "last_output": None, "events": [],
                },
                "coordinator": {
                    "name": "Координатор", "status": "waiting",
                    "task": "Ожидает проект закупки",
                    "model": selected_models["coordinator"], "calls": 0,
                    "context_messages": 0, "last_input": None,
                    "last_output": None, "events": [],
                },
            }
            agent_monitor = copy.deepcopy(initial_states)
            bus = MessageBus()
            current_round = 1

            def publish(role: str, update: dict[str, Any] | None = None) -> None:
                state = agent_monitor[role]
                update = update or {}
                state.update(copy.deepcopy(update))
                event = {
                    "at": datetime.now(timezone.utc).isoformat(),
                    "status": state["status"],
                    "task": state.get("task", ""),
                    "model": state.get("model", ""),
                }
                if update.get("last_output") is not None:
                    event["result_received"] = True
                if update.get("error"):
                    event["error"] = update["error"]
                state["events"].append(event)
                state["events"] = state["events"][-30:]
                progress = {
                    "run_id": current_run_id,
                    "status": "running",
                    "round": current_round,
                    "models": dict(selected_models),
                    "agents": copy.deepcopy(agent_monitor),
                    "messages": bus.history(),
                }
                if progress_callback:
                    try:
                        progress_callback(progress)
                    except Exception:
                        # Monitoring must never change the result of an agent's real work.
                        pass

            run: dict[str, Any] = {
                "run_id": current_run_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "company": workspace["company"],
                "workspace_fingerprint": workspace_fingerprint,
                "model": selected_models["analyst"],
                "models": dict(selected_models),
                "analysis": analysis,
                "proposal": {},
                "coordination": {},
                "agents": {},
                "agent_monitor": agent_monitor,
                "messages": [],
                "rounds": 0,
                "learning_examples_used": 0,
                "approval": None,
            }
            examples = self.feedback.find_similar(
                FeedbackMemory.tags_for(analysis, {"status": "PENDING"})
            )
            run["learning_examples_used"] = len(examples)

            analyst = AnalystAgent(
                self.agent_clients["analyst"],
                reporter=publish,
            )
            supplier = SupplierAgent(
                self.agent_clients["procurement"],
                reporter=publish,
            )
            coordinator = CoordinatorAgent(
                self.agent_clients["coordinator"],
                reporter=publish,
            )

            analyst_result: dict[str, Any]
            supplier_result: dict[str, Any]
            coordinator_result: dict[str, Any]
            proposal: dict[str, Any]
            validation: dict[str, Any]

            # Each actor executes on a worker thread with its own Ollama client and private context.
            # The sequence is dependency-driven: procurement waits for analysis; coordination waits
            # for the proposal. Their tasks are not three labels over one shared model response.
            with (
                ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="agent-analyst"
                ) as analyst_worker,
                ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="agent-procurement"
                ) as procurement_worker,
                ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="agent-coordinator"
                ) as coordinator_worker,
            ):
                publish("analyst", {
                    "status": "working",
                    "task": "Анализ склада, производственного плана и рисков",
                })
                analyst_result = analyst_worker.submit(
                    analyst.analyse,
                    analysis, bus.history(), examples,
                    selected_models["analyst"], bus, 1,
                ).result()
                self._require_llm("Аналитик", analyst_result)
                publish("analyst", {
                    "status": "done",
                    "task": "Отчёт передан снабженцу",
                    "calls": analyst.calls,
                    "context_messages": len(analyst.history),
                })

                for round_number in range(1, self.max_rounds + 1):
                    current_round = round_number
                    run["rounds"] = round_number
                    if round_number > 1:
                        feedback_messages = [
                            message for message in bus.history()
                            if message["message_type"] == "risk_feedback"
                        ]
                        publish("analyst", {
                            "status": "working",
                            "task": "Повторная проверка рисков по замечаниям координатора",
                        })
                        analyst_result = analyst_worker.submit(
                            analyst.analyse,
                            analysis, feedback_messages, examples,
                            selected_models["analyst"], bus, round_number,
                        ).result()
                        self._require_llm("Аналитик", analyst_result)
                        publish("analyst", {
                            "status": "done",
                            "task": "Обновлённый отчёт передан команде",
                            "calls": analyst.calls,
                            "context_messages": len(analyst.history),
                        })

                    publish("procurement", {
                        "status": "working",
                        "task": f"Подбор поставщиков · раунд {round_number}",
                    })
                    proposal, supplier_result = procurement_worker.submit(
                        supplier.prepare,
                        analysis, bus, selected_models["procurement"],
                        round_number, examples,
                    ).result()
                    self._require_llm("Снабженец", supplier_result)
                    publish("procurement", {
                        "status": "done",
                        "task": "Проект закупки передан координатору",
                        "calls": supplier.calls,
                        "context_messages": len(supplier.history),
                    })

                    validation = validate_purchase_plan(analysis, proposal)
                    publish("coordinator", {
                        "status": "working",
                        "task": f"Проверка проекта и ограничений · раунд {round_number}",
                    })
                    coordinator_result = coordinator_worker.submit(
                        coordinator.review,
                        analysis, proposal, validation, bus,
                        selected_models["coordinator"], round_number, examples,
                        round_number < self.max_rounds,
                    ).result()
                    self._require_llm("Координатор", coordinator_result)
                    publish("coordinator", {
                        "status": (
                            "done"
                            if coordinator_result["status"] in {
                                "READY_FOR_APPROVAL", "NO_PURCHASE_NEEDED"
                            } or coordinator_result["decision"] == "block"
                            else "revision"
                        ),
                        "task": coordinator_result["summary"],
                        "calls": coordinator.calls,
                        "context_messages": len(coordinator.history),
                    })
                    if coordinator_result["status"] in {
                        "READY_FOR_APPROVAL", "NO_PURCHASE_NEEDED"
                    }:
                        break
                    if (
                        coordinator_result["decision"] == "block"
                        or round_number == self.max_rounds
                    ):
                        break

            run["proposal"] = proposal
            run["coordination"] = coordinator_result
            run["agents"] = {
                "analyst": analyst_result,
                "supplier": supplier_result,
                "coordinator": {
                    "mode": coordinator_result["mode"],
                    "note": {
                        "summary": coordinator_result["summary"],
                        "issues": coordinator_result["issues"],
                        "attention": coordinator_result.get("attention", []),
                        "decision": coordinator_result["decision"],
                    },
                    "llm_call_ms": coordinator_result["llm_call_ms"],
                    "llm_error": None,
                },
            }
            run["messages"] = bus.history()
            run["agent_monitor"] = copy.deepcopy(agent_monitor)
            self.latest_run = run
            return run

    @staticmethod
    def _fingerprint(workspace: dict[str, Any]) -> str:
        canonical = json.dumps(
            workspace, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @staticmethod
    def _require_llm(agent_name: str, result: dict[str, Any]) -> None:
        if result.get("mode") != "ollama" or result.get("llm_error"):
            detail = result.get("llm_error") or "фактический ответ модели не подтверждён"
            raise OllamaError(f"{agent_name}: {detail}")
        if not isinstance(result.get("llm_call_ms"), int) or result["llm_call_ms"] < 1:
            raise OllamaError(f"{agent_name}: не подтверждён фактический вызов Ollama.")

    def approve(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self.latest_run
            if not run or run["run_id"] != run_id:
                raise ValueError("Расчёт устарел. Запустите агентов заново.")
            if not run["coordination"]["can_approve"]:
                raise ValueError("Координатор не разрешил подтверждение этой заявки.")
            current_workspace = validate_workspace(self.workspace_store.load())
            if self._fingerprint(current_workspace) != run.get("workspace_fingerprint"):
                self.latest_run = None
                raise ValueError(
                    "Рабочие данные изменились после расчёта. Повторно запустите агентов."
                )
            if run.get("approval"):
                return run["approval"]
            approval = {
                "order_id": str(uuid4()),
                "status": "APPROVED_IN_SIMULATOR",
                "approved_at": datetime.now(timezone.utc).isoformat(),
                "note": "Человек подтвердил проект закупки в симуляторе. Заказ поставщику не отправлялся.",
            }
            run["approval"] = approval
            self.approved_orders.append({
                "order_id": approval["order_id"],
                "run_id": run_id,
                "orders": run["proposal"]["orders"],
                "status": approval["status"],
            })
            return approval

    def add_feedback(
        self,
        run_id: str,
        rating: str,
        comment: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            if not self.latest_run or self.latest_run["run_id"] != run_id:
                raise ValueError("Оценить можно только последний расчёт.")
            return self.feedback.add(self.latest_run, rating, comment)
