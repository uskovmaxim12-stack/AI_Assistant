"""Autonomous multi-agent workflow using each enterprise's own workspace."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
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
    ) -> None:
        self.workspace_store = workspace_store or WorkspaceStore()
        self.ollama = ollama or OllamaClient()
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

    def run(self, model: str | None = None) -> dict[str, Any]:
        with self._lock:
            # Any edit or failed attempt invalidates previous results.
            self.latest_run = None
            available_models = self.ollama.list_models()
            if not available_models:
                raise OllamaError("В Ollama не установлены модели. Анализ не запущен.")
            selected_model = model or available_models[0]
            if selected_model not in available_models:
                raise OllamaError("Выбранной модели нет в списке локальной Ollama.")

            workspace = validate_workspace(self.workspace_store.load())
            if not workspace["materials"]:
                raise ValueError("Сначала добавьте материалы на склад или импортируйте номенклатуру.")
            if not workspace["products"] or not workspace["bom"]:
                raise ValueError(
                    "Для прогноза по производству добавьте изделия и состав изделий "
                    "(нормы расхода сырья)."
                )
            if not workspace["production_orders"] and not any(
                movement["type"] == "consumption" for movement in workspace["movements"]
            ):
                raise ValueError(
                    "Нет данных для прогноза: добавьте план производства "
                    "или импортируйте историю расхода сырья."
                )

            analysis = analyse_inventory(workspace)
            run: dict[str, Any] = {
                "run_id": str(uuid4()),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "company": workspace["company"],
                "model": selected_model,
                "analysis": analysis,
                "proposal": {},
                "coordination": {},
                "agents": {},
                "messages": [],
                "rounds": 0,
                "learning_examples_used": 0,
                "approval": None,
            }
            initial_tags = FeedbackMemory.tags_for(
                analysis, {"status": "PENDING"}
            )
            examples = self.feedback.find_similar(initial_tags)
            run["learning_examples_used"] = len(examples)

            bus = MessageBus()
            analyst = AnalystAgent(self.ollama)
            supplier = SupplierAgent(self.ollama)
            coordinator = CoordinatorAgent(self.ollama)

            analyst_result = analyst.analyse(
                analysis, bus.history(), examples, selected_model, bus, 1
            )
            self._require_llm("Аналитик", analyst_result)
            supplier_result: dict[str, Any]
            coordinator_result: dict[str, Any]
            proposal: dict[str, Any]
            validation: dict[str, Any]

            for round_number in range(1, self.max_rounds + 1):
                run["rounds"] = round_number
                if round_number > 1:
                    feedback_messages = [
                        message for message in bus.history()
                        if message["message_type"] == "risk_feedback"
                    ]
                    analyst_result = analyst.analyse(
                        analysis,
                        feedback_messages,
                        examples,
                        selected_model,
                        bus,
                        round_number,
                    )
                    self._require_llm("Аналитик", analyst_result)

                proposal, supplier_result = supplier.prepare(
                    analysis, bus, selected_model, round_number, examples
                )
                self._require_llm("Снабженец", supplier_result)
                validation = validate_purchase_plan(analysis, proposal)
                coordinator_result = coordinator.review(
                    analysis,
                    proposal,
                    validation,
                    bus,
                    selected_model,
                    round_number,
                    examples,
                    can_request_revision=round_number < self.max_rounds,
                )
                self._require_llm("Координатор", coordinator_result)
                if coordinator_result["status"] in {"READY_FOR_APPROVAL", "NO_PURCHASE_NEEDED"}:
                    break
                if coordinator_result["decision"] == "block" or round_number == self.max_rounds:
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
            self.latest_run = run
            return run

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
