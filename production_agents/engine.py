"""Autonomous multi-agent orchestration and human approval boundary."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from .agents import AnalystAgent, CoordinatorAgent, SupplierAgent
from .domain import analyse_inventory, apply_inputs, validate_purchase_plan
from .messaging import MessageBus
from .ollama import OllamaClient, OllamaError


class FeedbackMemory:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = (
            Path(path)
            if path
            else Path.home() / ".production_agents" / "feedback.jsonl"
        )

    @staticmethod
    def tags_for(run: dict[str, Any]) -> list[str]:
        tags = []
        inputs = run["inputs"]
        proposal = run["proposal"]
        review = run["coordination"]
        if inputs["daily_units"] > 120:
            tags.append("production_surge")
        if inputs["extra_delay_days"] > 0:
            tags.append("delivery_delay")
        if proposal["total_cost"] > proposal["budget"]:
            tags.append("budget_pressure")
        if proposal["unfulfilled"] or review["status"] == "NEEDS_REVIEW":
            tags.append("supply_risk")
        if any(
            item["days_until_empty"] is not None and item["days_until_empty"] < 4
            for item in run["analysis"]["materials"]
        ):
            tags.append("low_coverage")
        return tags or ["normal_operation"]

    def add(self, run: dict[str, Any], rating: str, comment: str = "") -> dict[str, Any]:
        if rating not in {"good", "bad"}:
            raise ValueError("Оценка должна быть good или bad.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "run_id": run["run_id"],
            "rating": rating,
            "comment": comment.strip()[:500],
            "tags": self.tags_for(run),
            "outcome": {
                "status": run["coordination"]["status"],
                "total_cost": run["proposal"]["total_cost"],
                "budget": run["proposal"]["budget"],
                "rounds": run["rounds"],
            },
            "agent_notes": {
                key: value["note"] for key, value in run["agents"].items()
            },
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def find_similar(self, tags: list[str], limit: int = 4) -> list[dict[str, Any]]:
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
        rows.sort(
            key=lambda row: (row["_overlap"], row.get("created_at", "")),
            reverse=True,
        )
        return [
            {key: value for key, value in row.items() if key != "_overlap"}
            for row in rows[:limit]
        ]


class ProductionEngine:
    def __init__(
        self,
        scenario_path: str | Path | None = None,
        ollama: OllamaClient | None = None,
        feedback: FeedbackMemory | None = None,
        max_rounds: int = 3,
    ) -> None:
        path = Path(scenario_path) if scenario_path else Path(__file__).with_name("scenario.json")
        self.base_scenario = json.loads(path.read_text(encoding="utf-8"))
        self.ollama = ollama or OllamaClient()
        self.feedback = feedback or FeedbackMemory()
        self.max_rounds = max(1, min(max_rounds, 3))
        self.latest_run: dict[str, Any] | None = None
        self.approved_orders: list[dict[str, Any]] = []
        self._lock = RLock()

    def run(
        self,
        inputs: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            # A failed new run must never leave the previous result approvable.
            self.latest_run = None
            available_models = self.ollama.list_models()
            if not available_models:
                raise OllamaError(
                    "Ollama не подключена или в ней нет моделей. "
                    "Расчёт остановлен: результаты без вызова ИИ не формируются."
                )
            selected_model = model or available_models[0]
            if selected_model not in available_models:
                raise OllamaError("Выбранной модели нет в списке локальной Ollama.")

            scenario = apply_inputs(self.base_scenario, inputs)
            analysis = analyse_inventory(scenario)
            effective_inputs = {
                "daily_units": scenario["production"]["daily_units"],
                "budget": scenario["production"]["budget"],
                "extra_delay_days": scenario["production"]["extra_delay_days"],
                "stocks": {
                    item["sku"]: item["stock"] for item in scenario["materials"]
                },
            }

            run: dict[str, Any] = {
                "run_id": str(uuid4()),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "model": selected_model,
                "inputs": effective_inputs,
                "analysis": analysis,
                "proposal": {},
                "coordination": {},
                "agents": {},
                "messages": [],
                "rounds": 0,
                "learning_examples_used": 0,
                "warnings": [],
            }
            tags = self.feedback.tags_for({
                "inputs": effective_inputs,
                "proposal": {"total_cost": 0, "budget": scenario["production"]["budget"], "unfulfilled": []},
                "coordination": {"status": "PENDING"},
                "analysis": analysis,
                "rounds": 0,
            })
            examples = self.feedback.find_similar(tags)
            run["learning_examples_used"] = len(examples)

            bus = MessageBus()
            analyst = AnalystAgent(self.ollama)
            supplier = SupplierAgent(self.ollama)
            coordinator = CoordinatorAgent(self.ollama)

            analyst_result = analyst.analyse(
                analysis, bus.history(), examples, selected_model, bus, 1
            )
            self._require_llm("Аналитик", analyst_result)
            supplier_result: dict[str, Any] = {"mode": "rules", "note": {}}
            coordinator_result: dict[str, Any] = {"mode": "rules", "note": {}}
            proposal: dict[str, Any] = {}
            review: dict[str, Any] = {}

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
                review = validate_purchase_plan(analysis, proposal)
                coordinator_result = coordinator.review(
                    analysis,
                    proposal,
                    review,
                    bus,
                    selected_model,
                    round_number,
                    examples,
                    can_request_revision=round_number < self.max_rounds,
                )
                self._require_llm("Координатор", coordinator_result)
                if review["status"] in {"READY_FOR_APPROVAL", "NO_PURCHASE_NEEDED"}:
                    break
                if round_number == self.max_rounds:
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
                        "status": coordinator_result["status"],
                    },
                    "llm_call_ms": coordinator_result.get("llm_call_ms", 0),
                    "llm_error": coordinator_result.get("llm_error"),
                },
            }
            run["messages"] = bus.history()
            self.latest_run = run
            return run

    @staticmethod
    def _require_llm(agent_name: str, result: dict[str, Any]) -> None:
        if result.get("mode") != "ollama" or result.get("llm_error"):
            detail = result.get("llm_error") or "модель не подтвердила успешный ответ"
            raise OllamaError(f"{agent_name}: {detail}")
        if not isinstance(result.get("llm_call_ms"), int) or result["llm_call_ms"] < 1:
            raise OllamaError(f"{agent_name}: не подтверждён фактический вызов Ollama.")

    def approve(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self.latest_run
            if not run or run["run_id"] != run_id:
                raise ValueError("Этот расчёт уже не последний. Запустите агентов заново.")
            if not run["coordination"]["can_approve"]:
                raise ValueError("Координатор не разрешил подтверждение этой заявки.")
            if run.get("approval"):
                return run["approval"]

            approval = {
                "order_id": str(uuid4()),
                "status": "APPROVED_IN_SIMULATOR",
                "approved_at": datetime.now(timezone.utc).isoformat(),
                "note": "Человек подтвердил заявку. Реальный заказ поставщику не отправлялся.",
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
