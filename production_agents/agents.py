"""Company-neutral LLM agents for stock analysis and procurement."""
from __future__ import annotations

import json
from typing import Any, Callable

from .domain import build_purchase_plan
from .messaging import MessageBus
from .ollama import AgentResponseError, OllamaClient


ANALYST_PROMPT = (
    "Ты автономный агент-аналитик производственного склада. "
    "Проанализируй переданный прогноз по всем материалам, план производства, "
    "остатки, страховой запас и историю расхода. Найди дефициты, избыточные запасы, "
    "риск остановки производства и ошибки исходных данных. Приоритизируй только реальные "
    "материалы из входных данных. Не выдумывай факты и не пересчитывай числа. "
    "Передай снабженцу понятные выводы. Верни JSON: headline (строка), "
    "risks (массив строк), priority_material_ids (массив id), "
    "observations (массив строк), handoff (строка)."
)

SUPPLIER_PROMPT = (
    "Ты автономный агент по снабжению. Ты получаешь отчёт аналитика и проверенные "
    "коммерческие предложения поставщиков для каждого материала. Выбери ровно одно "
    "предложение для каждого material_id из required_materials. Выбирай только точный "
    "offer_id из вариантов этого материала. Учитывай цену, срок, надёжность, MOQ, размер "
    "упаковки, доступное количество и замечания координатора. Не меняй расчётные объёмы, "
    "цены и сроки. Не пропускай материалы. Верни JSON: choices — массив объектов "
    "{material_id, offer_id, reason}; summary — строка. Не придумывай поставщиков и offer_id."
)

COORDINATOR_PROMPT = (
    "Ты автономный агент-координатор. Ты получаешь прогноз аналитика, выбор снабженца "
    "и независимую проверку ограничений программой. Проверь обоснованность предложения, "
    "сроки, полноту, риски, бюджет и конфликты. Прими решение approve, revise или block. "
    "Никогда не разрешай подтверждение, если independent_validation.can_approve=false. "
    "При устранимых проблемах выбери revise и действие budget_optimize или resolve_supply_risk. "
    "Если заявка безопасна и проверка пройдена — approve. Верни JSON: decision, "
    "revision_action (или none), summary, attention (массив строк)."
)


class AgentSession:
    """One agent's private model context and observable model-call events."""

    def __init__(
        self,
        ollama: OllamaClient,
        name: str,
        reporter: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.ollama = ollama
        self.name = name
        self.reporter = reporter
        self.history: list[dict[str, str]] = []
        self.calls = 0

    def _chat(
        self,
        model: str,
        system: str,
        payload: dict[str, Any],
        task: str,
    ) -> dict[str, Any]:
        if self.reporter:
            self.reporter(self.name, {
                "status": "working",
                "task": task,
                "model": model,
                "last_input": payload,
                "last_output": None,
            })
        try:
            result = self.ollama.chat_json(
                model, system, payload, history=list(self.history)
            )
        except Exception as exc:
            if self.reporter:
                self.reporter(self.name, {
                    "status": "error",
                    "task": task,
                    "model": model,
                    "error": str(exc),
                })
            raise
        self.calls += 1
        self.history.extend([
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)},
        ])
        self.history = self.history[-16:]
        if self.reporter:
            self.reporter(self.name, {
                "status": "working",
                "task": task,
                "model": model,
                "last_input": payload,
                "last_output": result,
                "calls": self.calls,
                "context_messages": len(self.history),
            })
        return result


def _required_text(data: dict[str, Any], key: str, agent: str, limit: int = 500) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise AgentResponseError(f"{agent}: модель не вернула обязательное поле {key}.")
    return value.strip()[:limit]


class AnalystAgent(AgentSession):
    name = "analyst"

    def __init__(self, ollama: OllamaClient, reporter=None) -> None:
        super().__init__(ollama, self.name, reporter)

    def analyse(
        self,
        analysis: dict[str, Any],
        messages: list[dict[str, Any]],
        examples: list[dict[str, Any]],
        model: str,
        bus: MessageBus,
        round_number: int = 1,
    ) -> dict[str, Any]:
        compact = [
            {
                "material_id": item["material_id"],
                "sku": item["sku"],
                "name": item["name"],
                "unit": item["unit"],
                "current_stock": item["stock"],
                "planned_demand": item["planned_demand"],
                "recent_consumption_30d": item["recent_consumption_30d"],
                "daily_demand_forecast": item["daily_demand"],
                "safety_buffer": item["safety_buffer"],
                "required_purchase_quantity": item["required_quantity"],
                "days_until_empty": item["days_until_empty"],
                "needs_order": item["needs_order"],
                "available_supplier_options": len(item["eligible_options"]),
                "linked_products": item["linked_products"],
            }
            for item in analysis["materials"]
        ]
        result = self._chat(
            model,
            ANALYST_PROMPT,
            {
                "company": analysis["company"],
                "as_of": analysis["as_of"],
                "planning_horizon_days": analysis["horizon_days"],
                "active_production_orders": analysis["active_production_orders"],
                "materials": compact,
                "previous_messages": messages[-10:],
                "reviewed_examples": examples,
                "round": round_number,
            },
            "Проверка складских остатков, расхода и риска дефицита",
        )
        headline = _required_text(result, "headline", "Аналитик")
        handoff = _required_text(result, "handoff", "Аналитик")
        risks = result.get("risks")
        priorities = result.get("priority_material_ids")
        observations = result.get("observations")
        known_ids = {item["material_id"] for item in analysis["materials"]}
        if not isinstance(risks, list) or not all(
            isinstance(value, str) and value.strip() for value in risks
        ):
            raise AgentResponseError("Аналитик: risks должен быть массивом непустых строк.")
        if not isinstance(priorities, list) or not all(
            isinstance(value, str) and value in known_ids for value in priorities
        ):
            raise AgentResponseError("Аналитик: priority_material_ids содержит неизвестный id.")
        if not isinstance(observations, list) or not all(
            isinstance(value, str) and value.strip() for value in observations
        ):
            raise AgentResponseError("Аналитик: observations должен быть массивом непустых строк.")
        note = {
            "headline": headline,
            "risks": [value.strip()[:220] for value in risks[:8]],
            "priority_material_ids": list(dict.fromkeys(priorities))[:30],
            "observations": [value.strip()[:220] for value in observations[:8]],
            "handoff": handoff,
        }
        bus.send(
            self.name,
            "procurement",
            "analysis_report",
            "Аналитик передал прогноз склада и риски снабженцу",
            note,
            round_number,
        )
        bus.send(
            self.name,
            "coordinator",
            "analysis_report",
            "Аналитик передал прогноз склада и риски координатору",
            note,
            round_number,
        )
        return {
            "mode": "ollama",
            "note": note,
            "llm_call_ms": self.ollama.last_call_ms,
            "llm_error": None,
        }


class SupplierAgent(AgentSession):
    name = "procurement"
    MAX_MISSING_RETRIES = 2

    def __init__(self, ollama: OllamaClient, reporter=None) -> None:
        super().__init__(ollama, self.name, reporter)

    def prepare(
        self,
        analysis: dict[str, Any],
        bus: MessageBus,
        model: str,
        round_number: int,
        examples: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        inbox = bus.inbox(self.name)
        analyst_messages = [
            message.payload for message in inbox
            if message.message_type == "analysis_report"
        ]
        revision_messages = [
            message.payload for message in inbox
            if message.message_type == "revision_request"
        ]
        revision = revision_messages[-1] if revision_messages else {}
        if not analyst_messages:
            raise AgentResponseError(
                "Снабженец не получил адресный отчёт аналитика. Работа остановлена."
            )
        materials = {item["material_id"]: item for item in analysis["materials"]}
        options_by_material = {
            item["material_id"]: item["eligible_options"]
            for item in analysis["materials"]
            if item["needs_order"] and item["eligible_options"]
        }
        required_materials = {
            material_id: {
                "sku": materials[material_id]["sku"],
                "name": materials[material_id]["name"],
                "unit": materials[material_id]["unit"],
                "required_quantity": materials[material_id]["required_quantity"],
                "options": [
                    {
                        "offer_id": option["offer_id"],
                        "supplier_id": option["supplier_id"],
                        "supplier": option["supplier"],
                        "quantity": option["quantity"],
                        "unit_price": option["unit_price"],
                        "currency": option["currency"],
                        "total_cost": option["total_cost"],
                        "lead_time_days": option["lead_time_days"],
                        "reliability": option["reliability"],
                        "min_order_qty": option["min_order_qty"],
                        "pack_size": option["pack_size"],
                        "max_quantity": option["max_quantity"],
                    }
                    for option in options_by_material[material_id]
                ],
            }
            for material_id in options_by_material
        }

        base_payload = {
            "task": "select_supplier_offer_for_each_required_material",
            "required_materials": required_materials,
            "analyst_reports": analyst_messages[-3:],
            "coordinator_revision": revision,
            "reviewed_examples": examples or [],
            "round": round_number,
        }
        result = self._chat(
            model, SUPPLIER_PROMPT, base_payload,
            "Сравнение коммерческих предложений и выбор поставщиков",
        )
        total_call_ms = self.ollama.last_call_ms
        summary = _required_text(result, "summary", "Снабженец")
        choices: dict[str, str] = {}
        reasoning: dict[str, str] = {}

        def absorb(response: dict[str, Any], expected: set[str]) -> None:
            rows = response.get("choices")
            if not isinstance(rows, list):
                raise AgentResponseError("Снабженец: choices должен быть массивом.")
            for row in rows:
                if not isinstance(row, dict):
                    raise AgentResponseError("Снабженец вернул некорректный выбор.")
                material_id = row.get("material_id")
                offer_id = row.get("offer_id")
                if not isinstance(material_id, str) or not isinstance(offer_id, str):
                    raise AgentResponseError(
                        "Снабженец должен вернуть строковые material_id и offer_id."
                    )
                if material_id not in expected or material_id in choices:
                    raise AgentResponseError("Снабженец вернул лишний или повторный материал.")
                allowed = {item["offer_id"] for item in options_by_material[material_id]}
                if offer_id not in allowed:
                    raise AgentResponseError(
                        f"Снабженец выбрал неизвестное предложение для {materials[material_id]['name']}."
                    )
                reason = row.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    raise AgentResponseError(
                        f"Снабженец не объяснил выбор для {materials[material_id]['name']}."
                    )
                choices[material_id] = offer_id
                reasoning[material_id] = reason.strip()[:240]

        absorb(result, set(options_by_material))
        missing = set(options_by_material) - set(choices)
        retries = 0
        while missing and retries < self.MAX_MISSING_RETRIES:
            retries += 1
            missing_payload = {
                material_id: required_materials[material_id]
                for material_id in sorted(missing)
            }
            result = self._chat(
                model,
                SUPPLIER_PROMPT,
                {
                    "task": "complete_missing_material_selections",
                    "instruction": (
                        "Предыдущий ответ неполный. Выбери предложение только для каждого "
                        "material_id из missing_materials. Не повторяй уже выбранные материалы. "
                        "Используй только offer_id из options. Верни choices и reason."
                    ),
                    "missing_materials": missing_payload,
                    "already_selected": choices,
                    "coordinator_revision": revision,
                    "round": round_number,
                },
                "Повторный выбор для материалов, пропущенных в первом ответе",
            )
            total_call_ms += self.ollama.last_call_ms
            absorb(result, set(missing))
            missing = set(options_by_material) - set(choices)

        if missing:
            labels = [materials[key]["name"] for key in sorted(missing)]
            raise AgentResponseError(
                "Снабженец не завершил выбор предложений для: "
                + ", ".join(labels)
            )

        proposal = build_purchase_plan(analysis, choices)
        result_note = {
            "choices": choices,
            "reasoning": reasoning,
            "summary": summary,
            "completion_retries": retries,
            "revision_round": round_number,
            "model": model,
            "model_calls": self.calls,
            "context_messages": len(self.history),
        }
        bus.send(
            self.name,
            "coordinator",
            "purchase_proposal",
            "Снабженец передал проект закупки на независимую проверку",
            {
                "choices": choices,
                "orders": proposal["orders"],
                "unfulfilled": proposal["unfulfilled"],
                "total_cost": proposal["total_cost"],
                "currency": proposal["currency"],
                "reasoning": reasoning,
                "summary": summary,
                "revision_round": round_number,
            },
            round_number,
        )
        return proposal, {
            "mode": "ollama",
            "note": result_note,
            "llm_call_ms": total_call_ms,
            "llm_error": None,
        }


class CoordinatorAgent(AgentSession):
    name = "coordinator"

    def __init__(self, ollama: OllamaClient, reporter=None) -> None:
        super().__init__(ollama, self.name, reporter)

    def review(
        self,
        analysis: dict[str, Any],
        proposal: dict[str, Any],
        validation: dict[str, Any],
        bus: MessageBus,
        model: str,
        round_number: int,
        examples: list[dict[str, Any]] | None = None,
        can_request_revision: bool = True,
    ) -> dict[str, Any]:
        analyst_reports = [
            message.payload for message in bus.inbox(self.name)
            if message.message_type == "analysis_report"
        ]
        procurement_reports = [
            message.payload for message in bus.inbox(self.name)
            if message.message_type == "purchase_proposal"
        ]
        if not analyst_reports or not procurement_reports:
            raise AgentResponseError(
                "Координатор не получил отчёт аналитика и проект снабженца."
            )
        result = self._chat(
            model,
            COORDINATOR_PROMPT,
            {
                "independent_validation": validation,
                "latest_proposal": proposal,
                "analyst_messages": analyst_reports[-3:],
                "procurement_messages": procurement_reports[-3:],
                "reviewed_examples": examples or [],
                "round": round_number,
            },
            "Независимая проверка проекта закупки, бюджета и рисков",
        )
        decision = result.get("decision")
        revision_action = result.get("revision_action")
        if not isinstance(decision, str) or decision not in {"approve", "revise", "block"}:
            raise AgentResponseError("Координатор: decision должен быть approve, revise или block.")
        if not isinstance(revision_action, str) or revision_action not in {
            "budget_optimize", "resolve_supply_risk", "none"
        }:
            raise AgentResponseError("Координатор: неверное revision_action.")
        summary = _required_text(result, "summary", "Координатор")
        attention = result.get("attention")
        if not isinstance(attention, list) or not all(
            isinstance(item, str) and item.strip() for item in attention
        ):
            raise AgentResponseError(
                "Координатор: attention должен быть массивом непустых строк."
            )

        if (
            not validation["can_approve"]
            and validation["status"] != "NO_PURCHASE_NEEDED"
            and decision == "approve"
        ):
            effective_decision = "revise" if can_request_revision else "block"
            summary = "Независимая проверка не разрешила подтверждение; требуется пересмотр."
        elif decision == "revise" and not can_request_revision:
            effective_decision = "block"
        else:
            effective_decision = decision
        can_approve = bool(validation["can_approve"]) and effective_decision == "approve"
        issues = list(validation["issues"])
        if validation["can_approve"] and effective_decision == "block":
            issues.append("Координатор заблокировал заявку.")
        if validation["can_approve"] and effective_decision == "revise":
            issues.append("Координатор запросил дополнительный пересмотр.")

        status = (
            "NO_PURCHASE_NEEDED"
            if validation["status"] == "NO_PURCHASE_NEEDED" and effective_decision == "approve"
            else "READY_FOR_APPROVAL" if can_approve
            else "NEEDS_REVIEW"
        )
        review = {
            **validation,
            "status": status,
            "can_approve": can_approve,
            "issues": issues,
            "summary": summary,
            "attention": attention[:8],
            "decision": effective_decision,
            "revision_action": revision_action,
            "round": round_number,
            "mode": "ollama",
            "llm_call_ms": self.ollama.last_call_ms,
            "llm_error": None,
        }
        if can_approve or status == "NO_PURCHASE_NEEDED":
            bus.send(
                self.name, "human",
                "approval_ready" if can_approve else "no_order_required",
                "Координатор завершил проверку", review, round_number,
            )
        elif effective_decision == "revise" and can_request_revision:
            action = revision_action
            if action == "none":
                action = (
                    "budget_optimize"
                    if any("Бюджет превышен" in issue for issue in validation["issues"])
                    else "resolve_supply_risk"
                )
            request = {
                "action": action,
                "issues": issues,
                "instruction": (
                    "Пересмотри выбор поставщиков и предложи минимально затратный безопасный вариант."
                    if action == "budget_optimize"
                    else "Пересмотри поставщиков и сроки, не нарушая ограничения."
                ),
            }
            bus.send(
                self.name, "procurement", "revision_request",
                "Координатор запросил пересмотр закупки", request, round_number,
            )
            bus.send(
                self.name, "analyst", "risk_feedback",
                "Координатор передал замечания аналитику", request, round_number,
            )
        else:
            bus.send(
                self.name, "human", "final_review_blocked",
                "Координатор заблокировал заявку", review, round_number,
            )
        return review
