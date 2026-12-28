"""Specialized LLM agents. Business arithmetic and hard constraints stay deterministic."""
from __future__ import annotations

from typing import Any

from .domain import build_purchase_plan
from .messaging import MessageBus
from .ollama import OllamaClient, OllamaError


ANALYST_PROMPT = (
    "Ты автономный агент-аналитик производственного склада. "
    "Изучи переданные расчёты и историю сообщений. Определи приоритеты и риски. "
    "Не придумывай и не пересчитывай числа. Передай снабженцу короткий деловой отчёт. "
    "Верни JSON с полями headline (строка), risks (массив строк), "
    "priority_skus (массив SKU из входных данных), handoff (строка)."
)

SUPPLIER_PROMPT = (
    "Ты автономный агент-снабженец. Используй отчёт аналитика и проверенные варианты "
    "поставщиков. Самостоятельно выбери ровно одного поставщика для каждого SKU, у которого "
    "есть eligible_options. Выбирай только точное имя из вариантов этого SKU. "
    "Не меняй объём, цену, срок и единицы: они рассчитаны программой. "
    "Учитывай запрос координатора и при budget_optimize минимизируй стоимость. "
    "Верни JSON: choices — массив объектов {sku, supplier, reason}; summary — строка. "
    "Если допустимых вариантов нет, choices должен быть пустым массивом."
)

COORDINATOR_PROMPT = (
    "Ты автономный агент-координатор. Прочитай отчёты аналитика и снабженца, проект заявки "
    "и независимую проверку программы. Самостоятельно реши: approve, revise или block. "
    "Никогда не разрешай подтверждение, если independent_validation.can_approve=false. "
    "Если есть устранимые замечания, выбери revise и revision_action: budget_optimize "
    "или resolve_supply_risk. Если всё безопасно и проверка пройдена — approve. "
    "Верни JSON: decision, revision_action (или none), summary, attention (массив строк)."
)


def _required_text(data: dict[str, Any], key: str, agent: str, limit: int = 420) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise OllamaError(f"{agent}: модель не вернула обязательное поле {key}.")
    return value.strip()[:limit]


class AnalystAgent:
    name = "analyst"

    def __init__(self, ollama: OllamaClient) -> None:
        self.ollama = ollama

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
                "sku": item["sku"],
                "name": item["name"],
                "stock": item["stock"],
                "daily_need": item["daily_need"],
                "days_until_empty": item["days_until_empty"],
                "needs_order": item["needs_order"],
                "eligible_suppliers": [
                    option["supplier"] for option in item["eligible_options"]
                ],
            }
            for item in analysis["materials"]
        ]
        result = self.ollama.chat_json(
            model,
            ANALYST_PROMPT,
            {
                "inventory": compact,
                "previous_messages": messages[-8:],
                "reviewed_examples": examples,
                "round": round_number,
            },
        )
        headline = _required_text(result, "headline", "Аналитик")
        handoff = _required_text(result, "handoff", "Аналитик")
        risks = result.get("risks")
        priorities = result.get("priority_skus")
        known_skus = {item["sku"] for item in analysis["materials"]}
        if not isinstance(risks, list) or not all(isinstance(value, str) for value in risks):
            raise OllamaError("Аналитик: поле risks должно быть массивом строк.")
        if not isinstance(priorities, list) or not all(
            isinstance(value, str) and value in known_skus for value in priorities
        ):
            raise OllamaError("Аналитик: поле priority_skus содержит неверный SKU.")
        note = {
            "headline": headline,
            "risks": [value.strip()[:180] for value in risks[:5]],
            "priority_skus": list(dict.fromkeys(priorities))[:10],
            "handoff": handoff,
        }
        bus.send(
            self.name,
            "procurement",
            "analysis_report",
            "Аналитик передал результаты проверки склада",
            note,
            round_number,
        )
        return {
            "mode": "ollama",
            "note": note,
            "llm_call_ms": self.ollama.last_call_ms,
            "llm_error": None,
        }


class SupplierAgent:
    name = "procurement"

    def __init__(self, ollama: OllamaClient) -> None:
        self.ollama = ollama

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
        options_by_sku = {
            item["sku"]: item["eligible_options"]
            for item in analysis["materials"]
            if item["eligible_options"]
        }
        eligible_payload = {
            sku: [
                {
                    "supplier": option["supplier"],
                    "lead_time_days": option["lead_time_days"],
                    "unit_price": option["unit_price"],
                    "quantity": option["quantity"],
                    "total_cost": option["total_cost"],
                    "reliability": option["reliability"],
                }
                for option in options
            ]
            for sku, options in options_by_sku.items()
        }
        result = self.ollama.chat_json(
            model,
            SUPPLIER_PROMPT,
            {
                "analyst_reports": analyst_messages[-2:],
                "coordinator_revision": revision,
                "revision_round": round_number,
                "reviewed_examples": examples or [],
                "eligible_options": eligible_payload,
            },
        )
        raw_choices = result.get("choices")
        if not isinstance(raw_choices, list):
            raise OllamaError("Снабженец: поле choices должно быть массивом.")
        choices: dict[str, str] = {}
        reasoning: dict[str, str] = {}
        for item in raw_choices:
            if not isinstance(item, dict):
                raise OllamaError("Снабженец: некорректный элемент choices.")
            sku = item.get("sku")
            supplier = item.get("supplier")
            allowed = {option["supplier"] for option in options_by_sku.get(sku, [])}
            if sku not in options_by_sku or supplier not in allowed or sku in choices:
                raise OllamaError("Снабженец выбрал неизвестный или повторный вариант поставщика.")
            reason = item.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise OllamaError(f"Снабженец не объяснил выбор для материала {sku}.")
            choices[sku] = supplier
            reasoning[sku] = reason.strip()[:200]

        missing = set(options_by_sku) - set(choices)
        if missing:
            raise OllamaError(
                "Снабженец не выбрал поставщика для всех доступных материалов: "
                + ", ".join(sorted(missing))
            )
        summary = _required_text(result, "summary", "Снабженец")
        proposal = build_purchase_plan(analysis, choices)
        result_note = {
            "choices": choices,
            "reasoning": reasoning,
            "summary": summary,
            "revision_round": round_number,
        }
        bus.send(
            self.name,
            "coordinator",
            "purchase_proposal",
            "Снабженец передал проект заявки на проверку",
            {
                "choices": choices,
                "total_cost": proposal["total_cost"],
                "orders": proposal["orders"],
                "unfulfilled": proposal["unfulfilled"],
                "reasoning": reasoning,
                "summary": summary,
                "revision_round": round_number,
            },
            round_number,
        )
        return proposal, {
            "mode": "ollama",
            "note": result_note,
            "llm_call_ms": self.ollama.last_call_ms,
            "llm_error": None,
        }


class CoordinatorAgent:
    name = "coordinator"

    def __init__(self, ollama: OllamaClient) -> None:
        self.ollama = ollama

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
        result = self.ollama.chat_json(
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
        )
        decision = result.get("decision")
        revision_action = result.get("revision_action")
        if decision not in {"approve", "revise", "block"}:
            raise OllamaError("Координатор: decision должен быть approve, revise или block.")
        if revision_action not in {"budget_optimize", "resolve_supply_risk", "none"}:
            raise OllamaError("Координатор: неверное значение revision_action.")
        summary = _required_text(result, "summary", "Координатор")
        attention = result.get("attention")
        if not isinstance(attention, list) or not all(isinstance(value, str) for value in attention):
            raise OllamaError("Координатор: поле attention должно быть массивом строк.")

        if not validation["can_approve"] and decision == "approve":
            # Never let a model override a failed deterministic safety check.
            effective_decision = "revise" if can_request_revision else "block"
            summary = (
                "Независимая проверка заблокировала заявку. "
                "Перед подтверждением требуется устранить замечания."
            )
        elif decision == "revise" and not can_request_revision:
            effective_decision = "block"
        else:
            effective_decision = decision
        can_approve = bool(validation["can_approve"]) and effective_decision == "approve"
        issues = list(validation["issues"])
        if validation["can_approve"] and effective_decision == "block":
            issues.append("Координатор заблокировал заявку для дополнительной проверки.")
        if validation["can_approve"] and effective_decision == "revise":
            issues.append("Координатор запросил дополнительный пересмотр заявки.")

        review = {
            **validation,
            "status": (
                "NO_PURCHASE_NEEDED"
                if validation["status"] == "NO_PURCHASE_NEEDED" and decision != "block"
                else "READY_FOR_APPROVAL" if can_approve
                else "NEEDS_REVIEW"
            ),
            "can_approve": can_approve,
            "issues": issues,
            "summary": summary,
            "attention": attention[:6],
            "decision": effective_decision,
            "revision_action": revision_action,
            "round": round_number,
            "mode": "ollama",
            "llm_call_ms": self.ollama.last_call_ms,
            "llm_error": None,
        }

        if can_approve or review["status"] == "NO_PURCHASE_NEEDED":
            bus.send(
                self.name,
                "human",
                "approval_ready" if can_approve else "no_order_required",
                "Результат проверки координатора",
                review,
                round_number,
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
                    "Повторно выбери поставщиков и минимизируй итоговую стоимость."
                    if action == "budget_optimize"
                    else "Проверь альтернативные варианты поставки, не нарушая сроки и мощности."
                ),
            }
            bus.send(
                self.name,
                "procurement",
                "revision_request",
                "Координатор запросил пересмотр заявки",
                request,
                round_number,
            )
            bus.send(
                self.name,
                "analyst",
                "risk_feedback",
                "Координатор передал замечания по рискам",
                request,
                round_number,
            )
        else:
            bus.send(
                self.name,
                "human",
                "final_review_blocked",
                "Координатор завершил согласование с замечаниями",
                review,
                round_number,
            )
        return review
