"""Specialized agents. LLMs decide within verified choices; Python owns arithmetic."""
from __future__ import annotations

from typing import Any

from .domain import build_purchase_plan
from .messaging import MessageBus
from .ollama import OllamaClient, OllamaError


ANALYST_PROMPT = (
    "Ты автономный агент-аналитик производственного склада. "
    "Изучи переданные расчёты и историю сообщений. Определи приоритеты и риски. "
    "Не придумывай и не пересчитывай числа. Передай снабженцу короткий деловой отчёт. "
    "Верни только JSON-объект с полями headline, risks (массив строк), priority_skus (массив строк), handoff."
)

SUPPLIER_PROMPT = (
    "Ты автономный агент-снабженец. Ты получил отчёт аналитика и список уже проверенных "
    "вариантов поставщиков. Самостоятельно выбери поставщика для каждого материала. "
    "Выбирай только точное имя из eligible_options. Не меняй объём, цену, срок и единицы: "
    "они рассчитаны системой. При запросе пересмотра из-за бюджета предпочитай минимальную "
    "итоговую стоимость, при других рисках предпочитай наиболее надёжный вариант среди "
    "быстрых. Верни только JSON: choices — массив объектов sku, supplier, reason; "
    "summary — краткое обоснование."
)

COORDINATOR_PROMPT = (
    "Ты автономный агент-координатор. Прочитай отчёты, историю сообщений и независимую "
    "проверку программы. Объясни статус и риски. Не меняй числа и не отменяй замечания "
    "валидатора. Решение о допуске к подтверждению уже принято проверкой. "
    "Верни только JSON с полями summary и attention."
)


def _short_text(value: Any, default: str, limit: int = 420) -> str:
    if not isinstance(value, str) or not value.strip():
        return default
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
        model: str | None,
        bus: MessageBus,
        round_number: int = 1,
    ) -> dict[str, Any]:
        compact = []
        for item in analysis["materials"]:
            compact.append({
                "sku": item["sku"],
                "name": item["name"],
                "stock": item["stock"],
                "daily_need": item["daily_need"],
                "days_until_empty": item["days_until_empty"],
                "needs_order": item["needs_order"],
                "eligible_suppliers": [
                    option["supplier"] for option in item["eligible_options"]
                ],
            })

        fallback_risks = [
            f"{item['name']}: запас закончится примерно через {item['days_until_empty']} дн."
            for item in analysis["materials"]
            if item["days_until_empty"] is not None and item["days_until_empty"] < 6
        ]
        fallback = {
            "headline": "Проверка складских остатков завершена.",
            "risks": fallback_risks or ["Критических рисков по срокам исчерпания не выявлено."],
            "priority_skus": [
                item["sku"] for item in analysis["materials"] if item["needs_order"]
            ],
            "handoff": "Передаю снабженцу список материалов и безопасные варианты поставщиков.",
        }
        note = fallback
        mode = "rules"
        llm_error = None

        if model:
            try:
                result = self.ollama.chat_json(
                    model,
                    ANALYST_PROMPT,
                    {
                        "inventory": compact,
                        "previous_messages": messages[-8:],
                        "reviewed_examples": examples,
                    },
                )
                note = {
                    "headline": _short_text(result.get("headline"), fallback["headline"]),
                    "risks": [
                        _short_text(value, "", 180)
                        for value in result.get("risks", [])[:5]
                        if isinstance(value, str)
                    ] or fallback["risks"],
                    "priority_skus": [
                        sku for sku in result.get("priority_skus", [])
                        if sku in {item["sku"] for item in analysis["materials"]}
                    ][:10],
                    "handoff": _short_text(result.get("handoff"), fallback["handoff"]),
                }
                mode = "ollama"
            except (OllamaError, TypeError, AttributeError) as exc:
                llm_error = str(exc)

        bus.send(
            self.name,
            "procurement",
            "analysis_report",
            "Аналитик передал результаты проверки склада",
            note,
            round_number,
        )
        return {"mode": mode, "note": note, "llm_call_ms": self.ollama.last_call_ms if model else 0, "llm_error": llm_error}


class SupplierAgent:
    name = "procurement"

    def __init__(self, ollama: OllamaClient) -> None:
        self.ollama = ollama

    def prepare(
        self,
        analysis: dict[str, Any],
        bus: MessageBus,
        model: str | None,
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
        budget_revision = revision.get("action") == "budget_optimize"

        options_by_sku: dict[str, list[dict[str, Any]]] = {}
        for item in analysis["materials"]:
            options_by_sku[item["sku"]] = item["eligible_options"]

        choices: dict[str, str] = {}
        reasoning: dict[str, str] = {}
        fallback_choices: dict[str, str] = {}

        for sku, options in options_by_sku.items():
            if not options:
                continue
            ranked = sorted(
                options,
                key=lambda option: (
                    option["total_cost"],
                    option["lead_time_days"],
                    -option["reliability"],
                ),
            )
            fallback_choices[sku] = ranked[0]["supplier"]

        llm_used = False
        llm_error = None
        if model and options_by_sku:
            try:
                result = self.ollama.chat_json(
                    model,
                    SUPPLIER_PROMPT,
                    {
                        "analyst_reports": analyst_messages[-2:],
                        "coordinator_revision": revision,
                        "revision_round": round_number,
                        "selection_mode": "minimum_total_cost" if budget_revision else "balanced",
                        "reviewed_examples": examples or [],
                        "eligible_options": {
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
                        },
                    },
                )
                llm_used = True
                for item in result.get("choices", []):
                    if not isinstance(item, dict):
                        continue
                    sku = item.get("sku")
                    supplier = item.get("supplier")
                    allowed = {
                        option["supplier"] for option in options_by_sku.get(sku, [])
                    }
                    if supplier in allowed:
                        choices[sku] = supplier
                        reasoning[sku] = _short_text(
                            item.get("reason"),
                            "Выбран допустимый поставщик.",
                            200,
                        )
            except (OllamaError, TypeError, AttributeError) as exc:
                llm_error = str(exc)
                choices = {}

        # A coordinator's budget revision is authoritative: choose the cheapest
        # validated option even if the language model suggested another supplier.
        if budget_revision:
            choices = dict(fallback_choices)
            reasoning = {
                sku: "Пересмотрено по запросу координатора: минимальная проверенная стоимость."
                for sku in choices
            }
        else:
            for sku, supplier in fallback_choices.items():
                choices.setdefault(sku, supplier)
                reasoning.setdefault(sku, "Выбран допустимый вариант с учётом цены и срока.")

        proposal = build_purchase_plan(analysis, choices)
        result_note = {
            "choices": choices,
            "reasoning": reasoning,
            "summary": (
                f"Сформирована заявка на {proposal['total_cost']:.2f}. "
                f"Позиций: {len(proposal['orders'])}; неразрешённых дефицитов: "
                f"{len(proposal['unfulfilled'])}."
            ),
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
                "summary": result_note["summary"],
                "revision_round": round_number,
            },
            round_number,
        )
        return proposal, {"mode": "ollama" if llm_used else "rules", "note": result_note, "llm_call_ms": self.ollama.last_call_ms if model and options_by_sku else 0, "llm_error": llm_error}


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
        model: str | None,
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

        default_summary = (
            "Проверка пройдена. Заявка может быть передана человеку на подтверждение."
            if validation["can_approve"]
            else "Заявка требует пересмотра. Подтверждение заблокировано до устранения замечаний."
        )
        summary = default_summary
        mode = "rules"
        llm_error = None
        if model:
            try:
                result = self.ollama.chat_json(
                    model,
                    COORDINATOR_PROMPT,
                    {
                        "independent_validation": validation,
                        "latest_proposal": proposal,
                        "analyst_messages": analyst_reports[-2:],
                        "procurement_messages": procurement_reports[-2:],
                        "reviewed_examples": examples or [],
                    },
                )
                summary = _short_text(result.get("summary"), default_summary)
                mode = "ollama"
            except (OllamaError, TypeError, AttributeError) as exc:
                llm_error = str(exc)

        review = {
            **validation,
            "summary": summary,
            "round": round_number,
            "mode": mode,
            "llm_call_ms": self.ollama.last_call_ms if model else 0,
            "llm_error": llm_error,
        }

        if validation["can_approve"] or validation["status"] == "NO_PURCHASE_NEEDED":
            bus.send(
                self.name,
                "human",
                "approval_ready" if validation["can_approve"] else "no_order_required",
                "Результат проверки координатора",
                review,
                round_number,
            )
        elif can_request_revision:
            action = (
                "budget_optimize"
                if any("Бюджет превышен" in issue for issue in validation["issues"])
                else "resolve_supply_risk"
            )
            request = {
                "action": action,
                "issues": validation["issues"],
                "instruction": (
                    "Сравни поставщиков ещё раз и минимизируй итоговую стоимость."
                    if action == "budget_optimize"
                    else "Проверь, есть ли другой допустимый вариант поставки. Не нарушай сроки и мощность."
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
