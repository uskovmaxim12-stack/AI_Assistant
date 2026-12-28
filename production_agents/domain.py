"""Deterministic production, inventory, supplier and budget calculations."""
from __future__ import annotations

import copy
import math
from typing import Any


def apply_inputs(base: dict[str, Any], inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    scenario = copy.deepcopy(base)
    values = inputs or {}
    production = scenario["production"]

    limits = {
        "daily_units": (1, 100_000),
        "budget": (0, 1_000_000_000),
        "extra_delay_days": (0, 365),
    }
    for key, (minimum, maximum) in limits.items():
        if key not in values:
            continue
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Поле {key} должно быть числом.")
        if not minimum <= value <= maximum:
            raise ValueError(f"Поле {key}: допустимый диапазон {minimum}–{maximum}.")
        production[key] = value

    stock_overrides = values.get("stocks", {})
    if not isinstance(stock_overrides, dict):
        raise ValueError("Поле stocks должно быть объектом.")
    known = {item["sku"] for item in scenario["materials"]}
    for sku, value in stock_overrides.items():
        if sku not in known:
            raise ValueError(f"Неизвестный материал: {sku}.")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1_000_000_000:
            raise ValueError(f"Некорректный остаток для {sku}.")
        next(item for item in scenario["materials"] if item["sku"] == sku)["stock"] = value

    return scenario


def round_up_to_pack(quantity: float, pack_size: float) -> int:
    if quantity <= 0:
        return 0
    return int(math.ceil(quantity / pack_size) * pack_size)


def analyse_inventory(scenario: dict[str, Any]) -> dict[str, Any]:
    production = scenario["production"]
    daily_units = production["daily_units"]
    delay = production["extra_delay_days"]
    result: list[dict[str, Any]] = []

    for material in scenario["materials"]:
        daily_need = daily_units * material["per_unit"]
        stock = material["stock"]
        days_until_empty = stock / daily_need if daily_need else math.inf
        suppliers = [item for item in scenario["suppliers"] if item["sku"] == material["sku"]]
        effective_leads = [
            item["lead_time_days"] + delay
            for item in suppliers
        ]
        fastest_lead = min(effective_leads) if effective_leads else production["max_delivery_days"] + 1
        reorder_point = daily_need * (fastest_lead + production["safety_days"])
        needs_order = stock <= reorder_point
        options: list[dict[str, Any]] = []

        for supplier in suppliers:
            lead = supplier["lead_time_days"] + delay
            target_stock = daily_need * (lead + production["target_cover_days"])
            quantity = round_up_to_pack(
                max(0, target_stock - stock),
                material["pack_size"],
            )
            arrives_before_stockout = lead < days_until_empty
            within_delivery_limit = lead <= production["max_delivery_days"]
            capacity_ok = quantity <= supplier["capacity"]
            eligible = needs_order and arrives_before_stockout and within_delivery_limit and capacity_ok

            options.append({
                "supplier": supplier["name"],
                "lead_time_days": lead,
                "unit_price": supplier["unit_price"],
                "capacity": supplier["capacity"],
                "reliability": supplier["reliability"],
                "quantity": quantity,
                "total_cost": round(quantity * supplier["unit_price"], 2),
                "stock_at_arrival": round(stock - daily_need * lead, 3),
                "arrives_before_stockout": arrives_before_stockout,
                "within_delivery_limit": within_delivery_limit,
                "capacity_ok": capacity_ok,
                "eligible": eligible,
            })

        eligible_options = [option for option in options if option["eligible"]]
        eligible_options.sort(
            key=lambda item: (
                item["total_cost"],
                item["lead_time_days"],
                -item["reliability"],
            )
        )
        result.append({
            "sku": material["sku"],
            "name": material["name"],
            "unit": material["unit"],
            "stock": stock,
            "daily_need": round(daily_need, 3),
            "days_until_empty": round(days_until_empty, 2) if math.isfinite(days_until_empty) else None,
            "reorder_point": round(reorder_point, 2),
            "needs_order": needs_order,
            "eligible_options": eligible_options,
            "supplier_options": options,
        })

    return {
        "daily_units": daily_units,
        "max_delivery_days": production["max_delivery_days"],
        "budget": production["budget"],
        "materials": result,
    }


def build_purchase_plan(
    analysis: dict[str, Any],
    choices: dict[str, str] | None = None,
) -> dict[str, Any]:
    choices = choices or {}
    eligible_skus = {
        item["sku"] for item in analysis["materials"] if item["eligible_options"]
    }
    unknown_choices = set(choices) - eligible_skus
    missing_choices = eligible_skus - set(choices)
    if unknown_choices:
        raise ValueError("Выбран неизвестный или недоступный материал: " + ", ".join(sorted(unknown_choices)))
    if missing_choices:
        raise ValueError("Агент-снабженец не выбрал поставщика для: " + ", ".join(sorted(missing_choices)))

    orders: list[dict[str, Any]] = []
    no_order: list[dict[str, Any]] = []
    unfulfilled: list[dict[str, Any]] = []

    for item in analysis["materials"]:
        if not item["needs_order"]:
            no_order.append({
                "sku": item["sku"],
                "material": item["name"],
                "reason": "Текущий запас покрывает расход до безопасной точки повторного заказа.",
            })
            continue

        options = item["eligible_options"]
        if not options:
            unfulfilled.append({
                "sku": item["sku"],
                "material": item["name"],
                "reason": "Нет поставщика, который успевает до исчерпания запаса и может поставить нужный объём.",
            })
            continue

        selected = next(
            (option for option in options if option["supplier"] == choices[item["sku"]]),
            None,
        )
        if selected is None:
            raise ValueError(
                f"Недопустимый поставщик для материала {item['sku']}."
            )
        orders.append({
            "sku": item["sku"],
            "material": item["name"],
            "quantity": selected["quantity"],
            "unit": item["unit"],
            "supplier": selected["supplier"],
            "lead_time_days": selected["lead_time_days"],
            "unit_price": selected["unit_price"],
            "total_cost": selected["total_cost"],
            "stock_at_arrival": selected["stock_at_arrival"],
            "reliability": selected["reliability"],
            "capacity": selected["capacity"],
        })

    total_cost = round(sum(order["total_cost"] for order in orders), 2)
    return {
        "orders": orders,
        "no_order": no_order,
        "unfulfilled": unfulfilled,
        "total_cost": total_cost,
        "budget": analysis["budget"],
        "budget_remaining": round(analysis["budget"] - total_cost, 2),
    }


def validate_purchase_plan(
    analysis: dict[str, Any],
    proposal: dict[str, Any],
) -> dict[str, Any]:
    issues: list[str] = []
    for item in proposal["unfulfilled"]:
        issues.append(f"{item['material']}: {item['reason']}")

    for order in proposal["orders"]:
        if order["stock_at_arrival"] <= 0:
            issues.append(f"{order['material']}: запас закончится до поставки.")
        if order["quantity"] > order["capacity"]:
            issues.append(f"{order['material']}: объём превышает мощность поставщика.")

    verified_total = round(
        sum(order["quantity"] * order["unit_price"] for order in proposal["orders"]),
        2,
    )
    if verified_total != proposal["total_cost"]:
        issues.append("Контрольная сумма заявки не совпадает с пересчётом координатора.")
    if verified_total > proposal["budget"]:
        issues.append(
            f"Бюджет превышен на {verified_total - proposal['budget']:.2f}."
        )

    if not proposal["orders"] and not proposal["unfulfilled"]:
        status = "NO_PURCHASE_NEEDED"
    elif issues:
        status = "NEEDS_REVIEW"
    else:
        status = "READY_FOR_APPROVAL"

    return {
        "status": status,
        "can_approve": status == "READY_FOR_APPROVAL",
        "issues": issues,
        "verified_total": verified_total,
        "budget": proposal["budget"],
        "budget_remaining": round(proposal["budget"] - verified_total, 2),
        "human_confirmation_required": status == "READY_FOR_APPROVAL",
    }
