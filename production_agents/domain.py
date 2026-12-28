"""Company-neutral inventory forecasting and procurement constraints."""
from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any


ACTIVE_ORDER_STATES = {"planned", "in_progress"}


def _ceil_pack(quantity: float, pack_size: float) -> float:
    if quantity <= 0:
        return 0.0
    return round(math.ceil((quantity - 1e-10) / pack_size) * pack_size, 6)


def _current_stock(material: dict[str, Any], movements: list[dict[str, Any]]) -> float:
    balance = float(material["opening_stock"])
    for movement in movements:
        if movement["material_id"] != material["id"]:
            continue
        if movement["type"] == "receipt":
            balance += movement["quantity"]
        elif movement["type"] == "consumption":
            balance -= movement["quantity"]
        else:
            balance += movement["quantity"]
    return round(balance, 6)


def analyse_inventory(workspace: dict[str, Any], as_of: date | None = None) -> dict[str, Any]:
    """Forecast each material from the actual workspace's BOM, orders and movements."""
    today = as_of or date.today()
    settings = workspace["settings"]
    horizon = int(settings["planning_horizon_days"])
    horizon_end = today + timedelta(days=horizon)
    materials = workspace["materials"]
    products = {item["id"]: item for item in workspace["products"]}
    supplier_by_id = {item["id"]: item for item in workspace["suppliers"]}
    movements = workspace["movements"]

    bom_by_product: dict[str, list[dict[str, Any]]] = {}
    for row in workspace["bom"]:
        bom_by_product.setdefault(row["product_id"], []).append(row)

    active_orders = []
    for order in workspace["production_orders"]:
        if order["status"] not in ACTIVE_ORDER_STATES:
            continue
        planned_date = date.fromisoformat(order["planned_date"])
        if today <= planned_date <= horizon_end:
            active_orders.append({**order, "_planned_date": planned_date})

    material_results: list[dict[str, Any]] = []
    for material in materials:
        stock = _current_stock(material, movements)
        planned_demand = 0.0
        demand_by_date: dict[date, float] = {}
        linked_products: set[str] = set()

        for order in active_orders:
            for bom_row in bom_by_product.get(order["product_id"], []):
                if bom_row["material_id"] != material["id"]:
                    continue
                required = float(order["quantity"]) * float(bom_row["quantity_per_unit"])
                planned_demand += required
                demand_by_date[order["_planned_date"]] = (
                    demand_by_date.get(order["_planned_date"], 0.0) + required
                )
                linked_products.add(products[order["product_id"]]["name"])

        recent_consumption = sum(
            movement["quantity"]
            for movement in movements
            if movement["material_id"] == material["id"]
            and movement["type"] == "consumption"
            and today - timedelta(days=30) < date.fromisoformat(movement["date"]) <= today
        )
        historical_daily = recent_consumption / 30.0
        planned_daily = planned_demand / max(horizon, 1)
        daily_demand = max(historical_daily, planned_daily)
        safety_buffer = max(
            float(material["safety_stock"]),
            daily_demand * float(settings["safety_days"]),
        )
        target_stock = planned_demand + max(float(material["minimum_stock"]), safety_buffer)
        required_quantity = max(0.0, target_stock - stock)
        days_cover = stock / daily_demand if daily_demand > 0 else None
        first_need_date = min(demand_by_date) if demand_by_date else None
        days_until_first_need = (
            max(0, (first_need_date - today).days) if first_need_date else None
        )

        options: list[dict[str, Any]] = []
        for offer in workspace["offers"]:
            if offer["material_id"] != material["id"]:
                continue
            supplier = supplier_by_id[offer["supplier_id"]]
            quantity = _ceil_pack(
                max(required_quantity, float(offer["min_order_qty"])),
                float(offer["pack_size"]),
            )
            arrival_date = today + timedelta(days=offer["lead_time_days"])
            planned_consumption_before_arrival = sum(
                demand for due_date, demand in demand_by_date.items()
                if due_date <= arrival_date
            )
            stock_at_arrival = (
                stock
                - historical_daily * offer["lead_time_days"]
                - planned_consumption_before_arrival
            )
            capacity_ok = quantity <= float(offer["max_quantity"])
            future_need_after_arrival = (
                first_need_date is None or first_need_date >= arrival_date
            )
            arrives_before_stockout = (
                stock_at_arrival >= -1e-6
                and (future_need_after_arrival or stock_at_arrival > 0)
            )
            currency_ok = offer["currency"] == workspace["company"]["currency"]
            options.append({
                "offer_id": offer["id"],
                "supplier_id": supplier["id"],
                "supplier": supplier["name"],
                "lead_time_days": offer["lead_time_days"],
                "unit_price": offer["unit_price"],
                "currency": offer["currency"],
                "quantity": quantity,
                "min_order_qty": offer["min_order_qty"],
                "pack_size": offer["pack_size"],
                "max_quantity": offer["max_quantity"],
                "total_cost": round(quantity * offer["unit_price"], 2),
                "reliability": offer["reliability"],
                "stock_at_arrival": round(stock_at_arrival, 3),
                "capacity_ok": capacity_ok,
                "arrives_before_stockout": arrives_before_stockout,
                "currency_ok": currency_ok,
                "eligible": (
                    required_quantity > 0
                    and capacity_ok
                    and arrives_before_stockout
                    and currency_ok
                ),
            })

        eligible_options = [option for option in options if option["eligible"]]
        eligible_options.sort(key=lambda option: (
            option["total_cost"],
            option["lead_time_days"],
            -option["reliability"],
        ))
        material_results.append({
            "material_id": material["id"],
            "sku": material["sku"],
            "name": material["name"],
            "unit": material["unit"],
            "stock": stock,
            "opening_stock": material["opening_stock"],
            "minimum_stock": material["minimum_stock"],
            "safety_buffer": round(safety_buffer, 3),
            "planned_demand": round(planned_demand, 3),
            "recent_consumption_30d": round(recent_consumption, 3),
            "daily_demand": round(daily_demand, 4),
            "days_until_empty": round(days_cover, 2) if days_cover is not None else None,
            "days_until_first_need": days_until_first_need,
            "first_need_date": first_need_date.isoformat() if first_need_date else None,
            "linked_products": sorted(linked_products),
            "target_stock": round(target_stock, 3),
            "required_quantity": round(required_quantity, 3),
            "needs_order": required_quantity > 0,
            "supplier_options": options,
            "eligible_options": eligible_options,
            "no_offer_reason": (
                "Нет подходящего предложения в валюте предприятия."
                if required_quantity > 0 and not eligible_options
                else None
            ),
        })

    return {
        "as_of": today.isoformat(),
        "horizon_days": horizon,
        "horizon_end": horizon_end.isoformat(),
        "budget": float(settings["budget"]),
        "currency": workspace["company"]["currency"],
        "company": workspace["company"]["name"],
        "active_production_orders": len(active_orders),
        "materials": material_results,
    }


def build_purchase_plan(
    analysis: dict[str, Any],
    choices: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build orders only from explicit supplier-agent offer IDs."""
    choices = choices or {}
    eligible_ids = {
        item["material_id"]
        for item in analysis["materials"]
        if item["eligible_options"]
    }
    unknown_choices = set(choices) - eligible_ids
    missing_choices = eligible_ids - set(choices)
    if unknown_choices:
        raise ValueError("Выбран неизвестный или недопустимый материал.")
    if missing_choices:
        raise ValueError(
            "Агент-снабженец не выбрал предложение для материалов: "
            + ", ".join(sorted(missing_choices))
        )

    orders: list[dict[str, Any]] = []
    no_order: list[dict[str, Any]] = []
    unfulfilled: list[dict[str, Any]] = []
    for item in analysis["materials"]:
        if not item["needs_order"]:
            no_order.append({
                "material_id": item["material_id"],
                "material": item["name"],
                "reason": "Прогнозный остаток покрывает план и страховой запас.",
            })
            continue
        if not item["eligible_options"]:
            unfulfilled.append({
                "material_id": item["material_id"],
                "sku": item["sku"],
                "material": item["name"],
                "required_quantity": item["required_quantity"],
                "reason": item["no_offer_reason"] or "Нет безопасного предложения поставщика.",
            })
            continue

        offer_id = choices[item["material_id"]]
        selected = next(
            (option for option in item["eligible_options"] if option["offer_id"] == offer_id),
            None,
        )
        if selected is None:
            raise ValueError(f"Снабженец выбрал недопустимое предложение для {item['name']}.")
        orders.append({
            "material_id": item["material_id"],
            "sku": item["sku"],
            "material": item["name"],
            "quantity": selected["quantity"],
            "unit": item["unit"],
            "supplier_id": selected["supplier_id"],
            "supplier": selected["supplier"],
            "offer_id": selected["offer_id"],
            "lead_time_days": selected["lead_time_days"],
            "unit_price": selected["unit_price"],
            "currency": selected["currency"],
            "total_cost": selected["total_cost"],
            "stock_at_arrival": selected["stock_at_arrival"],
            "reliability": selected["reliability"],
            "max_quantity": selected["max_quantity"],
        })

    total_cost = round(sum(order["total_cost"] for order in orders), 2)
    return {
        "orders": orders,
        "no_order": no_order,
        "unfulfilled": unfulfilled,
        "total_cost": total_cost,
        "budget": analysis["budget"],
        "currency": analysis["currency"],
        "budget_remaining": round(analysis["budget"] - total_cost, 2),
    }


def validate_purchase_plan(
    analysis: dict[str, Any],
    proposal: dict[str, Any],
) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []
    for item in proposal["unfulfilled"]:
        issues.append(f"{item['material']}: {item['reason']}")
    for order in proposal["orders"]:
        if order["stock_at_arrival"] < -1e-6:
            issues.append(f"{order['material']}: запас может закончиться до поставки.")
        if order["quantity"] > order["max_quantity"]:
            issues.append(f"{order['material']}: объём превышает лимит поставщика.")
    verified_total = round(sum(
        order["quantity"] * order["unit_price"] for order in proposal["orders"]
    ), 2)
    if abs(verified_total - proposal["total_cost"]) > 0.01:
        issues.append("Контрольная сумма заявки не совпадает с пересчётом.")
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
    if proposal["budget"] and verified_total > 0:
        share = verified_total / proposal["budget"] * 100
        if share > 90 and share <= 100:
            warnings.append("Заявка использует более 90% доступного бюджета.")
    return {
        "status": status,
        "can_approve": status == "READY_FOR_APPROVAL",
        "issues": issues,
        "warnings": warnings,
        "verified_total": verified_total,
        "budget": proposal["budget"],
        "budget_remaining": round(proposal["budget"] - verified_total, 2),
        "human_confirmation_required": status == "READY_FOR_APPROVAL",
    }
