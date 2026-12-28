"""Company-neutral workspace schema, validation, persistence and CSV import."""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import tempfile
from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4


def new_id() -> str:
    return uuid4().hex


def empty_workspace() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "company": {"name": "", "currency": "RUB"},
        "settings": {
            "planning_horizon_days": 30,
            "safety_days": 7,
            "budget": 0.0,
        },
        "materials": [],
        "products": [],
        "bom": [],
        "suppliers": [],
        "offers": [],
        "movements": [],
        "production_orders": [],
    }


def _rows(data: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"Раздел «{key}» должен быть списком записей.")
    return value


def _text(row: dict[str, Any], key: str, label: str, *, optional: bool = False) -> str:
    value = row.get(key, "")
    if optional and value is None:
        return ""
    if not isinstance(value, str) or (not optional and not value.strip()):
        raise ValueError(f"Заполните поле «{label}».")
    return value.strip()


def _number(
    row: dict[str, Any],
    key: str,
    label: str,
    *,
    minimum: float = 0,
    allow_zero: bool = True,
    default: float | None = None,
) -> float:
    value = row.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Поле «{label}» должно быть числом.")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"Поле «{label}» должно быть конечным числом.") from exc
    if not math.isfinite(result):
        raise ValueError(f"Поле «{label}» должно быть конечным числом.")
    if result < minimum or (not allow_zero and result == 0):
        raise ValueError(f"Поле «{label}» имеет недопустимое значение.")
    return result


def _integer(
    row: dict[str, Any],
    key: str,
    label: str,
    *,
    minimum: int = 0,
    allow_zero: bool = True,
    default: int | None = None,
) -> int:
    value = _number(
        row, key, label, minimum=minimum, allow_zero=allow_zero, default=default
    )
    if not value.is_integer():
        raise ValueError(f"Поле «{label}» должно быть целым числом.")
    return int(value)


def _signed_number(row: dict[str, Any], key: str, label: str) -> float:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Поле «{label}» должно быть числом.")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"Поле «{label}» должно быть конечным ненулевым числом.") from exc
    if not math.isfinite(result) or result == 0:
        raise ValueError(f"Поле «{label}» должно быть конечным ненулевым числом.")
    return result


def _currency_code(value: str, label: str) -> str:
    code = value.strip().upper()
    if not re.fullmatch(r"[A-Z]{3}", code):
        raise ValueError(f"Поле «{label}» должно содержать трёхбуквенный код валюты.")
    return code


def _unique_ids(rows: list[dict[str, Any]], section: str) -> set[str]:
    result: set[str] = set()
    for row in rows:
        ident = row.get("id")
        if not isinstance(ident, str) or not ident.strip():
            raise ValueError(f"В разделе «{section}» у записи отсутствует id.")
        if ident in result:
            raise ValueError(f"В разделе «{section}» повторяется id {ident}.")
        result.add(ident)
    return result


def validate_workspace(source: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(source, dict):
        raise ValueError("Рабочая область должна быть JSON-объектом.")
    data = json.loads(json.dumps(source, ensure_ascii=False))
    data.setdefault("schema_version", 1)
    if isinstance(data["schema_version"], bool) or data["schema_version"] != 1:
        raise ValueError("Версия структуры данных не поддерживается.")

    company = data.setdefault("company", {"name": "", "currency": "RUB"})
    if not isinstance(company, dict):
        raise ValueError("Раздел предприятия должен быть объектом.")
    company["name"] = _text(company, "name", "Название предприятия", optional=True)
    raw_currency = _text(company, "currency", "Валюта", optional=True) or "RUB"
    company["currency"] = _currency_code(raw_currency, "Валюта предприятия")

    settings = data.setdefault("settings", {})
    if not isinstance(settings, dict):
        raise ValueError("Настройки должны быть объектом.")
    settings["planning_horizon_days"] = _integer(
        settings, "planning_horizon_days", "Горизонт планирования",
        minimum=1, allow_zero=False, default=30
    )
    settings["safety_days"] = _integer(
        settings, "safety_days", "Страховой запас в днях", default=7
    )
    settings["budget"] = _number(settings, "budget", "Бюджет", default=0)

    sections = {
        key: _rows(data, key)
        for key in ("materials", "products", "bom", "suppliers", "offers", "movements", "production_orders")
    }
    for key, rows in sections.items():
        _unique_ids(rows, key)

    material_ids = {row["id"] for row in sections["materials"]}
    product_ids = {row["id"] for row in sections["products"]}
    supplier_ids = {row["id"] for row in sections["suppliers"]}

    seen_skus: set[str] = set()
    for row in sections["materials"]:
        row["sku"] = _text(row, "sku", "Артикул материала")
        if row["sku"] in seen_skus:
            raise ValueError(f"Артикул материала {row['sku']} повторяется.")
        seen_skus.add(row["sku"])
        row["name"] = _text(row, "name", "Название материала")
        row["unit"] = _text(row, "unit", "Единица измерения")
        row["opening_stock"] = _number(row, "opening_stock", "Начальный остаток", default=0)
        row["minimum_stock"] = _number(row, "minimum_stock", "Минимальный остаток", default=0)
        row["safety_stock"] = _number(row, "safety_stock", "Страховой остаток", default=0)
        row["notes"] = _text(row, "notes", "Примечание", optional=True)

    seen_skus.clear()
    for row in sections["products"]:
        row["sku"] = _text(row, "sku", "Артикул продукции")
        if row["sku"] in seen_skus:
            raise ValueError(f"Артикул продукции {row['sku']} повторяется.")
        seen_skus.add(row["sku"])
        row["name"] = _text(row, "name", "Название продукции")
        row["unit"] = _text(row, "unit", "Единица выпуска")
    for row in sections["bom"]:
        if row.get("product_id") not in product_ids or row.get("material_id") not in material_ids:
            raise ValueError("В составе изделия выбрано неизвестное изделие или сырьё.")
        row["quantity_per_unit"] = _number(
            row, "quantity_per_unit", "Норма сырья на единицу продукции",
            allow_zero=False
        )
    for row in sections["suppliers"]:
        row["name"] = _text(row, "name", "Название поставщика")
        row["contact"] = _text(row, "contact", "Контакт поставщика", optional=True)
        row["notes"] = _text(row, "notes", "Примечание поставщика", optional=True)
    for row in sections["offers"]:
        if row.get("supplier_id") not in supplier_ids or row.get("material_id") not in material_ids:
            raise ValueError("В предложении выбран неизвестный поставщик или материал.")
        row["unit_price"] = _number(row, "unit_price", "Цена за единицу")
        row["lead_time_days"] = _integer(
            row, "lead_time_days", "Срок поставки в днях",
            minimum=1, allow_zero=False
        )
        row["min_order_qty"] = _number(row, "min_order_qty", "Минимальный заказ", default=0)
        row["pack_size"] = _number(row, "pack_size", "Размер упаковки", allow_zero=False, default=1)
        row["max_quantity"] = _number(row, "max_quantity", "Максимальный объём поставки", default=1e12)
        row["reliability"] = _number(row, "reliability", "Надёжность поставщика", minimum=0, default=95)
        if row["reliability"] > 100:
            raise ValueError("Надёжность поставщика должна быть от 0 до 100%.")
        raw_currency = _text(row, "currency", "Валюта предложения", optional=True) or company["currency"]
        row["currency"] = _currency_code(raw_currency, "Валюта предложения")
    for row in sections["movements"]:
        if row.get("material_id") not in material_ids:
            raise ValueError("Движение склада ссылается на неизвестный материал.")
        if row.get("type") not in {"receipt", "consumption", "adjustment"}:
            raise ValueError("Тип движения должен быть receipt, consumption или adjustment.")
        if row["type"] in {"receipt", "consumption"}:
            row["quantity"] = _number(
                row, "quantity", "Количество движения", allow_zero=False
            )
        else:
            row["quantity"] = _signed_number(
                row, "quantity", "Корректировка складского остатка"
            )
        row["date"] = _text(row, "date", "Дата движения")
        try:
            movement_date = date.fromisoformat(row["date"])
        except ValueError as exc:
            raise ValueError("Дата движения должна быть в формате ГГГГ-ММ-ДД.") from exc
        if movement_date > date.today():
            raise ValueError(
                "Дата складского движения не может быть в будущем: "
                "журнал содержит уже состоявшиеся операции."
            )
        row["note"] = _text(row, "note", "Комментарий движения", optional=True)
    for row in sections["production_orders"]:
        if row.get("product_id") not in product_ids:
            raise ValueError("План производства ссылается на неизвестное изделие.")
        row["quantity"] = _number(row, "quantity", "Количество выпуска", allow_zero=False)
        row["planned_date"] = _text(row, "planned_date", "Дата выпуска")
        try:
            date.fromisoformat(row["planned_date"])
        except ValueError as exc:
            raise ValueError("Дата выпуска должна быть в формате ГГГГ-ММ-ДД.") from exc
        if row.get("status", "planned") not in {"planned", "in_progress", "completed", "cancelled"}:
            raise ValueError("Неизвестный статус производственного задания.")
        row["status"] = row.get("status", "planned")
        row["reference"] = _text(row, "reference", "Номер задания", optional=True)
    return data


class WorkspaceStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else Path.home() / ".production_agents" / "workspace.json"

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return empty_workspace()
        try:
            source = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Не удалось прочитать рабочие данные: {exc}") from exc
        return validate_workspace(source)

    def save(self, workspace: dict[str, Any]) -> dict[str, Any]:
        clean = validate_workspace(workspace)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix="workspace-", suffix=".tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(clean, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, self.path)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise
        return clean


def import_csv(workspace: dict[str, Any], entity: str, csv_text: str) -> dict[str, Any]:
    """Append CSV rows using documented column names; resolve references by SKU/name."""
    data = validate_workspace(workspace)
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise ValueError("CSV-файл пустой или не содержит заголовков.")
    rows = list(reader)
    if not rows:
        raise ValueError("В CSV-файле нет строк с данными.")

    def number(row: dict[str, str], key: str, default: float = 0) -> float:
        raw = (row.get(key) or "").strip()
        try:
            return float(raw.replace(",", ".")) if raw else default
        except ValueError as exc:
            raise ValueError(f"В CSV неверное число в столбце {key}.") from exc

    def find(items: list[dict[str, Any]], key: str, value: str, label: str) -> dict[str, Any]:
        matches = [item for item in items if item[key] == value]
        if not matches:
            raise ValueError(f"Не найдено {label}: {value}. Сначала импортируйте справочник.")
        if len(matches) > 1:
            raise ValueError(
                f"Найдено несколько записей «{label}» со значением «{value}». "
                "Уточните справочник, чтобы ссылка была однозначной."
            )
        return matches[0]

    added = 0
    for row in rows:
        row = {key: (value or "").strip() for key, value in row.items() if key}
        if entity == "materials":
            data["materials"].append({
                "id": new_id(), "sku": row.get("sku", ""), "name": row.get("name", ""),
                "unit": row.get("unit", ""), "opening_stock": number(row, "opening_stock"),
                "minimum_stock": number(row, "minimum_stock"),
                "safety_stock": number(row, "safety_stock"),
                "notes": row.get("notes", ""),
            })
        elif entity == "products":
            data["products"].append({
                "id": new_id(), "sku": row.get("sku", ""), "name": row.get("name", ""),
                "unit": row.get("unit", ""),
            })
        elif entity == "suppliers":
            data["suppliers"].append({
                "id": new_id(), "name": row.get("name", ""),
                "contact": row.get("contact", ""), "notes": row.get("notes", ""),
            })
        elif entity == "bom":
            product = find(data["products"], "sku", row.get("product_sku", ""), "изделие")
            material = find(data["materials"], "sku", row.get("material_sku", ""), "материал")
            data["bom"].append({
                "id": new_id(), "product_id": product["id"], "material_id": material["id"],
                "quantity_per_unit": number(row, "quantity_per_unit"),
            })
        elif entity == "offers":
            supplier = find(data["suppliers"], "name", row.get("supplier_name", ""), "поставщик")
            material = find(data["materials"], "sku", row.get("material_sku", ""), "материал")
            data["offers"].append({
                "id": new_id(), "supplier_id": supplier["id"], "material_id": material["id"],
                "unit_price": number(row, "unit_price"),
                "lead_time_days": number(row, "lead_time_days"),
                "min_order_qty": number(row, "min_order_qty"),
                "pack_size": number(row, "pack_size", 1),
                "max_quantity": number(row, "max_quantity", 1e12),
                "reliability": number(row, "reliability", 95),
                "currency": row.get("currency") or data["company"]["currency"],
            })
        elif entity == "production_orders":
            product = find(data["products"], "sku", row.get("product_sku", ""), "изделие")
            data["production_orders"].append({
                "id": new_id(), "product_id": product["id"],
                "quantity": number(row, "quantity"),
                "planned_date": row.get("planned_date", ""),
                "status": row.get("status") or "planned",
                "reference": row.get("reference", ""),
            })
        elif entity == "movements":
            material = find(data["materials"], "sku", row.get("material_sku", ""), "материал")
            data["movements"].append({
                "id": new_id(), "material_id": material["id"],
                "date": row.get("date", ""), "type": row.get("type", ""),
                "quantity": number(row, "quantity"), "note": row.get("note", ""),
            })
        else:
            raise ValueError("Неизвестный тип CSV-данных.")
        added += 1
    return validate_workspace(data), added
