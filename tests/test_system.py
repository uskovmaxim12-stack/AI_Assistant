from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from datetime import date, timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from production_agents.agents import ANALYST_PROMPT, COORDINATOR_PROMPT, SUPPLIER_PROMPT
from production_agents.domain import analyse_inventory, build_purchase_plan, validate_purchase_plan
from production_agents.engine import FeedbackMemory, ProductionEngine
from production_agents.messaging import MessageBus
from production_agents.ollama import AgentResponseError, OllamaError
from production_agents.workspace import WorkspaceStore, empty_workspace, import_csv, validate_workspace


def make_workspace(budget: float = 100000) -> dict:
    due = (date.today() + timedelta(days=10)).isoformat()
    return validate_workspace({
        "schema_version": 1,
        "company": {"name": "Учебное предприятие", "currency": "RUB"},
        "settings": {
            "planning_horizon_days": 30,
            "safety_days": 7,
            "budget": budget,
        },
        "materials": [
            {
                "id": "mat-steel", "sku": "STEEL-01", "name": "Листовой металл",
                "unit": "кг", "opening_stock": 20, "minimum_stock": 5,
                "safety_stock": 0, "notes": "",
            },
            {
                "id": "mat-pack", "sku": "PACK-01", "name": "Упаковка",
                "unit": "шт.", "opening_stock": 0, "minimum_stock": 5,
                "safety_stock": 0, "notes": "",
            },
        ],
        "products": [
            {"id": "prod-a", "sku": "PRODUCT-A", "name": "Изделие А", "unit": "шт."}
        ],
        "bom": [
            {"id": "bom-1", "product_id": "prod-a", "material_id": "mat-steel", "quantity_per_unit": 2},
            {"id": "bom-2", "product_id": "prod-a", "material_id": "mat-pack", "quantity_per_unit": 1},
        ],
        "suppliers": [
            {"id": "sup-a", "name": "Поставщик А", "contact": "", "notes": ""},
            {"id": "sup-b", "name": "Поставщик Б", "contact": "", "notes": ""},
        ],
        "offers": [
            {
                "id": "offer-steel-a", "supplier_id": "sup-a", "material_id": "mat-steel",
                "unit_price": 100, "lead_time_days": 3, "min_order_qty": 0,
                "pack_size": 5, "max_quantity": 1000, "reliability": 96, "currency": "RUB",
            },
            {
                "id": "offer-steel-b", "supplier_id": "sup-b", "material_id": "mat-steel",
                "unit_price": 95, "lead_time_days": 5, "min_order_qty": 0,
                "pack_size": 5, "max_quantity": 1000, "reliability": 92, "currency": "RUB",
            },
            {
                "id": "offer-pack-a", "supplier_id": "sup-a", "material_id": "mat-pack",
                "unit_price": 10, "lead_time_days": 2, "min_order_qty": 10,
                "pack_size": 5, "max_quantity": 1000, "reliability": 96, "currency": "RUB",
            },
        ],
        "movements": [],
        "production_orders": [
            {
                "id": "order-1", "product_id": "prod-a", "quantity": 20,
                "planned_date": due, "status": "planned", "reference": "PLAN-001",
            }
        ],
    })


class UnavailableOllama:
    def list_models(self):
        raise OllamaError("Ollama is offline in this test.")

    def chat_json(self, model, system, user_payload):
        raise AssertionError("No LLM request expected when Ollama is offline.")


class FakeOllama:
    """Predictable test double; each agent call still follows the real Ollama interface."""

    def __init__(
        self,
        fail_on: str | None = None,
        always_revise: bool = False,
        invalid_offer: bool = False,
        approve_when_blocked: bool = False,
        omit_material_once: str | None = None,
        omit_material_always: str | None = None,
    ):
        self.fail_on = fail_on
        self.always_revise = always_revise
        self.invalid_offer = invalid_offer
        self.approve_when_blocked = approve_when_blocked
        self.omit_material_once = omit_material_once
        self.omit_material_always = omit_material_always
        self.omit_used = False
        self.calls: list[str] = []
        self.supplier_payloads: list[dict] = []
        self.call_records: list[dict] = []
        self.last_call_ms = 2

    def list_models(self):
        return [
            "test-model:latest",
            "analyst-model:latest",
            "procurement-model:latest",
            "coordinator-model:latest",
        ]

    def chat_json(self, model, system, user_payload, history=None):
        self.calls.append(system)
        self.call_records.append({
            "system": system,
            "model": model,
            "history": list(history or []),
            "thread": threading.current_thread().name,
        })
        self.last_call_ms = 2
        if system == self.fail_on:
            raise OllamaError("Simulated Ollama inference failure.")
        if system == ANALYST_PROMPT:
            materials = user_payload["materials"]
            return {
                "headline": "Прогноз потребности сформирован.",
                "risks": ["Тестовый риск запасов."],
                "priority_material_ids": [
                    item["material_id"] for item in materials if item["needs_order"]
                ],
                "observations": ["Проверены производственные задания и остатки."],
                "handoff": "Передаю снабженцу список дефицитов.",
            }
        if system == SUPPLIER_PROMPT:
            self.supplier_payloads.append(user_payload)
            source = user_payload.get("missing_materials") or user_payload.get("required_materials") or {}
            choices = []
            for material_id, item in source.items():
                options = item.get("options") or item.get("eligible_options") or []
                chosen = min(options, key=lambda x: (x["total_cost"], x["lead_time_days"]))
                choices.append({
                    "material_id": material_id,
                    "offer_id": chosen["offer_id"],
                    "reason": "Выбрано тестовой моделью среди разрешённых предложений.",
                })
            omitted = self.omit_material_always
            if self.omit_material_once and not self.omit_used and "missing_materials" not in user_payload:
                omitted = self.omit_material_once
                self.omit_used = True
            if omitted:
                choices = [item for item in choices if item["material_id"] != omitted]
            if self.invalid_offer and choices:
                choices[0]["offer_id"] = "UNKNOWN-OFFER"
            return {
                "choices": choices,
                "summary": "Поставщики сравнены по цене и сроку.",
            }
        if system == COORDINATOR_PROMPT:
            validation = user_payload["independent_validation"]
            decision = (
                "approve" if self.approve_when_blocked else
                "revise" if self.always_revise or not validation["can_approve"] else
                "approve"
            )
            action = (
                "budget_optimize"
                if any("Бюджет превышен" in issue for issue in validation["issues"])
                else "resolve_supply_risk" if decision == "revise" else "none"
            )
            return {
                "decision": decision,
                "revision_action": action,
                "summary": "Проверка пройдена." if decision == "approve" else "Требуется пересмотр.",
                "attention": [],
            }
        raise AssertionError("Unknown agent prompt.")


class WorkspaceTests(unittest.TestCase):
    def test_empty_workspace_has_no_preloaded_company_or_demo_records(self):
        workspace = empty_workspace()
        self.assertEqual(workspace["company"]["name"], "")
        self.assertEqual(workspace["materials"], [])
        self.assertEqual(workspace["suppliers"], [])

    def test_workspace_rejects_broken_references(self):
        workspace = make_workspace()
        workspace["bom"][0]["material_id"] = "missing-material"
        with self.assertRaisesRegex(ValueError, "неизвестное изделие или сырьё"):
            validate_workspace(workspace)

    def test_local_store_persists_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WorkspaceStore(Path(directory) / "workspace.json")
            source = make_workspace()
            store.save(source)
            self.assertEqual(store.load(), source)

    def test_csv_import_resolves_material_and_supplier_names(self):
        workspace = make_workspace()
        csv_text = (
            "supplier_name,material_sku,unit_price,lead_time_days,min_order_qty,pack_size,max_quantity,reliability,currency\n"
            "Поставщик Б,PACK-01,11,4,0,1,2000,94,RUB\n"
        )
        imported, count = import_csv(workspace, "offers", csv_text)
        self.assertEqual(count, 1)
        self.assertEqual(len(imported["offers"]), 4)
        self.assertEqual(imported["offers"][-1]["supplier_id"], "sup-b")



    def test_workspace_rejects_non_finite_numbers(self):
        workspace = make_workspace()
        workspace["offers"][0]["unit_price"] = float("nan")
        with self.assertRaisesRegex(ValueError, "конечным числом"):
            validate_workspace(workspace)

    def test_integer_fields_reject_fractional_values_instead_of_truncating(self):
        workspace = make_workspace()
        workspace["settings"]["planning_horizon_days"] = 30.5
        with self.assertRaisesRegex(ValueError, "целым числом"):
            validate_workspace(workspace)
        workspace = make_workspace()
        workspace["offers"][0]["lead_time_days"] = 2.5
        with self.assertRaisesRegex(ValueError, "целым числом"):
            validate_workspace(workspace)

    def test_adjustment_may_be_signed_but_not_zero(self):
        workspace = make_workspace()
        movement = {
            "id": "adjust-negative", "material_id": "mat-steel",
            "type": "adjustment", "quantity": -3.5,
            "date": date.today().isoformat(), "note": "Инвентаризация",
        }
        workspace["movements"] = [movement]
        validated = validate_workspace(workspace)
        self.assertEqual(validated["movements"][0]["quantity"], -3.5)
        workspace["movements"][0]["quantity"] = 0
        with self.assertRaisesRegex(ValueError, "ненулевым числом"):
            validate_workspace(workspace)

    def test_future_stock_movements_are_rejected(self):
        workspace = make_workspace()
        workspace["movements"] = [{
            "id": "future", "material_id": "mat-steel", "type": "receipt",
            "quantity": 100, "date": (date.today() + timedelta(days=1)).isoformat(),
            "note": "",
        }]
        with self.assertRaisesRegex(ValueError, "не может быть в будущем"):
            validate_workspace(workspace)

    def test_csv_import_rejects_ambiguous_supplier_names(self):
        workspace = make_workspace()
        workspace["suppliers"].append({
            "id": "sup-c", "name": "Поставщик А", "contact": "", "notes": "",
        })
        csv_text = (
            "supplier_name,material_sku,unit_price,lead_time_days,min_order_qty,pack_size,max_quantity,reliability,currency\n"
            "Поставщик А,PACK-01,11,4,0,1,2000,94,RUB\n"
        )
        with self.assertRaisesRegex(ValueError, "несколько записей"):
            import_csv(workspace, "offers", csv_text)

class DomainTests(unittest.TestCase):
    def test_forecast_uses_bom_and_dated_production_plan(self):
        workspace = make_workspace()
        analysis = analyse_inventory(workspace)
        steel = next(x for x in analysis["materials"] if x["material_id"] == "mat-steel")
        packaging = next(x for x in analysis["materials"] if x["material_id"] == "mat-pack")

        self.assertEqual(steel["planned_demand"], 40)
        self.assertEqual(packaging["planned_demand"], 20)
        self.assertTrue(steel["needs_order"])
        self.assertTrue(packaging["needs_order"])
        self.assertEqual(analysis["active_production_orders"], 1)

    def test_lead_time_is_checked_against_production_due_date(self):
        analysis = analyse_inventory(make_workspace())
        packaging = next(x for x in analysis["materials"] if x["material_id"] == "mat-pack")
        self.assertTrue(packaging["eligible_options"])
        self.assertTrue(packaging["eligible_options"][0]["arrives_before_stockout"])

    def test_purchase_plan_requires_explicit_agent_offer_for_each_required_material(self):
        analysis = analyse_inventory(make_workspace())
        with self.assertRaisesRegex(ValueError, "не выбрал предложение"):
            build_purchase_plan(analysis, {"mat-steel": "offer-steel-a"})

    def test_purchase_plan_rejects_offer_outside_that_material(self):
        analysis = analyse_inventory(make_workspace())
        with self.assertRaises(ValueError):
            build_purchase_plan(analysis, {
                "mat-steel": "offer-pack-a",
                "mat-pack": "offer-pack-a",
            })

    def test_budget_is_independently_checked(self):
        analysis = analyse_inventory(make_workspace(budget=1))
        plan = build_purchase_plan(analysis, {
            "mat-steel": "offer-steel-b",
            "mat-pack": "offer-pack-a",
        })
        result = validate_purchase_plan(analysis, plan)
        self.assertFalse(result["can_approve"])
        self.assertTrue(any("Бюджет превышен" in issue for issue in result["issues"]))



    def test_future_movements_do_not_affect_as_of_stock(self):
        workspace = make_workspace()
        workspace["movements"].append({
            "id": "future", "material_id": "mat-steel", "type": "receipt",
            "quantity": 999, "date": (date.today() + timedelta(days=5)).isoformat(),
            "note": "",
        })
        analysis = analyse_inventory(workspace, as_of=date.today())
        steel = next(x for x in analysis["materials"] if x["material_id"] == "mat-steel")
        self.assertEqual(steel["stock"], 20)

    def test_overdue_active_production_orders_remain_in_forecast(self):
        workspace = make_workspace()
        workspace["production_orders"][0]["planned_date"] = (
            date.today() - timedelta(days=3)
        ).isoformat()
        analysis = analyse_inventory(workspace, as_of=date.today())
        self.assertEqual(analysis["active_production_orders"], 1)
        steel = next(x for x in analysis["materials"] if x["material_id"] == "mat-steel")
        self.assertEqual(steel["planned_demand"], 40)

    def test_unfulfilled_material_prevents_purchase_approval(self):
        workspace = make_workspace()
        workspace["offers"] = [
            offer for offer in workspace["offers"]
            if offer["material_id"] != "mat-pack"
        ]
        analysis = analyse_inventory(workspace)
        plan = build_purchase_plan(analysis, {"mat-steel": "offer-steel-a"})
        result = validate_purchase_plan(analysis, plan)
        self.assertFalse(result["can_approve"])
        self.assertTrue(any("не обеспечена" in issue for issue in result["issues"]))

    def test_validator_rejects_tampered_order_and_non_finite_total(self):
        analysis = analyse_inventory(make_workspace())
        choices = {"mat-steel": "offer-steel-a", "mat-pack": "offer-pack-a"}
        plan = build_purchase_plan(analysis, choices)
        plan["orders"][0]["quantity"] += 1
        self.assertFalse(validate_purchase_plan(analysis, plan)["can_approve"])
        plan = build_purchase_plan(analysis, choices)
        plan["orders"][0]["quantity"] += 0.005
        self.assertFalse(validate_purchase_plan(analysis, plan)["can_approve"])
        plan = build_purchase_plan(analysis, choices)
        plan["total_cost"] = float("nan")
        self.assertFalse(validate_purchase_plan(analysis, plan)["can_approve"])

class MessagingTests(unittest.TestCase):
    def test_addressed_messages_are_delivered_to_each_agent(self):
        bus = MessageBus()
        bus.send("analyst", "procurement", "analysis_report", "Прогноз", {"risks": []})
        bus.send("procurement", "coordinator", "purchase_proposal", "Закупка", {"total": 42})
        bus.send("coordinator", "procurement", "revision_request", "Пересмотр", {"action": "budget_optimize"})
        self.assertEqual(len(bus.inbox("procurement")), 2)
        self.assertEqual(len(bus.inbox("coordinator")), 1)
        self.assertEqual(len(bus.history()), 3)


class EngineTests(unittest.TestCase):
    def test_default_engine_owns_three_distinct_ollama_clients(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WorkspaceStore(Path(directory) / "workspace.json")
            store.save(make_workspace())
            engine = ProductionEngine(
                workspace_store=store,
                feedback=FeedbackMemory(Path(directory) / "feedback.jsonl"),
            )
            clients = [
                engine.agent_clients["analyst"],
                engine.agent_clients["procurement"],
                engine.agent_clients["coordinator"],
            ]
            self.assertEqual(len({id(client) for client in clients}), 3)

    def test_each_agent_can_use_a_different_installed_model(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama()
            engine = self.make_engine(model, directory)
            selected = {
                "analyst": "analyst-model:latest",
                "procurement": "procurement-model:latest",
                "coordinator": "coordinator-model:latest",
            }
            run = engine.run(selected)
            by_role = {
                "analyst": ANALYST_PROMPT,
                "procurement": SUPPLIER_PROMPT,
                "coordinator": COORDINATOR_PROMPT,
            }
            actual = {
                role: next(
                    call["model"] for call in model.call_records
                    if call["system"] == prompt
                )
                for role, prompt in by_role.items()
            }
            self.assertEqual(actual, selected)
            self.assertEqual(run["models"], selected)

    def test_each_agent_has_a_private_context_and_its_own_worker_thread(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama()
            engine = self.make_engine(model, directory)
            run = engine.run({
                "analyst": "test-model:latest",
                "procurement": "test-model:latest",
                "coordinator": "test-model:latest",
            })
            first_calls = {
                role: next(record for record in model.call_records if record["system"] == prompt)
                for role, prompt in (
                    ("analyst", ANALYST_PROMPT),
                    ("procurement", SUPPLIER_PROMPT),
                    ("coordinator", COORDINATOR_PROMPT),
                )
            }
            self.assertTrue(all(record["history"] == [] for record in first_calls.values()))
            self.assertEqual(
                len({record["thread"] for record in first_calls.values()}), 3
            )
            self.assertIn("models", run)
            self.assertEqual(set(run["models"]), {"analyst", "procurement", "coordinator"})
            self.assertGreater(run["agent_monitor"]["analyst"]["context_messages"], 0)
            self.assertGreater(run["agent_monitor"]["procurement"]["context_messages"], 0)
            self.assertGreater(run["agent_monitor"]["coordinator"]["context_messages"], 0)

    def make_engine(self, ollama, directory, workspace=None):
        store = WorkspaceStore(Path(directory) / "workspace.json")
        store.save(workspace or make_workspace())
        return ProductionEngine(
            workspace_store=store,
            ollama=ollama,
            feedback=FeedbackMemory(Path(directory) / "feedback.jsonl"),
        )

    def test_all_three_agents_call_ollama_and_exchange_real_messages(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama()
            engine = self.make_engine(model, directory)
            run = engine.run()

            self.assertIn(ANALYST_PROMPT, model.calls)
            self.assertIn(SUPPLIER_PROMPT, model.calls)
            self.assertIn(COORDINATOR_PROMPT, model.calls)
            self.assertTrue(all(x["mode"] == "ollama" for x in run["agents"].values()))
            self.assertEqual(set(run["agents"]), {"analyst", "supplier", "coordinator"})
            self.assertTrue(any(
                x["sender"] == "analyst" and x["recipient"] == "procurement"
                for x in run["messages"]
            ))
            self.assertTrue(any(
                x["sender"] == "analyst" and x["recipient"] == "coordinator"
                for x in run["messages"]
            ))
            self.assertTrue(any(
                x["sender"] == "procurement" and x["recipient"] == "coordinator"
                for x in run["messages"]
            ))
            self.assertEqual(run["coordination"]["status"], "READY_FOR_APPROVAL")
            self.assertEqual(len(run["proposal"]["orders"]), 2)

    def test_ollama_offline_produces_no_result(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make_engine(UnavailableOllama(), directory)
            with self.assertRaises(OllamaError):
                engine.run()
            self.assertIsNone(engine.latest_run)

    def test_missing_supplier_choice_is_repaired_by_another_llm_call(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama(omit_material_once="mat-pack")
            engine = self.make_engine(model, directory)
            run = engine.run()
            self.assertEqual(len(model.supplier_payloads), 2)
            self.assertEqual(
                set(run["agents"]["supplier"]["note"]["choices"]),
                {"mat-steel", "mat-pack"},
            )
            self.assertEqual(run["agents"]["supplier"]["note"]["completion_retries"], 1)
            self.assertEqual(run["agents"]["supplier"]["llm_call_ms"], 4)

    def test_missing_supplier_choice_after_retries_stops_run(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama(omit_material_always="mat-pack")
            engine = self.make_engine(model, directory)
            with self.assertRaisesRegex(AgentResponseError, "Упаковка"):
                engine.run()
            self.assertIsNone(engine.latest_run)
            self.assertEqual(len(model.supplier_payloads), 3)

    def test_invalid_offer_from_llm_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make_engine(FakeOllama(invalid_offer=True), directory)
            with self.assertRaises(AgentResponseError):
                engine.run()
            self.assertIsNone(engine.latest_run)

    def test_failure_of_any_agent_aborts_entire_run(self):
        for prompt in (ANALYST_PROMPT, SUPPLIER_PROMPT, COORDINATOR_PROMPT):
            with self.subTest(agent=prompt[:20]):
                with tempfile.TemporaryDirectory() as directory:
                    model = FakeOllama(fail_on=prompt)
                    engine = self.make_engine(model, directory)
                    with self.assertRaises(OllamaError):
                        engine.run()
                    self.assertIsNone(engine.latest_run)

    def test_coordinator_revises_then_blocks_when_budget_stays_exceeded(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama(always_revise=True)
            engine = self.make_engine(model, directory, make_workspace(budget=1))
            run = engine.run()
            self.assertEqual(run["rounds"], 3)
            self.assertEqual(run["coordination"]["status"], "NEEDS_REVIEW")
            self.assertEqual(
                sum(x["message_type"] == "revision_request" for x in run["messages"]), 2
            )
            self.assertFalse(run["coordination"]["can_approve"])

    def test_coordinator_cannot_override_failed_budget_check(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make_engine(FakeOllama(approve_when_blocked=True), directory, make_workspace(1))
            run = engine.run()
            self.assertFalse(run["coordination"]["can_approve"])
            self.assertEqual(run["coordination"]["status"], "NEEDS_REVIEW")

    def test_human_approval_is_required_and_only_simulated(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make_engine(FakeOllama(), directory)
            run = engine.run()
            self.assertIsNone(run["approval"])
            approved = engine.approve(run["run_id"])
            self.assertEqual(approved["status"], "APPROVED_IN_SIMULATOR")
            self.assertIn("не отправлялся", approved["note"])

    def test_feedback_is_saved_and_retrieved(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = FeedbackMemory(Path(directory) / "feedback.jsonl")
            engine = self.make_engine(FakeOllama(), directory)
            run = engine.run()
            record = engine.add_feedback(run["run_id"], "good", "Проверено.")
            self.assertEqual(record["rating"], "good")
            self.assertTrue(memory.find_similar(["purchase_required"]))



    def test_history_only_workspace_can_run_without_products_or_bom(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = make_workspace()
            workspace["products"] = []
            workspace["bom"] = []
            workspace["production_orders"] = []
            workspace["materials"][0]["opening_stock"] = 100
            workspace["movements"] = [{
                "id": "history", "material_id": "mat-steel", "type": "consumption",
                "quantity": 90, "date": date.today().isoformat(), "note": "Фактический расход",
            }]
            model = FakeOllama()
            engine = self.make_engine(model, directory, workspace)
            run = engine.run()
            self.assertEqual(run["analysis"]["active_production_orders"], 0)
            self.assertGreater(
                next(x for x in run["analysis"]["materials"]
                     if x["material_id"] == "mat-steel")["recent_consumption_30d"],
                0,
            )

    def test_old_consumption_without_active_plan_is_not_a_valid_forecast_source(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = make_workspace()
            workspace["production_orders"] = []
            workspace["movements"] = [{
                "id": "old-history", "material_id": "mat-steel", "type": "consumption",
                "quantity": 10, "date": (date.today() - timedelta(days=45)).isoformat(),
                "note": "",
            }]
            engine = self.make_engine(FakeOllama(), directory, workspace)
            with self.assertRaisesRegex(ValueError, "последние 30 дней"):
                engine.run()

    def test_approval_is_invalidated_when_workspace_changes_after_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama()
            engine = self.make_engine(model, directory)
            run = engine.run()
            changed = engine.workspace_store.load()
            changed["settings"]["budget"] = 90000
            engine.workspace_store.save(changed)
            with self.assertRaisesRegex(ValueError, "изменились после расчёта"):
                engine.approve(run["run_id"])
            self.assertIsNone(engine.latest_run)


    def test_no_purchase_needed_finishes_without_revision_or_human_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = make_workspace()
            for material in workspace["materials"]:
                material["opening_stock"] = 1000
            model = FakeOllama(approve_when_blocked=True)
            engine = self.make_engine(model, directory, workspace)
            run = engine.run()
            self.assertEqual(run["rounds"], 1)
            self.assertEqual(run["coordination"]["status"], "NO_PURCHASE_NEEDED")
            self.assertFalse(run["coordination"]["can_approve"])
            self.assertIsNone(run["approval"])
            self.assertTrue(any(
                message["message_type"] == "no_order_required"
                for message in run["messages"]
            ))

class ApiTests(unittest.TestCase):
    def test_run_endpoint_exposes_live_states_from_three_real_workers(self):
        from production_agents import app as app_module

        previous_engine = app_module.ENGINE
        previous_runs = app_module.RUNS
        with tempfile.TemporaryDirectory() as directory:
            store = WorkspaceStore(Path(directory) / "workspace.json")
            store.save(make_workspace())
            model = FakeOllama()
            app_module.RUNS = {}
            app_module.ENGINE = ProductionEngine(
                workspace_store=store,
                ollama=model,
                feedback=FeedbackMemory(Path(directory) / "feedback.jsonl"),
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), app_module.RequestHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                request = Request(
                    f"http://127.0.0.1:{server.server_port}/api/run",
                    data=json.dumps({
                        "models": {
                            "analyst": "test-model:latest",
                            "procurement": "test-model:latest",
                            "coordinator": "test-model:latest",
                        }
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(request, timeout=5) as response:
                    self.assertEqual(response.status, 202)
                    job = json.loads(response.read().decode())
                self.assertEqual(job["status"], "running")

                deadline = time.monotonic() + 10
                state = None
                while time.monotonic() < deadline:
                    with urlopen(
                        f"http://127.0.0.1:{server.server_port}/api/runs/{job['run_id']}",
                        timeout=5,
                    ) as response:
                        state = json.loads(response.read().decode())
                    if state["status"] != "running":
                        break
                    time.sleep(0.02)

                self.assertIsNotNone(state)
                self.assertEqual(state["status"], "completed", state.get("error"))
                self.assertEqual(state["result"]["run_id"], job["run_id"])
                self.assertEqual(
                    {key for key, value in state["agents"].items() if value["calls"] > 0},
                    {"analyst", "procurement", "coordinator"},
                )
                for role in ("analyst", "procurement", "coordinator"):
                    self.assertIsInstance(state["agents"][role]["last_input"], dict)
                    self.assertIsInstance(state["agents"][role]["last_output"], dict)
                    self.assertEqual(
                        state["agents"][role]["model"],
                        "test-model:latest",
                    )
                worker_names = {
                    record["thread"] for record in model.call_records
                    if record["system"] in {
                        ANALYST_PROMPT, SUPPLIER_PROMPT, COORDINATOR_PROMPT
                    }
                }
                self.assertEqual(len(worker_names), 3)
                self.assertTrue(state["messages"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
                app_module.ENGINE = previous_engine
                app_module.RUNS = previous_runs

    def test_run_endpoint_returns_503_when_ollama_is_offline(self):
        from production_agents import app as app_module

        previous_engine = app_module.ENGINE
        with tempfile.TemporaryDirectory() as directory:
            app_module.ENGINE = ProductionEngine(
                workspace_store=WorkspaceStore(Path(directory) / "workspace.json"),
                ollama=UnavailableOllama(),
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), app_module.RequestHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                request = Request(
                    f"http://127.0.0.1:{server.server_port}/api/run",
                    data=json.dumps({"model": "test-model:latest"}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as raised:
                    urlopen(request, timeout=5)
                self.assertEqual(raised.exception.code, 503)
                data = json.loads(raised.exception.read().decode())
                self.assertEqual(data["code"], "OLLAMA_REQUIRED")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
                app_module.ENGINE = previous_engine

    def test_mutation_endpoint_rejects_cross_origin_request(self):
        from production_agents import app as app_module

        previous_engine = app_module.ENGINE
        with tempfile.TemporaryDirectory() as directory:
            app_module.ENGINE = ProductionEngine(
                workspace_store=WorkspaceStore(Path(directory) / "workspace.json"),
                ollama=UnavailableOllama(),
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), app_module.RequestHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                request = Request(
                    f"http://127.0.0.1:{server.server_port}/api/workspace",
                    data=json.dumps(empty_workspace()).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Origin": "http://attacker.example",
                    },
                    method="PUT",
                )
                with self.assertRaises(HTTPError) as raised:
                    urlopen(request, timeout=5)
                self.assertEqual(raised.exception.code, 403)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
                app_module.ENGINE = previous_engine

    def test_mutation_endpoint_requires_application_json(self):
        from production_agents import app as app_module

        previous_engine = app_module.ENGINE
        with tempfile.TemporaryDirectory() as directory:
            app_module.ENGINE = ProductionEngine(
                workspace_store=WorkspaceStore(Path(directory) / "workspace.json"),
                ollama=UnavailableOllama(),
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), app_module.RequestHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                request = Request(
                    f"http://127.0.0.1:{server.server_port}/api/workspace",
                    data=json.dumps(empty_workspace()).encode(),
                    headers={"Content-Type": "text/plain"},
                    method="PUT",
                )
                with self.assertRaises(HTTPError) as raised:
                    urlopen(request, timeout=5)
                self.assertEqual(raised.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
                app_module.ENGINE = previous_engine


if __name__ == "__main__":
    unittest.main()
