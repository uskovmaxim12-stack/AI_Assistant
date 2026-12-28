from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from production_agents.agents import ANALYST_PROMPT, COORDINATOR_PROMPT, SUPPLIER_PROMPT
from production_agents.domain import (
    analyse_inventory,
    apply_inputs,
    build_purchase_plan,
    validate_purchase_plan,
)
from production_agents.engine import FeedbackMemory, ProductionEngine
from production_agents.messaging import MessageBus
from production_agents.ollama import AgentResponseError, OllamaError


ROOT = Path(__file__).parents[1]
SCENARIO = json.loads(
    (ROOT / "production_agents" / "scenario.json").read_text(encoding="utf-8")
)


def explicit_test_choices(analysis):
    # Explicit fixture choice; production code must receive this from the LLM agent.
    return {
        item["sku"]: item["eligible_options"][0]["supplier"]
        for item in analysis["materials"]
        if item["eligible_options"]
    }


class UnavailableOllama:
    def list_models(self):
        raise OllamaError("Ollama is offline in this test.")

    def chat_json(self, model, system, user_payload):
        raise AssertionError("No LLM request is expected when Ollama is offline.")


class EmptyOllama:
    def list_models(self):
        return []

    def chat_json(self, model, system, user_payload):
        raise AssertionError("No LLM request is expected without an installed model.")


class FakeOllama:
    """Deterministic test double that records all three real agent call paths."""

    def __init__(
        self,
        fail_on: str | None = None,
        always_revise: bool = False,
        invalid_supplier: bool = False,
        approve_when_blocked: bool = False,
        omit_sku_once: str | None = None,
        omit_sku_always: str | None = None,
    ):
        self.fail_on = fail_on
        self.always_revise = always_revise
        self.invalid_supplier = invalid_supplier
        self.approve_when_blocked = approve_when_blocked
        self.omit_sku_once = omit_sku_once
        self.omit_sku_always = omit_sku_always
        self.omit_used = False
        self.supplier_payloads: list[dict] = []
        self.calls: list[str] = []
        self.last_call_ms = 2

    def list_models(self):
        return ["test-model:latest"]

    def chat_json(self, model, system, user_payload):
        self.calls.append(system)
        self.last_call_ms = 2
        if system == self.fail_on:
            raise OllamaError("Simulated model failure.")
        if system == ANALYST_PROMPT:
            inventory = user_payload["inventory"]
            return {
                "headline": "Анализ выполнен тестовой моделью.",
                "risks": [],
                "priority_skus": [item["sku"] for item in inventory if item["needs_order"]],
                "handoff": "Передаю проверенные варианты снабженцу.",
            }
        if system == SUPPLIER_PROMPT:
            self.supplier_payloads.append(user_payload)
            if "missing_skus" in user_payload:
                options_by_sku = {
                    sku: item["eligible_options"]
                    for sku, item in user_payload["missing_skus"].items()
                }
            else:
                options_by_sku = user_payload["eligible_options"]
            choices = []
            for sku, options in options_by_sku.items():
                selected = min(
                    options,
                    key=lambda item: (
                        item["total_cost"],
                        item["lead_time_days"],
                        -item["reliability"],
                    ),
                )
                choices.append({
                    "sku": sku,
                    "supplier": selected["supplier"],
                    "reason": "Выбор тестовой модели среди разрешённых вариантов.",
                })
            omitted = self.omit_sku_always
            if (
                "missing_skus" not in user_payload
                and self.omit_sku_once
                and not self.omit_used
            ):
                omitted = self.omit_sku_once
                self.omit_used = True
            if omitted:
                choices = [item for item in choices if item["sku"] != omitted]
            if self.invalid_supplier and choices:
                choices[0]["supplier"] = "UNKNOWN SUPPLIER"
            return {
                "choices": choices,
                "summary": "Поставщики выбраны тестовой моделью.",
            }
        if system == COORDINATOR_PROMPT:
            validation = user_payload["independent_validation"]
            decision = (
                "approve" if self.approve_when_blocked else
                "revise" if self.always_revise or not validation["can_approve"] else
                "approve"
            )
            if any("Бюджет превышен" in issue for issue in validation["issues"]):
                action = "budget_optimize"
            else:
                action = "resolve_supply_risk" if decision == "revise" else "none"
            return {
                "decision": decision,
                "revision_action": action,
                "summary": (
                    "Требуется пересмотр." if decision == "revise"
                    else "Проверка пройдена."
                ),
                "attention": [],
            }
        raise AssertionError("Unexpected agent prompt.")


class DomainTests(unittest.TestCase):
    def test_baseline_generates_three_safe_orders(self):
        scenario = apply_inputs(SCENARIO, {})
        analysis = analyse_inventory(scenario)
        plan = build_purchase_plan(analysis, explicit_test_choices(analysis))
        result = validate_purchase_plan(analysis, plan)

        self.assertEqual(len(plan["orders"]), 3)
        self.assertTrue(all(order["stock_at_arrival"] > 0 for order in plan["orders"]))
        self.assertLess(plan["total_cost"], plan["budget"])
        self.assertTrue(result["can_approve"])

    def test_low_budget_blocks_approval(self):
        scenario = apply_inputs(SCENARIO, {"budget": 1000})
        analysis = analyse_inventory(scenario)
        plan = build_purchase_plan(analysis, explicit_test_choices(analysis))
        result = validate_purchase_plan(analysis, plan)

        self.assertFalse(result["can_approve"])
        self.assertEqual(result["status"], "NEEDS_REVIEW")
        self.assertTrue(any("Бюджет превышен" in issue for issue in result["issues"]))

    def test_supplier_delay_and_stockout_are_detected(self):
        scenario = apply_inputs(
            SCENARIO,
            {"extra_delay_days": 4, "stocks": {"steel": 10}},
        )
        analysis = analyse_inventory(scenario)
        plan = build_purchase_plan(analysis, explicit_test_choices(analysis))
        result = validate_purchase_plan(analysis, plan)

        steel = next(item for item in analysis["materials"] if item["sku"] == "steel")
        self.assertTrue(steel["needs_order"])
        self.assertFalse(steel["eligible_options"])
        self.assertFalse(result["can_approve"])
        self.assertTrue(plan["unfulfilled"])

    def test_purchase_plan_rejects_missing_agent_choices(self):
        analysis = analyse_inventory(apply_inputs(SCENARIO, {}))
        with self.assertRaises(ValueError):
            build_purchase_plan(analysis)

    def test_inputs_are_validated(self):
        with self.assertRaises(ValueError):
            apply_inputs(SCENARIO, {"daily_units": -1})
        with self.assertRaises(ValueError):
            apply_inputs(SCENARIO, {"stocks": {"not-a-material": 12}})


class MessagingTests(unittest.TestCase):
    def test_agents_exchange_addressed_messages(self):
        bus = MessageBus()
        bus.send("analyst", "procurement", "analysis_report", "Stock report", {"risks": []})
        bus.send("procurement", "coordinator", "purchase_proposal", "Draft", {"total": 42})
        bus.send("coordinator", "procurement", "revision_request", "Revise", {"action": "budget_optimize"})

        self.assertEqual(len(bus.inbox("procurement")), 2)
        self.assertEqual(len(bus.inbox("coordinator")), 1)
        self.assertEqual(len(bus.history()), 3)


class EngineTests(unittest.TestCase):
    def make_engine(self, ollama, directory):
        return ProductionEngine(
            ollama=ollama,
            feedback=FeedbackMemory(Path(directory) / "feedback.jsonl"),
        )

    def test_unavailable_ollama_stops_without_a_result(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make_engine(UnavailableOllama(), directory)
            with self.assertRaises(OllamaError):
                engine.run({})
            self.assertIsNone(engine.latest_run)

    def test_no_installed_models_stops_without_a_result(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make_engine(EmptyOllama(), directory)
            with self.assertRaises(OllamaError):
                engine.run({})
            self.assertIsNone(engine.latest_run)

    def test_all_three_agents_call_ollama_and_exchange_messages(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama()
            engine = self.make_engine(model, directory)
            run = engine.run({})

            self.assertIn(ANALYST_PROMPT, model.calls)
            self.assertIn(SUPPLIER_PROMPT, model.calls)
            self.assertIn(COORDINATOR_PROMPT, model.calls)
            self.assertEqual(set(run["agents"]), {"analyst", "supplier", "coordinator"})
            self.assertTrue(all(agent["mode"] == "ollama" for agent in run["agents"].values()))
            self.assertEqual(run["coordination"]["status"], "READY_FOR_APPROVAL")
            self.assertTrue(any(
                item["sender"] == "analyst" and item["recipient"] == "procurement"
                for item in run["messages"]
            ))
            self.assertTrue(any(
                item["sender"] == "procurement" and item["recipient"] == "coordinator"
                for item in run["messages"]
            ))
            self.assertTrue(any(
                item["sender"] == "coordinator" and item["recipient"] == "human"
                for item in run["messages"]
            ))

    def test_failure_of_any_agent_aborts_entire_run(self):
        for failing_prompt in (ANALYST_PROMPT, SUPPLIER_PROMPT, COORDINATOR_PROMPT):
            with self.subTest(agent=failing_prompt[:24]):
                with tempfile.TemporaryDirectory() as directory:
                    model = FakeOllama(fail_on=failing_prompt)
                    engine = self.make_engine(model, directory)
                    with self.assertRaises(OllamaError):
                        engine.run({})
                    self.assertIsNone(engine.latest_run)
                    self.assertIn(failing_prompt, model.calls)

    def test_supplier_repairs_an_omitted_sku_with_a_second_ollama_call(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama(omit_sku_once="packaging")
            engine = self.make_engine(model, directory)
            run = engine.run({})

            self.assertEqual(len(model.supplier_payloads), 2)
            self.assertEqual(
                set(run["agents"]["supplier"]["note"]["choices"]),
                {"steel", "polymer", "packaging"},
            )
            self.assertEqual(
                run["agents"]["supplier"]["note"]["completion_retries"], 1
            )
            self.assertTrue(any(
                order["sku"] == "packaging" for order in run["proposal"]["orders"]
            ))
            self.assertEqual(run["agents"]["supplier"]["llm_call_ms"], 4)

    def test_supplier_still_fails_if_retry_does_not_return_missing_sku(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama(omit_sku_always="packaging")
            engine = self.make_engine(model, directory)
            with self.assertRaisesRegex(OllamaError, "packaging"):
                engine.run({})
            self.assertEqual(len(model.supplier_payloads), 3)
            self.assertIsNone(engine.latest_run)

    def test_supplier_cannot_fall_back_to_an_unverified_choice(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama(invalid_supplier=True)
            engine = self.make_engine(model, directory)
            with self.assertRaises(OllamaError):
                engine.run({})
            self.assertIsNone(engine.latest_run)

    def test_coordinator_requests_revision_and_finally_blocks_unsafe_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama(always_revise=True)
            engine = self.make_engine(model, directory)
            run = engine.run({"budget": 1000})

            self.assertEqual(run["rounds"], 3)
            self.assertEqual(run["coordination"]["status"], "NEEDS_REVIEW")
            self.assertEqual(
                sum(item["message_type"] == "revision_request" for item in run["messages"]),
                2,
            )
            self.assertTrue(any(
                item["message_type"] == "final_review_blocked"
                and item["recipient"] == "human"
                for item in run["messages"]
            ))
            self.assertFalse(run["coordination"]["can_approve"])

    def test_coordinator_cannot_override_failed_validator(self):
        with tempfile.TemporaryDirectory() as directory:
            model = FakeOllama(approve_when_blocked=True)
            engine = self.make_engine(model, directory)
            run = engine.run({"budget": 1000})

            self.assertFalse(run["coordination"]["can_approve"])
            self.assertEqual(run["coordination"]["status"], "NEEDS_REVIEW")
            self.assertEqual(run["rounds"], 3)
            self.assertTrue(any(
                item["message_type"] == "final_review_blocked"
                for item in run["messages"]
            ))

    def test_human_approval_is_required_and_only_simulated(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.make_engine(FakeOllama(), directory)
            run = engine.run({})
            self.assertNotIn("approval", run)
            approval = engine.approve(run["run_id"])

            self.assertEqual(approval["status"], "APPROVED_IN_SIMULATOR")
            self.assertIn("не отправлялся", approval["note"])

    def test_feedback_is_saved_and_retrieved_for_similar_scenario(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = FeedbackMemory(Path(directory) / "feedback.jsonl")
            engine = self.make_engine(FakeOllama(), directory)
            run = engine.run({"daily_units": 230})
            record = engine.add_feedback(run["run_id"], "good", "Расчёт проверен.")
            examples = memory.find_similar(["production_surge"])

            self.assertEqual(record["rating"], "good")
            self.assertEqual(len(examples), 1)
            self.assertEqual(examples[0]["comment"], "Расчёт проверен.")


class ApiTests(unittest.TestCase):
    def test_run_endpoint_returns_502_when_agent_response_stays_incomplete(self):
        from production_agents import app as app_module

        previous_engine = app_module.ENGINE
        with tempfile.TemporaryDirectory() as directory:
            app_module.ENGINE = ProductionEngine(
                ollama=FakeOllama(omit_sku_always="packaging"),
                feedback=FeedbackMemory(Path(directory) / "feedback.jsonl"),
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), app_module.RequestHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                request = Request(
                    f"http://127.0.0.1:{server.server_port}/api/run",
                    data=json.dumps({
                        "inputs": {},
                        "model": "test-model:latest",
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as raised:
                    urlopen(request, timeout=5)
                self.assertEqual(raised.exception.code, 502)
                payload = json.loads(raised.exception.read().decode("utf-8"))
                self.assertEqual(payload["code"], "AGENT_RESPONSE_INVALID")
                self.assertIn("packaging", payload["error"])
                self.assertNotIn("result", payload)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
                app_module.ENGINE = previous_engine

    def test_run_endpoint_returns_503_when_ollama_is_unavailable(self):
        from production_agents import app as app_module

        previous_engine = app_module.ENGINE
        with tempfile.TemporaryDirectory() as directory:
            app_module.ENGINE = ProductionEngine(
                ollama=UnavailableOllama(),
                feedback=FeedbackMemory(Path(directory) / "feedback.jsonl"),
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), app_module.RequestHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                request = Request(
                    f"http://127.0.0.1:{server.server_port}/api/run",
                    data=json.dumps({"inputs": {}}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as raised:
                    urlopen(request, timeout=5)
                self.assertEqual(raised.exception.code, 503)
                payload = json.loads(raised.exception.read().decode("utf-8"))
                self.assertEqual(payload["code"], "OLLAMA_REQUIRED")
                self.assertNotIn("result", payload)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)
                app_module.ENGINE = previous_engine


if __name__ == "__main__":
    unittest.main()
