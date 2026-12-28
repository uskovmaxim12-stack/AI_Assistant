from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from production_agents.domain import (
    analyse_inventory,
    apply_inputs,
    build_purchase_plan,
    validate_purchase_plan,
)
from production_agents.engine import FeedbackMemory, ProductionEngine
from production_agents.messaging import MessageBus


ROOT = Path(__file__).parents[1]
SCENARIO = json.loads(
    (ROOT / "production_agents" / "scenario.json").read_text(encoding="utf-8")
)


class UnavailableOllama:
    def list_models(self):
        return []

    def chat_json(self, model, system, user_payload):
        raise AssertionError("LLM must not be called in rules-only tests.")


class DomainTests(unittest.TestCase):
    def test_baseline_generates_three_safe_orders(self):
        scenario = apply_inputs(SCENARIO, {})
        analysis = analyse_inventory(scenario)
        plan = build_purchase_plan(analysis)
        result = validate_purchase_plan(analysis, plan)

        self.assertEqual(len(plan["orders"]), 3)
        self.assertTrue(all(order["stock_at_arrival"] > 0 for order in plan["orders"]))
        self.assertLess(plan["total_cost"], plan["budget"])
        self.assertTrue(result["can_approve"])

    def test_low_budget_blocks_approval(self):
        scenario = apply_inputs(SCENARIO, {"budget": 1000})
        analysis = analyse_inventory(scenario)
        plan = build_purchase_plan(analysis)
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
        plan = build_purchase_plan(analysis)
        result = validate_purchase_plan(analysis, plan)

        steel = next(item for item in analysis["materials"] if item["sku"] == "steel")
        self.assertTrue(steel["needs_order"])
        self.assertFalse(steel["eligible_options"])
        self.assertFalse(result["can_approve"])
        self.assertTrue(plan["unfulfilled"])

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
    def test_autonomous_cycle_runs_agents_and_records_messages(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = FeedbackMemory(Path(directory) / "feedback.jsonl")
            engine = ProductionEngine(ollama=UnavailableOllama(), feedback=memory)
            run = engine.run({})

            self.assertEqual(set(run["agents"]), {"analyst", "supplier", "coordinator"})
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

    def test_human_approval_is_required_and_only_simulated(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = ProductionEngine(
                ollama=UnavailableOllama(),
                feedback=FeedbackMemory(Path(directory) / "feedback.jsonl"),
            )
            run = engine.run({})
            approval = engine.approve(run["run_id"])

            self.assertEqual(approval["status"], "APPROVED_IN_SIMULATOR")
            self.assertIn("не отправлялся", approval["note"])

    def test_feedback_is_saved_and_retrieved_for_similar_scenario(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = FeedbackMemory(Path(directory) / "feedback.jsonl")
            engine = ProductionEngine(ollama=UnavailableOllama(), feedback=memory)
            run = engine.run({"daily_units": 230})
            record = engine.add_feedback(run["run_id"], "good", "Расчёт проверен.")
            examples = memory.find_similar(["production_surge"])

            self.assertEqual(record["rating"], "good")
            self.assertEqual(len(examples), 1)
            self.assertEqual(examples[0]["comment"], "Расчёт проверен.")

    def test_budget_issue_triggers_an_agent_revision_round(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = ProductionEngine(
                ollama=UnavailableOllama(),
                feedback=FeedbackMemory(Path(directory) / "feedback.jsonl"),
            )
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


if __name__ == "__main__":
    unittest.main()
