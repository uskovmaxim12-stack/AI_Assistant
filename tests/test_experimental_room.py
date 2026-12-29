from __future__ import annotations

import json
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from unittest.mock import patch

from experimental_agent_room import server


class FakeOllama:
    def __init__(self, ask=False):
        self.ask = ask
        self.last_raw = ""
        self.last_call_ms = 1
        self.calls = []

    def list_models(self):
        return ["test-model:latest"]

    def chat_json(self, model, system, user_payload, history=None):
        role = user_payload["agent"]["id"]
        step = user_payload["round"]
        self.calls.append({"role": role, "step": step, "history": list(history or [])})
        if self.ask and role == "analyst" and step == 1:
            result = {
                "status": "blocked", "public_update": "Не хватает срока поставки.",
                "reason_summary": "Без срока нельзя проверить реализуемость закупки.",
                "plan": ["Запросить дату"], "action": {
                    "type": "ask_manager", "question": "Какая крайняя дата поставки?"
                }, "final_report": ""
            }
        elif step == 1 and role == "procurement":
            result = {
                "status": "continue", "public_update": "Проверяю условия поставки.",
                "reason_summary": "Передаю аналитику вопрос по условиям.",
                "plan": ["Сверить условия"], "action": {
                    "type": "send_message", "to": "analyst",
                    "subject": "Проверь данные", "content": "Нужна проверка исходных условий."
                }, "final_report": ""
            }
        elif step == 1 and role == "coordinator":
            result = {
                "status": "continue", "public_update": "Нашёл пробел в исходных данных.",
                "reason_summary": "Фиксирую недостающую информацию.",
                "plan": ["Проверить срок"], "action": {
                    "type": "record_finding", "title": "Срок не указан",
                    "details": "В задаче не указан срок поставки.",
                    "confidence": "high", "source": "provided_task"
                }, "final_report": ""
            }
        elif step == 1:
            result = {
                "status": "continue", "public_update": "Анализирую данные.",
                "reason_summary": "Проверяю исходную задачу.",
                "plan": ["Продолжить анализ"], "action": {
                    "type": "record_finding", "title": "Наблюдение аналитика",
                    "details": "Проверка исходных данных.", "confidence": "medium",
                    "source": "agent_inference"
                }, "final_report": ""
            }
        else:
            result = {
                "status": "done", "public_update": "Проверил информацию команды и завершил работу.",
                "reason_summary": "Сверил собственные выводы с сообщениями коллег.",
                "plan": ["Передать итог"], "action": {"type": "none"},
                "final_report": "Итог агента " + role
            }
        self.last_raw = json.dumps(result, ensure_ascii=False)
        return result


class RoomTests(unittest.TestCase):
    def make_factory(self, instances, ask=False):
        def factory():
            item = FakeOllama(ask=ask)
            instances.append(item)
            return item
        return factory

    def wait(self, room, expected, seconds=5):
        deadline = time.time() + seconds
        while time.time() < deadline:
            value = room.get_snapshot()
            if value["status"] == expected:
                return value
            time.sleep(0.02)
        self.fail("Room status did not become " + expected + ": " + room.get_snapshot()["status"])

    def test_three_distinct_agent_clients_and_real_tool_exchange(self):
        clients = []
        with patch.object(server, "CLIENT_FACTORY", self.make_factory(clients)), patch.dict(server.RUNS, {}, clear=True):
            started = server.start_run({
                "task": "Подготовить закупку.", "max_steps": 3,
                "models": {role: "test-model:latest" for role in server.ROLES}
            })
            room = server.get_run(started["run_id"])
            snapshot = self.wait(room, "completed")
            self.assertEqual(len({id(room.agents[r].client) for r in server.ROLES}), 3)
            self.assertEqual(len(clients), 4)  # model discovery + three agent clients
            self.assertEqual(len(snapshot["messages"]), 1)
            self.assertEqual(len(snapshot["findings"]), 2)
            for role in server.ROLES:
                self.assertEqual(snapshot["agents"][role]["status"], "done")
                self.assertGreaterEqual(snapshot["agents"][role]["calls"], 2)
                self.assertTrue(snapshot["agents"][role]["final_report"])
            self.assertTrue(all(call["history"] for c in clients[1:] for call in c.calls if call["step"] > 1))

    def test_agents_can_ask_manager_and_resume(self):
        clients = []
        with patch.object(server, "CLIENT_FACTORY", self.make_factory(clients, ask=True)), patch.dict(server.RUNS, {}, clear=True):
            started = server.start_run({
                "task": "Подготовить план закупки.", "max_steps": 3,
                "models": {role: "test-model:latest" for role in server.ROLES}
            })
            room = server.get_run(started["run_id"])
            waiting = self.wait(room, "waiting_user")
            self.assertEqual(waiting["questions"][0]["question"], "Какая крайняя дата поставки?")
            room.resume("Поставка должна быть до 20 января.")
            finished = self.wait(room, "completed")
            self.assertTrue(finished["questions"][0]["answered"])
            self.assertIn("20 января", finished["context"])
            self.assertTrue(any(x["sender"] == "manager" for x in finished["messages"]))

    def test_tools_reject_unknown_recipients(self):
        bus = server.MessageBus()
        board = server.SharedBoard()
        events = []
        tools = server.RoomTools(bus, board, [], threading.RLock(), lambda *x: events.append(x))
        with self.assertRaises(server.AgentActionError):
            tools.execute("analyst", {"type": "send_message", "to": "external",
                                      "subject": "x", "content": "y"}, 1)

    def test_http_api_runs_room_and_returns_snapshot(self):
        clients = []
        with patch.object(server, "CLIENT_FACTORY", self.make_factory(clients)), patch.dict(server.RUNS, {}, clear=True):
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.RequestHandler)
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = "http://127.0.0.1:" + str(httpd.server_address[1])
            try:
                with urlopen(base + "/api/models", timeout=3) as response:
                    models = json.loads(response.read().decode("utf-8"))
                    self.assertTrue(models["available"])
                    self.assertEqual(response.headers.get("X-Frame-Options"), "DENY")
                payload = {"task": "Проверить задачу.", "max_steps": 2,
                           "models": {role: "test-model:latest" for role in server.ROLES}}
                request = Request(base + "/api/run", data=json.dumps(payload).encode("utf-8"),
                                  headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(request, timeout=3) as response:
                    run_id = json.loads(response.read().decode("utf-8"))["run_id"]
                    self.assertEqual(response.status, 202)
                room = server.get_run(run_id)
                self.assertEqual(self.wait(room, "completed")["status"], "completed")
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
