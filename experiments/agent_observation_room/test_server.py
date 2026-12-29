from __future__ import annotations

import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

from . import server


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_port}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)

    def test_room_page_and_health_endpoint(self):
        with urlopen(self.base + "/", timeout=3) as response:
            html = response.read().decode("utf-8")
        self.assertIn("AGENT OBSERVATION ROOM", html)
        with urlopen(self.base + "/api/health", timeout=3) as response:
            body = json.loads(response.read().decode("utf-8"))
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["mode"], "read-only workspace")

    def test_unknown_run_is_not_found(self):
        with self.assertRaises(HTTPError) as raised:
            urlopen(self.base + "/api/runs/not-a-real-run", timeout=3)
        self.assertEqual(raised.exception.code, 404)

    def test_cross_origin_mutation_is_rejected(self):
        request = Request(
            self.base + "/api/runs",
            data=json.dumps({"task": "test", "models": {}}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Origin": "http://attacker.example",
            },
            method="POST",
        )
        with self.assertRaises(HTTPError) as raised:
            urlopen(request, timeout=3)
        self.assertEqual(raised.exception.code, 403)


if __name__ == "__main__":
    unittest.main()
