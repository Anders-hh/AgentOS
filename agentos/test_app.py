"""Exercise the local HTTP workflow during concurrent polling."""
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import time
import tomllib
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
import zipfile

import app


class LocalWorkflowTest(unittest.TestCase):
    def test_runs_and_exports_while_polling(self):
        with tempfile.TemporaryDirectory(dir=app.ROOT) as logs, patch.object(app, "RUNS", Path(logs)):
            server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_port}"

            def fetch(path, body=None):
                payload = json.dumps(body).encode() if body is not None else None
                headers = {"Content-Type": "application/json"} if payload else {}
                with urlopen(Request(base + path, data=payload, headers=headers), timeout=5) as response:
                    return response.read()

            def poll(path):
                for _ in range(100):
                    state = json.loads(fetch(path))
                    if state["status"] != "running":
                        return state
                    time.sleep(0.02)
                self.fail("Run did not reach a terminal state")

            def submit(scenario, content=None):
                body = {"scenario": scenario, "mode": "local"}
                if content is not None:
                    body["csv"] = content
                return "/api/runs/" + json.loads(fetch("/api/runs", body))["id"]

            try:
                self.assertTrue(all(fetch(path) for path in ("/", "/app.js", "/style.css", "/api/scenarios")))
                order_path = submit("fulfillment")
                with ThreadPoolExecutor(max_workers=3) as pool:
                    order = list(pool.map(poll, [order_path] * 3))[0]
                self.assertEqual("completed", order["status"])
                late = order["report"]["metrics"][0]
                self.assertEqual((6534, 96470), (late["numerator"], late["denominator"]))
                self.assertEqual(12, len(order["report"]["queue"]["rows"]))
                with zipfile.ZipFile(io.BytesIO(fetch(order_path + "/skill"))) as bundle:
                    self.assertEqual(4, len(bundle.namelist()))
                    role = bundle.read(".codex/agents/agentos-fulfillment.toml").decode()
                    self.assertEqual("gpt-6-luna", tomllib.loads(role)["model"])
                anomaly = poll(submit("anomaly"))
                self.assertEqual("completed", anomaly["status"])
                self.assertEqual(1, anomaly["report"]["metrics"][0]["numerator"])
                self.assertEqual(1, anomaly["report"]["queue"]["total"])
                self.assertEqual("failed", poll(submit("anomaly", "bad,value\n2025-01-01,1\n"))["status"])
                columns = ",".join(app.SCENARIOS["fulfillment"]["fields"])
                custom_order = "1,delivered,2024-01-01,2024-01-01,2024-01-03 22:00:00,2024-01-03 00:00:00"
                custom = poll(submit("fulfillment", f"{columns}\n{custom_order}\n"))
                self.assertEqual(0, custom["report"]["metrics"][0]["value"])
                self.assertIsNone(custom["expert"]["model"])
            finally:
                server.shutdown()
                server.server_close()
