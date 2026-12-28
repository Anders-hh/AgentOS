"""Verify published workflow contracts and causal replay over HTTP."""
import csv
import io
import json
import sqlite3
import tempfile
import threading
import time
import unittest
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

import app
import replay
import studio
from workflow import canonical, digest


def signal_csv(offset, values):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["timestamp", "value", "Label"])
    start = datetime(2020, 1, 1) + timedelta(minutes=offset)
    writer.writerows(((start + timedelta(minutes=index)).isoformat(), v, 1)
                     for index, v in enumerate(values))
    return stream.getvalue()


class StudioTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(dir=app.ROOT)
        self.addCleanup(work.cleanup)
        folder = patch.object(studio, "STUDIO", Path(work.name))
        folder.start()
        self.addCleanup(folder.stop)

    def publish(self, scenario="anomaly", detector="mad", mode="local"):
        options = {"scenario": scenario, "mode": mode, "detector": detector, "share_training_summary": True}
        if scenario == "anomaly":
            options.update(source="upload", train_csv=signal_csv(0, [40] * 30),
                           validation_csv=signal_csv(60, [40] * 20))
        build_id = studio.start_build(options, background=False)
        build = studio.get_build(build_id)
        self.assertEqual(build["status"], "completed", build.get("error"))
        return studio.publish(build_id)

    def test_build_zip_contract_and_input_isolation(self):
        publication = self.publish()
        with zipfile.ZipFile(studio.STUDIO / "versions" / publication["id"] / "workflow.zip") as bundle:
            contract = json.loads(bundle.read("workflow.json"))
            self.assertEqual(contract, publication["manifest"])
            self.assertEqual(digest(canonical(contract)), publication["manifest_sha256"])
            self.assertIn(".agents/skills/agentos-anomaly/SKILL.md", bundle.namelist())
        with self.assertRaisesRegex(ValueError, "晚于验证"):
            replay.start({"version_id": publication["id"], "source": "upload",
                          "test_csv": signal_csv(65, [40] * 5)}, background=False)
        state = studio.get_build(publication["build_id"])
        self.assertEqual(state["manifest"]["parameters"]["center"], 40)
        self.assertEqual(state["dataset"]["train"]["count"], 30)

    def test_sse_persists_and_resumes_from_cursor(self):
        publication = self.publish(detector="rolling_mad")
        server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}/api/studio/"

        def fetch(path, body=None, headers=None):
            headers = dict(headers or {})
            data = None if body is None else json.dumps(body).encode()
            if data:
                headers["Content-Type"] = "application/json"
            with urlopen(Request(base + path, data=data, headers=headers), timeout=8) as resp:
                return resp.read().decode()

        path = "replays/" + json.loads(fetch("replays", {
            "version_id": publication["id"], "source": "upload",
            "test_csv": signal_csv(100, [40, 47, 50, 42] + [40] * 16), "speed": "normal",
        }))["id"]
        deadline = time.monotonic() + 4
        while json.loads(fetch(path))["status"] == "queued" and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertEqual(json.loads(fetch(path + "/control", {"action": "pause"}))["status"], "paused")
        self.assertEqual(json.loads(fetch(path + "/control", {"action": "resume"}))["status"], "running")
        stream = fetch(path + "/events", headers={"Last-Event-ID": "3"})
        ids = [int(line.split()[1]) for line in stream.splitlines() if line.startswith("id:")]
        self.assertEqual(ids, list(range(4, ids[-1] + 1)))
        self.assertIn("event: terminal", stream)
        self.assertIn('"node":"verify"', stream)
        state = json.loads(fetch(path))
        self.assertEqual((state["status"], state["seen"], state["alerts"]), ("completed", 20, 2))
        self.assertEqual(state["evaluation"]["status"], "unlabeled")
        self.assertNotIn('"Label"', stream)

    def test_order_batches_update_cumulative_metrics(self):
        publication = self.publish("fulfillment")
        run_id = replay.start({"version_id": publication["id"], "speed": "fast"}, background=False)
        result = replay.snapshot(run_id)
        self.assertEqual(result["status"], "completed", result.get("error"))
        self.assertEqual(result["seen"], result["dataset"]["count"])
        self.assertGreater(result["alerts"], 0)
        events = replay.events_since(run_id, 0)
        nodes = {event["node"] for event in events if event["node"]}
        self.assertEqual(nodes, {node["id"] for node in publication["manifest"]["nodes"]})

    def test_future_points_cannot_change_prefix(self):
        version = self.publish(detector="rolling_mad")
        early = [40] * 25 + [48, 40, 42]
        results = []
        for future in ([40, 43], [500, -500]):
            run = replay.start({"version_id": version["id"], "source": "upload",
                                "test_csv": signal_csv(100, early + future), "speed": "fast"}, background=False)
            decisions = [e["payload"] for e in replay.events_since(run, 0)
                         if e["node"] == "compute" and e["kind"] == "result"]
            self.assertEqual(len(decisions), len(early) + 2)
            results.append(decisions[:len(early)])
        self.assertEqual(*results)

    def test_bad_model_output_falls_back_to_validated_actions(self):
        with patch.object(studio, "codex_design", side_effect=lambda report, *args: studio.local_design(report)):
            version = self.publish(mode="codex")
        with patch.object(replay, "codex_review", return_value=({"action_ids": ["unknown"]}, {})):
            run = replay.start({"version_id": version["id"], "source": "upload", "share_test_summary": True,
                                "test_csv": signal_csv(100, [40, 53, 40]), "speed": "fast"}, background=False)
        state = replay.snapshot(run)
        events = replay.events_since(run, 0)
        self.assertEqual((state["status"], state["agent_calls"], state["alerts"]), ("completed", 1, 1))
        self.assertTrue(any(e["kind"] == "degraded" for e in events))
        result = next(e["payload"] for e in events if e["node"] == "verify")
        self.assertEqual((result["source"], result["valid"]), ("rule", True))

    def test_publication_rejects_replaced_expert_instructions(self):
        version = self.publish()
        path = studio.STUDIO / "versions" / version["id"] / "publication.json"
        version["expert"]["description"] += " 修改后"
        studio.write_json(path, version)
        with self.assertRaisesRegex(ValueError, "元数据不一致"):
            studio.verified_version(version["id"])

    def test_restart_retains_partial_run_evidence(self):
        version = self.publish()
        run = replay.start({"version_id": version["id"], "source": "upload",
                            "test_csv": signal_csv(100, [40, 53]), "speed": "fast"}, background=False)
        path = replay.run_path(run)
        state = replay.snapshot(run)
        state.update(status="running", owner_pid=0)
        before = replay.events_since(run, 0)
        with sqlite3.connect(path) as conn:
            conn.execute("UPDATE snapshot SET value=?", (canonical(state).decode(),))
        conn.close()
        replay.recover_interrupted()
        after = replay.events_since(run, 0)
        self.assertEqual(after[:-1], before)
        self.assertEqual(after[-1]["payload"], "failed")
        self.assertEqual(replay.snapshot(run)["seen"], 2)
        build_file = studio.STUDIO / "builds" / version["build_id"] / "build.json"
        build = studio.get_build(version["build_id"])
        build.update(status="running", owner_pid=0)
        studio.write_json(build_file, build)
        studio.recover_interrupted(replay.process_alive)
        recovered = studio.get_build(version["build_id"])
        self.assertEqual(recovered["status"], "failed")
        self.assertEqual(recovered["events"], build["events"])

