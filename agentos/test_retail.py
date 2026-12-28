"""Regression checks for the published retail policy and approval transaction."""
import csv
import io
import json
import os
import sqlite3
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import replay
import retail
import studio


class RetailTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory(dir=studio.ROOT))
        self.enterContext(patch.object(studio, "STUDIO", Path(directory)))

    def publication(self, **options):
        build_id = studio.start_build({"scenario": retail.ID, "mode": "local", **options}, background=False)
        build = studio.get_build(build_id)
        self.assertEqual(build["status"], "completed", build.get("error"))
        self.assertEqual(build["validation"]["correct"], 7)
        return studio.publish(build_id)

    def test_standalone_and_published_policy_agree(self):
        publication = self.publication()
        with zipfile.ZipFile(studio.STUDIO / "versions" / publication["id"] / "workflow.zip") as bundle:
            self.assertEqual(json.loads(bundle.read("workflow.json"))["method"], retail.METHOD)
        run_id = replay.start({"version_id": publication["id"], "speed": "fast"}, background=False)
        expected = [retail.assess(retail.normalize(row), retail.parameters(7))
                    for row in csv.DictReader(io.StringIO(retail.source_csv(2)))]
        self.assertEqual(replay.retail_cases(run_id), expected)
        state = replay.snapshot(run_id)
        self.assertEqual(state["status"], "completed", state.get("error"))
        self.assertEqual(state["evaluation"]["correct"], 7)
        events = replay.events_since(run_id, 0)
        self.assertTrue(all("expected" not in json.dumps(event) for event in events))
        self.assertEqual([event["seq"] for event in replay.events_since(run_id, 3)],
                         list(range(4, len(events) + 1)))

    def test_concurrent_approval_is_idempotent_and_confirmation_is_enforced(self):
        publication = self.publication()
        run_id = replay.start({"version_id": publication["id"], "speed": "fast"}, background=False)
        with self.assertRaisesRegex(ValueError, "可审批"):
            replay.decide_case(run_id, "CASE-2-3", "approve")
        with ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(lambda _: replay.decide_case(run_id, "CASE-2-2", "approve"), range(4)))
        self.assertTrue(all(item == receipts[0] for item in receipts))
        with closing(sqlite3.connect(replay.run_path(run_id))) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 1)
        events = replay.events_since(run_id, 0)
        self.assertEqual(sum(event["node"] == "receipt" for event in events), 1)
        with self.assertRaisesRegex(ValueError, "可审批"):
            replay.decide_case(run_id, "CASE-2-2", "reject")

    def test_order_identity_and_time_are_held_out(self):
        publication = self.publication()
        controls = {"version_id": publication["id"], "source": "upload", "speed": "fast"}
        with self.assertRaisesRegex(ValueError, "晚于验证"):
            replay.start({**controls, "test_csv": retail.source_csv(1)}, background=False)
        with self.assertRaisesRegex(ValueError, "订单 ID"):
            replay.start({**controls, "test_csv": retail.source_csv(2).replace("ORDER-2-2", "ORDER-0-2")},
                         background=False)

    def test_installed_method_version_is_frozen_and_changed_code_cannot_create_actions(self):
        script = studio.STUDIO / "example_method.py"
        script.write_text(
            'import json, sys\n'
            'order = json.load(sys.stdin)["order"]\n'
            'assert "order_id" not in order and "case_id" not in order and "expected" not in order\n'
            'print(json.dumps({"decision": "manual_review"}))\n', encoding="utf-8")
        with patch.dict(os.environ, {"AGENTOS_RETAIL_METHOD_SCRIPT": str(script)}):
            build_id = studio.start_build({"scenario": retail.ID, "mode": "local", "method": retail.INSTALLED},
                                          background=False)
            build = studio.get_build(build_id)
            self.assertEqual(build["status"], "completed", build.get("error"))
            publication = studio.publish(build_id)
            self.assertEqual(publication["manifest"]["nodes"][2]["tool"], retail.INSTALLED)
            data = {"version_id": publication["id"], "speed": "fast"}
            run_id = replay.start(data, background=False)
            self.assertEqual(replay.snapshot(run_id)["evaluation"]["method_failures"], 0)
            script.write_text('raise AssertionError("changed method ran")\n', encoding="utf-8")
            changed = replay.start(data, background=False)
            self.assertEqual(replay.snapshot(changed)["evaluation"]["method_failures"], 7)
            self.assertTrue(all(case["approval"] == "none" for case in replay.retail_cases(changed)))

    def test_runtime_agent_advises_without_changing_policy_or_actions(self):
        with patch.object(studio, "codex_design", side_effect=lambda report, *_: studio.local_design(report)):
            publication = self.publication(mode="codex")
        with patch.object(replay, "codex_single", return_value=({"followup": "核对最后一条物流轨迹"}, {})) as call:
            run_id = replay.start({"version_id": publication["id"], "speed": "fast"}, background=False)
        self.assertEqual(call.call_count, 1)
        self.assertNotIn("ORDER-2-6", call.call_args.args[0])
        case = replay.retail_cases(run_id)[-1]
        self.assertEqual((case["decision"], case["action"]), ("manual_review", None))
        self.assertEqual(case["agent_followup"], "核对最后一条物流轨迹")


if __name__ == "__main__":
    unittest.main()
