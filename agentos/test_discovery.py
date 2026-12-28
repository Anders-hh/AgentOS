"""Contract regression tests. Fake author fixtures never count as Codex acceptance."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import discovery
import expert_ops as ops
from expert_audit import audit
from expert_data import example, partition
from expert_eval import evaluate, fit_threshold, validate
from expert_runtime import Program, formula


def fixture(*args):
    return {"decision": "build", "reason": "test", "keys": ["queue_id"],
            "required": ["backlog", "overdue_count"], "target": "overdue_count",
            "horizon": 1, "event": "positive",
            "nodes": [{"id": "distance", "expression": "abs(backlog-36)", "reason": "test"},
                      {"id": "risk", "expression": "-distance", "reason": "test"}],
            "baseline": "-backlog",
            "candidates": [{"fields": ["backlog"], "name": name} for name in ("test", "alternative")]}


def batch(first, count=1):
    lines = example(2, days=120).splitlines()
    first += 84
    return "\n".join([lines[0], *lines[1 + first * 20:1 + (first + count) * 20]])


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(patch.object(discovery, "BASE", Path(temp.name)))
        self.profile, self.train, self.validation, self.holdout = partition(example(2))
        self.graph = validate(fixture(), self.profile, "fixture")

    def build(self):
        with patch.object(discovery, "fit_models", return_value={}):
            version = discovery.start(example(2), True, background=False, author=fixture)
        state = discovery.summary(version)
        self.assertEqual(state["status"], "ready", state.get("error"))
        self.assertEqual(state["replayed"], 1680)
        return version

    def test_no_consent_or_insufficient_input(self):
        with self.assertRaises(ValueError):
            discovery.start(example(), False)
        for content in ("", batch(0, 12), "x,y,z\n1,2,3", "id,day,n\n" + "\n".join(
                "A," + row["day"] + ",1" for row in self.train + self.validation)):
            with self.assertRaises(ValueError):
                partition(content)

    def test_graph_controls_execution_and_future_does_not(self):
        expected = Program(self.graph).run(self.train)
        changed = copy.deepcopy(self.graph)
        changed["nodes"][-1]["expression"] = "distance"
        result = Program(changed).run(self.train)
        self.assertNotEqual(expected[0]["score"], result[0]["score"])
        later = copy.deepcopy(self.validation)
        later[0]["backlog"] = "10000"
        self.assertEqual(Program(self.graph).run(self.train + later)[:len(expected)], expected)
        self.assertEqual(partition(example(2, 84).replace("2026-03-25,25", "2026-03-25,999"))[0], self.profile)

    def test_percentile_is_frozen_before_validation(self):
        graph = validate({**fixture(), "event": "above_p90", "target": "requests"}, self.profile, "fixture")
        fit_threshold(graph, self.train)
        expected = sorted(float(r["requests"]) for r in self.train)[int(.9 * (len(self.train) - 1))]
        self.validation[20]["requests"] = "500"
        _, result = evaluate(graph, self.train, self.validation)
        self.assertEqual(graph["threshold"], expected)
        self.assertTrue(result[0]["actual"])

    def test_refinement_freezes_target_and_discards_worse_graph(self):
        with patch.object(discovery, "fit_models", return_value={}):
            graph, stats = discovery.develop(fixture(), self.profile, "fixture", self.train, self.validation)
            alternative = fixture()
            alternative["target"] = "requests"
            alternative["nodes"][-1]["expression"] = "distance"
            result = discovery.refine(fixture(), graph, stats, self.profile, self.train, self.validation,
                                      discovery.BASE, lambda *a, **kw: None, lambda *a: alternative)
        self.assertEqual(result[1]["target"], "overdue_count")
        self.assertGreaterEqual(result[2]["score"]["hits"], stats["score"]["hits"])

    def test_no_dynamic_code_or_unbounded_windows(self):
        for text in ("__import__('os')", "x.real", "2**x", "lag(x,0)", "mean(x,15)",
                     "x[0]", "unknown", "float('inf')", "min(x,1,2)", "1"):
            with self.assertRaises(ValueError, msg=text):
                formula(text, {"x"}, {"x"})

    def test_missing_and_unknown_stay_visible(self):
        self.holdout[0]["backlog"] = ""
        self.holdout[20]["overdue_count"] = ""
        metrics, results = evaluate(self.graph, self.train + self.validation, self.holdout)
        self.assertIsNone(results[0]["score"])
        self.assertIsNone(results[0]["actual"])
        self.assertEqual(metrics["slots"], 100)
        self.assertEqual(metrics["unknown"], 1)
        self.assertEqual(metrics["abstentions"], 2)
        self.assertNotIn("actual", results[-1])

    def test_duplicate_object_is_rejected(self):
        with self.assertRaises(ValueError):
            Program(self.graph).run(self.train + self.train[:1])

    def test_missing_inventory_is_routed_before_score(self):
        profile, rows, *_ = partition(example())
        design = fixture()
        design.update(keys=["sku"], required=["sales_qty"], target="sales_qty", baseline="sales_qty",
                      candidates=[{"name": n, "fields": ["sales_qty"]} for n in ("a", "b")])
        design["nodes"][0]["expression"] = "sales_qty"
        graph = validate(design, profile, "fixture")
        for field in ("on_hand", "lead_time_days"):
            result = Program(graph).run([{**rows[0], field: ""}])[0]
            self.assertIsNone(result["score"])
            self.assertFalse(result["trace"])
            self.assertIn(field, result["reason"])

    def test_schedule_idempotence_and_rollback(self):
        version = self.build()
        ops.control(version, "activate")
        self.assertEqual(ops.enqueue(version, batch(0, 10))["added"], 10)
        self.assertEqual(ops.enqueue(version, batch(0, 10))["added"], 0)
        for _ in range(10):
            self.assertTrue(ops.tick())
        self.assertFalse(ops.tick())
        with ops.database() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM actions").fetchone()[0], 200)
        other = self.build()
        ops.control(other, "activate")
        with self.assertRaises(ValueError):
            ops.enqueue(other, batch(0))
        restored = ops.control(other, "rollback")
        self.assertEqual(restored["route"]["current"], version)
        self.assertEqual(restored["route"]["watermark"], "2026-04-04")
        ops.control(version, "pause")
        with self.assertRaises(ValueError):
            ops.enqueue(version, batch(10))

    def test_drift_pauses_without_advancing(self):
        version = self.build()
        ops.control(version, "activate")
        ops.enqueue(version, batch(0).replace("backlog", "unknown"))
        ops.tick()
        state = ops.status(version)
        self.assertEqual(state["jobs"], {"review": 1})
        self.assertIsNone(state["route"]["watermark"])
        self.assertTrue(state["route"]["paused"])
        ops.control(version, "activate")
        self.assertEqual(ops.enqueue(version, batch(0))["added"], 1)
        self.assertTrue(ops.tick())
        self.assertEqual(ops.status(version)["jobs"], {"done": 1})

    def test_inbox_order_and_observed_feedback(self):
        version = self.build()
        ops.control(version, "activate")
        inbox = discovery.folder_for(version) / "inbox"
        (inbox / "late.csv").write_text(batch(0, 3))
        (inbox / "early.csv").write_text(batch(3, 2))
        (inbox / "partial.csv").write_text("incomplete")
        ops.ingest()
        ops.ingest()
        for _ in range(5):
            self.assertTrue(ops.tick())
        self.assertFalse(ops.tick())
        state = ops.status(version)
        self.assertEqual(state["route"]["watermark"], "2026-03-30")
        self.assertEqual(len(state["feedback"]), 4)
        self.assertEqual(len(list(inbox.glob("*.rejected"))), 1)
        with self.assertRaises(ValueError):
            ops.enqueue(version, example(2))

    def test_separate_audit_rejects_reuse_and_overlapping_dates(self):
        try:
            import sklearn
        except ImportError:
            self.skipTest("scikit-learn unavailable")
        version = discovery.start(example(2), True, background=False, author=fixture)
        ledger = discovery.BASE / "audit"
        with self.assertRaises(ValueError):
            audit(version, example(2), ledger)
        result = audit(version, batch(0, 36), ledger)
        self.assertEqual(result["metrics"]["slots"], 105)
        with self.assertRaises(FileExistsError):
            audit(version, batch(0, 36), ledger)

    def test_worker_interruption(self):
        version = self.build()
        state = discovery.summary(version)
        state["status"] = "running"
        discovery.write_json(discovery.folder_for(version) / "build.json", state)
        discovery.recover_interrupted(lambda pid: True)
        self.assertEqual(discovery.summary(version)["status"], "running")
        discovery.recover_interrupted(lambda pid: False)
        self.assertEqual(discovery.summary(version)["status"], "failed")

    def test_tampering_dead_letters_after_three_attempts(self):
        version = self.build()
        ops.control(version, "activate")
        ops.enqueue(version, batch(0))
        (discovery.folder_for(version) / "package/graph.yaml").write_text("{}")
        for _ in range(3):
            self.assertTrue(ops.tick())
        self.assertFalse(ops.tick())
        self.assertEqual(ops.status(version)["jobs"], {"dead": 1})
        self.assertEqual(ops.status(version)["results"], [])

    def test_failed_development_retries_are_bounded(self):
        calls = []
        def broken(*args):
            calls.append(args[0])
            return {**fixture(), "nodes": []}
        version = discovery.start(example(2), True, background=False, author=broken)
        self.assertEqual(calls, [self.profile] * 3)
        self.assertEqual(discovery.summary(version)["status"], "failed")
        self.assertFalse((discovery.folder_for(version) / "holdout.json").exists())
