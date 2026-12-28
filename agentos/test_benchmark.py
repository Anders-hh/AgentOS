"""Inspect scorer equivalence and the separation of benchmark partitions."""
import unittest
from datetime import datetime, timedelta

import benchmark


class BenchmarkTests(unittest.TestCase):
    def test_nab_suffix_cannot_change_prefix(self):
        stamps = [datetime(2020, 1, 1) + timedelta(minutes=i) for i in range(150)]
        first_values = [30 + (i % 5) * .1 if i != 102 else 55 for i in range(130)]
        before = list(zip(stamps, first_values + [30] * 20))
        after = list(zip(stamps, first_values + [99] * 20))
        for tool in ("mad", "rolling_mad"):
            reference = benchmark.nab_predict(before, tool, 4)[2]
            changed = benchmark.nab_predict(after, tool, 4)[2]
            self.assertEqual([x for x in reference if x < stamps[130]],
                             [x for x in changed if x < stamps[130]])

    @unittest.skipUnless((benchmark.CACHE / "sources.json").exists(), "官方基准缓存未准备")
    def test_official_reference_on_synthetic_boundaries_and_ties(self):
        import numpy as np
        import tsb

        tsb.upstream()
        rng = np.random.default_rng(7)
        for window in (0, 1, 7, 16):
            labels = np.zeros(56, dtype=int)
            labels[:2] = 1
            labels[8:13] = 1
            labels[14:18] = 1
            labels[-3:] = 1
            scores = rng.integers(0, 5, size=len(labels)).astype(float)
            self.assertAlmostEqual(tsb.vus_pr(labels, scores, window),
                                   tsb.vus_pr(labels, scores, window, reference=True), places=10)

    @unittest.skipUnless((benchmark.CACHE / "sources.json").exists(), "官方基准缓存未准备")
    def test_pinned_split_is_disjoint(self):
        import tsb

        inputs = benchmark.prepare()
        fit = inputs["tsb"]
        self.assertEqual([len(fit[key]) for key in ("build", "validation", "eval")], [35, 13, 350])
        self.assertFalse(set(fit["eval"]).intersection(fit["build"] + fit["validation"]))
        self.assertFalse({tsb.source_group(name) for name in fit["build"]} &
                         {tsb.source_group(name) for name in fit["validation"]})
        groups = inputs["nab"]
        self.assertFalse(set(groups["eval"]) & set(groups["development"]))
        self.assertNotIn(benchmark.NAB_DEMO, groups["eval"])

    @unittest.skipUnless((benchmark.CACHE / "paper-hp-list.py").exists(), "历史基线源码未准备")
    def test_historical_detector_uses_pointwise_original_configuration(self):
        from baseline_reconcile import source_metadata

        source = source_metadata(benchmark.CACHE)
        self.assertEqual(source["parameters"], {
            "periodicity": 1, "sub": False, "n_estimators": 200,
            "max_features": 1, "n_jobs": 1,
        })

