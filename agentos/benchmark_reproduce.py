"""Verify the published results, or rerun the same frozen suite independently."""
import argparse
import json
import math
from collections import Counter
from contextlib import contextmanager
from statistics import mean
from uuid import uuid4

import benchmark
from factory import ROOT, write_json
from studio import verified_version

ORIGINAL = ROOT / "runs" / "benchmark"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(valid, message):
    if not valid:
        raise ValueError(message)


def verify():
    from workflow import digest

    frozen = load(ORIGINAL / "freeze.json")
    report = load(ORIGINAL / "leaderboard.json")
    splits = load(ORIGINAL / "splits.json")
    version = verified_version(frozen["version_id"])
    require(report["freeze"] == frozen and version["manifest_sha256"] == frozen["workflow_sha256"],
            "最终结果与发布版本不一致")
    require(splits["sha256"] == frozen["split_sha256"], "冻结切分不匹配")
    require(frozen["runner_sha256"] == digest((ROOT / "benchmark.py").read_bytes()) and
            frozen["scorer_sha256"] == digest((ROOT / "tsb.py").read_bytes()), "冻结代码不匹配")
    tsb = report["tsb"]
    expected = set(splits["tsb"]["eval"])
    for row in tsb["rows"]:
        if row["origin"] != "local":
            continue
        scores = [(d["series"], d["vus_pr"]) for d in tsb["detail"] if d["tool"] == row["tool"]]
        require(Counter(name for name, _ in scores) == Counter(expected), "TSB 逐序列覆盖不完整")
        require(math.isclose(row["score"], mean(score for _, score in scores), abs_tol=1e-12), "TSB 均值不一致")
    baseline = tsb["baseline"]
    values = [d["vus_pr"] for d in tsb["detail"] if d["tool"] == baseline["method"]]
    require(len(values) == baseline["count"] == len(expected), "复现基线缺少序列")
    require(math.isclose(mean(values), baseline["reproduced"], abs_tol=1e-12), "基线复现值不一致")
    require(baseline["pass"] == (abs(mean(values) - baseline["reference"]) <= baseline["tolerance"]),
            "基线容差不一致")
    if source := baseline.get("historical_source"):
        from baseline_reconcile import source_metadata

        require(source == source_metadata(benchmark.CACHE), "历史基线来源不匹配")
        first = load(ORIGINAL / "leaderboard-first-pass.json")
        require(first["freeze"] == frozen and first["nab"] == report["nab"], "基线追溯改变了其他榜单")
        require([row for row in first["tsb"]["detail"] if row["tool"] != baseline["method"]] ==
                [row for row in tsb["detail"] if row["tool"] != baseline["method"]],
                "历史基线追溯改变了候选的测试结果")
    expected_nab = set(splits["nab"]["eval"])
    for row in report["nab"]["rows"]:
        raw = [d for d in report["nab"]["detail"] if d["tool"] == row["tool"] and d["multiplier"] == row["multiplier"]]
        require(Counter(d["series"] for d in raw) == Counter(expected_nab), "NAB 逐序列覆盖不完整")
        result = benchmark.summarize_nab(raw, [(row["tool"], row["multiplier"])], len(expected_nab))[0]
        for field, val in result.items():
            require(row[field] == val, f"NAB 聚合不一致 · {field}")
    for key in ("tsb", "nab"):
        rows = report[key]["rows"]
        if key == "tsb" and not baseline["pass"]:
            rows = [row for row in rows if row["origin"] == "official"]
        corrected = benchmark.rankings(rows)
        require(corrected == rows, f"{key} 榜单名次不一致")
    return {"status": "verified", "version": version["id"], "tsb_series": len(expected),
            "nab_series": len(expected_nab), "baseline_pass": baseline["pass"]}


@contextmanager
def independent_run():
    target = ROOT / "runs" / "benchmark-reproductions" / uuid4().hex
    target.mkdir(parents=True)
    benchmark.RESULTS = target
    try:
        yield target
    finally:
        benchmark.RESULTS = ORIGINAL


def main():
    parser = argparse.ArgumentParser(description="核对或独立重跑冻结榜单")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    result = verify()
    if args.rerun:
        original = load(ORIGINAL / "leaderboard.json")
        with independent_run() as target:
            manifest = benchmark.prepare()
            write_json(target / "freeze.json", original["freeze"])
            replayed = benchmark.final(manifest)
            if source := original["tsb"]["baseline"].get("historical_source"):
                from baseline_reconcile import evaluate_historical, reconciled

                rows, errors = evaluate_historical(manifest, source["parameters"])
                replayed, _ = reconciled(replayed, rows, errors, source)
                write_json(target / "leaderboard.json", replayed)
            for board in ("tsb", "nab"):
                expected = [(r["method"], r.get("rank"), r["coverage"], r["score"]) for r in original[board]["rows"]]
                actual = [(r["method"], r.get("rank"), r["coverage"], r["score"]) for r in replayed[board]["rows"]]
                require(len(expected) == len(actual) and all(a[:3] == b[:3] and math.isclose(
                    a[3], b[3], abs_tol=1e-10) for a, b in zip(expected, actual)), f"{board} 独立重跑不一致")
            result["rerun"] = str(target.relative_to(ROOT))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

