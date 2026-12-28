"""Prepare disjoint development splits and publish complete benchmark batches."""
import argparse
import csv
import io
import json
import math
import sqlite3
import time
import zipfile
from collections import defaultdict, deque
from datetime import datetime
from statistics import mean, median

from benchmark_fetch import CACHE
from factory import write_json
from workflow import ROOT, canonical, digest, timestamp

RESULTS = ROOT / "runs" / "benchmark"
NAB_DEMO = "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv"
NAB_MULTIPLIERS = (3.0, 4.0, 5.0)


def prepare():
    import tsb

    sources = tsb.verify_inputs()
    splits = tsb.splits()
    path = CACHE / sources["NAB code and data"]["path"]
    groups = defaultdict(list)
    with zipfile.ZipFile(path) as source:
        for name in source.namelist():
            if "/data/" in name and name.endswith(".csv"):
                key = name.split("/data/", 1)[1]
                if "/" in key and key != NAB_DEMO:
                    groups[key.split("/", 1)[0]].append(key)
    nab = {"development": [], "eval": [], "excluded": [NAB_DEMO]}
    for category, names in sorted(groups.items()):
        names.sort(key=lambda name: digest(name.encode()))
        boundary = max(1, min(len(names) - 1, round(.6 * len(names))))
        nab["development"].extend(names[:boundary])
        nab["eval"].extend(names[boundary:])
    manifest = {
        "protocol": "agentos-benchmark-v1", "sources": sources,
        "tsb": splits, "nab": nab, "sha256": digest(canonical({"tsb": splits, "nab": nab})),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    target = RESULTS / "splits.json"
    if target.exists():
        old = json.loads(target.read_text(encoding="utf-8"))
        if old != manifest:
            raise ValueError("已有冻结切分或来源与当前缓存不同")
    else:
        write_json(target, manifest)
    return manifest


def nab_predict(rows, method, multiplier):
    warmup = max(20, int(.2 * len(rows)))
    if warmup >= len(rows):
        raise ValueError("序列没有足够的因果样本")
    initial = [value for _, value in rows[:warmup]]
    prior = deque(initial[-120:], maxlen=120)
    initial_center = median(initial)
    initial_scale = 1.4826 * median(abs(value - initial_center) for value in initial)
    alerts = []
    for stamp, value in rows[warmup:]:
        center, scale = initial_center, initial_scale
        if method == "rolling_mad":
            center = median(prior)
            scale = 1.4826 * median(abs(v - center) for v in prior)
        # The NAB corpus mixes units. Use a positive scale-relative floor, set without labels.
        floor = max(initial_scale * .2, 1e-9)
        if abs(value - center) > max(floor, multiplier * scale):
            alerts.append(stamp)
        prior.append(value)
    return rows[warmup][0], rows[-1][0], alerts


def nab_score(predictions, windows):
    first, last, alerts = predictions
    labels = [(datetime.fromisoformat(a), datetime.fromisoformat(b)) for a, b in windows]
    complete = [(a, b) for a, b in labels if first <= a <= b <= last]
    delays = []
    for start, end in complete:
        hit = next((stamp for stamp in alerts if start <= stamp <= end), None)
        if hit:
            delays.append((hit - start).total_seconds())
    outside = sum(not any(a <= stamp <= b for a, b in labels) for stamp in alerts)
    return {"windows": len(complete), "hits": len(delays), "outside_alerts": outside,
            "delay_seconds": delays, "alerts": len(alerts)}


def evaluate_nab(manifest, names, recipes):
    source = manifest["sources"]["NAB code and data"]
    predictions, failures = [], []
    with zipfile.ZipFile(CACHE / source["path"]) as data:
        root = data.namelist()[0].split("/")[0]
        for name in names:
            try:
                reader = csv.DictReader(io.StringIO(data.read(root + "/data/" + name).decode()))
                rows = [(datetime.fromisoformat(r["timestamp"]), float(r["value"])) for r in reader]
                if any(not math.isfinite(v) for _, v in rows):
                    raise ValueError("NAB 时间戳或数值无效")
                quality = {"duplicate_timestamps": len(rows) - len({stamp for stamp, _ in rows}),
                           "out_of_order": sum(b[0] < a[0] for a, b in zip(rows, rows[1:]))}
                # Stable ties preserve source order within a timestamp.
                rows.sort(key=lambda point: point[0])
                for method, multiplier in recipes:
                    start = time.perf_counter()
                    output = nab_predict(rows, method, multiplier)
                    predictions.append((name, method, multiplier, len(rows),
                                        time.perf_counter() - start, output, quality))
            except (ValueError, KeyError, TypeError) as exc:
                failures.append({"series": name, "error": str(exc)})
        # Predict all input sequences before opening their annotation windows.
        labels = json.loads(data.read(root + "/labels/combined_windows.json"))
    rows = []
    for name, method, multiplier, n, latency, output, quality in predictions:
        if name not in labels:
            failures.append({"series": name, "method": method, "error": "缺少公开标注"})
            continue
        rows.append({"series": name, "tool": method, "multiplier": multiplier, "samples": n,
                     "runtime_s": latency, "input_quality": quality, **nab_score(output, labels[name])})
    return rows, failures


def summarize_nab(rows, recipes, expected):
    result = []
    for tool, multiplier in recipes:
        group = [r for r in rows if r["tool"] == tool and r["multiplier"] == multiplier]
        if not group:
            continue
        hits = sum(r["hits"] for r in group)
        windows = sum(r["windows"] for r in group)
        outside = sum(r["outside_alerts"] for r in group)
        delays = [delay for row in group for delay in row["delay_seconds"]]
        denominator = windows + hits + outside
        result.append({
            "method": f"AgentOS · {tool} × {multiplier:g}", "tool": tool, "multiplier": multiplier,
            "score": 2 * hits / denominator if denominator else 0,
            "coverage": len(group), "total": expected, "hits": hits, "windows": windows,
            "window_recall": hits / windows if windows else None, "outside_alerts": outside,
            "median_delay_s": median(delays) if delays else None,
            "ms_per_1000_points": 1e6 * sum(r["runtime_s"] for r in group) / sum(r["samples"] for r in group),
            "input_tokens": 0, "output_tokens": 0, "origin": "local",
        })
    return result


def evaluate_tsb(manifest, names, tools, checkpoint=None):
    import numpy as np
    import tsb
    from TSB_AD.utils.slidingWindows import find_length_rank

    data_path = CACHE / manifest["sources"]["TSB-AD-U data"]["path"]
    rows, errors = [], []
    with zipfile.ZipFile(data_path) as archive:
        for position, name in enumerate(names, 1):
            try:
                values, labels, prefix = tsb.load_series(archive, name)
                window = find_length_rank(values, rank=1)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                errors.append({"series": name, "error": str(exc)})
                continue
            # The score generators receive only values and the official training prefix.
            for tool in tools:
                if checkpoint is not None:
                    cached = checkpoint.execute("SELECT result FROM scores WHERE series=? AND tool=?",
                                                (name, tool)).fetchone()
                    if cached is not None:
                        rows.append(json.loads(cached[0]))
                        continue
                start = time.perf_counter()
                try:
                    scores = tsb.official_iforest(values) if tool == tsb.BASELINE else tsb.local_scores(values, prefix, tool)
                    detection_s = time.perf_counter() - start
                    score = tsb.vus_pr(labels, scores, window)
                    if not math.isfinite(score):
                        raise ValueError("VUS-PR 非有限值")
                    result = {"series": name, "tool": tool, "vus_pr": score, "length": len(values),
                              "train_prefix": prefix, "window": int(window), "detection_s": detection_s}
                    if checkpoint is not None:
                        with checkpoint:
                            checkpoint.execute("INSERT INTO scores VALUES (?, ?, ?)",
                                               (name, tool, canonical(result).decode()))
                    rows.append(result)
                except Exception as exc:
                    errors.append({"series": name, "tool": tool, "error": str(exc)})
            if position % 10 == 0:
                print(f"Evaluated {position}/{len(names)} TSB series", flush=True)
    return rows, errors


def development(manifest):
    import tsb

    validation = manifest["tsb"]["validation"]
    data_path = CACHE / manifest["sources"]["TSB-AD-U data"]["path"]
    checks = tsb.check_equivalence(data_path, validation)
    discovery, discovery_errors = evaluate_tsb(manifest, manifest["tsb"]["build"], ("mad", "rolling_mad"))
    rows, errors = evaluate_tsb(manifest, validation, ("mad", "rolling_mad", tsb.BASELINE))
    tsb_summary = {tool: mean(group) for tool in tsb.METHODS
                   if len(group := [r["vus_pr"] for r in rows if r["tool"] == tool]) == len(validation)}
    if not tsb_summary:
        raise ValueError("候选检测器未完成验证集")
    selected = max(tsb_summary, key=tsb_summary.get)
    recipes = [(tool, multiplier) for tool in tsb.METHODS for multiplier in NAB_MULTIPLIERS]
    nab_names = manifest["nab"]["development"]
    nab_rows, nab_errors = evaluate_nab(manifest, nab_names, recipes)
    nab_summary = summarize_nab(nab_rows, recipes, len(nab_names))
    candidate = max((r for r in nab_summary if r["tool"] == selected and r["coverage"] == r["total"]),
                    key=lambda r: (r["score"], -r["outside_alerts"], -abs(r["multiplier"] - 4)))
    report = {
        "split_sha256": manifest["sha256"], "time": timestamp(), "selected": selected,
        "nab_multiplier": candidate["multiplier"], "score_equivalence": checks,
        "tsb_build": discovery, "tsb_build_errors": discovery_errors,
        "tsb_validation": rows, "tsb_errors": errors, "validation_mean_vus_pr": tsb_summary,
        "nab_validation": nab_rows, "nab_errors": nab_errors, "nab_validation_summary": nab_summary,
    }
    write_json(RESULTS / "development.json", report)
    print(json.dumps({"validation": tsb_summary, "selected": selected, "nab_multiplier": candidate["multiplier"],
                      "errors": errors + nab_errors}, ensure_ascii=False), flush=True)
    return report


def rankings(rows):
    eligible = sorted((r for r in rows if r["coverage"] == r["total"]), key=lambda r: -r["score"])
    return [{**row, "rank": 1 + sum(other["score"] > row["score"] for other in eligible)
             if row in eligible else None} for row in sorted(rows, key=lambda r: -r["score"])]


def freeze(manifest, version_id):
    import studio

    publication = studio.get_version(version_id)
    detector = next(node["tool"] for node in publication["manifest"]["nodes"] if node["id"] == "compute")
    details = json.loads((RESULTS / "development.json").read_text(encoding="utf-8"))
    if publication["scenario"] != "anomaly" or details["split_sha256"] != manifest["sha256"] or detector != details["selected"]:
        raise ValueError("发布的工作流必须使用当前开发验证选出的检测器")
    profile = publication["manifest"].get("benchmark_profile", {})
    if (profile.get("split_sha256") != manifest["sha256"]
            or profile.get("nab_multiplier") != details["nab_multiplier"]):
        raise ValueError("发布的工作流须包含冻结的基准配置")
    value = {
        "split_sha256": manifest["sha256"], "time": timestamp(), "version_id": version_id,
        "workflow_sha256": publication["manifest_sha256"], "selected": detector,
        "nab_multiplier": details["nab_multiplier"],
        "development_sha256": digest((RESULTS / "development.json").read_bytes()),
        "baseline": "IForest", "scorer_sha256": digest((ROOT / "tsb.py").read_bytes()),
        "runner_sha256": digest((ROOT / "benchmark.py").read_bytes()),
    }
    with (RESULTS / "freeze.json").open("xb") as stream:
        stream.write(canonical(value))
    return value


def final(manifest):
    import tsb

    freeze = json.loads((RESULTS / "freeze.json").read_text(encoding="utf-8"))
    if (freeze["split_sha256"] != manifest["sha256"] or
            freeze["scorer_sha256"] != digest((ROOT / "tsb.py").read_bytes()) or
            freeze["runner_sha256"] != digest((ROOT / "benchmark.py").read_bytes())):
        raise ValueError("当前评分器或切分与冻结记录不一致")
    if (RESULTS / "leaderboard.json").exists():
        raise ValueError("最终批次已公开，禁止重复选型评测")
    marker_path = RESULTS / "eval-started.json"
    if not marker_path.exists():
        write_json(marker_path, {"started_at": timestamp(), "freeze": freeze})
    elif json.loads(marker_path.read_text(encoding="utf-8"))["freeze"] != freeze:
        raise ValueError("不允许修改已启动批次的工作流")
    official, reference = tsb.published_rows()
    names = manifest["tsb"]["eval"]
    tools = list(dict.fromkeys((tsb.BASELINE, "mad", freeze["selected"])))
    with sqlite3.connect(RESULTS / "sealed-scores.sqlite") as checkpoint:
        checkpoint.execute("CREATE TABLE IF NOT EXISTS scores "
                           "(series TEXT, tool TEXT, result TEXT, PRIMARY KEY(series, tool))")
        series, errors = evaluate_tsb(manifest, names, tools, checkpoint=checkpoint)
    baselines = [r for r in series if r["tool"] == tsb.BASELINE]
    baseline_score = mean(r["vus_pr"] for r in baselines) if baselines else None
    ref_mean = mean(reference.values())
    diff = abs(baseline_score - ref_mean) if baseline_score is not None else None
    baseline_gate = len(baselines) == len(names) and diff is not None and diff <= .005
    local = []
    for tool in ("mad", freeze["selected"]):
        group = [r for r in series if r["tool"] == tool]
        if not group:
            continue
        local.append({"method": ("当前稳健偏差" if not local else "AgentOS 发布工作流检测组件"),
                      "tool": tool, "score": mean(r["vus_pr"] for r in group),
                      "coverage": len(group), "total": len(names),
                      "origin": "local", "version_id": freeze["version_id"] if local else None})
    recipes = list(dict.fromkeys([("mad", 4.0), (freeze["selected"], freeze["nab_multiplier"])]))
    nab, nab_errors = evaluate_nab(manifest, manifest["nab"]["eval"], recipes)
    rows = rankings(summarize_nab(nab, recipes, len(manifest["nab"]["eval"])))
    report = {
        "freeze": freeze, "completed_at": timestamp(),
        "tsb": {"name": tsb.BENCHMARK, "metric": "平均 VUS-PR", "protocol": "按官网发布的原始 350 序列协议",
                "baseline": {"method": tsb.BASELINE, "reproduced": baseline_score, "reference": ref_mean,
                             "delta": diff, "tolerance": .005, "pass": baseline_gate, "count": len(baselines)},
                "rows": rankings(official + local) if baseline_gate else rankings(official) + local,
                "failures": errors, "detail": series},
        "nab": {"name": "NAB 因果回放", "metric": "异常窗口与窗口外告警 F1",
                "rows": rows, "failures": nab_errors, "detail": nab},
    }
    write_json(RESULTS / "leaderboard.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="AgentOS 基准评分")
    parser.add_argument("stage", choices=("prepare", "develop", "freeze", "final"))
    parser.add_argument("--version")
    options = parser.parse_args()
    manifest = prepare()
    if options.stage == "prepare":
        print(json.dumps({"tsb": {k: len(v) for k, v in manifest["tsb"].items()},
                          "nab": {k: len(v) for k, v in manifest["nab"].items()},
                          "sha256": manifest["sha256"]}, indent=2))
    elif options.stage == "develop":
        development(manifest)
    elif options.stage == "freeze":
        if not options.version:
            parser.error("freeze 需要 --version")
        print(json.dumps(freeze(manifest, options.version), indent=2))
    else:
        result = final(manifest)
        print(json.dumps({k: result[k]["rows"] for k in ("tsb", "nab")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

