"""Offline evaluator for a separately held future CSV. No Codex or author callbacks."""
import argparse
import json
import random
from pathlib import Path
from statistics import mean

import discovery
from expert_data import read_table
from expert_eval import evaluate
from expert_runtime import digest
from factory import write_json


def paired_interval(daily, comparator, k, horizon):
    # Resample consecutive days together because adjacent labels overlap.
    rng = random.Random(37)
    differences = [(r["score"] - r[comparator]) / k for r in daily]
    n = len(differences)
    estimates = []
    for _ in range(2000):
        sample = []
        while len(sample) < n:
            start = rng.randrange(n)
            sample.extend(differences[(start + j) % n] for j in range(horizon))
        estimates.append(mean(sample[:n]))
    estimates.sort()
    return {"delta": mean(differences), "lower": estimates[49], "upper": estimates[1949]}


def audit(version, source, ledger):
    folder = discovery.folder_for(version)
    graph = discovery.verify(folder)
    if not graph.get("through") or not graph.get("models"):
        raise ValueError("缺少封存时间或成熟算法对照，不能进行独立复评")
    clock, rows = read_table(source, graph["clock"])
    if rows[0][clock] <= graph["through"]:
        raise ValueError("复评数据必须全部晚于构建期")
    canonical = json.dumps(sorted(json.dumps(row, sort_keys=True) for row in rows))
    snapshot = digest(canonical.encode())
    ledger.mkdir(parents=True, exist_ok=True)
    target = ledger / snapshot
    # Reserve once before scoring. A crash or failure still consumes the snapshot.
    target.mkdir()
    record = {"version": version, "input": snapshot, "status": "started",
              "package": discovery.summary(version)["checksum"], "rows": len(rows),
              "scorer": digest(Path(__file__).with_name("expert_eval.py").read_bytes())}
    write_json(target / "receipt.json", record)
    try:
        days = sorted({r[clock] for r in rows})
        if len(days) < 14 + 4 * graph["horizon"] + 1:
            raise ValueError("复评需 14 天历史和至少四个完整标签窗口")
        cutoff = days[14]
        history = [r for r in rows if r[clock] < cutoff]
        sample = [r for r in rows if r[clock] >= cutoff]
        metrics, results = evaluate(graph, history, sample)
        comparisons = {name: paired_interval(metrics["daily"], name, metrics["k"], graph["horizon"])
                       for name in ("baseline", "raw")}
        passed = (metrics["positive"] > 0 and metrics["unknown"] == 0 and
                  all(item["delta"] >= .02 and item["lower"] > 0 for item in comparisons.values()))
        record.update(metrics=metrics, comparisons=comparisons, status="pass" if passed else "retain",
                      first_scored=cutoff, through=days[-1])
        write_json(target / "predictions.json", results)
    except Exception as exc:
        record.update(status="error", error=str(exc))
        raise
    finally:
        write_json(target / "receipt.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    options = parser.parse_args()
    report = audit(options.version, options.input.read_text("utf-8-sig"), options.ledger)
    print(json.dumps({k: report[k] for k in ("version", "input", "status", "comparisons")}, indent=2))
