"""Platform-owned temporal evaluation. Future observations are never program inputs."""
from collections import defaultdict
from datetime import date

from expert_runtime import Program, number


def validate(design, profile, version):
    fields = profile["fields"]
    if design["decision"] != "build":
        raise ValueError("未选择构建")
    if len(design["candidates"]) < 2 or any(
            not c["fields"] or not set(c["fields"]) <= fields.keys() or not all(c.values())
            for c in design["candidates"]):
        raise ValueError("至少需要两个有完整字段证据的方向")
    keys, target = design["keys"], design["target"]
    if (not keys or not set(keys) <= fields.keys() or profile["clock"] in keys or target in keys
            or fields.get(target, {}).get("type") != "number" or not 1 <= design["horizon"] <= 7
            or target.lower().endswith("id") or fields[target]["distinct"] < 2
            or design["event"] not in ("zero", "positive", "above_p90", "below_p10")):
        raise ValueError("无效的观测目标、时间窗或对象键")
    graph = {k: design[k] for k in ("keys", "required", "nodes", "baseline", "target", "event", "horizon")}
    graph.update(clock=profile["clock"], columns=list(fields), version=version)
    graph["required"] = sorted(set(graph["required"]) | ({"on_hand", "lead_time_days"} & fields.keys()))
    program = Program(graph)
    if any(fields.get(k, {}).get("type") != "number" for k in program.fields):
        raise ValueError("数值计算依赖非数值字段")
    graph["dependencies"] = program.edges
    return graph


def fit_threshold(graph, train):
    if graph["event"] in ("above_p90", "below_p10"):
        field = graph["target"]
        values = sorted(number(row[field]) for row in train if row[field])
        percentile = .9 if graph["event"] == "above_p90" else .1
        graph["threshold"] = values[int((len(values) - 1) * percentile)]


def label(index, day, key, graph):
    try:
        values = [number(index[day + delta, key][graph["target"]])
                  for delta in range(1, graph["horizon"] + 1)]
    except (KeyError, ValueError, ArithmeticError):
        return None
    if graph["event"] == "above_p90":
        return max(values) > graph["threshold"]
    if graph["event"] == "below_p10":
        return min(values) < graph["threshold"]
    return any(v == 0 if graph["event"] == "zero" else v > 0 for v in values)


def evaluate(graph, history, sample, k=5):
    program = Program(graph)
    clock = graph["clock"]
    start = sample[0][clock]
    predictions = program.run(history + sample, start)
    index = {(date.fromisoformat(row[clock]).toordinal(), program.identity(row)): row for row in sample}
    last = max(day for day, _ in index)
    by_day = defaultdict(list)
    for pred in predictions:
        day = date.fromisoformat(pred["day"]).toordinal()
        if day + graph["horizon"] <= last:
            pred["actual"] = label(index, day, pred["key"], graph)
            by_day[pred["day"]].append(pred)
    if not by_day:
        raise ValueError("可评估日期不足")
    measures = ["score", "baseline"]
    if graph.get("models"):
        measures.extend(["raw", "derived", "direct"])
    daily = []
    for stamp, items in by_day.items():
        record = {"day": stamp, "positive": sum(p["actual"] is True for p in items),
                  "unknown": sum(p["actual"] is None for p in items)}
        for field in measures:
            ordered = sorted((p for p in items if p.get(field) is not None),
                             key=lambda p: (-p[field], p["key"]))
            record[field] = sum(p["actual"] is True for p in ordered[:k])
        daily.append(record)
    positives = sum(r["positive"] for r in daily)
    slots = len(daily) * k
    result = {"k": k, "slots": slots, "positive": positives, "rows": len(sample),
              "evaluated": sum(map(len, by_day.values())), "daily": daily,
              "unknown": sum(r["unknown"] for r in daily),
              "abstentions": sum(p["score"] is None for p in predictions)}
    for field in measures:
        hits = sum(r[field] for r in daily)
        result[field] = {"hits": hits, "precision": hits / slots,
                         "recall": hits / positives if positives else None}
    return result, predictions
