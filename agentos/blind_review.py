"""Blind, paired triage comparison on public development examples."""
import json
import random
import time
from uuid import uuid4

from analytics import fulfillment
from factory import MODEL, codex_collaborate, object_schema, write_json
from replay import codex_single
from triage import SCHEMA as ACTION_SCHEMA, allowed_actions, review_actions, rule_actions
from workflow import ROOT, canonical, demo_partitions, digest, robust_fit, timestamp

SCHEMA = object_schema({"cases": {"type": "array", "items": object_schema(
    {"case_id": {"type": "string"}, **ACTION_SCHEMA["properties"]})}})
ARTIFACTS = ROOT / "runs" / "reviews"
USAGE_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens")


def validation_cases():
    train, val, _ = demo_partitions("anomaly")
    fit = robust_fit([r[2]["value"] for r in train])
    ranked = sorted(val, key=lambda r: -abs(r[2]["value"] - fit["center"]))
    incidents = []
    for index, record in enumerate(ranked[:3], 1):
        value = record[2]["value"]
        incidents.append({"case_id": f"D{index}", "scenario": "anomaly",
                          "evidence": {"K1": {"value": value, "center": fit["center"],
                                              "deviation": value - fit["center"], "threshold": fit["threshold"]},
                                       "K2": "该批次只提供单点值",
                                       "K3": "变更与流量记录待查"},
                          "essential": ["check_measurement", "verify_change", "correlate_signals"]})
    _, val, _ = demo_partitions("fulfillment")
    for index in range(3):
        records = [r[2] for r in val[index * 150:(index + 1) * 150]]
        metrics, *_ = fulfillment(records)
        brief = [{"id": m["id"], "n": m["numerator"], "d": m["denominator"]} for m in metrics]
        handoff = next(m["n"] for m in brief if m["id"] == "late_handoff")
        incidents.append({"case_id": f"D{index + 4}", "scenario": "fulfillment",
                          "evidence": {"K1": brief, "K2": "检查交接时已逾期的记录",
                                       "K3": "根因判定需要备货、交接及签收证据"},
                          "essential": ["reconcile_counts", "inspect_full_chain",
                                        "inspect_pre_handoff" if handoff else "collect_missing_events"]})
    return incidents


def grade(outputs, cases):
    grouped = {}
    for output in outputs:
        if isinstance(output, dict):
            grouped.setdefault(output.get("case_id"), []).append(output)
    result = []
    for case in cases:
        expected = set(case["essential"])
        rows = grouped.get(case["case_id"], ())
        try:
            if len(rows) != 1:
                raise ValueError("案例缺失或重复")
            candidate = review_actions(rows[0], allowed_actions(case["scenario"], case["evidence"]))
            coverage = len(expected.intersection(candidate["action_ids"]))
            result.append({"case_id": case["case_id"], "verified": True, "covered": coverage,
                           "required": len(expected), "action_ids": candidate["action_ids"]})
        except (ValueError, TypeError) as exc:
            result.append({"case_id": case["case_id"], "verified": False, "covered": 0,
                           "required": len(expected), "error": str(exc)})
    return result


def main():
    path = ARTIFACTS / ("triage-" + uuid4().hex)
    path.mkdir(parents=True)
    cases = validation_cases()
    public = [{k: v for k, v in case.items() if k != "essential"} for case in cases]
    for case in public:
        case["actions"] = allowed_actions(case["scenario"], case["evidence"])
    write_json(path / "rubric.json", {"cases": cases, "dataset": "public development validation partitions",
                                     "scoring": "valid unique actions, coverage of three evidence-backed actions"})
    common = ("为每个案例选择 1 到 3 个不同的可执行 action_ids，按优先级排列。"
              "只能使用该案例 actions 中的动作，覆盖关键证据和下一步排查。"
              "输入为公共验证汇总。不要访问文件、Shell、网络或外部工具。")
    payload = canonical(public).decode()
    total_usage = {}
    durations = {}
    outputs = {}

    start = time.monotonic()
    outputs["rule"] = [{"case_id": c["case_id"], **rule_actions(c["scenario"], c["evidence"])} for c in cases]
    durations["rule"] = time.monotonic() - start
    total_usage["rule"] = dict.fromkeys(USAGE_KEYS, 0)

    start = time.monotonic()
    result, usage = codex_single(common + "\n" + payload, SCHEMA, path, 120)
    outputs["single"] = result["cases"]
    durations["single"] = time.monotonic() - start
    total_usage["single"] = {k: usage.get(k) for k in USAGE_KEYS}
    print("Single-agent comparison arm complete", flush=True)

    def event(sender, target, kind, ref="", payload=None, occurred=None):
        if kind == "turn.completed":
            total_usage["multi"] = {k: payload.get(k) for k in USAGE_KEYS}
        with (path / "multi-events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(sender=sender, target=target, kind=kind, ref=ref,
                                         payload=payload, time=occurred or timestamp()), ensure_ascii=False) + "\n")

    start = time.monotonic()
    multi = ("必须使用 Codex 原生多 Agent。启动 knowledge_analyst 和 metric_designer 并给它们同一组案例。"
             "让他们分别判断证据支持的动作和指标约束。等待两方返回后，将候选动作发给 expert_reviewer。"
             "审阅完成后返回逐案例 JSON。只能使用协作工具。")
    outputs["multi"] = codex_collaborate(multi + common + "\n" + payload, SCHEMA, path, event)["cases"]
    durations["multi"] = time.monotonic() - start

    arms = list(outputs)
    random.Random(9).shuffle(arms)
    mapping = {f"arm-{index + 1}": arm for index, arm in enumerate(arms)}
    masked = {label: outputs[arm] for label, arm in mapping.items()}
    write_json(path / "blind-input.json", masked)
    grading = {label: grade(result, cases) for label, result in masked.items()}
    write_json(path / "blind-scores.json", grading)
    report = {"model": MODEL, "model_usage_scope": "Codex CLI turn.completed reported usage",
              "cases_sha256": digest(canonical(cases)), "mapping": mapping, "arms": {}}
    for label, arm in mapping.items():
        scores = grading[label]
        report["arms"][arm] = {"verified": sum(s["verified"] for s in scores),
                               "covered": sum(s["covered"] for s in scores),
                               "total_actions": sum(s["required"] for s in scores),
                               "duration_s": durations[arm], "usage": total_usage.get(arm)}
    write_json(path / "report.json", report)
    write_json(ARTIFACTS / "latest-triage.json", {"path": path.name, **report})
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

