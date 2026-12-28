"""Evidence-bound triage actions. The runtime only renders validated actions."""
MENUS = {
    "anomaly": {
        "verify_change": ("K3", "核对告警时点附近的发布、扩缩容或负载变化。"),
        "correlate_signals": ("K3", "对照流量和相邻监控指标，查找同期变化。"),
        "check_measurement": ("K1", "核对采样值、偏差方向和阈值，排除采样错误。"),
        "monitor_next": ("K2", "观察后续采样点，复核告警是否持续。"),
    },
    "fulfillment": {
        "reconcile_counts": ("K1", "复核可评估订单数、逾期数和统计分母。"),
        "inspect_pre_handoff": ("K2", "优先核对审批、备货和交接前记录。"),
        "inspect_full_chain": ("K3", "核对承运扫描和签收记录，复核完整履约链路。"),
        "collect_missing_events": ("K3", "补齐交接、承运或签收证据后再判断责任。"),
    },
}

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["action_ids"],
    "properties": {"action_ids": {"type": "array", "items": {"type": "string"}}},
}


def allowed_actions(scenario, evidence):
    menu = MENUS[scenario]
    allowed = {id_: {"evidence_id": anchor, "recommendation": text}
               for id_, (anchor, text) in menu.items() if anchor in evidence}
    if scenario == "fulfillment":
        counts = evidence.get("K1", [])
        handoff = next((m.get("n") for m in counts if m["id"] == "late_handoff"), 0)
        if not handoff:
            allowed.pop("inspect_pre_handoff", None)
    return allowed


def rule_actions(scenario, evidence):
    allowed = allowed_actions(scenario, evidence)
    if scenario == "anomaly":
        preferred = ["check_measurement", "verify_change", "correlate_signals"]
    else:
        preferred = ["reconcile_counts", "inspect_pre_handoff", "inspect_full_chain"]
    selected = [action for action in preferred if action in allowed]
    return {"action_ids": (selected + [key for key in allowed if key not in selected])[:3]}


def review_actions(proposal, allowed):
    ids = proposal.get("action_ids") if isinstance(proposal, dict) else None
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 3
            or any(not isinstance(value, str) or value not in allowed for value in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("研判动作缺少证据、不可执行或包含重复项")
    evidence_ids = list(dict.fromkeys(allowed[action]["evidence_id"] for action in ids))
    return {"action_ids": ids, "evidence_ids": evidence_ids,
            "recommendation": " ".join(allowed[action]["recommendation"] for action in ids)}

