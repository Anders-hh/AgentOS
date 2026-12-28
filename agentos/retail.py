"""Retail case data contract and standalone, versioned policy method."""
import csv
import io
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path


ID = "retail"
TITLE = "电商订单与售后处置"
FIELDS = ("case_id", "order_id", "timestamp", "intent", "order_status", "promised_date",
          "delivered_date", "customer_confirmed")
METHOD = {"id": "retail_policy", "version": 1, "permission": "read_only"}
INSTALLED = "installed"
METHOD_TIMEOUT = 10
INTENTS = {"delivery", "return", "exchange", "cancel", "other"}
STATUSES = {"pending", "shipped", "delivered", "cancelled", "unknown"}
NODES = (
    ("validate", "输入与订单校验", "python", "validate_retail", "input", "validated"),
    ("lookup", "读取订单与物流快照", "api", "order_snapshot", "validated", "order"),
    ("compute", "审核履约与售后资格", "python", METHOD["id"], "order", "proposal"),
    ("approval", "人工审批", "human", "confirm_action", "proposal", "decision"),
    ("receipt", "写入模拟工单", "api", "ticket_simulator", "decision", "receipt"),
)
OUTCOMES = {
    "delivery_late": "已超承诺日，建议创建物流核查工单",
    "delivery_on_time": "尚未超过承诺日或已按时送达",
    "return_eligible": "符合退货条件，建议创建退货工单",
    "exchange_eligible": "符合换货条件，建议创建换货工单",
    "cancel_eligible": "待处理订单，建议创建取消申请工单",
    "ineligible": "当前状态或申请时间不符合策略",
    "manual_review": "证据缺失或需要人工研判",
}


def parameters(return_days):
    if type(return_days) is not int or not 0 <= return_days <= 365:
        raise ValueError("售后期限须为 0–365 天的整数")
    return {"return_days": return_days}


def _installed_script():
    configured = os.environ.get("AGENTOS_RETAIL_METHOD_SCRIPT")
    if not configured:
        raise ValueError("未配置已安装的零售方法")
    script = Path(configured)
    if not script.is_absolute() or script.suffix.lower() != ".py" or not script.is_file():
        raise ValueError("已安装零售方法须指向绝对路径上的 Python 文件")
    return script


def method_spec(selection):
    if selection == METHOD["id"]:
        return METHOD.copy()
    if selection != INSTALLED:
        raise ValueError("零售方法未登记")
    script = _installed_script()
    return {"id": INSTALLED, "version": 1, "permission": "read_only",
            "sha256": hashlib.sha256(script.read_bytes()).hexdigest()}


def validate_method(spec):
    if spec == METHOD:
        return
    if (not isinstance(spec, dict) or spec.keys() != METHOD.keys() | {"sha256"}
            or spec["id"] != INSTALLED or spec["version"] != 1 or spec["permission"] != "read_only"
            or not isinstance(spec["sha256"], str) or len(spec["sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in spec["sha256"])):
        raise ValueError("零售方法契约无效")


def normalize(row):
    case = {key: (row.get(key) or "").strip() for key in FIELDS}
    if any(not case[key] or len(case[key]) > 120 for key in ("case_id", "order_id")):
        raise ValueError("缺少有效案件或订单 ID")
    observed = datetime.fromisoformat(case["timestamp"])
    if observed.tzinfo is not None:
        raise ValueError("使用同一业务时区的无偏移时间")
    case["timestamp"] = observed.isoformat(timespec="microseconds")
    for key in ("promised_date", "delivered_date"):
        if case[key]:
            case[key] = date.fromisoformat(case[key]).isoformat()
    if case["delivered_date"] and date.fromisoformat(case["delivered_date"]) > observed.date():
        raise ValueError("实际送达日期晚于观测日")
    if (case["intent"] not in INTENTS or case["order_status"] not in STATUSES
            or case["customer_confirmed"] not in {"yes", "no"}):
        raise ValueError("请求、订单状态或客户确认无效")
    return case


def assess(order, policy):
    """Return a recommendation from only the order facts observed at request time."""
    intent, status = order["intent"], order["order_status"]
    observed = order["timestamp"][:10]
    delivered, promised = order["delivered_date"], order["promised_date"]
    decision, action = "manual_review", None
    if status == "unknown" or intent == "other":
        pass
    elif intent == "delivery":
        if status != "cancelled" and promised and (delivered or status != "delivered"):
            decision = "delivery_late" if (delivered or observed) > promised else "delivery_on_time"
            action = "logistics_inquiry" if decision == "delivery_late" else None
    elif intent in {"return", "exchange"} and status == "delivered" and not delivered:
        pass
    elif intent in {"return", "exchange"}:
        if status == "delivered" and (date.fromisoformat(observed) - date.fromisoformat(delivered)).days <= policy["return_days"]:
            decision, action = intent + "_eligible", intent + "_request"
        else:
            decision = "ineligible"
    elif intent == "cancel":
        decision, action = ("cancel_eligible", "cancel_request") if status == "pending" else ("ineligible", None)
    confirmed = order["customer_confirmed"] == "yes"
    approval = "none" if action is None else "waiting" if confirmed or action == "logistics_inquiry" else "confirmation_required"
    return {"case_id": order["case_id"], "order_id": order["order_id"], "decision": decision,
            "action": action, "approval": approval, "recommendation": OUTCOMES[decision]}


def apply_method(order, policy, spec):
    baseline = assess(order, policy)
    if spec["id"] == METHOD["id"]:
        return baseline
    evidence = {key: order[key] for key in FIELDS if key not in {"case_id", "order_id"}}
    try:
        if method_spec(INSTALLED) != spec:
            raise ValueError("方法文件与发布版本不一致")
        script = _installed_script()
        proc = subprocess.run([sys.executable, str(script)], cwd=script.parent,
                              input=json.dumps({"order": evidence, "policy": policy}), encoding="utf-8",
                              capture_output=True, timeout=METHOD_TIMEOUT, check=True)
        result = json.loads(proc.stdout)
        decision = result.get("decision") if isinstance(result, dict) else None
        if decision not in (baseline["decision"], "manual_review"):
            raise ValueError("方法决策超出已发布政策")
        if decision == baseline["decision"]:
            return baseline
    except (ValueError, OSError, subprocess.SubprocessError):
        baseline["method_degraded"] = True
    return {**baseline, "decision": "manual_review", "action": None, "approval": "none",
            "recommendation": OUTCOMES["manual_review"]}


def source_csv(split):
    """Synthetic cases with disjoint order identities and chronological splits."""
    base = date(2026, 1, 1) + timedelta(days=split * 45)
    examples = (
        ("delivery", "shipped", -2, None, "no", "delivery_late"),
        ("delivery", "shipped", 2, None, "yes", "delivery_on_time"),
        ("return", "delivered", 1, -2, "yes", "return_eligible"),
        ("exchange", "delivered", 1, -2, "no", "exchange_eligible"),
        ("return", "delivered", 1, -35, "yes", "ineligible"),
        ("cancel", "pending", 1, None, "yes", "cancel_eligible"),
        ("delivery", "unknown", None, None, "no", "manual_review"),
    )
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow((*FIELDS, "expected"))
    for index, (intent, status, promise, delivered, confirmed, expected) in enumerate(examples):
        observed = base + timedelta(days=index)
        writer.writerow((f"CASE-{split}-{index}", f"ORDER-{split}-{index}", observed.isoformat(),
                         intent, status, observed + timedelta(days=promise) if promise is not None else "",
                         observed + timedelta(days=delivered) if delivered is not None else "", confirmed, expected))
    return out.getvalue()


def expected_outcomes(content):
    reader = csv.DictReader(io.StringIO(content.removeprefix("\ufeff")))
    if "expected" not in (reader.fieldnames or ()):
        return {}
    labels = {}
    for row in reader:
        key, label = (row.get("case_id") or "").strip(), (row.get("expected") or "").strip()
        if label:
            if label not in OUTCOMES or key in labels:
                raise ValueError("处置标注无效或重复")
            labels[key] = label
    return labels


def score(predictions, labels):
    counts = Counter(item["decision"] for item in predictions)
    matched = [item for item in predictions if item["case_id"] in labels]
    return {"status": "scored" if matched else "unlabeled", "evaluated": len(predictions),
            "labeled": len(matched), "correct": sum(item["decision"] == labels[item["case_id"]]
                                                    for item in matched),
            "method_failures": sum(item.get("method_degraded", False) for item in predictions),
            "outcomes": dict(counts)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the standalone retail policy")
    parser.add_argument("csv_file", type=argparse.FileType(encoding="utf-8-sig"))
    parser.add_argument("--return-days", type=int, default=7)
    parser.add_argument("--method", choices=(METHOD["id"], INSTALLED), default=METHOD["id"])
    options = parser.parse_args()
    spec = method_spec(options.method)
    with options.csv_file as stream:
        for row in csv.DictReader(stream):
            print(json.dumps(apply_method(normalize(row), parameters(options.return_days), spec), ensure_ascii=True))
