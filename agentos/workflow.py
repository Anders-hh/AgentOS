"""Data partitions and executable workflow manifests for the Studio."""
import csv
import gzip
import hashlib
import io
import json
import math
import platform
import re
from datetime import datetime, timezone
from statistics import median

from analytics import DATA, SCENARIOS, date, read_csv
from factory import MODEL, ROOT
import retail

ID = r"[0-9a-f]{32}"
SCHEMA_VERSION = 1
TERMINAL = {"completed", "failed", "stopped"}
BUILD_ROLES = {
    "coordinator": "构建协调 Agent",
    "knowledge_analyst": "知识审阅 Agent",
    "metric_designer": "指标审阅 Agent",
    "expert_reviewer": "流程审阅 Agent",
}
PROFILES = {"mad": "训练集稳健偏差", "rolling_mad": "滚动稳健偏差"}


def digest(content):
    return hashlib.sha256(content).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def partition(scenario, content):
    """Return a chronological partition, with stable row keys and no labels."""
    fields = retail.FIELDS if scenario == retail.ID else SCENARIOS[scenario]["fields"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("需要 UTF-8 CSV")
    rows, rejected, missing = read_csv(io.StringIO(content.removeprefix("\ufeff"), newline=""), fields)
    records = []
    keys = set()
    for row in rows:
        try:
            if scenario == retail.ID:
                record = retail.normalize(row)
                key, t = record["case_id"], date(record["timestamp"])
            elif scenario == "anomaly":
                t = date(row["timestamp"])
                value = float(row["value"])
                if t is None or t.tzinfo is not None or not math.isfinite(value):
                    raise ValueError
                key = t.isoformat()
                record = {"timestamp": key, "value": value}
            else:
                key = row["order_id"]
                t = date(row["order_delivered_customer_date"])
                # Replay models orders observed after delivery.
                if not key or t is None or t.tzinfo is not None or row["order_status"].lower() != "delivered":
                    raise ValueError
                record = row
        except (TypeError, ValueError, OverflowError):
            rejected += 1
            continue
        if key in keys:
            raise ValueError("分区内存在重复订单 ID 或时间戳")
        keys.add(key)
        records.append((t.isoformat(), key, record))
    records.sort(key=lambda row: (row[0], row[1]))
    if not records:
        raise ValueError("CSV 没有可回放记录")
    # Hash the normalized rows so row ordering and line endings do not change identity.
    return records, {"count": len(records), "rejected": rejected, "missing": dict(missing),
                     "first": records[0][0], "last": records[-1][0], "sha256": digest(canonical(records))}


def demo_content(scenario):
    if scenario == "anomaly":
        return (DATA / "cpu.csv").read_text(encoding="utf-8-sig")
    return gzip.decompress((DATA / "orders.csv.gz").read_bytes()).decode("utf-8-sig")


def demo_partitions(scenario):
    records, _ = partition(scenario, demo_content(scenario))
    # Move boundaries past ties so no timestamp appears in both splits.
    def boundary(fraction):
        pos = int(len(records) * fraction)
        while pos < len(records) and records[pos - 1][0] == records[pos][0]:
            pos += 1
        return pos

    train_end, val_end = boundary(.5), boundary(.7)
    return records[:train_end], records[train_end:val_end], records[val_end:]


def csv_for(scenario, records):
    output = io.StringIO(newline="")
    fields = retail.FIELDS if scenario == retail.ID else SCENARIOS[scenario]["fields"]
    writer = csv.DictWriter(output, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(record for _, _, record in records)
    return output.getvalue()


def verify_boundary(left, right, left_name, right_name):
    if left[-1][0] >= right[0][0]:
        raise ValueError(f"{left_name}结束时间须早于{right_name}开始时间")
    if {row[1] for row in left}.intersection(row[1] for row in right):
        raise ValueError(f"{left_name}与{right_name}存在相同样本 ID")


def partition_keys(scenario, records):
    keys = {digest(key.encode()) for _, key, _ in records}
    if scenario == retail.ID:
        keys.update("order:" + digest(row["order_id"].encode()) for _, _, row in records)
    return keys


def robust_fit(values):
    center = median(values)
    spread = median(abs(value - center) for value in values)
    return {"center": center, "threshold": max(3.0, 4 * 1.4826 * spread)}


def node(id_, title, kind, tool, incoming, outgoing, *, trigger="每输入单元", role=None,
         timeout=0, retries=0, budget=None, fallback=None, evidence=()):
    return {
        "id": id_, "title": title, "kind": kind, "tool": tool, "inputs": incoming,
        "output": outgoing, "trigger": trigger, "role": role, "timeout_s": timeout,
        "retries": retries, "budget": budget, "fallback": fallback, "evidence": list(evidence),
    }


def compile_manifest(scenario, design, detector, mode, source, training, validation, *, policy=None, method=None):
    if detector not in PROFILES or mode not in {"local", "codex"}:
        raise ValueError("工作流工具或模式不受支持")
    signal = scenario == "anomaly"
    scope = "告警事件" if signal else "订单批次"
    budget = {"max_calls_per_run": 3, "max_context_chars": 12000} if mode == "codex" else None
    nodes = [
        node("validate", "输入校验", "python", "validate_input", ["input"], "validated"),
        node("compute", "时序异常检测" if signal else "履约计算", "python",
             detector if signal else "fulfillment", ["validated"], "computed", evidence=("K1",)),
        node("evidence", "证据整理", "python", "summarize_evidence", ["computed"], "evidence",
             trigger=scope, evidence=("K1", "K2", "K3")),
        node("review", design["expert_name"], "agent" if mode == "codex" else "python",
             "codex_triage" if mode == "codex" else "rule_triage", ["evidence"], "review",
             role="runtime_expert" if mode == "codex" else None, trigger=scope,
             timeout=45 if mode == "codex" else 0, budget=budget, fallback="rule_triage",
             evidence=("K1", "K2", "K3")),
        node("verify", "结果校验", "python", "verify_evidence", ["evidence", "review"], "verified",
             trigger=scope, fallback="rule_triage"),
    ]
    if scenario == retail.ID:
        nodes = retail_nodes(mode, method)
    producer = {n["output"]: n["id"] for n in nodes}
    edges = [
        {"from": producer[port], "to": n["id"], "contract": port}
        for n in nodes for port in n["inputs"] if port in producer
    ]
    role_files = sorted((ROOT / "runtime" / ".codex" / "agents").glob("*.toml"))
    runtime_names = ["analytics.py", "workflow.py", "factory.py", "studio.py", "replay.py", "triage.py"]
    if scenario == retail.ID:
        runtime_names.append("retail.py")
    runtime_files = [ROOT / name for name in runtime_names
                     if (ROOT / name).is_file()]
    manifest = {
        "schema_version": SCHEMA_VERSION, "scenario": scenario, "mode": mode, "source": source,
        "model": {"id": MODEL, "tier": "standard", "reasoning_effort": "low"} if mode == "codex" else None,
        "nodes": nodes, "edges": edges, "dataset": {"train": training, "validation": validation},
        "acceptance": ["分区按时间严格分离", "运行事件可追溯到节点", "引用必须存在于本次证据"],
        "tools": {"python": platform.python_version(),
                  "source_sha256": {p.name: digest(p.read_bytes()) for p in runtime_files},
                  "build_roles_sha256": {p.name: digest(p.read_bytes()) for p in role_files}},
    }
    if scenario == retail.ID:
        manifest.update(parameters=policy, method=method)
        manifest["acceptance"] = ["案件与订单跨分区隔离", "执行事件关联节点", "模拟工单仅在人工审批后生成"]
    return manifest


def retail_nodes(mode, method):
    permissions = {"lookup": "读取本次输入的订单快照", "compute": "只读策略",
                   "approval": "本地操作员确认", "receipt": "写入本次运行的模拟工单"}
    nodes = [node(id_, title, kind, tool, [incoming], outgoing, trigger="每个售后案件")
             for id_, title, kind, tool, incoming, outgoing in retail.NODES]
    for item in nodes:
        item["permission"] = permissions.get(item["id"], "读取本次输入")
    nodes[2]["method_version"] = retail.METHOD["version"]
    nodes[2]["fallback"] = "manual_review"
    if method["id"] == retail.INSTALLED:
        nodes[2].update(kind="python", tool=retail.INSTALLED, timeout_s=retail.METHOD_TIMEOUT,
                        method_sha256=method["sha256"])
    if mode == "codex":
        review = node("review", "售后研判 Agent", "agent", "codex_retail", ["proposal"], "reviewed",
                      trigger="需人工研判的案件", role="retail_reviewer", timeout=45,
                      budget={"max_calls_per_run": 3}, fallback="manual_review", evidence=("order_snapshot",))
        review["permission"] = "读取去除订单和案件标识的汇总证据"
        nodes.insert(3, review)
        nodes[4]["inputs"] = ["reviewed"]
    return nodes


def validate_manifest(manifest):
    """Reject unknown tools and incompatible or cyclic data dependencies."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("工作流协议版本不受支持")
    scenario, mode = manifest.get("scenario"), manifest.get("mode")
    if scenario == retail.ID:
        method = manifest.get("method")
        retail.validate_method(method)
        nodes = retail_nodes(mode, method)
        edges = [{"from": left["id"], "to": right["id"], "contract": left["output"]}
                 for left, right in zip(nodes, nodes[1:])]
        if (mode not in {"local", "codex"} or manifest.get("nodes") != nodes or manifest.get("edges") != edges
                or (mode == "codex" and (manifest.get("model") or {}).get("id") != MODEL)):
            raise ValueError("零售工作流的节点、权限或方法契约无效")
        policy = manifest.get("parameters") or {}
        if policy != retail.parameters(policy.get("return_days")):
            raise ValueError("零售工作流参数无效")
        return
    if scenario not in SCENARIOS or mode not in {"local", "codex"}:
        raise ValueError("工作流场景或运行模式不受支持")
    nodes = manifest["nodes"]
    if [n["id"] for n in nodes] != ["validate", "compute", "evidence", "review", "verify"]:
        raise ValueError("工作流节点顺序无效")
    allowed = {
        "validate": ({"validate_input"}, ["input"], "validated"),
        "compute": (set(PROFILES) if scenario == "anomaly" else {"fulfillment"},
                    ["validated"], "computed"),
        "evidence": ({"summarize_evidence"}, ["computed"], "evidence"),
        "review": ({"codex_triage"} if mode == "codex" else {"rule_triage"}, ["evidence"], "review"),
        "verify": ({"verify_evidence"}, ["evidence", "review"], "verified"),
    }
    producer = {"input": None}
    edges = []
    for item in nodes:
        tools, incoming, outgoing = allowed[item["id"]]
        if item["tool"] not in tools or item["inputs"] != incoming or item["output"] != outgoing:
            raise ValueError(f"工具或端口不兼容 · {item['id']}")
        for port in item["inputs"]:
            if port not in producer:
                raise ValueError(f"依赖缺失或成环 · {item['id']}")
            if producer[port]:
                edges.append({"from": producer[port], "to": item["id"], "contract": port})
        producer[outgoing] = item["id"]
    review = nodes[3]
    if review["fallback"] != "rule_triage" or nodes[4]["fallback"] != "rule_triage":
        raise ValueError("工作流缺少可执行的降级出口")
    if mode == "codex" and (manifest.get("model", {}).get("id") != MODEL or
                            review["role"] != "runtime_expert" or not 1 <= review["timeout_s"] <= 60 or
                            review["retries"] != 0 or review["budget"] !=
                            {"max_calls_per_run": 3, "max_context_chars": 12000}):
        raise ValueError("Agent 模型、超时或预算配置无效")
    if manifest["edges"] != edges:
        raise ValueError("图中的连线与节点端口不一致")


def check_id(value):
    if not isinstance(value, str) or not re.fullmatch(ID, value):
        raise ValueError("版本或运行标识无效")
    return value

