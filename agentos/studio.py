"""Offline build, immutable publication, and access to version artifacts."""
import io
import json
import os
import threading
import zipfile
from collections import Counter
from uuid import uuid4

from analytics import SCENARIOS, analyze, fulfillment, knowledge
from factory import ROOT, codex_design, local_design, make_package, read_run_file, write_json
from statistics import mean
import retail

from workflow import (
    BUILD_ROLES, PROFILES, canonical, check_id, compile_manifest, csv_for,
    demo_partitions, digest, partition, partition_keys, robust_fit, timestamp, validate_manifest, verify_boundary,
)

STUDIO = ROOT / "runs" / "studio"
BUILD_GATE = threading.BoundedSemaphore(1)
PUBLISH_LOCK = threading.Lock()


def read_json(path):
    return json.loads(read_run_file(path))


def get_build(build_id):
    return read_json(STUDIO / "builds" / check_id(build_id) / "build.json")


def prepare_build(scenario, source, data):
    if source == "demo" and scenario == retail.ID:
        train_csv, val_csv = retail.source_csv(0), retail.source_csv(1)
    elif source == "demo":
        train, validation, _ = demo_partitions(scenario)
        train_csv, val_csv = (csv_for(scenario, records) for records in (train, validation))
    elif source == "upload":
        train_csv, val_csv = data.get("train_csv"), data.get("validation_csv")
    else:
        raise ValueError("数据来源无效")
    train, train_meta = partition(scenario, train_csv)
    validation, val_meta = partition(scenario, val_csv)
    verify_boundary(train, validation, "训练集", "验证集")
    if scenario == retail.ID and partition_keys(scenario, train) & partition_keys(scenario, validation):
        raise ValueError("训练集与验证集存在相同订单 ID")
    if scenario == "anomaly" and len(train) < 20:
        raise ValueError("异常场景训练集至少需要 20 条有效样本")
    return train, train_meta, validation, val_meta, val_csv


def training_report(scenario, train, training):
    if scenario == retail.ID:
        intents = Counter(row["intent"] for _, _, row in train)
        unknown = sum(row["order_status"] == "unknown" for _, _, row in train)
        unconfirmed = sum(row["customer_confirmed"] == "no" for _, _, row in train)
        cards = [
            knowledge("K1", "物流核查", "按观测日或实际送达日核对承诺日",
                      f"训练集包含 {intents['delivery']} 个物流请求，{unknown} 个案件缺少已知状态",
                      "查阅物流快照，状态缺失时转人工"),
            knowledge("K2", "售后资格", "按已发布策略判定售后期限及适用状态",
                      f"训练集有 {intents['return']} 个退货请求、{intents['exchange']} 个换货请求和 "
                      f"{intents['cancel']} 个取消请求", "核验送达日、请求类型和订单状态"),
            knowledge("K3", "工单审批", "执行前核对动作、客户确认与审批",
                      f"训练集中 {unconfirmed}/{len(train)} 个案件缺少客户确认", "保留审批和回执"),
        ]
        return {"scenario": scenario, "title": retail.TITLE, "source": "训练集", "url": None,
                "profile": {"rows": len(train), "sha256": training["sha256"]}, "metrics": [],
                "knowledge": cards, "evaluation": {"rows": []}}
    if scenario == "fulfillment":
        report = analyze(scenario, csv_for(scenario, train))
        report["profile"]["sha256"] = training["sha256"]
        return report
    values = [row[2]["value"] for row in train]
    fit = robust_fit(values)
    cards = [
        knowledge("K1", "稳健中心", "使用训练集的中位数拟合基准",
                  f"训练集 {len(train)} 点，中位数 {fit['center']:.4f}", "核对偏差方向和幅度"),
        knowledge("K2", "偏差告警", "按双侧偏差判断告警",
                  f"训练集拟合阈值 {fit['threshold']:.4f}", "按连续告警聚合异常事件"),
        knowledge("K3", "根因证据", "核对变更、流量和相关指标",
                  "单变量时间序列仅提供偏差证据", "补充变更记录与相关指标再判断根因"),
    ]
    return {
        "scenario": scenario, "title": "单变量时序异常检测", "source": "训练集", "url": None,
        "profile": {"rows": len(train), "sha256": training["sha256"]}, "metrics": [],
        "knowledge": cards, "evaluation": {"rows": []},
    }


def start_build(data, *, background=True):
    scenario, mode = data["scenario"], data["mode"]
    source, detector = data.get("source", "demo"), data.get("detector", "mad")
    if scenario not in {*SCENARIOS, retail.ID} or mode not in {"local", "codex"} or detector not in PROFILES:
        raise ValueError("场景、模式或检测器无效")
    if source == "upload" and mode == "codex" and data.get("share_training_summary") is not True:
        raise ValueError("Codex 需要接收训练集汇总证据，请选择是否发送")
    benchmark_profile = None
    if data.get("benchmark_profile"):
        if scenario != "anomaly" or source != "demo":
            raise ValueError("基准检测器需要关联公开异常检测场景")
        directory = ROOT / "runs" / "benchmark"
        dev, splits = (read_json(directory / filename) for filename in ("development.json", "splits.json"))
        if dev["selected"] != detector or dev["split_sha256"] != splits["sha256"]:
            raise ValueError("发布候选必须使用开发验证选出的检测器")
        training_scores = [row["vus_pr"] for row in dev["tsb_build"] if row["tool"] == detector]
        benchmark_profile = {
            "split_sha256": splits["sha256"],
            "build_count": len(splits["tsb"]["build"]),
            "validation_count": len(splits["tsb"]["validation"]),
            "build_mean_vus_pr": mean(training_scores),
            "tuning_scorer": "TSB-AD-U VUS-PR",
            "nab_multiplier": dev["nab_multiplier"],
        }
    policy = retail.parameters(data.get("return_days", 7)) if scenario == retail.ID else None
    method = retail.method_spec(data.get("method", retail.METHOD["id"])) if scenario == retail.ID else None
    train, training, val, validation, val_csv = prepare_build(scenario, source, data)
    if not BUILD_GATE.acquire(blocking=False):
        raise ValueError("已有离线构建任务正在运行")
    build_id = uuid4().hex
    folder = STUDIO / "builds" / build_id
    state = {
        "id": build_id, "scenario": scenario, "mode": mode, "source": source, "status": "running",
        "owner_pid": os.getpid(),
        "created_at": timestamp(), "dataset": {"train": training, "validation": validation}, "events": [],
    }

    def persist():
        write_json(folder / "build.json", state)

    def event(sender, target, event_type, ref="", payload=None, occurred=None):
        state["events"].append(dict(sender=sender, target=target, type=event_type, ref=ref,
                                    payload=payload, time=occurred or timestamp()))
        persist()

    def build():
        try:
            event("训练集", "数据画像", "构建输入已隔离", "train", training)
            report = training_report(scenario, train, training)
            if benchmark_profile:
                report["evaluation"] = {"title": "公开构建集检测证据", "rows": [
                    {"label": "TSB‑AD‑U 构建集序列数", "value": benchmark_profile["build_count"]},
                    {"label": "构建集平均 VUS‑PR", "value": benchmark_profile["build_mean_vus_pr"]},
                ]}
            if mode == "codex":
                # Only the numeric/business summary reaches Codex, via the existing generator.
                design = codex_design(report, folder, event)
            else:
                design = local_design(report)
                event("训练集", "规则设计", "生成本地工作流")
            manifest = compile_manifest(scenario, design, detector, mode, source, training, validation,
                                        policy=policy, method=method)
            if scenario != retail.ID:
                manifest["parameters"] = (robust_fit([record[2]["value"] for record in train])
                                          if scenario == "anomaly" else {"batch_size": 200, "sla": "delivery_date"})
            if benchmark_profile:
                manifest["benchmark_profile"] = benchmark_profile
            if scenario == "anomaly":
                params = manifest["parameters"]
                alerts = sum(abs(r[2]["value"] - params["center"]) > params["threshold"] for r in val)
                diagnostics = {"evaluated": len(val), "static_baseline_alerts": alerts}
            elif scenario == retail.ID:
                diagnostics = retail.score([retail.apply_method(r[2], policy, method) for r in val],
                                           retail.expected_outcomes(val_csv))
                if diagnostics["method_failures"]:
                    raise ValueError("零售方法在验证集发生错误，未发布候选")
            else:
                metrics, *_ = fulfillment([r[2] for r in val])
                diagnostics = {"evaluated": len(val), "metrics": metrics}
            validate_manifest(manifest)
            state.update(manifest=manifest, expert=design, validation=diagnostics,
                         build_roles=BUILD_ROLES if mode == "codex" else {})
            write_json(folder / "partition_keys.json", sorted(partition_keys(scenario, train + val)))
            make_package(report, design, folder, mode)
            event("验证集", "工作流校验", "工作流通过契约检查", "validation", diagnostics)
            state["status"] = "completed"
        except Exception as exc:
            state.update(status="failed", error=str(exc))
        finally:
            try:
                persist()
            finally:
                BUILD_GATE.release()

    try:
        folder.mkdir(parents=True)
        persist()
    except OSError:
        BUILD_GATE.release()
        raise
    if background:
        threading.Thread(target=build, daemon=True).start()
    else:
        build()
    return build_id


def list_builds():
    return list_documents(STUDIO / "builds", "build.json", ("id", "scenario", "mode", "status", "created_at"))


def recover_interrupted(is_alive):
    for file in (STUDIO / "builds").glob("*/build.json"):
        state = read_json(file)
        if state["status"] != "running" or is_alive(state.get("owner_pid")):
            continue
        state.update(status="failed", error="构建进程已退出。已保留收到的协作记录，请重新构建。")
        write_json(file, state)


def list_documents(folder, name, keys=None):
    results = []
    paths = sorted(folder.glob("*/" + name), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in paths[:60]:
        value = read_json(path)
        results.append({k: value[k] for k in keys} if keys else value)
    return results


def get_version(version_id):
    return read_json(STUDIO / "versions" / check_id(version_id) / "publication.json")


def verified_version(version_id):
    version = get_version(version_id)
    manifest = version["manifest"]
    validate_manifest(manifest)
    bundle = read_run_file(STUDIO / "versions" / version_id / "workflow.zip")
    if digest(bundle) != version["bundle_sha256"] or digest(canonical(manifest)) != version["manifest_sha256"]:
        raise ValueError("已发布工作流或导出包哈希不一致")
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        embedded = json.loads(archive.read("publication.json"))
    if embedded != {key: value for key, value in version.items() if key != "bundle_sha256"}:
        raise ValueError("已发布工作流的专家规则或版本元数据不一致")
    return version


def list_versions():
    return list_documents(STUDIO / "versions", "publication.json")


def legacy_experts():
    """Expose the latest local demo per scenario through the read-only comparison UI."""
    result = {}
    for version in list_versions():
        scenario = version["scenario"]
        if scenario in result or version["mode"] != "local" or version["manifest"]["source"] != "demo":
            continue
        if scenario == retail.ID and version["manifest"]["method"]["id"] != retail.METHOD["id"]:
            continue
        try:
            verified_version(version["id"])
        except (ValueError, OSError, zipfile.BadZipFile):
            continue
        result[scenario] = {"version": version["id"], "scenario": scenario,
                            "name": version["expert"]["expert_name"]}
    return list(result.values())


def publish(build_id):
    state = get_build(build_id)
    if state["status"] != "completed":
        raise ValueError("只有成功且完成验证的构建才能发布")
    manifest = state["manifest"]
    validate_manifest(manifest)
    version_id = uuid4().hex
    publication = {
        "id": version_id, "build_id": build_id, "scenario": state["scenario"], "mode": state["mode"],
        "created_at": timestamp(), "manifest": manifest, "expert": state["expert"],
        "manifest_sha256": digest(canonical(manifest)),
    }
    folder = STUDIO / "versions" / version_id
    build_dir = STUDIO / "builds" / build_id
    buf = io.BytesIO()
    with zipfile.ZipFile(build_dir / "scenario.zip") as existing, zipfile.ZipFile(
            buf, mode="w", compression=zipfile.ZIP_DEFLATED) as exported:
        for info in existing.infolist():
            exported.writestr(info.filename, existing.read(info.filename))
        exported.writestr("workflow.json", canonical(manifest))
        exported.writestr("validation.json", canonical(state["validation"]))
        exported.writestr("build-events.json", canonical(state["events"]))
        exported.writestr("publication.json", canonical(publication))
    bundle = buf.getvalue()
    publication["bundle_sha256"] = digest(bundle)
    with PUBLISH_LOCK:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "workflow.zip").write_bytes(bundle)
        write_json(folder / "publication.json", publication)
    return publication

