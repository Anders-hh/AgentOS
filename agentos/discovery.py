"""Autonomous expert build lifecycle, independent replay and export."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from uuid import uuid4

from expert_data import partition, read_table
from expert_design import collaborate, generate
from expert_eval import evaluate, fit_threshold, validate
from expert_fit import fit_models
from expert_runtime import Program, digest
from factory import MODEL, ROOT, CollaborationMissing, write_json

BASE = ROOT / "runs" / "discovery"
LOCK = threading.Lock()


def folder_for(version):
    if len(version) != 32 or any(c not in "0123456789abcdef" for c in version):
        raise ValueError("版本标识无效")
    return BASE / version


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summary(version):
    return read(folder_for(version) / "build.json")


def versions():
    result = []
    for path in sorted(BASE.glob("*/build.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        state = read(path)
        result.append({k: state[k] for k in ("version", "status", "name", "created")})
    return result


def recover_interrupted(is_alive):
    for path in BASE.glob("*/build.json"):
        state = read(path)
        if state["status"] == "running" and not is_alive(state.get("owner_pid")):
            state.update(status="failed", error="构建进程中断，请重新提交快照")
            write_json(path, state)


def verify(folder):
    package = folder / "package"
    manifest = package / "checksums.json"
    state = read(folder / "build.json")
    if digest(manifest.read_bytes()) != state["checksum"]:
        raise ValueError("清单已变更")
    for name, value in read(manifest).items():
        if digest((package / name).read_bytes()) != value:
            raise ValueError("文件已变更 " + name)
    if state.get("runtime") and digest((ROOT / "expert_runtime.py").read_bytes()) != state["runtime"]:
        raise ValueError("运行时版本不兼容，请使用原封存包或重新验证")
    return read(package / "graph.yaml")


def preview(version, content):
    graph = verify(folder_for(version))
    clock, rows = read_table(content, graph["clock"])
    if graph.get("through") and rows[0][clock] <= graph["through"]:
        raise ValueError("复跑需使用构建期之后的新日期")
    results = Program(graph).run(rows)
    last_day = rows[-1][clock]
    last = [item for item in results if item["day"] == last_day]
    valid = sorted((p for p in last if p["score"] is not None), key=lambda p: (-p["score"], p["key"]))
    abstained = [p for p in last if p["score"] is None]
    return {"rows": len(results), "through": last_day, "ranked": valid[:5],
            "missing": len(abstained), "examples": abstained[:5]}


def package_expert(folder, state, content, expected):
    package = folder / "package"
    package.mkdir()
    graph = state["graph"]
    assets = {
        "manifest.yaml": {"name": state["name"], "version": state["version"], "python": "3.11+",
                          "snapshot": state["snapshot"], "permissions": ["read_csv", "write_decisions"],
                          "entry": "src/agentos-run", "model": MODEL, "budget": {"max_rows": 50000}},
        "graph.yaml": graph, "schemas/input.json": state["profile"],
        "ops/policy.json": {"mode": "shadow", "history_days": 14, "max_attempts": 3,
                            "partition": graph["clock"], "key": graph["keys"], "drift_limit": .2},
        "eval/results.json": state["metrics"], "eval/design.json": state["design"],
        "tests/replay.json": {"expected_sha256": digest(json.dumps(expected).encode()), "rows": len(expected)},
    }
    for name, data in assets.items():
        path = package / name
        path.parent.mkdir(exist_ok=True)
        write_json(path, data)
    (package / "src").mkdir()
    entry = package / "src" / "agentos-run"
    shutil.copyfile(ROOT / "expert_runtime.py", entry)
    state["runtime"] = digest(entry.read_bytes())
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        source = Path(temp) / "snapshot.csv"
        source.write_text(content, encoding="utf-8")
        write_json(package / "checksums.json", {"graph.yaml": digest((package / "graph.yaml").read_bytes())})
        subprocess.run([sys.executable, "-I", str(entry), "--package", str(package), "--input", str(source),
                        "--output", temp], check=True, capture_output=True, timeout=60)
        rerun = read(Path(temp) / "decisions.json")
        if rerun != json.loads(json.dumps(expected)):
            raise ValueError("独立进程复跑差异")
    state["replayed"] = len(expected)
    stats = state["metrics"]["holdout"]
    model_result = f"原始字段决策树命中 {stats['raw']['hits']}/{stats['slots']}。" if "raw" in stats else ""
    report = (f"# {state['name']}\n\n只读开发候选 · {state['version']}\n\n"
              f"输入 SHA256 {state['snapshot']}。独立进程复跑 {len(expected)} 行一致。\n\n"
              f"按日 Precision@{stats['k']}，专家 {stats['score']['hits']}/{stats['slots']}，"
              f"生成的朴素对照 {stats['baseline']['hits']}/{stats['slots']}。"
              f"{model_result}标签未知 {stats['unknown']}，弃权 {stats['abstentions']}。详见 eval/results.json。\n\n"
              f"切换基线后 {state['changed']} 行得分变化。{state['verdict']}。未进行客户收益验证。\n\n"
              "在解包目录使用 Python 3.11+ 运行 "
              "`python -I src/agentos-run --package . --input snapshot.csv --output out`。"
              "以完整历史快照复跑，结果写入 out/decisions.json。")
    (package / "REPORT.md").write_text(report, encoding="utf-8")
    write_json(package / "checksums.json", {
        p.relative_to(package).as_posix(): digest(p.read_bytes())
        for p in package.rglob("*") if p.is_file() and p.name != "checksums.json"
    })
    state["checksum"] = digest((package / "checksums.json").read_bytes())
    archive = folder / ("agentos-expert-" + state["version"] + "-1.tar.zst")
    subprocess.run(["tar", "--zstd", "-cf", str(archive), "-C", str(package), "."],
                   check=True, capture_output=True, timeout=60)
    state.update(archive=archive.name, archive_hash=digest(archive.read_bytes()))


def strongest_baseline(metrics):
    return max(metrics[k]["hits"] for k in ("baseline", "raw") if k in metrics)


def develop(design, profile, version, train, validation):
    graph = validate(design, profile, version)
    fit_threshold(graph, train)
    graph["models"] = fit_models(graph, train)
    graph["selected"] = "direct"
    stats, _ = evaluate(graph, train, validation)
    if not 0 < stats["positive"] < stats["evaluated"] - stats["unknown"] or stats["abstentions"] == len(validation):
        raise ValueError("验证窗口缺少正负对照或全部弃权")
    if graph["models"] and stats["derived"]["hits"] > stats["direct"]["hits"]:
        graph["selected"] = "derived"
        stats["score"] = stats["derived"]
        for row in stats["daily"]:
            row["score"] = row["derived"]
    return graph, stats


def refine(design, graph, stats, profile, train, validation, folder, progress, author):
    # The comparison contract is immutable. The author can only change computation nodes.
    contract = {key: design[key] for key in ("keys", "target", "horizon", "event", "required", "baseline", "nodes")}
    feedback = {"contract": contract, "validation_hits": stats["score"]["hits"],
                "slots": stats["slots"], "best_baseline_hits": strongest_baseline(stats)}
    prompt = ("在同一任务的开发验证中未超过对照。原有字段和口径冻结，只改写 nodes，"
              "尝试能识别时序变化的特征。其余属性按原契约返回。" + json.dumps(feedback, ensure_ascii=False))
    progress("验证未胜过对照，委托 Codex 修订节点")
    try:
        response = author(profile, folder, progress, prompt)
        if response["decision"] != "build":
            raise ValueError("修订未生成候选")
        revised = {**design, "nodes": response["nodes"]}
        write_json(folder / "revision.json", revised)
        alternative, metrics = develop(revised, profile, graph["version"], train, validation)
        progress(f"修订前后验证命中 {stats['score']['hits']} → {metrics['score']['hits']}")
        if metrics["score"]["hits"] > stats["score"]["hits"]:
            return revised, alternative, metrics
    except (ValueError, OSError) as exc:
        progress("修订未通过，保留已验证程序", reason=str(exc)[:200])
    return design, graph, stats


def start(content, consent, *, background=True, author=collaborate):
    if consent is not True:
        raise ValueError("需确认允许发送开发字段与统计摘要给 Codex")
    if not isinstance(content, str):
        raise ValueError("需提供 CSV 文本")
    snapshot = digest(content.encode())
    if not LOCK.acquire(blocking=False):
        raise ValueError("已有专家正在构建")
    version = uuid4().hex
    folder = folder_for(version)
    state = dict(version=version, name="数据探索", created=time.time(), events=[], status="running",
                 snapshot=snapshot, model=MODEL, owner_pid=os.getpid())

    def progress(stage, **extra):
        state["events"].append({"stage": stage, "elapsed": round(time.time() - state["created"], 3), **extra})
        write_json(folder / "build.json", state)

    def build():
        try:
            profile, train, validation, holdout = partition(content)
            state.update(profile=profile, partitions=[len(train), len(validation), len(holdout)],
                         through=holdout[-1][profile["clock"]])
            progress("按日期隔离开发、验证与留出数据")
            correction = ""
            for attempt in range(1, 4):
                progress("Codex 发现价值并编写计算图", attempt=attempt)
                try:
                    design = author(profile, folder, progress, correction)
                except CollaborationMissing:
                    correction = "必须实际调用三个指定子 Agent 并等待真实协作交接完成，再输出最终 JSON。"
                    progress("协作证据不完整，拒收本次结果")
                    if attempt == 3:
                        raise
                    continue
                write_json(folder / f"design-{attempt}.json", design)
                state["design"] = design
                if design["decision"] == "decline":
                    state.update(status="declined", error=design["reason"])
                    progress("证据不足，停止构建")
                    return
                try:
                    graph, validation_stats = develop(design, profile, version, train, validation)
                    break
                except ValueError as exc:
                    correction = str(exc)
                    progress("开发验证失败", reason=correction)
                    if attempt == 3:
                        raise
            if attempt < 3 and validation_stats["score"]["hits"] <= strongest_baseline(validation_stats):
                design, graph, validation_stats = refine(
                    design, graph, validation_stats, profile, train, validation, folder, progress,
                    generate if author is collaborate else author)
            state.update(graph=graph, design=design, name=design["candidates"][0]["name"])
            progress("验证集选型 · " + graph["selected"])
            progress("冻结图与评测口径")
            graph["through"] = state["through"]
            write_json(folder / "frozen.json", graph)
            stats, predictions = evaluate(graph, train + validation, holdout)
            write_json(folder / "holdout.json", predictions)
            program = Program(graph)
            rows = train + validation + holdout
            counter = program.run(rows, holdout[0][graph["clock"]], baseline_only=True)
            changed = sum(a["score"] != b["score"] for a, b in zip(predictions, counter))
            improved = (stats["score"]["hits"] > strongest_baseline(stats) and changed > 0
                        and validation_stats["score"]["hits"] > strongest_baseline(validation_stats))
            state.update(metrics={"validation": validation_stats, "holdout": stats}, changed=changed,
                         verdict="验证及留出均优于对照，仅供影子验证" if improved else "未同时胜过验证和留出对照，保留基线",
                         preview=[{k: p[k] for k in ("day","trace","score")} for p in predictions[-5:]])
            progress("留出评分与基线替换完成")
            package_expert(folder, state, content, program.run(rows))
            state["status"] = "ready" if improved else "research"
            progress("无 Codex 依赖复跑一致，专家包已归档")
        except Exception as exc:
            state.update(status="failed", error=str(exc)[:500])
            progress("构建失败")
        finally:
            LOCK.release()

    try:
        folder.mkdir(parents=True)
        progress("已接收快照")
        if background:
            threading.Thread(target=build, daemon=True).start()
    except Exception:
        LOCK.release()
        raise
    if not background:
        build()
    return version
