"""Audit the five-round Studio candidate and package the strongest eligible release."""
import argparse
import json
import re
import zipfile
from pathlib import Path

import benchmark
from benchmark_reproduce import verify as verify_scores
import studio
from factory import ROOT, write_json
from workflow import canonical, digest, timestamp, validate_manifest

REVIEW_DIR = ROOT / "runs" / "reviews"
BASELINE_SCORE = (5, 5, 4, 8, 0)
DIMENSIONS = ("functionality", "evaluation", "observability", "interface", "cost")
FULFILLMENT_BUILD = "d5b8f54ff82f4950a9e5d9ab58028cc7"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_publication(id_):
    version = studio.get_version(id_)
    build = studio.get_build(version["build_id"])
    validate_manifest(version["manifest"])
    exported = studio.STUDIO / "versions" / id_ / "workflow.zip"
    if digest(exported.read_bytes()) != version["bundle_sha256"]:
        raise ValueError("发布包哈希不一致")
    with zipfile.ZipFile(exported) as bundle:
        if digest(bundle.read("workflow.json")) != version["manifest_sha256"]:
            raise ValueError("发布包执行图哈希不一致")
    roles = {e["payload"].get("角色") for e in build["events"]
             if isinstance(e.get("payload"), dict) and e["type"] == "启动子 Agent"}
    if not {"knowledge_analyst", "metric_designer", "expert_reviewer"}.issubset(roles):
        raise ValueError("无足够的三角色原生协作记录")
    return version, exported


def accepted_round(round_, points, evidence, gate=False):
    return {"round": round_, "total": sum(points), "points": dict(zip(DIMENSIONS, points)),
            "gates_passed": gate, "evidence": evidence}


def audit(test_log):
    if not re.search(r"Ran \d+ tests?.*\n\s*\nOK", test_log.read_text(encoding="utf-8"), re.S):
        raise ValueError("测试记录未达到完成要求")
    board = load(benchmark.RESULTS / "leaderboard.json")
    score_audit = verify_scores()
    freeze = load(benchmark.RESULTS / "freeze.json")
    if board["freeze"] != freeze:
        raise ValueError("公开榜单未绑定冻结版本")
    if not board["tsb"]["baseline"]["pass"]:
        raise ValueError("官方基线未达到复现容差")
    local = [r for r in board["tsb"]["rows"] if r["origin"] == "local"]
    if len(local) != 2 or any(r["rank"] is None or r["coverage"] != 350 for r in local):
        raise ValueError("公开测试尚未达到完整发布覆盖率")
    if len(board["nab"]["rows"]) < 2 or any(row["coverage"] != row["total"] or row["rank"] is None
                                          for row in board["nab"]["rows"]):
        raise ValueError("NAB 实跑对照或覆盖率不全")
    versions = [verify_publication(freeze["version_id"]), verify_publication(FULFILLMENT_BUILD)]
    browser = load(REVIEW_DIR / "browser-final" / "browser-report.json")
    if (browser["status"] != "pass" or browser["full_scoreboard"] is not True or
            browser["native_codex_replay"] is not True or len(browser["checks"]) != 7):
        raise ValueError("浏览器最终验收未通过")
    screenshots = sorted((REVIEW_DIR / "browser-final").glob("0*.png"))
    if len(screenshots) != 7 or min(p.stat().st_size for p in screenshots) < 1000:
        raise ValueError("缺少桌面、原生研判或紧凑视图验收截图")
    performance = load(REVIEW_DIR / "fulfillment-performance.json")
    if not performance["identical_reports"] or performance["speedup"] <= 1:
        raise ValueError("履约累计计算对账或性能基准未通过")
    blind = load(REVIEW_DIR / "latest-triage.json")
    if set(blind["arms"]) != {"rule", "single", "multi"} or any(
            not r["usage"] or len(r["usage"]) != 3 for r in blind["arms"].values()):
        raise ValueError("三方法盲评或 token 记录不完整")
    online = load(REVIEW_DIR / "online-codex.json")
    if {r["scenario"] for r in online} != {"fulfillment", "anomaly"} or any(
            r["verified_codex"] < 1 or r["agent_calls"] > 3 for r in online):
        raise ValueError("没有双场景的在线 GPT‑6 Luna 实跑验收")
    rounds = [
        accepted_round("R0", BASELINE_SCORE, ["评审记录.md"]),
        accepted_round("R1", (15, 10, 4, 8, 0), ["两场景原生构建记录、契约和导出包"]),
        accepted_round("R2", (20, 15, 12, 12, 0), ["因果前缀、SSE 续读、暂停继续的回归测试"]),
        accepted_round("R3", (25, 25, 12, 12, 0), ["benchmark/leaderboard.json", "benchmark/freeze.json"], True),
        accepted_round("R4", (25, 25, 16, 12, 10), ["reviews/latest-triage.json",
                         "reviews/fulfillment-performance.json", "reviews/online-codex.json"], True),
        accepted_round("R5", (25, 25, 20, 20, 10), ["reviews/browser-final/browser-report.json",
                          "五个界面截图以及服务异常中断恢复回归"], True),
    ]
    winner = max((r for r in rounds if r["gates_passed"]), key=lambda r: r["total"])
    print(json.dumps({"rounds": rounds, "winner": winner}, ensure_ascii=False, indent=2))
    return versions, screenshots, {"reviewed_at": timestamp(), "rounds": rounds, "highest": winner,
                                  "benchmark_freeze": freeze, "score_audit": score_audit, "verified_online": online}


def pack(versions, screenshots, report, test_log):
    output = ROOT / "runs" / "release-v2"
    output.mkdir(exist_ok=True)
    archive = output / "agentos-v2.zip"
    docs = [ROOT / "README.md", ROOT / "开发计划.md", ROOT / "评审记录.md", ROOT / "启动工作台.cmd"]
    source = sorted(ROOT.glob("*.py")) + list((ROOT / "web").glob("*"))
    evidence = [
        benchmark.RESULTS / name for name in ("splits.json", "development.json", "freeze.json", "leaderboard.json")
    ] + [
        REVIEW_DIR / name for name in ("latest-triage.json", "online-codex.json", "fulfillment-performance.json")
    ] + [REVIEW_DIR / "browser-final" / "browser-report.json", test_log]
    blind_path = REVIEW_DIR / load(REVIEW_DIR / "latest-triage.json")["path"]
    evidence.extend(blind_path / name for name in ("rubric.json", "blind-input.json", "blind-scores.json",
                                                   "report.json", "multi-events.jsonl"))
    evidence.extend(benchmark.CACHE / name for name in ("sources.json", "tsb.commit", "nab.commit",
                                                       "tsb-site.html", "tsb-frame-1.html", "tsb-frame-2.html",
                                                       "tsb-frame-3.html", "tsb-frame-4.html"))
    if (benchmark.RESULTS / "baseline-history.json").exists():
        from baseline_reconcile import FILES

        evidence.extend(benchmark.RESULTS / name for name in ("baseline-history.json", "baseline-history-source.json",
                                                              "leaderboard-first-pass.json"))
        evidence.extend(benchmark.CACHE / name for name in FILES)
    runtime = sorted(p for root in (ROOT / "runtime", ROOT / ".agents") for p in root.rglob("*") if p.is_file())
    datasets = [ROOT / "data" / name for name in ("orders.csv.gz", "cpu.csv", "windows.json", "NAB-LICENSE.txt")]
    report["source_sha256"] = {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in source + runtime}
    report["workflow_versions"] = [v["id"] for v, _ in versions]
    write_json(output / "release-audit.json", report)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in docs + source + runtime + datasets + evidence + screenshots:
            z.write(path, path.relative_to(ROOT).as_posix())
        for version, exported in versions:
            folder = exported.parent
            for path in (exported, folder / "publication.json"):
                z.write(path, path.relative_to(ROOT).as_posix())
            build = studio.STUDIO / "builds" / version["build_id"]
            for name in ("build.json", "partition_keys.json", "scenario.zip", "codex.jsonl"):
                path = build / name
                z.write(path, path.relative_to(ROOT).as_posix())
        for replay in report["verified_online"]:
            path = studio.STUDIO / "replays" / replay["id"] / "events.sqlite"
            if path.with_name(path.name + "-wal").exists():
                raise ValueError("实跑记录仍有活动 WAL")
            z.write(path, path.relative_to(ROOT).as_posix())
        z.writestr("release-audit.json", canonical(report))
    report["release_sha256"] = digest(archive.read_bytes())
    write_json(output / "release-audit.json", report)
    print(f"{archive}: {report['release_sha256']}")


def main():
    parser = argparse.ArgumentParser(description="五轮验收与发布")
    parser.add_argument("--test-log", type=Path, default=REVIEW_DIR / "test-final.log")
    parser.add_argument("--package", action="store_true")
    options = parser.parse_args()
    versions, screenshots, report = audit(options.test_log)
    if options.package:
        pack(versions, screenshots, report, options.test_log)


if __name__ == "__main__":
    main()

