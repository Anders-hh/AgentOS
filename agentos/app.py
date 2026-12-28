"""Run the local dashboard and scenario CLI using the Python standard library."""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from uuid import uuid4
from urllib.parse import parse_qs, urlsplit

from analytics import SCENARIOS, analyze
from factory import ROOT, codex_design, local_design, make_package, read_run_file, write_json
import studio
import replay
import retail
import benchmark
import discovery
import expert_ops
import builder_engine
import delivery_runtime
import sota_skills
from expert_data import example
from workflow import TERMINAL, canonical

RUNS = ROOT / "runs"
DEFAULT_PORT = 8766
MAX_BYTES = 32 * 1024 * 1024
NATIVE = threading.BoundedSemaphore(1)


def new_run(scenario, mode, csv_text=None, background=True):
    if scenario not in SCENARIOS or mode not in ("local", "codex"):
        raise ValueError("场景或运行模式无效")
    if mode == "codex" and csv_text is not None:
        raise ValueError("Codex 模式当前仅处理公开样本摘要。本地 CSV 可用本地模式。")
    if mode == "codex" and not NATIVE.acquire(blocking=False):
        raise ValueError("已有 Codex 任务正在运行")
    run_id = uuid4().hex
    folder = RUNS / run_id
    state = dict(id=run_id, scenario=scenario, mode=mode, status="running", events=[])
    try:
        folder.mkdir(parents=True)
        write_json(folder / "run.json", state)
    except OSError:
        if mode == "codex":
            NATIVE.release()
        raise

    def perform():
        def event(sender, target, type_, ref="", payload=None, occurred=None):
            time = (datetime.fromisoformat(occurred) if occurred else datetime.now()).astimezone()
            state["events"].append(dict(time=time.isoformat(timespec="seconds"),
                                       sender=sender, target=target, type=type_, ref=ref, payload=payload))
            write_json(folder / "run.json", state)

        try:
            event("数据接入", "数据处理", "读取 CSV", "", {"输入": "公开样本" if csv_text is None else "本地 CSV"})
            report = analyze(scenario, csv_text)
            state["report"] = report
            event("数据处理", "知识提取", "字段质量与统计口径", "profile", report["profile"]["issues"])
            event("知识提取", "专家生成", "交付知识卡", "knowledge", [k["id"] for k in report["knowledge"]])
            event("指标计算", "专家生成", "交付可运行 KPI", "metrics", [k["id"] for k in report["metrics"]])
            if mode == "codex":
                event("专家生成", "Codex 主线程", "提交公开样本摘要")
                design = codex_design(report, folder, event)
            else:
                design = local_design(report)
            state["expert"] = make_package(report, design, folder, mode)
            event("专家生成", "场景交付", "保存 Skill 和专家定义", "scenario.zip")
            state["status"] = "completed"
        except (ValueError, OSError, TypeError) as exc:
            state.update(status="failed", error=str(exc))
        except Exception as exc:
            state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            try:
                write_json(folder / "run.json", state)
            finally:
                if mode == "codex":
                    NATIVE.release()

    if background:
        threading.Thread(target=perform, daemon=True).start()
    else:
        perform()
    return run_id


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, code, value, mime, name=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(value)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; frame-ancestors 'none'; base-uri 'none'",
        )
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(value)

    def send_json(self, code, value):
        self.send_bytes(code, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def local_request(self):
        port = self.server.server_port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in allowed and (
            origin is None or origin in {f"http://{host}" for host in allowed})

    def do_GET(self):
        if not self.local_request():
            return self.send_json(403, {"error": "仅接受本机请求"})
        pages = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                 "/tokens.css": ("tokens.css", "text/css"),
                 "/builder": ("builder.html", "text/html"),
                 "/builder.js": ("builder.js", "text/javascript"),
                 "/builder.css": ("builder.css", "text/css"),
                 "/deliver": ("deliver.html", "text/html"),
                 "/deliver.js": ("deliver.js", "text/javascript"),
                 "/deliver.css": ("deliver.css", "text/css"),
                 "/discover": ("discover.html", "text/html"),
                 "/discover.js": ("discover.js", "text/javascript"),
                 "/discover.css": ("discover.css", "text/css"),
                 "/studio": ("studio.html", "text/html"), "/studio.js": ("studio.js", "text/javascript"),
                 "/studio.css": ("studio.css", "text/css"),
                 "/style.css": ("style.css", "text/css")}
        if self.path in pages:
            name, mime = pages[self.path]
            return self.send_bytes(200, (ROOT / "web" / name).read_bytes(), mime + "; charset=utf-8")
        if re.fullmatch(r"/deliver/[0-9a-f]{32}", urlsplit(self.path).path):
            return self.send_bytes(200, (ROOT / "web" / "deliver.html").read_bytes(), "text/html; charset=utf-8")
        if self.path.startswith("/api/deliver/"):
            try:
                return self.get_deliver(urlsplit(self.path).path)
            except FileNotFoundError as exc:
                return self.send_json(404, {"error": str(exc) or "找不到交付系统或批次"})
            except (ValueError, KeyError, TypeError) as exc:
                return self.send_json(400, {"error": str(exc)})
        if self.path.startswith("/api/builder/"):
            try:
                return self.get_builder(urlsplit(self.path).path)
            except FileNotFoundError:
                return self.send_json(404, {"error": "找不到构建记录"})
            except (ValueError, KeyError, TypeError) as exc:
                return self.send_json(400, {"error": str(exc)})
        if self.path == "/api/scenarios":
            return self.send_json(200, SCENARIOS)
        if self.path.startswith("/api/studio/"):
            try:
                return self.get_studio(urlsplit(self.path).path)
            except FileNotFoundError:
                return self.send_json(404, {"error": "找不到构建或版本"})
            except (ValueError, KeyError, TypeError) as exc:
                return self.send_json(400, {"error": str(exc)})
        if self.path == "/api/runs":
            history = []
            for path in sorted(RUNS.glob("*/run.json"), key=lambda p: p.parent.stat().st_mtime, reverse=True)[:30]:
                try:
                    value = json.loads(read_run_file(path))
                    history.append({k: value[k] for k in ("id", "scenario", "mode", "status")})
                except (OSError, ValueError):
                    continue
            return self.send_json(200, history)
        match = re.fullmatch(r"/api/runs/([a-f0-9]{32})(?:/(skill|trace))?", self.path)
        if match:
            run, download = match.groups()
            names = {None: "run.json", "skill": "scenario.zip", "trace": "codex.jsonl"}
            path = RUNS / run / names[download]
            try:
                content = read_run_file(path)
            except FileNotFoundError:
                pass
            except PermissionError:
                return self.send_json(503, {"error": "运行文件暂不可读，请稍后重试"})
            else:
                mime = {None: "application/json; charset=utf-8", "skill": "application/zip",
                        "trace": "application/x-ndjson"}[download]
                return self.send_bytes(200, content, mime, path.name if download else None)
        self.send_json(404, {"error": "未找到文件或运行记录"})

    def do_POST(self):
        if not self.local_request() or self.headers.get_content_type() != "application/json":
            return self.send_json(403, {"error": "仅接受本机 JSON 请求"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BYTES:
                raise ValueError("请求为空或大于 32 MB")
            data = json.loads(self.rfile.read(length))
            if self.path == "/api/builder/runs":
                return self.send_json(202, {"id": builder_engine.start_pipeline(data)})
            if self.path == "/api/deliver/llm-config":
                return self.send_json(200, delivery_runtime.save_llm_config(data))
            if self.path == "/api/deliver/llm-config/test":
                try:
                    return self.send_json(200, delivery_runtime.test_llm_connection(data))
                except Exception as exc:
                    return self.send_json(400, {"error": str(exc)})
            deliver_run = re.fullmatch(r"/api/deliver/([0-9a-f]{32})/runs", self.path)
            if deliver_run:
                res = delivery_runtime.execute_frozen_delivery(
                    deliver_run[1], data.get("csv", ""), data.get("business_note", ""), data.get("filename", "uploaded.csv")
                )
                return self.send_json(200, res)
            deliver_decide = re.fullmatch(r"/api/deliver/([0-9a-f]{32})/runs/([0-9a-f]{32})/decide", self.path)
            if deliver_decide:
                res = delivery_runtime.decide_case(
                    deliver_decide[1], deliver_decide[2], data["case_id"], data["decision"]
                )
                return self.send_json(200, res)
            if self.path == "/api/studio/discovery":
                author = discovery.generate if data.get("single") is True else discovery.collaborate
                version = discovery.start(data.get("csv"), data.get("consent"), author=author)
                return self.send_json(202, {"version": version})
            legacy = re.fullmatch(r"/api/studio/discovery/legacy/([0-9a-f]{32})", self.path)
            if legacy:
                if not any(row["version"] == legacy[1] for row in studio.legacy_experts()):
                    raise ValueError("请选择已核验的本地示例")
                run_id = replay.start({"version_id": legacy[1], "source": "demo", "speed": "fast"})
                return self.send_json(202, {"id": run_id})
            preview = re.fullmatch(r"/api/studio/discovery/([0-9a-f]{32})/preview", self.path)
            if preview:
                return self.send_json(200, discovery.preview(preview[1], data["csv"]))
            shadow = re.fullmatch(r"/api/studio/discovery/([0-9a-f]{32})/shadow", self.path)
            if shadow:
                if data["action"] == "enqueue":
                    return self.send_json(202, expert_ops.enqueue(shadow[1], data["csv"]))
                return self.send_json(200, expert_ops.control(shadow[1], data["action"]))
            if self.path == "/api/studio/builds":
                return self.send_json(202, {"id": studio.start_build(data)})
            if self.path == "/api/studio/versions":
                return self.send_json(201, studio.publish(data["build_id"]))
            if self.path == "/api/studio/replays":
                return self.send_json(202, {"id": replay.start(data)})
            decisions = re.fullmatch(r"/api/studio/replays/([0-9a-f]{32})/decisions", self.path)
            if decisions:
                return self.send_json(200, replay.decide_case(decisions[1], data["case_id"], data["decision"]))
            control = re.fullmatch(r"/api/studio/replays/([0-9a-f]{32})/control", self.path)
            if control:
                return self.send_json(200, replay.control(control[1], data["action"]))
            if self.path != "/api/runs":
                return self.send_json(404, {"error": "未知接口"})
            scenario, mode, content = data["scenario"], data["mode"], data.get("csv")
            if not isinstance(scenario, str) or not isinstance(mode, str):
                raise ValueError("场景和运行模式必须为字符串")
            if content is not None and not isinstance(content, str):
                raise ValueError("CSV 必须是 UTF-8 文本")
            run_id = new_run(scenario, mode, content)
            self.send_json(202, {"id": run_id})
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            self.send_json(400, {"error": str(exc)})
        except OSError as exc:
            self.send_json(500, {"error": f"无法创建运行记录 · {exc}"})


    def get_deliver(self, path):
        if path == "/api/deliver/latest":
            return self.send_json(200, {"build_id": delivery_runtime.get_latest_frozen_id()})
        if path == "/api/deliver/llm-config":
            return self.send_json(200, delivery_runtime.load_llm_config(include_secret=False))
        meta_m = re.fullmatch(r"/api/deliver/([0-9a-f]{32})/meta", path)
        if meta_m:
            return self.send_json(200, delivery_runtime.load_frozen_meta(meta_m[1]))
        sample_m = re.fullmatch(r"/api/deliver/([0-9a-f]{32})/sample", path)
        if sample_m:
            dirty = parse_qs(urlsplit(self.path).query).get("dirty", ["0"])[0] == "1"
            csv_text, filename = delivery_runtime.generate_unseen_sample_csv(sample_m[1], dirty=dirty)
            return self.send_json(200, {"csv": csv_text, "filename": filename})
        runs_m = re.fullmatch(r"/api/deliver/([0-9a-f]{32})/runs", path)
        if runs_m:
            return self.send_json(200, delivery_runtime.list_deliveries(runs_m[1]))
        run_m = re.fullmatch(r"/api/deliver/([0-9a-f]{32})/runs/([0-9a-f]{32})(/csv)?", path)
        if run_m:
            bid, did, want_csv = run_m.groups()
            if want_csv:
                data = delivery_runtime.export_delivery_csv(bid, did)
                return self.send_bytes(200, data, "text/csv; charset=utf-8", f"agentos-actions-{did[:8]}.csv")
            return self.send_json(200, delivery_runtime.get_delivery(bid, did))
        return self.send_json(404, {"error": "未知交付接口"})

    def get_builder(self, path):
        if path == "/api/builder/meta":
            return self.send_json(200, {
                "presets": list(sota_skills.DEMO_PRESETS.values()),
                "skills": sota_skills.SKILL_CATALOG,
            })
        if path == "/api/builder/runs":
            return self.send_json(200, builder_engine.list_builds())
        preset_csv = re.fullmatch(r"/api/builder/presets/([a-z0-9_]+)/csv", path)
        if preset_csv:
            pid = preset_csv[1]
            if pid not in sota_skills.DEMO_PRESETS:
                raise FileNotFoundError("未知演示数据集")
            csv_text = sota_skills.generate_messy_demo_csv(pid)
            return self.send_bytes(200, csv_text.encode("utf-8-sig"), "text/csv; charset=utf-8", f"{pid}_raw.csv")
        run_match = re.fullmatch(r"/api/builder/runs/([0-9a-f]{32})(/bundle|/trace)?", path)
        if run_match:
            run_id, resource = run_match.groups()
            if resource == "/bundle":
                content, filename = builder_engine.get_bundle_bytes(run_id)
                return self.send_bytes(200, content, "application/zip", filename)
            if resource == "/trace":
                trace_path = builder_engine.BUILDER_DIR / run_id / "codex.jsonl"
                if not trace_path.is_file():
                    raise FileNotFoundError("本次构建未使用 Codex 或暂无协作轨迹")
                return self.send_bytes(200, trace_path.read_bytes(), "application/x-ndjson; charset=utf-8", f"codex-{run_id[:8]}.jsonl")
            return self.send_json(200, builder_engine.get_build(run_id))
        return self.send_json(404, {"error": "未知构建工厂接口"})

    def get_studio(self, path):
        if path == "/api/studio/discovery":
            return self.send_json(200, discovery.versions())
        if path == "/api/studio/discovery/legacy":
            return self.send_json(200, studio.legacy_experts())
        if path == "/api/studio/discovery/example":
            return self.send_bytes(200, example().encode(), "text/csv; charset=utf-8", "t07.csv")
        expert = re.fullmatch(r"/api/studio/discovery/([0-9a-f]{32})(/shadow|/bundle)?", path)
        if expert:
            version, resource = expert.groups()
            state = discovery.summary(version)
            if resource == "/shadow":
                return self.send_json(200, expert_ops.status(version))
            if resource == "/bundle":
                folder = discovery.folder_for(version)
                discovery.verify(folder)
                archive = (folder / state["archive"]).read_bytes()
                if discovery.digest(archive) != state["archive_hash"]:
                    raise ValueError("专家包已变更")
                return self.send_bytes(200, archive, "application/zstd", state["archive"])
            return self.send_json(200, state)
        if path == "/api/studio/scenarios":
            return self.send_json(200, {**SCENARIOS, retail.ID: {"title": retail.TITLE, "fields": retail.FIELDS}})
        cases = re.fullmatch(r"/api/studio/replays/([0-9a-f]{32})/cases", path)
        if cases:
            return self.send_json(200, replay.retail_cases(cases[1]))
        if path == "/api/studio/builds":
            return self.send_json(200, studio.list_builds())
        if path == "/api/studio/versions":
            return self.send_json(200, studio.list_versions())
        if path == "/api/studio/replays":
            return self.send_json(200, replay.list_runs())
        if path in {"/api/studio/leaderboard", "/api/studio/leaderboard/report"}:
            report = benchmark.RESULTS / "leaderboard.json"
            if report.is_file():
                if path.endswith("/report"):
                    return self.send_bytes(200, read_run_file(report), "application/json", "leaderboard.json")
                result = studio.read_json(report)
                for key in ("tsb", "nab"):
                    result[key].pop("detail", None)
                return self.send_json(200, {"status": "final", **result})
            result = {"status": "pending"}
            if (benchmark.RESULTS / "eval-started.json").exists():
                result["status"] = "evaluating"
                checkpoint = benchmark.RESULTS / "sealed-scores.sqlite"
                if checkpoint.is_file():
                    try:
                        with sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True, timeout=1) as conn:
                            # Expose only the number of attempted series with checkpointed outputs.
                            result["series_with_checkpoints"] = conn.execute(
                                "SELECT COUNT(DISTINCT series) FROM scores").fetchone()[0]
                    except sqlite3.OperationalError:
                        pass
            return self.send_json(200, result)
        online = re.fullmatch(r"/api/studio/replays/([0-9a-f]{32})(/events)?", path)
        if online:
            state = replay.snapshot(online[1])
            if online[2]:
                after = parse_qs(urlsplit(self.path).query).get("after", ["0"])[0]
                cursor = max(0, int(self.headers.get("Last-Event-ID", after)))
                return self.stream_events(online[1], cursor)
            return self.send_json(200, state)
        build = re.fullmatch(r"/api/studio/builds/([0-9a-f]{32})", path)
        if build:
            return self.send_json(200, studio.get_build(build[1]))
        version = re.fullmatch(r"/api/studio/versions/([0-9a-f]{32})(/bundle)?", path)
        if version:
            publication = studio.get_version(version[1])
            if version[2]:
                bundle = read_run_file(studio.STUDIO / "versions" / version[1] / "workflow.zip")
                return self.send_bytes(200, bundle, "application/zip", "agentos-workflow.zip")
            return self.send_json(200, publication)
        return self.send_json(404, {"error": "未知工作流接口"})

    def stream_events(self, run_id, cursor):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        deadline = time.monotonic() + 15
        try:
            self.wfile.write(b"retry: 700\n\n")
            self.wfile.flush()
            while time.monotonic() < deadline:
                batch = replay.events_since(run_id, cursor)
                for event in batch:
                    cursor = event["seq"]
                    self.wfile.write(f"id: {cursor}\ndata: ".encode() + canonical(event) + b"\n\n")
                if batch:
                    self.wfile.flush()
                    continue
                if replay.snapshot(run_id)["status"] in TERMINAL:
                    # Re-read in case completion was committed between the two reads.
                    if replay.events_since(run_id, cursor):
                        continue
                    self.wfile.write(b"event: terminal\ndata: {}\n\n")
                    self.wfile.flush()
                    return
                time.sleep(.15)
            self.wfile.write(b": reconnect\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return


def main():
    parser = argparse.ArgumentParser(description="AgentOS 数据价值工作台")
    sub = parser.add_subparsers(dest="command")
    web = sub.add_parser("serve")
    web.add_argument("--port", type=int, default=DEFAULT_PORT)
    web.add_argument("--open", action="store_true", help="启动后用默认浏览器打开")
    cli = sub.add_parser("analyze")
    cli.add_argument("scenario", choices=SCENARIOS)
    cli.add_argument("--csv", type=Path)
    cli.add_argument("--codex", action="store_true")
    args = parser.parse_args()
    if args.command == "analyze":
        csv_text = args.csv.read_text(encoding="utf-8-sig") if args.csv else None
        run = new_run(args.scenario, "codex" if args.codex else "local", csv_text, background=False)
        state = json.loads((RUNS / run / "run.json").read_text(encoding="utf-8"))
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return int(state["status"] != "completed")
    server = ThreadingHTTPServer(("127.0.0.1", getattr(args, "port", DEFAULT_PORT)), Handler)
    studio.recover_interrupted(replay.process_alive)
    discovery.recover_interrupted(replay.process_alive)
    replay.recover_interrupted()
    stop = threading.Event()
    threading.Thread(target=expert_ops.scheduler, args=(stop,), daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    builder_url = f"{url}/builder"
    print(f"AgentOS Builder: {builder_url}", flush=True)
    print(f"AgentOS Deliver: {url}/deliver", flush=True)
    if getattr(args, "open", False):
        import webbrowser
        threading.Thread(target=webbrowser.open, args=(builder_url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

