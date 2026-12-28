"""Local shadow scheduler. SQLite commits snapshots, decisions and checkpoint together."""
import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import date, timedelta

import discovery
from expert_data import read_table
from expert_eval import label
from expert_runtime import Program, digest


@contextmanager
def database():
    discovery.BASE.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(discovery.BASE / "shadow.sqlite3", timeout=20)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS routes (
                stream TEXT PRIMARY KEY, current TEXT, previous TEXT, paused INTEGER, watermark TEXT);
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY, stream TEXT, version TEXT, stamp TEXT, fingerprint TEXT,
                payload TEXT, status TEXT, attempts INTEGER DEFAULT 0, detail TEXT, elapsed REAL,
                UNIQUE(stream,version,stamp,fingerprint));
            CREATE TABLE IF NOT EXISTS snapshots (
                stream TEXT, stamp TEXT, payload TEXT, PRIMARY KEY(stream,stamp));
            CREATE TABLE IF NOT EXISTS actions (
                stream TEXT, stamp TEXT, entity TEXT, kind TEXT, version TEXT, evidence TEXT,
                PRIMARY KEY(stream,stamp,entity,kind));
            CREATE TABLE IF NOT EXISTS events (
                stream TEXT, version TEXT, message TEXT, created REAL);
            CREATE TABLE IF NOT EXISTS feedback (
                stream TEXT, version TEXT, stamp TEXT, hits INTEGER, total INTEGER, unknown INTEGER,
                PRIMARY KEY(stream,version,stamp));
            """)
            db.execute("BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()


def stream_key(graph):
    return digest(json.dumps([graph["clock"], graph["keys"], sorted(graph["columns"]),
                              graph["target"], graph["event"], graph["horizon"]]).encode())


def log(db, stream, version, message):
    db.execute("INSERT INTO events VALUES (?,?,?,?)", (stream, version, message, time.time()))


def route(db, stream):
    return db.execute("SELECT * FROM routes WHERE stream=?", (stream,)).fetchone()


def control(version, action):
    graph = discovery.verify(discovery.folder_for(version))
    stream = stream_key(graph)
    with database() as db:
        active = route(db, stream)
        if action == "activate":
            if discovery.summary(version)["status"] != "ready":
                raise ValueError("未超过开发对照，禁止启用")
            (discovery.folder_for(version) / "inbox").mkdir(exist_ok=True)
            if not active:
                db.execute("INSERT INTO routes VALUES (?,?,NULL,0,NULL)", (stream, version))
            elif active["current"] == version:
                db.execute("UPDATE routes SET paused=0 WHERE stream=?", (stream,))
            else:
                if db.execute("SELECT 1 FROM jobs WHERE stream=? AND version=? AND status='queued'",
                              (stream, active["current"])).fetchone():
                    raise ValueError("当前版本尚有未处理分区，请处理完再切换")
                db.execute("UPDATE routes SET previous=current,current=?,paused=0 WHERE stream=?",
                           (version, stream))
        elif not active or active["current"] != version:
            raise ValueError("该版本尚未启用")
        elif action == "pause":
            db.execute("UPDATE routes SET paused=1 WHERE stream=?", (stream,))
        elif action == "rollback" and active["previous"]:
            discovery.verify(discovery.folder_for(active["previous"]))
            db.execute("UPDATE jobs SET status='review',detail='回滚，待重新校验' "
                       "WHERE stream=? AND version=? AND status='queued'", (stream, version))
            db.execute("UPDATE routes SET current=previous,previous=NULL,paused=0 WHERE stream=?", (stream,))
        else:
            raise ValueError("操作无效或无兼容历史版本")
        log(db, stream, version, action)
    return status(version)


def enqueue(version, content):
    graph = discovery.verify(discovery.folder_for(version))
    stream = stream_key(graph)
    clock, rows = read_table(content, graph["clock"])
    if len(rows) > 10000:
        raise ValueError("增量批次上限 10000 行")
    by_day = {}
    program = Program(graph)
    for row in rows:
        key = program.identity(row)
        group = by_day.setdefault(row[clock], {})
        if key in group:
            raise ValueError("增量快照内对象重复")
        group[key] = row
    added = 0
    with database() as db:
        active = route(db, stream)
        if not active or active["current"] != version or active["paused"]:
            raise ValueError("请先启用当前影子版本")
        for stamp, group in by_day.items():
            if graph.get("through") and stamp <= graph["through"]:
                raise ValueError("在线快照必须晚于构建与留出数据")
            payload = json.dumps([group[k] for k in sorted(group)], sort_keys=True, ensure_ascii=False)
            fingerprint = digest(payload.encode())
            existing = db.execute("SELECT fingerprint,status,id FROM jobs WHERE stream=? AND stamp=? AND version=?",
                                  (stream, stamp, version)).fetchone()
            if existing and existing["status"] in ("review", "dead"):
                if active["watermark"] and stamp <= active["watermark"]:
                    raise ValueError("不能覆盖已处理分区")
                db.execute("UPDATE jobs SET status='queued',fingerprint=?,payload=?,attempts=0,detail=NULL WHERE id=?",
                           (fingerprint, payload, existing["id"]))
                log(db, stream, version, f"{stamp} · 已重新提交人工复核批次")
                added += 1
                continue
            if existing:
                if existing[0] != fingerprint:
                    raise ValueError("同日快照冲突，请人工核对")
                continue
            if active["watermark"] and stamp <= active["watermark"]:
                raise ValueError("迟到批次早于检查点，转人工核对")
            db.execute("INSERT INTO jobs(stream,version,stamp,fingerprint,payload,status) VALUES (?,?,?,?,?,'queued')",
                       (stream, version, stamp, fingerprint, payload))
            added += 1
        log(db, stream, version, f"接收 {added} 个新分区")
    return {"added": added}


def measure_feedback(db, stream, version, graph, stamp, rows):
    """Close the previous prediction window after observed outcomes arrive."""
    day = date.fromisoformat(stamp) - timedelta(days=graph["horizon"])
    decisions = db.execute("SELECT entity FROM actions WHERE stream=? AND version=? AND stamp=? AND kind='复核'",
                           (stream, version, day.isoformat())).fetchall()
    if not decisions:
        return
    program = Program(graph)
    index = {(date.fromisoformat(r[graph["clock"]]).toordinal(), program.identity(r)): r for r in rows}
    outcomes = [label(index, day.toordinal(), tuple(json.loads(r[0])), graph) for r in decisions]
    hits = outcomes.count(True)
    db.execute("INSERT INTO feedback VALUES(?,?,?,?,?,?)",
               (stream, version, day.isoformat(), hits, 5, outcomes.count(None)))
    recent = db.execute("SELECT hits FROM feedback WHERE stream=? AND version=? ORDER BY stamp DESC LIMIT 7",
                        (stream, version)).fetchall()
    if len(recent) == 7:
        expected = discovery.summary(version)["metrics"]["holdout"]["score"]["precision"]
        if sum(row[0] for row in recent) / 35 < expected - .2:
            log(db, stream, version, "七期复核命中率下降超过 20 个百分点，建议重新评估")


def tick():
    with database() as db:
        job = db.execute("""SELECT j.*, r.watermark FROM jobs j JOIN routes r
            ON j.stream=r.stream AND j.version=r.current
            WHERE r.paused=0 AND j.status='queued' ORDER BY j.stamp,j.id LIMIT 1""").fetchone()
        if not job:
            return False
        start = time.perf_counter()
        stream, stamp, version = job["stream"], job["stamp"], job["version"]
        db.execute("SAVEPOINT process")
        try:
            if job["watermark"] and stamp <= job["watermark"]:
                raise ValueError("版本切换后的过期分区")
            graph = discovery.verify(discovery.folder_for(version))
            earlier = (date.fromisoformat(stamp) - timedelta(days=14)).isoformat()
            history = db.execute("SELECT payload FROM snapshots WHERE stream=? AND stamp>=? AND stamp<?",
                                 (stream, earlier, stamp))
            rows = [r for record in history for r in json.loads(record[0])]
            current = json.loads(job["payload"])
            rows.extend(current)
            results = Program(graph).run(rows, stamp)
            profile = discovery.summary(version)["profile"]
            for field, card in profile["fields"].items():
                if "min" not in card or field not in graph["required"]:
                    continue
                outside = 0
                for row in current:
                    try:
                        outside += not card["min"] <= float(row.get(field, "")) <= card["max"]
                    except ValueError:
                        continue
                if outside / len(current) > .2:
                    log(db, stream, version, f"{field} 超出开发范围的行数超过 20%，需要复评")
            drift = sum(p.get("reason", "").startswith(("需要补数", "非有限")) for p in results)
            if drift / len(results) > .2:
                db.execute("UPDATE routes SET paused=1 WHERE stream=?", (stream,))
                db.execute("UPDATE jobs SET status='review',detail='字段漂移' WHERE id=?", (job["id"],))
                log(db, stream, version, "字段异常超过 20%，已暂停并转人工")
                return True
            ordered = sorted((p for p in results if p["score"] is not None), key=lambda p: (-p["score"], p["key"]))
            top = {p["key"] for p in ordered[:5]}
            for item in results:
                kind = "补数" if item["score"] is None else "复核" if item["key"] in top else "观察"
                db.execute("INSERT OR IGNORE INTO actions VALUES(?,?,?,?,?,?)",
                           (stream, stamp, json.dumps(item["key"]), kind, version, json.dumps(item)))
            measure_feedback(db, stream, version, graph, stamp, rows)
            db.execute("INSERT INTO snapshots VALUES(?,?,?)", (stream, stamp, job["payload"]))
            db.execute("DELETE FROM snapshots WHERE stream=? AND stamp<?", (stream, earlier))
            db.execute("UPDATE routes SET watermark=? WHERE stream=?", (stamp, stream))
            elapsed = time.perf_counter() - start
            if elapsed > 2:
                log(db, stream, version, "单次计算超过 2 秒，请复核批量和延迟")
            if elapsed > 30:
                raise TimeoutError("单次计算超过 30 秒，撤销本批次")
            db.execute("UPDATE jobs SET status='done',attempts=attempts+1,elapsed=?,payload='' WHERE id=?",
                       (elapsed, job["id"]))
            log(db, stream, version, f"{stamp} · {len(results)} 条 · 复核 {len(top)} 条")
        except (ValueError, OSError, KeyError, ArithmeticError) as exc:
            db.execute("ROLLBACK TO process")
            outcome = "dead" if job["attempts"] >= 2 else "queued"
            db.execute("UPDATE jobs SET status=?,attempts=attempts+1,detail=? WHERE id=?",
                       (outcome, str(exc), job["id"]))
            if outcome == "dead":
                db.execute("UPDATE routes SET paused=1 WHERE stream=?", (stream,))
            log(db, stream, version, str(exc))
    return True


def status(version):
    graph = discovery.summary(version)["graph"]
    stream = stream_key(graph)
    with database() as db:
        active = route(db, stream)
        jobs = db.execute("SELECT status,count(*) FROM jobs WHERE version=? GROUP BY status", (version,))
        events = db.execute("SELECT message FROM events WHERE stream=? ORDER BY rowid DESC LIMIT 10", (stream,))
        results = db.execute("""SELECT kind,evidence FROM actions WHERE stream=? AND version=?
                              ORDER BY stamp DESC,kind='复核' DESC LIMIT 20""", (stream, version))
        feedback = db.execute("SELECT * FROM feedback WHERE version=? ORDER BY stamp DESC LIMIT 7", (version,))
        return {"route": dict(active) if active else None, "jobs": dict(jobs),
                "feedback": [dict(row) for row in feedback],
                "events": [e[0] for e in events], "results": [
                    {"kind": r[0], **json.loads(r[1])} for r in results]}


def ingest():
    """The producer atomically renames complete CSV files into a version inbox."""
    with database() as db:
        versions = [row[0] for row in db.execute("SELECT current FROM routes WHERE paused=0")]
    for version in versions:
        inbox = discovery.folder_for(version) / "inbox"
        for path in sorted(inbox.glob("*.csv"))[:10]:
            if inbox.is_symlink() or path.is_symlink() or not path.is_file():
                continue
            try:
                if path.stat().st_size > 8_000_000:
                    raise ValueError("增量快照超过 8 MB")
                enqueue(version, path.read_text("utf-8-sig"))
                suffix = ".received"
            except ValueError as exc:
                suffix = ".rejected"
                with database() as db:
                    key = stream_key(discovery.summary(version)["graph"])
                    log(db, key, version, f"拒收 {path.name} · {exc}")
            # Never overwrite producer files. Reprocessing after a crash is idempotent.
            path.rename(path.with_name(path.name + "." + str(time.time_ns()) + suffix))


def scheduler(stop):
    while not stop.wait(1):
        try:
            ingest()
            tick()
        except (sqlite3.Error, OSError, ValueError) as exc:
            print("影子调度暂不可用", exc, flush=True)
