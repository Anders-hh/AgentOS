"""Reproduce a local synthetic release, benchmark the scheduler and test its archive."""
import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import discovery
import expert_ops
from expert_data import example, read_table
from expert_runtime import Program, digest
from factory import ROOT, write_json


def verify_release(version, output):
    state = discovery.summary(version)
    folder = discovery.folder_for(version)
    graph = discovery.verify(folder)
    kind = next(i for i in range(3) if digest(example(i).encode()) == state["snapshot"])
    source = example(kind)
    archive = folder / state["archive"]
    if digest(archive.read_bytes()) != state["archive_hash"]:
        raise ValueError("发布包校验失败")
    report = {"version": version, "status": state["status"], "kind": kind, "changed": state["changed"],
              "duration": state["events"][-1]["elapsed"], "archive": state["archive_hash"],
              "usage": [x["usage"] for x in state["events"] if "usage" in x]}
    _, rows = read_table(source)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        unpack = work / "unpack"
        unpack.mkdir()
        subprocess.run(["tar", "-xf", str(archive), "-C", str(unpack)], check=True, timeout=30)
        snapshot = work / "input.csv"
        snapshot.write_text(source, encoding="utf-8")
        subprocess.run([sys.executable, "-I", "-S", str(unpack / "src/agentos-run"), "--package",
                        str(unpack), "--input", str(snapshot), "--output", str(work)], check=True, timeout=30)
        expected = Program(graph).run(rows)
        actual = discovery.read(work / "decisions.json")
        if json.loads(json.dumps(expected)) != actual:
            raise ValueError("发布包离线输出不一致")
        report["matched"] = len(actual)
        durations = []
        program = Program(graph)
        for _ in range(30):
            start = time.perf_counter()
            program.run(rows[:200])
            durations.append(time.perf_counter() - start)
        report["p95_ms"] = 1000 * sorted(durations)[math.ceil(len(durations) * .95) - 1]
        report["rows_per_second"] = 6000 / sum(durations)
        if state["status"] == "ready":
            with patch.object(discovery, "BASE", work / "scheduler"):
                shutil.copytree(folder, discovery.BASE / version)
                expert_ops.control(version, "activate")
                content = example(kind, 108).splitlines()
                warmup = "\n".join([content[0], *content[-480:-200]])
                expert_ops.enqueue(version, warmup)
                for _ in range(14):
                    if not expert_ops.tick():
                        raise ValueError("预热分区不足")
                batch = "\n".join([content[0], *content[-200:]])
                cutoff = batch.splitlines()[1].split(",")[content[0].split(",").index(graph["clock"])]
                added = expert_ops.enqueue(version, batch)
                duplicate = expert_ops.enqueue(version, batch)
                for _ in range(10):
                    if not expert_ops.tick():
                        raise ValueError("调度周期不足")
                with expert_ops.database() as db:
                    actions = dict(db.execute("SELECT kind,count(*) FROM actions WHERE stamp>=? GROUP BY kind", (cutoff,)))
                    count = sum(actions.values())
                    summary = dict(db.execute("SELECT status, count(*) FROM jobs WHERE stamp>=? GROUP BY status", (cutoff,)))
                    observed = [json.loads(row[0]) for row in db.execute(
                        "SELECT evidence FROM actions WHERE stamp>=? ORDER BY stamp,entity", (cutoff,))]
                _, future = read_table("\n".join([content[0], *content[-480:]]))
                expected = program.run(future, cutoff)
                order = lambda row: (row["day"], list(row["key"]))
                if sorted(observed, key=order) != sorted(json.loads(json.dumps(expected)), key=order):
                    raise ValueError("增量与整批结果不一致")
                if not (added["added"] == 10 and duplicate["added"] == 0 and count == 200 and summary == {"done": 10}):
                    raise ValueError("调度或幂等检查未过")
                report["scheduler"] = {"jobs": summary, "decisions": count, "duplicate": duplicate,
                                       "warmup": 14, "actions": actions, "batch_agreement": count}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / (version + ".json"), report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("versions", nargs="+")
    args = parser.parse_args()
    for version_id in args.versions:
        print(json.dumps(verify_release(version_id, ROOT / "runs/reviews/discovery"), indent=2))
