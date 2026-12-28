"""Reconcile the IForest control using the commit that uploaded the original table.

Candidate predictions and scorer remain frozen. Only the documented historical settings
of the public IForest control can be substituted.
"""
import ast
import hashlib
import importlib.util
import io
import json
import math
import time
import zipfile
from contextlib import redirect_stdout
from statistics import mean

import benchmark
import tsb
from factory import ROOT, write_json
from workflow import canonical, digest, timestamp

COMMIT = "35ba9c3b637fb62767c7bc9686aaf21cd21d755d"
PRE_NORMALIZATION = "37010a63f0523d88da1b5d4e7949b7cfb53f605b"
FILES = {
    "paper-model-wrapper.py": (COMMIT, "TSB_AD/model_wrapper.py", "82322bcce36e14a80a8cb3fe703be50a70ce3431"),
    "paper-hp-list.py": (COMMIT, "TSB_AD/HP_list.py", "03b465f6d9bbaa30cc53e9a9296f632152d9addd"),
    "paper-eval-reference.csv": (COMMIT, "benchmark_exp/benchmark_eval_results/uni_mergedTable_VUS-PR.csv",
                                 "c56f5fe18c7c4aa6edeffac02c0b51b4d878eaad"),
    "paper-iforest.py": (COMMIT, "TSB_AD/models/IForest.py", "dcbdf86839c2c6841f8c69896681d41e81c580ba"),
    "pre-norm-iforest.py": (PRE_NORMALIZATION, "TSB_AD/models/IForest.py", "e793c2553f7f884ddc3c68ac9a091eac3e340c8f"),
    "pre-norm-wrapper.py": (PRE_NORMALIZATION, "TSB_AD/model_wrapper.py", "a2e0954347e1c0ebb5fffc20da2d003f380f715c"),
}
RESULT_NAME = "baseline-history.json"


def get_defaults(cache):
    tree = ast.parse((cache / "paper-model-wrapper.py").read_text(encoding="utf-8"))
    wrapper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_IForest")
    names = [argument.arg for argument in wrapper.args.args][-len(wrapper.args.defaults):]
    defaults = dict(zip(names, (ast.literal_eval(v) for v in wrapper.args.defaults)))
    table = ast.parse((cache / "paper-hp-list.py").read_text(encoding="utf-8"))
    selected = next(node.value for node in table.body if isinstance(node, ast.Assign)
                    and any(isinstance(key, ast.Name) and key.id == "Optimal_Uni_algo_HP_dict"
                            for key in node.targets))
    hyperparameters = next(ast.literal_eval(v) for k, v in zip(selected.keys, selected.values)
                           if isinstance(k, ast.Constant) and k.value == "IForest")
    defaults.update(hyperparameters)
    constructor = next(n for n in ast.walk(wrapper) if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Name) and n.func.id == "IForest")
    defaults["sub"] = ast.literal_eval(next(kw.value for kw in constructor.keywords if kw.arg == "sub"))
    return {key: defaults[key] for key in ("periodicity", "sub", "n_estimators", "max_features", "n_jobs")}


def source_metadata(cache):
    files = {}
    for name, (ref, relative, expected) in FILES.items():
        raw = (cache / name).read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if blob != expected:
            raise ValueError(f"官方 Git 对象不一致 · {name}")
        files[name] = {"sha256": digest(raw),
                       "git_blob": blob,
                       "url": f"https://github.com/TheDatumOrg/TSB-AD/blob/{ref}/{relative}"}
    return {"commit": COMMIT, "implementation_commit": PRE_NORMALIZATION,
            "normalization_note": "Use the archived pointwise implementation before per-row normalization. "
                                  "At the table upload commit, per-row z-score on one column collapses every sample.",
            "files": files, "parameters": get_defaults(cache)}


def evaluate_historical(manifest, parameters):
    from TSB_AD.utils.slidingWindows import find_length_rank
    from sklearn.preprocessing import MinMaxScaler

    loader = importlib.util.spec_from_file_location(
        "TSB_AD.models._agentos_paper_iforest", benchmark.CACHE / "pre-norm-iforest.py")
    historical_module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(historical_module)
    options = {key: val for key, val in parameters.items() if key != "periodicity"}

    data_path = benchmark.CACHE / manifest["sources"]["TSB-AD-U data"]["path"]
    rows, errors = [], []
    names = manifest["tsb"]["eval"]
    with zipfile.ZipFile(data_path) as archive:
        for index, name in enumerate(names, 1):
            try:
                values, labels, prefix = tsb.load_series(archive, name)
                window = find_length_rank(values, rank=1)
                start = time.perf_counter()
                model = historical_module.IForest(slidingWindow=find_length_rank(values, rank=parameters["periodicity"]),
                                                  **options)
                with redirect_stdout(io.StringIO()):
                    model.fit(values.reshape(-1, 1))
                scores = MinMaxScaler(feature_range=(0, 1)).fit_transform(
                    model.decision_scores_.reshape(-1, 1)).ravel()
                runtime = time.perf_counter() - start
                score = tsb.vus_pr(labels, scores, window)
                if not math.isfinite(score):
                    raise ValueError("IForest 未给出有限分数")
                rows.append({"series": name, "tool": tsb.BASELINE, "vus_pr": score, "length": len(values),
                             "train_prefix": prefix, "window": int(window), "detection_s": runtime})
            except Exception as exc:
                errors.append({"series": name, "tool": tsb.BASELINE, "error": str(exc)})
            if index % 50 == 0:
                print(f"Historical baseline {index}/{len(names)}", flush=True)
    return rows, errors


def reconciled(report, baseline_rows, errors, source):
    original = report["tsb"]["baseline"]
    if not baseline_rows:
        raise ValueError("追溯基线没有可用分数")
    reproduced = mean(row["vus_pr"] for row in baseline_rows)
    diff = abs(reproduced - original["reference"])
    passed = (len(baseline_rows) == 350 and diff <= original["tolerance"] and not errors)
    reconciliation = {"source": source, "first_run": original, "count": len(baseline_rows),
                      "reproduced": reproduced, "delta": diff, "pass": passed, "errors": errors}
    if passed:
        tsb_report = report["tsb"]
        tsb_report["baseline"] = {**original, "reproduced": reproduced, "delta": diff,
                                  "pass": True, "count": len(baseline_rows), "historical_source": source}
        tsb_report["detail"] = [row for row in tsb_report["detail"] if row["tool"] != tsb.BASELINE] + baseline_rows
        tsb_report["rows"] = benchmark.rankings(tsb_report["rows"])
        tsb_report["baseline_reconciled_at"] = timestamp()
    return report, reconciliation


def main():
    root = benchmark.RESULTS
    score_path = root / "leaderboard.json"
    report = json.loads(score_path.read_text(encoding="utf-8"))
    if report["tsb"]["baseline"]["pass"] or (root / RESULT_NAME).exists():
        raise ValueError("已有通过记录或唯一追溯批次结果")
    source = source_metadata(benchmark.CACHE)
    manifest = benchmark.prepare()
    freeze = json.loads((root / "freeze.json").read_text(encoding="utf-8"))
    if (report["freeze"] != freeze or digest((ROOT / "tsb.py").read_bytes()) != freeze["scorer_sha256"]):
        raise ValueError("冻结版本或评分器已改变")
    import csv

    with (benchmark.CACHE / "paper-eval-reference.csv").open(encoding="utf-8-sig", newline="") as stream:
        reference = {row["file"]: float(row["IForest"]) for row in csv.DictReader(stream)}
    if set(reference) != set(manifest["tsb"]["eval"]) or not math.isclose(
            mean(reference.values()), report["tsb"]["baseline"]["reference"], abs_tol=1e-12):
        raise ValueError("历史参考表与已冻结的公开样本或基线值不同")
    original = (root / "leaderboard-first-pass.json")
    with original.open("xb") as stream:
        stream.write(score_path.read_bytes())
    write_json(root / "baseline-history-source.json", source)
    rows, errors = evaluate_historical(manifest, source["parameters"])
    revised, result = reconciled(report, rows, errors, source)
    write_json(root / RESULT_NAME, result)
    if result["pass"]:
        candidate = {"tsb": [r for r in revised["tsb"]["rows"] if r["origin"] == "local"]}
        write_json(root / "leaderboard.json", revised)
        print(json.dumps(candidate, ensure_ascii=False))
    print(canonical(result).decode())
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

