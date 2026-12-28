"""TSB-AD-U evaluator with frozen inputs and the upstream VUS-PR definition."""
import csv
import io
import json
import math
import re
import sys
import time
import zipfile
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from benchmark_fetch import CACHE
from workflow import canonical, digest

BENCHMARK = "TSB-AD-U Eval-350"
BASELINE = "IForest"
METHODS = {"mad": "AgentOS · 训练集稳健偏差", "rolling_mad": "AgentOS · 滚动稳健偏差"}
THRESHOLDS = 250


@lru_cache(maxsize=1)
def upstream():
    lock = json.loads((CACHE / "sources.json").read_text(encoding="utf-8"))
    root = CACHE / "upstream"
    root.mkdir(exist_ok=True)
    path = CACHE / lock["TSB-AD code"]["path"]
    if digest(path.read_bytes()) != lock["TSB-AD code"]["sha256"]:
        raise ValueError("TSB-AD 上游代码哈希不一致")
    with zipfile.ZipFile(path) as archive:
        folder = archive.namelist()[0].split("/")[0]
        # Only code and manifests used by the protocol are materialized.
        for member in archive.infolist():
            relative = Path(member.filename)
            if (relative.is_absolute() or ".." in relative.parts or member.is_dir()
                    or not member.filename.startswith(folder + "/")):
                continue
            if member.filename.endswith((".py", ".csv")):
                target = root / relative
                content = archive.read(member)
                if not target.is_file() or target.read_bytes() != content:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
    checkout = root / folder
    sys.path.insert(0, str(checkout))
    if (CACHE / "deps").exists():
        sys.path.insert(0, str(CACHE / "deps"))
    return checkout


def verify_inputs():
    sources = json.loads((CACHE / "sources.json").read_text(encoding="utf-8"))
    for key, artifact in sources.items():
        if key.startswith("TSB-AD") or key.startswith("NAB"):
            if digest((CACHE / artifact["path"]).read_bytes()) != artifact["sha256"]:
                raise ValueError(f"基准下载文件哈希不一致 · {key}")
    return sources


def file_list(kind):
    directory = upstream() / "Datasets" / "File_List"
    path = directory / ("TSB-AD-U-Eva.csv" if kind == "eval" else "TSB-AD-U-Tuning.csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        names = [row["file_name"] for row in csv.DictReader(stream)]
    if len(names) != (350 if kind == "eval" else 48) or len(set(names)) != len(names):
        raise ValueError(f"官方 {kind} 清单数量异常")
    return names


def source_group(name):
    # The group is the originating dataset, not the application class or anomaly index.
    return name.split("_", 2)[1]


def splits():
    training, validation = [], []
    names = file_list("tuning")
    groups = sorted({source_group(name) for name in names}, key=lambda group: digest(group.encode()))
    selected = set()
    count = 0
    for group in groups:
        members = [name for name in names if source_group(name) == group]
        if count >= round(len(names) * .25):
            break
        count += len(members)
        selected.add(group)
    for name in names:
        (validation if source_group(name) in selected else training).append(name)
    evaluation = file_list("eval")
    if not training or not validation or set(evaluation).intersection(names):
        raise ValueError("官方清单或开发分区重叠")
    return {"build": training, "validation": validation, "eval": evaluation}


def load_series(archive, name):
    frame = pd.read_csv(io.BytesIO(archive.read("TSB-AD-U/" + name))).dropna()
    label = frame["Label"].to_numpy(dtype=int)
    signal = frame.drop(columns=["Label"]).to_numpy(dtype=float)
    if signal.ndim != 2 or signal.shape[1] != 1 or len(label) != len(signal):
        raise ValueError("官方单变量格式或长度不符")
    if not np.isfinite(signal).all() or set(np.unique(label)) != {0, 1}:
        raise ValueError("样本或二元标签无效")
    # Consistent with Run_Detector_U.py. The suffix indicating anomaly location is discarded.
    index = int(re.search(r"_tr_(\d+)_1st_", name).group(1))
    if index <= 0:
        raise ValueError("官方训练前缀无效")
    return signal[:, 0], label, min(index, len(signal))


def local_scores(values, train_length, method):
    # The official batch adapter z-normalizes each series, then uses only its declared training
    # prefix for the initial fit. Causal replay uses raw values without this batch transform.
    scale = values.std()
    scaled = (values - values.mean()) / (scale or 1)
    training = scaled[:train_length]
    center = np.median(training)
    spread = np.median(np.abs(training - center))
    # Convert the CPU reference floor into the normalized coordinate system.
    floor = 3.0 / (scale or 1)
    scores = np.abs(scaled - center) / max(floor, 4 * 1.4826 * spread)
    if method == "mad":
        return scores
    # Same trailing 120 inputs and 20-point minimum as the Studio runtime.
    for width in range(20, min(120, len(scaled))):
        previous = scaled[:width]
        center = np.median(previous)
        scores[width] = abs(scaled[width] - center) / max(floor, 4 * 1.4826 * np.median(abs(previous - center)))
    if len(scaled) > 120:
        windows = np.lib.stride_tricks.sliding_window_view(scaled, 120)[:-1]
        for head in range(0, len(windows), 12000):
            history = windows[head:head + 12000]
            centers = np.median(history, axis=1)
            spreads = np.median(np.abs(history - centers[:, None]), axis=1)
            current = scaled[120 + head:120 + head + len(history)]
            scores[120 + head:120 + head + len(history)] = (
                np.abs(current - centers) / np.maximum(floor, 4 * 1.4826 * spreads))
    return scores


def official_iforest(values):
    from TSB_AD.models.IForest import IForest
    from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict

    model = IForest(slidingWindow=100, max_features=1, n_jobs=1, **Optimal_Uni_algo_HP_dict["IForest"])
    model.fit(values.reshape(-1, 1))
    return model.decision_scores_.ravel()


def vus_pr(labels, scores, window, *, reference=False):
    """Use upstream range construction and threshold semantics, with an exact rank reduction."""
    from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve

    if len(scores) != len(labels) or not np.isfinite(scores).all():
        raise ValueError("检测器没有提供逐点有限分数")
    if reference:
        return float(generate_curve(labels, scores, window, "opt", THRESHOLDS)[-1])
    grader = basic_metricor()
    anomalies = grader.range_convers_new(labels)
    max_ranges = grader.new_sequence(labels, anomalies, window)
    support = np.concatenate([np.arange(a, b + 1) for a, b in max_ranges])
    observed = scores[support]
    sorted_scores = np.sort(scores)
    cutoffs = sorted_scores[::-1][np.linspace(0, len(scores) - 1, THRESHOLDS).astype(int)]
    population = len(scores) - np.searchsorted(sorted_scores, cutoffs, side="left")
    first_hit = np.searchsorted(-cutoffs, -observed)
    positive = int(labels.sum())
    original_weights = labels[support]
    hit_original = np.cumsum(np.bincount(first_hit, weights=original_weights, minlength=THRESHOLDS + 1))[:-1]
    areas = []
    for width in range(window + 1):
        expanded = grader.sequencing(labels, anomalies, width)
        events = grader.new_sequence(expanded, anomalies, width)
        maxima = np.array([scores[a:b + 1].max() for a, b in events])
        exists = (cutoffs[:, None] <= maxima[None, :]).mean(axis=1)
        weighted_hits = np.cumsum(np.bincount(first_hit, weights=expanded[support], minlength=THRESHOLDS + 1))[:-1]
        positives = (2 * positive + weighted_hits - hit_original) / 2
        recall = np.minimum(weighted_hits / positives, 1) * exists
        areas.append(np.dot(np.diff(recall, prepend=0), weighted_hits / population))
    return float(mean(areas))


def published_rows():
    path = upstream() / "benchmark_exp" / "benchmark_eval_results" / "uni_mergedTable_VUS-PR.csv"
    frame = pd.read_csv(path)
    if list(frame.file) != file_list("eval"):
        if set(frame.file) != set(file_list("eval")) or len(frame) != 350:
            raise ValueError("官方参考表与 Eval 清单不一致")
    methods = list(frame.columns[1:frame.columns.get_loc("ts_len")])
    urls = {"original": "https://thedatumorg.github.io/TSB-AD/static/leaderboard/TSB-AD-U.html"}
    rows = [{"method": method, "score": float(frame[method].mean()),
             "coverage": int(frame[method].notna().sum()), "total": len(frame), "origin": "official",
             "source": urls["original"]} for method in methods]
    return rows, dict(zip(frame.file, frame[BASELINE]))


def check_equivalence(data, validation):
    from TSB_AD.utils.slidingWindows import find_length_rank

    samples = []
    with zipfile.ZipFile(data) as archive:
        # Use the smallest validation arrays to exercise the reference without touching Eval.
        names = sorted(validation, key=lambda name: archive.getinfo("TSB-AD-U/" + name).file_size)[:3]
        for name in names:
            values, labels, train = load_series(archive, name)
            window = find_length_rank(values, rank=1)
            for method in ("mad", "rolling_mad"):
                scores = local_scores(values, train, method)
                direct = vus_pr(labels, scores, window, reference=True)
                accelerated = vus_pr(labels, scores, window)
                delta = abs(direct - accelerated)
                if not math.isfinite(delta) or delta > 1e-10:
                    raise ValueError(f"VUS-PR 参考实现校验失败 · {method} · {delta}")
                samples.append({"series": name, "method": method, "reference": direct, "delta": delta})
    return samples

