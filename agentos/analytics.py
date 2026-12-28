"""Deterministic evidence and KPI computation for the two scenario contracts."""
import csv
import gzip
from heapq import nsmallest
import io
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

DATA = Path(__file__).with_name("data")
ORDER_FIELDS = (
    "order_id", "order_status", "order_purchase_timestamp",
    "order_delivered_carrier_date", "order_delivered_customer_date",
    "order_estimated_delivery_date",
)
SCENARIOS = {
    "fulfillment": {"title": "供应链 · 订单履约", "source": "Olist · CC BY-NC-SA 4.0",
                    "url": "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
                    "fields": ORDER_FIELDS},
    "anomaly": {"title": "运维 · CPU 异常检测", "source": "Numenta NAB · MIT",
                "url": "https://github.com/numenta/NAB",
                "fields": ("timestamp", "value")},
}


def read_csv(stream, required):
    reader = csv.DictReader(stream)
    missing = set(required).difference(reader.fieldnames or [])
    if missing:
        raise ValueError("缺少列 " + ", ".join(sorted(missing)))
    if len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError("CSV 存在重复列名")
    rows, rejected, missing_counts = [], 0, Counter()
    for row in reader:
        if None in row or any(row[k] is None for k in required):
            rejected += 1
            continue
        clean = {k: row[k].strip() for k in required}
        missing_counts.update(k for k in required if not clean[k])
        rows.append(clean)
    return rows, rejected, dict.fromkeys(required, 0) | missing_counts


def metric(key, label, value, unit, formula, n=None, d=None):
    return dict(id=key, label=label, value=value, unit=unit, formula=formula,
                numerator=n, denominator=d)


def ratio(n, d):
    return round(100 * n / d, 2) if d else None


def knowledge(key, title, rule, evidence, action):
    return dict(id=key, title=title, rule=rule, evidence=evidence, action=action)


def date(text):
    return datetime.fromisoformat(text) if text else None


class FulfillmentStats:
    """Accumulate the order KPI sufficient statistics over disjoint batches."""

    def __init__(self, counts=None):
        self.counts = counts
        self.status = Counter()
        self.month = defaultdict(lambda: [0, 0])
        self.issues = Counter()
        self.delivered = self.late = self.carrier_eligible = self.carrier_late = 0
        self.days, self.cases = [], []

    def add(self, rows):
        for row in rows:
            key = row["order_id"]
            if not key or self.counts is not None and self.counts[key] != 1:
                self.issues["缺少订单 ID 或同 ID 多行"] += 1
                continue
            state = row["order_status"].lower()
            self.status[state or "空状态"] += 1
            if state != "delivered":
                continue
            self.delivered += 1
            try:
                purchase = date(row["order_purchase_timestamp"])
                actual = date(row["order_delivered_customer_date"])
                promise = date(row["order_estimated_delivery_date"])
                valid = purchase and actual and promise and purchase <= actual and purchase <= promise
            except (ValueError, TypeError):
                valid = False
            if not valid:
                self.issues["已送达订单日期缺失或顺序异常"] += 1
                continue
            self.days.append((actual.date() - purchase.date()).days)
            after = actual.date() > promise.date()
            self.late += after
            handoff_after_promise = False
            bucket = self.month[purchase.strftime("%Y-%m")]
            bucket[0] += 1
            bucket[1] += after
            try:
                carrier = date(row["order_delivered_carrier_date"])
                if carrier and purchase <= carrier <= actual:
                    self.carrier_eligible += 1
                    handoff_after_promise = carrier.date() > promise.date()
                    self.carrier_late += handoff_after_promise
                else:
                    self.issues["可评估订单的交接时间缺失或顺序异常"] += 1
            except (ValueError, TypeError):
                self.issues["可评估订单的交接时间缺失或顺序异常"] += 1
            if after:
                overdue_days = (actual.date() - promise.date()).days
                self.cases.append((handoff_after_promise, overdue_days, key, actual.date(), promise.date()))

    def report(self):
        status = self.status
        month = self.month
        issues = self.issues
        delivered = self.delivered
        late = self.late
        carrier_eligible = self.carrier_eligible
        carrier_late = self.carrier_late
        days = self.days
        cases = self.cases
        eligible = len(days)
        median_days = median(days) if days else None
        metrics = [
            metric("late_rate", "送达逾期率", ratio(late, eligible), "%", "实际送达日 > 承诺送达日的订单 ÷ 可评估的已送达订单", late, eligible),
            metric("coverage", "已送达口径覆盖率", ratio(eligible, delivered), "%", "可评估的已送达订单 ÷ 唯一 ID 的已送达订单", eligible, delivered),
            metric("lead_time", "履约时长中位数", median_days, "天", "实际送达日与购买日相减，再取中位数", d=eligible),
            metric("late_handoff", "交接时已逾期率", ratio(carrier_late, carrier_eligible), "%", "交承运商日期晚于承诺日的订单 ÷ 有有效交接日期的可评估订单", carrier_late, carrier_eligible),
        ]
        cards = [
            knowledge("K1", "以自然日判断履约逾期", "比较送达日与承诺日。同一天送达记为准时。",
                      f"唯一已送达 {delivered:,} 单，符合日期口径 {eligible:,} 单，其中逾期 {late:,} 单。",
                      "按购买月复盘逾期率，报告每月分母。"),
            knowledge("K2", "用交接时点定位优先排查环节", "交承运商时已过承诺日的订单可优先核对交接前记录。",
                      f"{carrier_eligible:,} 单有有效交接日期，其中 {carrier_late:,} 单交接时已过承诺日。",
                      "核对审批、备货和交接日志后再判责。"),
            knowledge("K3", "显式保留口径外订单", "取消、未送达、重复 ID 和日期无效记录单独计数。",
                      f"所有状态合计 {sum(status.values()):,} 个唯一订单，已送达中 {delivered-eligible:,} 单日期未通过。",
                      "作为覆盖率检查项。实时预警还需在途状态快照。"),
        ]
        trend = [{"x": key, "y": ratio(v[1], v[0]), "n": v[1], "d": v[0]}
                 for key, v in sorted(month.items())]
        evaluation = {"title": "口径对账", "rows": [{"label": "已送达 = 可评估 + 日期口径外",
                       "value": f"{delivered} = {eligible} + {delivered-eligible}"},
                      {"label": "可评估 = 逾期 + 准时", "value": f"{eligible} = {late} + {eligible-late}"}]}
        priority = nsmallest(12, cases, key=lambda case: (-case[0], -case[1], case[2]))
        queue = {"title": "优先复核的逾期订单", "total": late, "rows": [
            {"label": key, "value": f"逾期 {days} 天 · 承诺 {promise} · 送达 {actual} · "
                                   + ("核对交接前记录" if before else "核对完整履约链路")}
            for before, days, key, actual, promise in priority
        ]}
        return metrics, cards, trend, "按购买月的送达逾期率（%）", evaluation, dict(issues), dict(status), queue


def fulfillment(rows):
    stats = FulfillmentStats(Counter(row["order_id"] for row in rows))
    stats.add(rows)
    return stats.report()


def anomaly(rows, windows=None):
    issues = Counter()
    points = []
    for row in rows:
        try:
            t = date(row["timestamp"])
            v = float(row["value"])
            if t is None or t.tzinfo is not None or not math.isfinite(v) or not 0 <= v <= 100:
                raise ValueError
            points.append((t, v))
        except (ValueError, TypeError):
            issues["无效时间或 CPU 不在 0–100"] += 1
    counts = Counter(t for t, _ in points)
    issues["重复时间戳"] = sum(n for n in counts.values() if n > 1)
    points = sorted((t, v) for t, v in points if counts[t] == 1)
    if len(points) < 20:
        raise ValueError("异常场景至少需要 20 个有效且唯一的 CPU 采样点")
    split = int(len(points) * .6)
    train = [v for _, v in points[:split]]
    center = median(train)
    mad = median(abs(v - center) for v in train)
    threshold = max(3.0, 4 * 1.4826 * mad)
    test = points[split:]
    flags = [t for t, v in test if abs(v - center) > threshold]
    baseline = [t for t, v in test if v >= 80]
    metrics = [
        metric("alert_rate", "异常点占比", ratio(len(flags), len(test)), "%", "检测触发点数 ÷ 测试采样点数", len(flags), len(test)),
        metric("baseline_rate", "固定阈值告警占比", ratio(len(baseline), len(test)), "%", "CPU ≥ 80% 的点数 ÷ 测试采样点数", len(baseline), len(test)),
        metric("center", "训练期 CPU 中位数", round(center, 2), "%", "按时间排序，前 60% 样本 CPU 中位数", d=split),
        metric("band", "稳健偏差阈值", round(threshold, 2), "pp", "max(3, 4 × 1.4826 × MAD)", d=split),
    ]
    gaps = sum((b[0] - a[0]).total_seconds() != 300 for a, b in zip(points, points[1:]))
    issues["偏离 5 分钟的采样间隔"] = gaps
    cards = [
        knowledge("K1", "CPU 异常可来自向上或向下偏离", "使用训练期中位数及 MAD 界定双侧偏离。",
                  f"中心 {center:.2f}%，偏差门限 {threshold:.2f} pp，测试期触发 {len(flags)} 个点。",
                  "先检查部署、扩缩容和流量变化，再判断是否需要升级。"),
        knowledge("K2", "高利用率阈值是对照基线", "固定阈值只捕捉 CPU ≥ 80% 的采样。",
                  f"同一测试分区触发 {len(baseline)} 个点。", "联合比较窗口召回和窗口外告警。"),
        knowledge("K3", "缺采样会改变告警解释", "采样间隔偏离 5 分钟时单独记录。",
                  f"共有 {gaps} 处间隔偏离。", "检查采集链路。结合工单与多指标排查根因。"),
    ]
    evaluation = {"title": "按时间留出评估", "rows": [
        {"label": "训练 / 测试采样", "value": f"{split} / {len(test)}"},
        {"label": "测试起点", "value": str(test[0][0])}]}
    if windows is not None:
        labels = [(date(a), date(b)) for a, b in windows]
        usable = [(a, b) for a, b in labels if test[0][0] <= a <= b <= test[-1][0]]
        for name, alerts in [("稳健偏差", flags), ("固定阈值", baseline)]:
            hits = sum(any(a <= t <= b for t in alerts) for a, b in usable)
            outside = sum(not any(a <= t <= b for a, b in labels) for t in alerts)
            evaluation["rows"].append({"label": name, "value": f"命中 {hits}/{len(usable)} 个完整测试窗口，窗口外告警点 {outside}"})
        evaluation["rows"].append({"label": "评估口径", "value": "简单窗口命中，独立于官方 NAB 记分。跨界窗口不计召回。"})
    else:
        evaluation["rows"].append({"label": "标签", "value": "导入数据无标签，窗口召回不可计算。"})
    flag_set = set(flags)
    # Preserve alert peaks while bounding chart output.
    stride = math.ceil(len(points) / 180)
    trend = []
    for idx in range(0, len(points), stride):
        block = points[idx:idx + stride]
        t, v = max(block, key=lambda kv: (kv[0] in flag_set, abs(kv[1] - center)))
        trend.append({"x": str(t), "y": round(v, 2), "flag": t in flag_set})
    queue = {"title": "优先复核的 CPU 告警", "total": len(flags), "rows": [
        {"label": str(t), "value": f"CPU {v:.2f}% · 偏离训练期中位数 {v-center:+.2f} pp · 核对变更与流量"}
        for t, v in sorted(((t, v) for t, v in test if t in flag_set),
                           key=lambda point: -abs(point[1] - center))[:12]
    ]}
    return metrics, cards, trend, "CPU 利用率（%） · 分桶保留偏差峰值", evaluation, dict(issues), {}, queue


def analyze(scenario, csv_text=None):
    import json
    from hashlib import sha256

    meta = SCENARIOS[scenario]
    file = DATA / ("orders.csv.gz" if scenario == "fulfillment" else "cpu.csv")
    payload = csv_text.encode("utf-8") if csv_text is not None else file.read_bytes()
    if csv_text is None and scenario == "fulfillment":
        payload = gzip.decompress(payload)
    with io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", newline="") as stream:
        rows, malformed, missing = read_csv(stream, meta["fields"])
    if not rows:
        raise ValueError("没有可处理的数据行")
    windows = (json.loads((DATA / "windows.json").read_text(encoding="utf-8"))
               if csv_text is None and scenario == "anomaly" else None)
    values = fulfillment(rows) if scenario == "fulfillment" else anomaly(rows, windows)
    metrics, cards, trend, chart, evaluation, issues, status, queue = values
    return dict(scenario=scenario, title=meta["title"],
                source=meta["source"] if csv_text is None else "本地 CSV",
                url=meta["url"] if csv_text is None else None,
                profile=dict(rows=len(rows) + malformed, malformed=malformed, missing=missing,
                             issues=issues, status=status, sha256=sha256(payload).hexdigest()),
                metrics=metrics, knowledge=cards, trend=trend, chart=chart, evaluation=evaluation, queue=queue)

