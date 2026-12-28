"""Pre-built SOTA Method Skill Library and realistic messy demo datasets for AgentOS."""
from __future__ import annotations

from datetime import date, timedelta
import io
import math
import random
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.inspection import permutation_importance


SKILL_CATALOG: list[dict[str, Any]] = [
    {
        "id": "relational_semantic_join",
        "name": "多表关系语义层与防膨胀聚合器",
        "category": "语义层",
        "algorithm": "Anti-Fanout Relational Join + Haversine Geo",
        "paper_ref": "RelBench / RelArena 多表关系建模规范",
        "badge": "多表 SOTA",
        "description": "校验多表主外键粒度，先对 1:N 明细表（商品行/支付/百万级邮编坐标）预聚合再连接，杜绝 GMV 重复计算并提取跨州物流距离。",
        "applicable_tasks": ["olist_fulfillment"],
        "inputs": ["9_relational_tables"],
        "outputs": ["order_grain_dataset", "geo_distance_km", "anti_fanout_audit"],
        "complexity": "O(N log N) 确定性",
    },
    {
        "id": "pii_privacy_sanitizer",
        "name": "PII 隐私扫描与商业敏感脱敏守卫",
        "category": "隐私合规",
        "algorithm": "Schema PII Drop + Regex Free-Text Redaction",
        "paper_ref": "《个人信息保护法》最小必要原则",
        "badge": "零泄露",
        "description": "自动识别并剥离客户唯一 ID、精细经纬度等直接/间接标识字段，并对评论自由文本中的邮箱/电话/链接执行正则脱敏。",
        "applicable_tasks": ["olist_fulfillment", "stockout_warning", "equipment_pdm"],
        "inputs": ["raw_tables", "free_text_columns"],
        "outputs": ["sanitized_df", "pii_audit_report"],
        "complexity": "O(N) 确定性",
    },
    {
        "id": "nlp_review_topic_miner",
        "name": "客户差评 TF-IDF 主题聚类与体验归因",
        "category": "NLP 归因",
        "algorithm": "TF-IDF Vectorizer + Complaint Topic Mining",
        "paper_ref": "Salton & Buckley / 电商 VOC 文本挖掘",
        "badge": "文本 NLP",
        "description": "从历史低分逾期订单的脱敏评论中抽取高频投诉主题，与物流延迟率做关联对照，严格区分“关联线索”与“因果结论”。",
        "applicable_tasks": ["olist_fulfillment"],
        "inputs": ["review_comment", "review_score", "late_delivery"],
        "outputs": ["top_complaint_terms", "voc_correlation"],
        "complexity": "O(N · V)",
    },
    {
        "id": "sla_policy_rule_engine",
        "name": "SLA 审批边界与分级处置策略引擎",
        "category": "策略审批",
        "algorithm": "4-Layer Evidence Policy + Approval Gate",
        "paper_ref": "企业级 Human-in-the-Loop 决策边界规范",
        "badge": "可控执行",
        "description": "强制将专家输出拆分为观测事实/关联线索/建议动作，对高金额改派、赔付等高影响操作锁定人工审批并留存审计回执。",
        "applicable_tasks": ["olist_fulfillment", "stockout_warning"],
        "inputs": ["risk_prob", "order_value", "evidence"],
        "outputs": ["tiered_action", "approval_required"],
        "complexity": "O(1) 确定性",
    },
    {
        "id": "ewma_holt_forecast",
        "name": "Holt 双指数平滑需求与趋势预测",
        "category": "时序预测",
        "algorithm": "Holt-Winters / EWMA Trend",
        "paper_ref": "Holt (1957) / Hyndman & Athanasopoulos (FPP3)",
        "badge": "时序 SOTA",
        "description": "对每个业务实体按时间滚动估计短期需求水平、趋势斜率与波动率，输出动态消耗速率与覆盖天数。",
        "applicable_tasks": ["stockout_warning", "equipment_pdm", "generic_risk"],
        "inputs": ["entity_id", "date", "demand_or_signal"],
        "outputs": ["ewma_level", "trend_slope", "volatility_7d", "days_of_cover"],
        "complexity": "O(N) 毫秒级",
    },
    {
        "id": "isolation_forest_anomaly",
        "name": "Isolation Forest 多维异常感知",
        "category": "异常检测",
        "algorithm": "Isolation Forest (scikit-learn)",
        "paper_ref": "Liu et al., ICDM 2008",
        "badge": "无监督 SOTA",
        "description": "在多维数值特征空间构建随机孤立树，同时捕捉销量突增、退货异动、交期拉长或传感器复合异常。",
        "applicable_tasks": ["stockout_warning", "equipment_pdm", "generic_risk"],
        "inputs": ["numeric_features"],
        "outputs": ["anomaly_score", "is_outlier"],
        "complexity": "O(N log N)",
    },
    {
        "id": "gbdt_risk_ranker",
        "name": "HistGradientBoosting 风险排序模型",
        "category": "风险排序",
        "algorithm": "HistGradientBoostingClassifier",
        "paper_ref": "Ke et al., NeurIPS 2017 (LightGBM 架构)",
        "badge": "表格 SOTA",
        "description": "工业界表格数据首选梯度提升树，融合时序滞后、移动均值、类别编码与异常分输出未来窗口风险概率。",
        "applicable_tasks": ["stockout_warning", "equipment_pdm", "generic_risk"],
        "inputs": ["engineered_features", "target_label"],
        "outputs": ["risk_prob", "feature_importances"],
        "complexity": "O(N · K) 秒级",
    },
    {
        "id": "perm_feature_attribution",
        "name": "局部特征归因与证据生成器",
        "category": "可解释归因",
        "algorithm": "Permutation Importance + Robust Z-Attribution",
        "paper_ref": "Breiman (2001) / Local Deviation Attribution",
        "badge": "防幻觉证据",
        "description": "计算全局特征贡献度与单条记录相对历史基线的偏离度，为运行期子 Agent 提供 100% 可核验的定量证据。",
        "applicable_tasks": ["stockout_warning", "equipment_pdm", "generic_risk"],
        "inputs": ["fitted_ranker", "entity_row", "train_stats"],
        "outputs": ["top_drivers", "evidence_bullets"],
        "complexity": "O(N · F)",
    },
    {
        "id": "eoq_safety_stock",
        "name": "安全库存与智能补货优化器 (ROP/EOQ)",
        "category": "运筹优化",
        "algorithm": "Service-Level ROP + Expected Stockout Loss",
        "paper_ref": "Silver, Pyke & Thomas (Inventory Management)",
        "badge": "运筹决策",
        "description": "结合服务水平 Z 值、需求标准差与供应商提前期，精准计算再订货点 (ROP)、建议补货量与预计挽回损失金额。",
        "applicable_tasks": ["stockout_warning"],
        "inputs": ["ewma_level", "volatility_7d", "lead_time_days", "on_hand", "price", "unit_cost"],
        "outputs": ["reorder_point", "recommended_qty", "estimated_saved_cny"],
        "complexity": "O(N) 确定性",
    },
    {
        "id": "psi_drift_guard",
        "name": "PSI / KS 数据漂移与合规熔断守卫",
        "category": "合规监测",
        "algorithm": "Population Stability Index + 2-Sample KS Test",
        "paper_ref": "Siddiqi (Credit Risk Scorecards) / Kolmogorov-Smirnov",
        "badge": "生产风控",
        "description": "对比留出/线上批次与开发集的特征分布漂移 (PSI) 及缺失率，超阈值自动熔断告警并转人工复核。",
        "applicable_tasks": ["stockout_warning", "equipment_pdm", "generic_risk"],
        "inputs": ["train_df", "eval_df", "numeric_cols"],
        "outputs": ["max_psi", "ks_pvalues", "drift_status", "missing_rate"],
        "complexity": "O(N · F)",
    },
]

SKILL_BY_ID = {item["id"]: item for item in SKILL_CATALOG}


DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "olist_9tables": {
        "id": "olist_9tables",
        "name": "Olist 电商 9 表（公开基准）",
        "badge": "真实公开基准",
        "tagline": "巴西真实电商 9 张关联表 · 9.6 万订单",
        "default_brief": (
            "基于 Olist 9 张电商关联表，在下单时点预测高逾期风险订单与送达天数，"
            "结合卖家历史逾期率与差评主题输出分级处置建议，高金额订单转人工审批。"
        ),
        "task_type": "olist_fulfillment",
        "horizon": 0,
        "top_k": 8,
        "multi_table": True,
    },
    "retail_supply_chain": {
        "id": "retail_supply_chain",
        "name": "零售供应链 · SKU 断货预警",
        "badge": "合成时序",
        "tagline": "门店日度销售与库存快照",
        "default_brief": (
            "提前 3 天预警高断货风险 SKU，每天输出 Top 6 重点复核清单，"
            "给出断货诱因、安全库存建议补货量与预计挽回毛利。"
        ),
        "task_type": "stockout_warning",
        "horizon": 3,
        "top_k": 6,
        "target_col": "on_hand",
        "target_event": "zero",
        "entity_cols": ["store_id", "sku_id"],
        "date_col": "record_date",
        "demand_col": "sales_qty",
    },
    "industrial_pdm": {
        "id": "industrial_pdm",
        "name": "智能制造 · CNC 设备维护",
        "badge": "工业场景",
        "tagline": "车间多传感器运行日志",
        "default_brief": (
            "提前 3 天识别高故障风险 CNC 设备，每天输出 Top 5 优先巡检清单，"
            "附异常传感器指标证据与建议检修动作。"
        ),
        "task_type": "equipment_pdm",
        "horizon": 3,
        "top_k": 5,
        "target_col": "fault_count",
        "target_event": "positive",
        "entity_cols": ["machine_id"],
        "date_col": "log_date",
        "demand_col": "vibration_mm_s",
    },
}


def generate_messy_demo_csv(preset_id: str = "retail_supply_chain", days: int = 64) -> str:
    """Generate realistic messy enterprise CSV (mixed dates, dirty headers, NaNs, dupes, outliers)."""
    rng = random.Random(202612 if preset_id == "retail_supply_chain" else 202699)
    buf = io.StringIO()

    if preset_id == "retail_supply_chain":
        # Deliberately include messy column names (spaces/hyphens) that Data Agent will clean.
        headers = [
            "store-id", "sku id", "sku_name", "category", "record date",
            "sales_qty", "on_hand", "promo_flag", "lead_time_days",
            "price", "unit_cost", "returns_qty", "traffic",
        ]
        skus = [
            ("S01", "SKU-101", "有机纯牛奶 1L", "生鲜乳品", 24.0, 14.5, 2),
            ("S01", "SKU-102", "低温酸奶 6连杯", "生鲜乳品", 29.0, 17.0, 2),
            ("S01", "SKU-103", "挂耳精品咖啡", "冲调饮品", 58.0, 31.0, 4),
            ("S01", "SKU-104", "无糖气泡水整箱", "冲调饮品", 46.0, 27.0, 3),
            ("S01", "SKU-105", "全麦吐司面包", "烘焙主食", 18.0, 9.5, 1),
            ("S01", "SKU-106", "特级初榨橄榄油", "粮油调味", 98.0, 58.0, 5),
            ("S01", "SKU-107", "原味每日坚果", "休闲零食", 79.0, 44.0, 4),
            ("S01", "SKU-108", "手撕牛肉干", "休闲零食", 49.0, 28.0, 3),
            ("S02", "SKU-101", "有机纯牛奶 1L", "生鲜乳品", 24.0, 14.5, 2),
            ("S02", "SKU-102", "低温酸奶 6连杯", "生鲜乳品", 29.0, 17.0, 3),
            ("S02", "SKU-103", "挂耳精品咖啡", "冲调饮品", 58.0, 31.0, 5),
            ("S02", "SKU-104", "无糖气泡水整箱", "冲调饮品", 46.0, 27.0, 3),
            ("S02", "SKU-105", "全麦吐司面包", "烘焙主食", 18.0, 9.5, 2),
            ("S02", "SKU-106", "特级初榨橄榄油", "粮油调味", 98.0, 58.0, 6),
            ("S02", "SKU-107", "原味每日坚果", "休闲零食", 79.0, 44.0, 4),
            ("S02", "SKU-108", "手撕牛肉干", "休闲零食", 49.0, 28.0, 3),
            ("S03", "SKU-101", "有机纯牛奶 1L", "生鲜乳品", 24.0, 14.5, 3),
            ("S03", "SKU-102", "低温酸奶 6连杯", "生鲜乳品", 29.0, 17.0, 2),
            ("S03", "SKU-103", "挂耳精品咖啡", "冲调饮品", 58.0, 31.0, 4),
            ("S03", "SKU-104", "无糖气泡水整箱", "冲调饮品", 46.0, 27.0, 4),
            ("S03", "SKU-105", "全麦吐司面包", "烘焙主食", 18.0, 9.5, 1),
            ("S03", "SKU-106", "特级初榨橄榄油", "粮油调味", 98.0, 58.0, 5),
            ("S03", "SKU-107", "原味每日坚果", "休闲零食", 79.0, 44.0, 4),
            ("S03", "SKU-108", "手撕牛肉干", "休闲零食", 49.0, 28.0, 3),
        ]
        lines = [",".join(headers)]
        start_day = date(2026, 9, 1)
        stock_state = {(s[0], s[1]): rng.randint(55, 130) for s in skus}
        pending_arrival: dict[tuple[str, str], list[tuple[int, int]]] = {(s[0], s[1]): [] for s in skus}

        for d in range(days):
            cur_date = start_day + timedelta(days=d)
            weekend = 1 if cur_date.weekday() >= 5 else 0
            for idx, (store, sku, name, cat, price, cost, base_lt) in enumerate(skus):
                key = (store, sku)
                # Receive arrived replenishments
                arrived = sum(q for arr_d, q in pending_arrival[key] if arr_d == d)
                pending_arrival[key] = [(arr_d, q) for arr_d, q in pending_arrival[key] if arr_d > d]
                stock = stock_state[key] + arrived

                promo = 1 if ((d + idx * 2) % 11 in (0, 1)) else 0
                lt_jitter = 2 if ((d + idx) % 19 == 0) else 0
                lead_time = base_lt + lt_jitter
                base_demand = 8 + (idx % 6) * 2.5 + weekend * 4.5 + promo * 9.5
                # Subtle demand wave so trend/EWMA & GBDT shine over naive low-stock rule
                wave = 3.5 * math.sin((d + idx * 3) / 5.0)
                demand = max(1, int(round(base_demand + wave + rng.gauss(0, 1.8))))
                sold = min(stock, demand)
                next_stock = max(0, stock - sold)
                # Naive replenishment triggers too late for fast-moving / promo items -> realistic stockouts
                if next_stock < 22 and not pending_arrival[key]:
                    pending_arrival[key].append((d + lead_time, int(base_demand * (lead_time + 4))))
                stock_state[key] = next_stock

                traffic = int(max(20, demand * 12 + promo * 90 + rng.randint(-15, 25)))
                returns = int(rng.random() < (0.14 if sold > 14 else 0.05))

                # Inject realistic enterprise dirtiness (~3-4% of rows)
                date_str = cur_date.strftime("%Y/%m/%d") if (d % 9 == 0 and idx % 3 == 0) else cur_date.isoformat()
                on_hand_str = "" if (d % 17 == 5 and idx == 4) else str(stock)
                sales_str = str(-sold) if (d % 23 == 7 and idx == 9) else str(sold)

                row = [
                    store, sku, name, cat, date_str,
                    sales_str, on_hand_str, str(promo), str(lead_time),
                    f"{price:.2f}", f"{cost:.2f}", str(returns), str(traffic),
                ]
                lines.append(",".join(row))
                # Occasional duplicate ERP export rows
                if d % 15 == 3 and idx in (2, 11):
                    lines.append(",".join(row))
        buf.write("\n".join(lines) + "\n")
        return buf.getvalue()

    # Industrial CNC predictive maintenance dataset
    headers = [
        "machine-id", "line_zone", "log date",
        "temperature_c", "vibration_mm_s", "spindle_load_pct",
        "runtime_hours", "oil_pressure_bar", "fault_count",
    ]
    zones = ["A区精加工", "B区重切", "C区装配"]
    lines = [",".join(headers)]
    start_day = date(2026, 9, 1)
    for d in range(days):
        cur_date = start_day + timedelta(days=d)
        for m in range(20):
            mid = f"CNC-{m + 1:02d}"
            zone = zones[m % 3]
            cycle = (d + m * 4) % (15 + m % 5)
            wear = max(0.0, (cycle - 8) / 6.0)
            temp = 52.0 + wear * 24.0 + rng.gauss(0, 1.8)
            vib = 1.6 + wear * 4.8 + rng.gauss(0, 0.25)
            load = 62.0 + wear * 26.0 + rng.gauss(0, 3.0)
            runtime = 14.0 + (m % 4) * 2.0 + rng.gauss(0, 0.8)
            pressure = max(1.2, 5.2 - wear * 1.9 + rng.gauss(0, 0.15))
            fault = 1 if (cycle >= 14 + (m % 5) - 1 and (vib > 5.0 or temp > 70.0)) else 0

            date_str = cur_date.strftime("%Y/%m/%d") if (d % 8 == 0 and m % 4 == 0) else cur_date.isoformat()
            temp_str = "" if (d % 16 == 4 and m == 3) else f"{temp:.2f}"
            vib_str = f"{-vib:.2f}" if (d % 21 == 6 and m == 7) else f"{vib:.2f}"
            row = [
                mid, zone, date_str,
                temp_str, vib_str, f"{load:.1f}", f"{runtime:.1f}", f"{pressure:.2f}", str(fault),
            ]
            lines.append(",".join(row))
            if d % 14 == 2 and m in (1, 10):
                lines.append(",".join(row))
    buf.write("\n".join(lines) + "\n")
    return buf.getvalue()


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 8) -> float:
    """Population Stability Index between train and holdout numeric arrays."""
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 10 or len(actual) < 10:
        return 0.0
    quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:
        return 0.0
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    exp_counts, _ = np.histogram(expected, bins=quantiles)
    act_counts, _ = np.histogram(actual, bins=quantiles)
    exp_pct = np.clip(exp_counts / max(1, len(expected)), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(1, len(actual)), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def run_ewma_holt_skill(df: pd.DataFrame, entity_col: str, date_col: str, signal_col: str,
                        stock_col: str | None = None, alpha: float = 0.35, beta: float = 0.15) -> pd.DataFrame:
    """Skill 1: Causal Holt / EWMA trend & volatility estimator per entity."""
    out = df.sort_values([entity_col, date_col]).copy()
    levels, trends, vols, covers = [], [], [], []

    for _, group in out.groupby(entity_col, sort=False):
        vals = group[signal_col].astype(float).to_numpy()
        stocks = group[stock_col].astype(float).to_numpy() if (stock_col and stock_col in group.columns) else None
        lvl = vals[0] if len(vals) else 0.0
        trd = 0.0
        hist: list[float] = []
        for idx, v in enumerate(vals):
            if idx == 0:
                lvl = v
                trd = 0.0
            else:
                prev_lvl = lvl
                lvl = alpha * v + (1 - alpha) * (lvl + trd)
                trd = beta * (lvl - prev_lvl) + (1 - beta) * trd
            hist.append(v)
            window = hist[-7:]
            vol = float(np.std(window)) if len(window) >= 2 else 0.0
            levels.append(round(float(lvl), 4))
            trends.append(round(float(trd), 4))
            vols.append(round(vol, 4))
            if stocks is not None:
                denom = max(0.5, float(lvl) + max(0.0, float(trd)))
                covers.append(round(float(stocks[idx]) / denom, 3))
            else:
                covers.append(0.0)

    out["sk_ewma_level"] = levels
    out["sk_trend_slope"] = trends
    out["sk_volatility_7d"] = vols
    if stock_col and stock_col in out.columns:
        out["sk_days_of_cover"] = covers
    return out


def fit_and_run_iforest_skill(train_df: pd.DataFrame, full_df: pd.DataFrame,
                              feature_cols: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Skill 2: Isolation Forest fitted strictly on train split, scored on all rows."""
    x_train = train_df[feature_cols].fillna(0.0).to_numpy(dtype=float)
    x_full = full_df[feature_cols].fillna(0.0).to_numpy(dtype=float)
    model = IsolationForest(n_estimators=80, contamination=0.08, random_state=42)
    model.fit(x_train)
    # Higher score = more anomalous
    raw_scores = -model.score_samples(x_full)
    min_s, max_s = float(np.min(raw_scores)), float(np.max(raw_scores))
    norm_scores = (raw_scores - min_s) / max(1e-9, max_s - min_s)
    out = full_df.copy()
    out["sk_anomaly_score"] = np.round(norm_scores, 4)
    artifact = {
        "n_estimators": 80,
        "contamination": 0.08,
        "feature_cols": feature_cols,
        "train_score_p90": round(float(np.quantile(-model.score_samples(x_train), 0.90)), 4),
    }
    if return_model:
        return out, artifact, model
    return out, artifact


def fit_and_run_gbdt_skill(train_df: pd.DataFrame, val_df: pd.DataFrame, full_df: pd.DataFrame,
                           feature_cols: list[str], label_col: str,
                           return_model: bool = False) -> tuple[Any, ...]:
    """Skill 3 & 4: HistGradientBoosting risk ranker + permutation importance attribution."""
    train_labeled = train_df[train_df[label_col].notna()].copy()
    val_labeled = val_df[val_df[label_col].notna()].copy()
    x_train = train_labeled[feature_cols].fillna(0.0).to_numpy(dtype=float)
    y_train = train_labeled[label_col].astype(int).to_numpy()

    model = HistGradientBoostingClassifier(
        max_depth=4,
        max_iter=80,
        learning_rate=0.08,
        min_samples_leaf=12,
        random_state=42,
    )
    model.fit(x_train, y_train)
    probs = model.predict_proba(full_df[feature_cols].fillna(0.0).to_numpy(dtype=float))[:, 1]
    out = full_df.copy()
    out["sk_risk_prob"] = np.round(probs, 4)

    # Global attribution on validation split (or train if val small)
    eval_src = val_labeled if len(val_labeled) >= 20 else train_labeled
    x_eval = eval_src[feature_cols].fillna(0.0).to_numpy(dtype=float)
    y_eval = eval_src[label_col].astype(int).to_numpy()
    perm = permutation_importance(model, x_eval, y_eval, n_repeats=5, random_state=42)
    importances = sorted(
        [{"feature": col, "importance": round(max(0.0, float(imp)), 4)}
         for col, imp in zip(feature_cols, perm.importances_mean)],
        key=lambda item: -item["importance"],
    )

    # Train stats for per-row z-score attribution
    train_stats = {}
    for col in feature_cols:
        series = train_df[col].astype(float)
        train_stats[col] = {
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std() or 1.0), 4),
        }

    artifact = {
        "max_depth": 4,
        "max_iter": 80,
        "train_rows": int(len(train_labeled)),
        "positive_rate": round(float(y_train.mean()), 4),
        "feature_cols": feature_cols,
        "top_importances": importances[:6],
        "train_stats": train_stats,
    }
    if return_model:
        return out, artifact, model
    return out, artifact


def run_eoq_safety_stock_skill(df: pd.DataFrame, service_z: float = 1.65) -> pd.DataFrame:
    """Skill 5: Operations research Reorder Point (ROP) & expected saved stockout loss."""
    out = df.copy()
    if not {"on_hand", "lead_time_days", "sk_ewma_level", "sk_volatility_7d"}.issubset(out.columns):
        return out
    demand = np.maximum(0.5, out["sk_ewma_level"].astype(float) + np.maximum(0.0, out["sk_trend_slope"].astype(float)))
    vol = out["sk_volatility_7d"].astype(float)
    lt = np.maximum(1.0, out["lead_time_days"].astype(float))
    on_hand = np.maximum(0.0, out["on_hand"].astype(float))

    rop = demand * lt + service_z * vol * np.sqrt(lt)
    target_level = rop + demand * 4.0
    rec_qty = np.maximum(0, np.ceil(target_level - on_hand)).astype(int)

    if {"price", "unit_cost"}.issubset(out.columns):
        margin = np.maximum(1.0, out["price"].astype(float) - out["unit_cost"].astype(float))
    else:
        margin = np.full(len(out), 15.0)
    expected_shortfall = np.maximum(0.0, demand * 3.0 - on_hand)
    saved_cny = np.round(expected_shortfall * margin, 1)

    out["sk_reorder_point"] = np.round(rop, 1)
    out["sk_recommended_qty"] = rec_qty
    out["sk_estimated_saved_cny"] = saved_cny
    return out


def run_drift_guard_skill(train_df: pd.DataFrame, holdout_df: pd.DataFrame,
                          numeric_cols: list[str]) -> dict[str, Any]:
    """Skill 6: PSI & KS-test distribution stability check."""
    feature_checks = []
    max_psi = 0.0
    for col in numeric_cols[:8]:
        tr = train_df[col].astype(float).dropna().to_numpy()
        ho = holdout_df[col].astype(float).dropna().to_numpy()
        psi = compute_psi(tr, ho)
        ks_stat, ks_p = (stats.ks_2samp(tr, ho) if len(tr) >= 10 and len(ho) >= 10 else (0.0, 1.0))
        max_psi = max(max_psi, psi)
        feature_checks.append({
            "feature": col,
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 4),
            "status": "normal" if psi < 0.2 else ("warning" if psi < 0.35 else "drift"),
        })
    missing_rate = round(float(holdout_df[numeric_cols].isna().mean().mean()), 4) if numeric_cols else 0.0
    status = "passed" if max_psi < 0.25 and missing_rate < 0.1 else "warning"
    return {
        "max_psi": round(max_psi, 4),
        "missing_rate": missing_rate,
        "status": status,
        "checks": feature_checks,
    }
