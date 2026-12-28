"""Standalone runtime for executing a frozen AgentOS bundle on new customer data + business instructions."""
from __future__ import annotations

from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.request
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

import builder_engine
import olist_pipeline
import sota_skills
from factory import write_json


LLM_CONFIG_PATH = builder_engine.ROOT / "runs" / "llm_config.json"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_llm_config(*, include_secret: bool = False) -> dict[str, Any]:
    """Load Agent 3 OpenAI-compatible LLM configuration from runs/llm_config.json or env vars."""
    saved: dict[str, Any] = {}
    if LLM_CONFIG_PATH.is_file():
        try:
            saved = json.loads(LLM_CONFIG_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}

    base_url = (saved.get("base_url") or os.environ.get("AGENTOS_LLM_BASE_URL") or "").strip().rstrip("/")
    model = (saved.get("model") or os.environ.get("AGENTOS_LLM_MODEL") or "").strip()
    api_key = (saved.get("api_key") or os.environ.get("AGENTOS_LLM_API_KEY") or "").strip()
    enabled = bool(saved.get("enabled", bool(base_url and model)))
    timeout_sec = max(5, min(60, int(saved.get("timeout_sec", 20))))

    result: dict[str, Any] = {
        "enabled": enabled,
        "base_url": base_url,
        "model": model,
        "timeout_sec": timeout_sec,
        "has_api_key": bool(api_key),
        "api_key_preview": (f"{api_key[:4]}••••{api_key[-4:]}" if len(api_key) >= 10 else ("已配置" if api_key else "")),
    }
    if include_secret:
        result["api_key"] = api_key
    return result


def save_llm_config(payload: dict[str, Any]) -> dict[str, Any]:
    """Persist Agent 3 LLM config inside runs/ (gitignored). Preserves existing key if api_key is omitted/blank."""
    current = load_llm_config(include_secret=True)
    new_key = payload.get("api_key")
    if isinstance(new_key, str) and new_key.strip():
        api_key = new_key.strip()
    elif payload.get("clear_api_key") is True:
        api_key = ""
    else:
        api_key = current["api_key"]

    data = {
        "enabled": bool(payload.get("enabled", current["enabled"])),
        "base_url": str(payload.get("base_url", current["base_url"]) or "").strip().rstrip("/"),
        "model": str(payload.get("model", current["model"]) or "").strip(),
        "api_key": api_key,
        "timeout_sec": max(5, min(60, int(payload.get("timeout_sec", current["timeout_sec"]) or 20))),
    }
    LLM_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_json(LLM_CONFIG_PATH, data)
    return load_llm_config(include_secret=False)


def _call_openai_compatible(cfg: dict[str, Any], messages: list[dict[str, str]], max_tokens: int = 1200) -> str:
    """Invoke any OpenAI-compatible /chat/completions endpoint using stdlib urllib (zero extra deps)."""
    base_url = cfg["base_url"].rstrip("/")
    if not base_url or not cfg["model"]:
        raise ValueError("请先填写 Base URL 和模型名称")
    endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    body = json.dumps({
        "model": cfg["model"],
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "messages": messages,
    }, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=cfg.get("timeout_sec", 20)) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:240]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接模型服务：{exc.reason}") from exc
    choices = raw.get("choices") or []
    if not choices:
        raise RuntimeError("模型未返回 choices 内容")
    return str((choices[0].get("message") or {}).get("content") or "").strip()


def test_llm_connection(override: dict[str, Any] | None = None) -> dict[str, Any]:
    """Quick connectivity check for the configured OpenAI-compatible LLM endpoint."""
    cfg = load_llm_config(include_secret=True)
    if override:
        if override.get("base_url"):
            cfg["base_url"] = str(override["base_url"]).strip().rstrip("/")
        if override.get("model"):
            cfg["model"] = str(override["model"]).strip()
        if isinstance(override.get("api_key"), str) and override["api_key"].strip():
            cfg["api_key"] = override["api_key"].strip()
    reply = _call_openai_compatible(cfg, [{"role": "user", "content": "请只回复 OK"}], max_tokens=16)
    return {"ok": True, "model": cfg["model"], "reply": reply[:80]}


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("模型返回中未找到有效 JSON 对象")
    return json.loads(cleaned[start: end + 1])


def enrich_cases_with_llm(
    cases: list[dict[str, Any]],
    meta: dict[str, Any],
    business_note: str,
) -> tuple[str, str | None]:
    """Run Agent 3 LLM advisor on Top-K flagged cases; automatically fall back to deterministic template on error."""
    cfg = load_llm_config(include_secret=True)
    if not cfg["enabled"] or not cfg["base_url"] or not cfg["model"]:
        return "deterministic_template", None

    knowledge_brief = [
        {"id": k.get("id"), "title": k.get("title"), "summary": k.get("summary")}
        for k in (meta.get("knowledge") or [])[:4]
    ]
    compact_cases = [
        {
            "case_id": c["case_id"],
            "entity": c["entity"],
            "subtitle": c["subtitle"],
            "risk_prob": c["risk_prob"],
            "risk_level": c["risk_level"],
            "facts": c["facts"],
            "clues": c["clues"],
            "default_action": c["action"],
            "estimated_saved_cny": c["estimated_saved_cny"],
        }
        for c in cases
    ]
    system_prompt = (
        "你是 AgentOS 冻结交付系统中的「Agent 3 · 证据研判与业务决策顾问」。\n"
        "严格约束：\n"
        "1. 只能引用输入中给出的 facts、clues、risk_prob 和业务知识，严禁编造任何未给出的数字或订单信息；\n"
        "2. 必须充分结合用户的「今日业务说明」调整每个案件的处置建议与研判重点；\n"
        "3. 区分观测事实与关联线索，若需人工核查请明确指出待核查项；\n"
        "4. 仅返回一个合法 JSON 对象，格式为："
        '{"cases": [{"case_id": "CASE-01", "action": "一句话具体中文处置建议", "advisor_note": "1-2句深度中文研判理由"}]}。'
    )
    user_payload = json.dumps({
        "expert_name": meta["name"],
        "today_business_note": business_note or "无额外临时说明，按标准 SLA 优先级研判",
        "frozen_knowledge": knowledge_brief,
        "flagged_cases": compact_cases,
    }, ensure_ascii=False)

    try:
        raw_reply = _call_openai_compatible(cfg, [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ], max_tokens=1400)
        parsed = _extract_json_block(raw_reply)
        updates = {
            str(item.get("case_id")): item
            for item in (parsed.get("cases") or [])
            if isinstance(item, dict) and item.get("case_id")
        }
        if not updates:
            raise ValueError("模型未返回有效的 cases 研判数组")
        applied = 0
        for c in cases:
            upd = updates.get(c["case_id"])
            if not upd:
                continue
            if isinstance(upd.get("action"), str) and upd["action"].strip():
                c["action"] = upd["action"].strip()[:180]
            if isinstance(upd.get("advisor_note"), str) and upd["advisor_note"].strip():
                c["advisor_note"] = upd["advisor_note"].strip()[:360]
                applied += 1
        if applied == 0:
            raise ValueError("模型返回未匹配任何案件 ID")
        return f"llm_advisor ({cfg['model']})", None
    except Exception as exc:
        return "deterministic_template", f"LLM 调用异常已自动降级为确定性模板：{str(exc)[:180]}"


def get_latest_frozen_id() -> str:
    for item in builder_engine.list_builds():
        if item.get("frozen"):
            return item["id"]
    raise FileNotFoundError("尚无已冻结导出的 Agent 系统，请先在构建工厂完成一次构建")


def load_frozen_meta(build_id: str) -> dict[str, Any]:
    state = builder_engine.get_build(build_id)
    if not state.get("export", {}).get("frozen"):
        raise ValueError("该版本尚未完成冻结导出")
    bundle_dir = builder_engine.BUILDER_DIR / build_id / "frozen_bundle"
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    agent_graph = json.loads((bundle_dir / "agent_graph.json").read_text(encoding="utf-8"))
    cleaning = json.loads((bundle_dir / "cleaning_pipeline.json").read_text(encoding="utf-8"))
    knowledge = json.loads((bundle_dir / "business_knowledge.json").read_text(encoding="utf-8"))
    return {
        "build_id": build_id,
        "name": state["name"],
        "preset_id": state.get("preset_id"),
        "frozen_at": state["export"]["frozen_at"],
        "archive": state["export"]["archive"],
        "sha256": state["export"]["sha256"],
        "top_k": state.get("top_k", 8),
        "schema": state["schema"],
        "manifest": manifest,
        "agent_graph": agent_graph,
        "cleaning_pipeline": cleaning,
        "knowledge": knowledge,
        "evaluation": state.get("evaluation", {}),
    }


def load_frozen_model(build_id: str) -> dict[str, Any] | None:
    """Verify SHA-256 against checksums.json and load the frozen scikit-learn model bundle."""
    bundle_dir = builder_engine.BUILDER_DIR / build_id / "frozen_bundle"
    model_path = bundle_dir / "skills" / "gbdt_model.joblib"
    if not model_path.is_file():
        return None
    checksums_path = bundle_dir / "checksums.json"
    if checksums_path.is_file():
        checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
        expected = checksums.get("skills/gbdt_model.joblib")
        if expected:
            actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError("冻结模型文件 SHA-256 校验失败，拒绝加载已篡改的模型")
    return joblib.load(model_path)


def score_with_frozen_olist_model(df: pd.DataFrame, model_bundle: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
    """Run real HistGradientBoostingClassifier.predict_proba & Regressor.predict on unseen Olist orders."""
    work = df.copy()
    # Compute derived point-in-time features if not already present
    if "same_state" not in work.columns and {"customer_state", "seller_state"}.issubset(work.columns):
        work["same_state"] = (work["customer_state"].astype(str) == work["seller_state"].astype(str)).astype(float)
    if "freight_ratio" not in work.columns and {"total_freight", "total_price"}.issubset(work.columns):
        tp = pd.to_numeric(work["total_price"], errors="coerce").fillna(1.0)
        tf = pd.to_numeric(work["total_freight"], errors="coerce").fillna(0.0)
        work["freight_ratio"] = (tf / np.maximum(1.0, tp)).clip(0.0, 5.0)
    if "required_km_per_day" not in work.columns and {"geo_distance_km", "estimated_days"}.issubset(work.columns):
        dist = pd.to_numeric(work["geo_distance_km"], errors="coerce").fillna(0.0)
        est = np.maximum(1.0, pd.to_numeric(work["estimated_days"], errors="coerce").fillna(15.0))
        work["required_km_per_day"] = np.round(dist / est, 2)
    if "freight_per_kg" not in work.columns and {"total_freight", "total_weight_g"}.issubset(work.columns):
        tf = pd.to_numeric(work["total_freight"], errors="coerce").fillna(0.0)
        wt = np.maximum(0.1, pd.to_numeric(work["total_weight_g"], errors="coerce").fillna(500.0) / 1000.0)
        work["freight_per_kg"] = np.round(tf / wt, 2)
    if "purchase_date" in work.columns:
        dt = pd.to_datetime(work["purchase_date"], errors="coerce")
        if "purchase_dow" not in work.columns:
            work["purchase_dow"] = dt.dt.dayofweek.fillna(2).astype(float)
        if "purchase_hour" not in work.columns:
            work["purchase_hour"] = dt.dt.hour.fillna(14).astype(float)

    for col, mapping in (model_bundle.get("cat_mappings") or {}).items():
        enc = f"cat_{col}"
        if col in work.columns:
            work[enc] = work[col].astype(str).map(mapping).fillna(0).astype(float)
        else:
            work[enc] = 0.0

    features = model_bundle["features"]
    medians = model_bundle.get("medians") or {}
    x_cols = []
    for col in features:
        if col in work.columns:
            s = pd.to_numeric(work[col], errors="coerce").fillna(medians.get(col, 0.0))
        else:
            s = pd.Series(medians.get(col, 0.0), index=work.index, dtype=float)
        x_cols.append(s.to_numpy(dtype=float))
    x_mat = np.column_stack(x_cols)

    probs = model_bundle["classifier"].predict_proba(x_mat)[:, 1]
    pred_days = model_bundle["regressor"].predict(x_mat) if model_bundle.get("regressor") is not None else None
    return probs, pred_days


def generate_unseen_sample_csv(build_id: str, dirty: bool = False) -> tuple[str, str]:
    """Produce a realistic unseen new-day batch matching the frozen build's schema (or a dirty batch for safety demo)."""
    meta = load_frozen_meta(build_id)
    task = meta["schema"].get("task_type")

    if task == "olist_fulfillment" and olist_pipeline.olist_ready():
        # Sample real unseen orders from the latest period of local Olist 9 tables
        df, _, _, _ = olist_pipeline.run_olist_data_agent(max_orders=5000)
        batch = df.tail(45).copy()
        cols = [
            "order_id", "purchase_date", "customer_state", "seller_state",
            "primary_category", "payment_type", "item_count", "total_price", "total_freight",
            "freight_ratio", "freight_per_kg", "total_weight_g", "total_volume_cm3",
            "payment_total", "payment_installments", "geo_distance_km", "same_state",
            "estimated_days", "required_km_per_day", "approval_hours",
            "seller_past_orders", "seller_past_late_rate",
            "state_past_late_rate", "route_past_late_rate",
        ]
        batch = batch[[c for c in cols if c in batch.columns]].copy()
        if dirty:
            # Deliberately drop geo_distance_km and corrupt half of total_price to demonstrate zero-hallucination guard
            batch = batch.drop(columns=["geo_distance_km"], errors="ignore")
            batch.loc[batch.index[:18], "total_price"] = np.nan
            return batch.to_csv(index=False), "olist_today_dirty_sample.csv"
        return batch.to_csv(index=False), "olist_today_new_orders.csv"

    if task == "equipment_pdm":
        csv_text = sota_skills.generate_messy_demo_csv("industrial_pdm", days=20)
        raw = pd.read_csv(io.StringIO(csv_text))
        batch = raw.tail(40).copy()
        if dirty:
            batch = batch.drop(columns=["vibration_mm_s"], errors="ignore")
            batch.loc[batch.index[:16], "temperature_c"] = np.nan
            return batch.to_csv(index=False), "cnc_today_dirty_sample.csv"
        return batch.to_csv(index=False), "cnc_today_new_logs.csv"

    # Retail supply chain default
    csv_text = sota_skills.generate_messy_demo_csv("retail_supply_chain", days=20)
    raw = pd.read_csv(io.StringIO(csv_text))
    batch = raw.tail(48).copy()
    if dirty:
        batch = batch.drop(columns=["on_hand"], errors="ignore")
        batch.loc[batch.index[:18], "sales_qty"] = np.nan
        return batch.to_csv(index=False), "retail_today_dirty_sample.csv"
    return batch.to_csv(index=False), "retail_today_new_snapshot.csv"


def parse_business_note(note: str) -> dict[str, Any]:
    """Extract lightweight operational directives from customer's daily business note (e.g. thresholds, regions, categories)."""
    text = (note or "").strip()
    directives: dict[str, Any] = {"raw": text, "min_value": None, "keywords": [], "strict_mode": False}
    if not text:
        return directives
    m = re.search(r"(?:超过|大于|高于|>=?|R\$|¥)\s*(\d+(?:\.\d+)?)", text)
    if m:
        directives["min_value"] = float(m.group(1))
    if any(w in text for w in ("大促", "爆单", "加急", "严格", "重点", "紧急")):
        directives["strict_mode"] = True
    # Capture state codes (SP, RJ, BA, AL, CE, MA, PA, MG) or Chinese focus terms
    for kw in ("SP", "RJ", "BA", "AL", "CE", "MA", "PA", "MG", "生鲜", "乳品", "咖啡", "零食", "精加工", "重切", "东北"):
        if kw in text.upper() or kw in text:
            directives["keywords"].append(kw)
    return directives


def execute_frozen_delivery(build_id: str, csv_text: str, business_note: str = "", filename: str = "uploaded.csv") -> dict[str, Any]:
    """Run the frozen Agent system on newly uploaded customer data + daily business instruction."""
    meta = load_frozen_meta(build_id)
    task = meta["schema"].get("task_type")
    top_k = meta["top_k"]
    directives = parse_business_note(business_note)

    if not csv_text or not csv_text.strip():
        raise ValueError("请先上传企业数据 CSV 文件")

    raw_df = pd.read_csv(io.StringIO(csv_text.lstrip("\ufeff")))
    if raw_df.empty:
        raise ValueError("上传的数据文件为空")

    # Step 1: Apply frozen deterministic column normalization & PII redaction
    rename_map = {col: builder_engine.sanitize_col(col) for col in raw_df.columns}
    df = raw_df.rename(columns=rename_map).copy()
    pii_dropped = []
    for pii_col in ("customer_unique_id", "customer_email", "customer_phone", "cust_lat", "cust_lng", "sell_lat", "sell_lng"):
        if pii_col in df.columns:
            df = df.drop(columns=[pii_col])
            pii_dropped.append(pii_col)

    # Step 2: Compliance & Missing-Field Safety Guard (Zero-Hallucination Circuit Breaker)
    required_by_task = {
        "olist_fulfillment": ["order_id", "geo_distance_km", "estimated_days", "total_price"],
        "stockout_warning": ["on_hand", "sales_qty"],
        "equipment_pdm": ["vibration_mm_s", "temperature_c"],
    }
    req_cols = required_by_task.get(task, [])
    missing_cols = [c for c in req_cols if c not in df.columns]
    present_req = [c for c in req_cols if c in df.columns]
    missing_cell_rate = float(df[present_req].isna().mean().mean()) if present_req else 1.0

    safety_blocked = bool(missing_cols) or missing_cell_rate > 0.20
    delivery_id = uuid4().hex
    deliveries_dir = builder_engine.BUILDER_DIR / build_id / "deliveries"
    deliveries_dir.mkdir(parents=True, exist_ok=True)

    if safety_blocked:
        reasons = []
        if missing_cols:
            reasons.append(f"缺少冻结契约必需字段：{', '.join(missing_cols)}")
        if missing_cell_rate > 0.20:
            reasons.append(f"关键字段缺失率达 {missing_cell_rate * 100:.1f}%（超过 20% 熔断红线）")
        record = {
            "id": delivery_id,
            "build_id": build_id,
            "expert_name": meta["name"],
            "created_at": now_iso(),
            "filename": filename,
            "business_note": business_note,
            "rows_processed": len(df),
            "status": "needs_data",
            "safety_notice": " · ".join(reasons) + "。系统已自动触发防幻觉熔断，拒绝胡乱猜测，请补齐数据后重新上传。",
            "pii_dropped": pii_dropped,
            "summary": {"total_rows": len(df), "flagged": 0, "high_risk": 0, "estimated_saved_cny": 0},
            "cases": [],
        }
        write_json(deliveries_dir / f"{delivery_id}.json", record)
        return record

    # Step 3: Real Frozen scikit-learn Model Inference (Sub-Agent 1) + Advisor Layer (Sub-Agent 2)
    frozen_model = load_frozen_model(build_id)
    inference_engine = "deterministic_fallback"
    cases: list[dict[str, Any]] = []
    if task == "olist_fulfillment":
        for col in ("geo_distance_km", "estimated_days", "total_price", "total_freight", "seller_past_late_rate", "seller_past_orders", "freight_ratio"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        val = df.get("total_price", pd.Series(100.0, index=df.index)).to_numpy(dtype=float) + df.get("total_freight", pd.Series(20.0, index=df.index)).to_numpy(dtype=float)
        pred_days = None

        if frozen_model is not None and frozen_model.get("task_type") == "olist_fulfillment":
            probs, pred_days = score_with_frozen_olist_model(df, frozen_model)
            inference_engine = f"frozen_sklearn_gbdt ({frozen_model.get('model_type', 'HistGradientBoosting')})"
        else:
            dist = df.get("geo_distance_km", pd.Series(500.0, index=df.index)).to_numpy(dtype=float)
            est = np.maximum(2.0, df.get("estimated_days", pd.Series(18.0, index=df.index)).to_numpy(dtype=float))
            s_rate = df.get("seller_past_late_rate", pd.Series(0.08, index=df.index)).to_numpy(dtype=float)
            f_ratio = df.get("freight_ratio", pd.Series(0.15, index=df.index)).to_numpy(dtype=float)
            raw_logit = -2.1 + 0.011 * np.minimum(dist / est, 180.0) + 4.8 * s_rate + 0.65 * np.minimum(f_ratio, 1.5)
            probs = 1.0 / (1.0 + np.exp(-raw_logit))

        if directives["strict_mode"]:
            probs = np.clip(probs * 1.15, 0.01, 0.98)
        df["_risk_prob"] = np.round(np.clip(probs, 0.01, 0.98) * 100.0, 1)
        df["_pred_days"] = np.round(pred_days, 1) if pred_days is not None else np.nan
        df["_val"] = np.round(val, 1)

        # Apply optional customer business note boost/filter
        df["_note_match"] = False
        if directives["min_value"] is not None:
            df["_note_match"] = df["_note_match"] | (df["_val"] >= directives["min_value"])
        if directives["keywords"]:
            kw_hit = pd.Series(False, index=df.index)
            for kw in directives["keywords"]:
                if kw == "东北":
                    kw_hit = kw_hit | df.get("customer_state", pd.Series("", index=df.index)).isin(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"])
                else:
                    for col in ("customer_state", "seller_state", "primary_category"):
                        if col in df.columns:
                            kw_hit = kw_hit | df[col].astype(str).str.contains(kw, case=False, na=False)
            df["_note_match"] = df["_note_match"] | kw_hit

        df["_rank_score"] = df["_risk_prob"] + df["_note_match"].astype(float) * 12.0
        ranked = df.sort_values("_rank_score", ascending=False).head(top_k)

        for idx, (_, row) in enumerate(ranked.iterrows(), start=1):
            prob = float(row["_risk_prob"])
            order_val = float(row["_val"])
            needs_approval = order_val >= 220.0 or prob >= 55.0 or bool(row["_note_match"])
            saved = round(order_val * 0.42, 0)
            note_tag = "（命中今日业务重点说明）" if row["_note_match"] else ""
            pred_d = row.get("_pred_days")
            pred_str = f"，冻结回归模型预计送达 {float(pred_d):.1f} 天" if pd.notna(pred_d) else ""
            cases.append({
                "case_id": f"CASE-{idx:02d}",
                "entity": f"订单 {str(row['order_id'])[:10]}…",
                "subtitle": f"{row.get('seller_state', 'SP')} → {row.get('customer_state', 'RJ')} · {row.get('primary_category', '电商商品')} · R${order_val:.0f}",
                "risk_prob": prob,
                "risk_level": "极高风险" if prob >= 60 else ("高风险" if prob >= 40 else "中风险"),
                "needs_approval": needs_approval,
                "estimated_saved_cny": saved,
                "facts": f"跨州距离 {float(row.get('geo_distance_km', 0)):.0f} km，承诺送达 {float(row.get('estimated_days', 0)):.1f} 天{pred_str}，金额 R${order_val:.0f}{note_tag}",
                "clues": f"卖家历史滚动逾期率 {float(row.get('seller_past_late_rate', 0.08)) * 100:.1f}%（履约 {int(row.get('seller_past_orders', 0))} 单），运费占比 {float(row.get('freight_ratio', 0)) * 100:.1f}%",
                "action": "建议立即联系承运商加急转运并向客户发送主动安抚短信" if needs_approval else "建议纳入今日跟单清单，核查卖家揽收扫描状态",
                "status": "pending",
                "receipt_id": None,
                "decided_at": None,
            })

    elif task == "equipment_pdm":
        for col in ("vibration_mm_s", "temperature_c", "spindle_load_pct", "oil_pressure_bar"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").abs().fillna(0.0)
        vib = df.get("vibration_mm_s", pd.Series(2.0, index=df.index)).to_numpy(dtype=float)
        temp = df.get("temperature_c", pd.Series(55.0, index=df.index)).to_numpy(dtype=float)
        pres = df.get("oil_pressure_bar", pd.Series(4.5, index=df.index)).to_numpy(dtype=float)
        score = np.clip((vib / 6.5) * 45.0 + np.maximum(0, temp - 50.0) * 1.4 + np.maximum(0, 5.0 - pres) * 10.0, 5.0, 97.0)
        df["_risk_prob"] = np.round(score, 1)
        latest = df.groupby("machine_id", as_index=False).last() if "machine_id" in df.columns else df
        ranked = latest.sort_values("_risk_prob", ascending=False).head(top_k)
        for idx, (_, row) in enumerate(ranked.iterrows(), start=1):
            prob = float(row["_risk_prob"])
            cases.append({
                "case_id": f"CASE-{idx:02d}",
                "entity": str(row.get("machine_id", f"设备-{idx}")),
                "subtitle": f"{row.get('line_zone', '核心产线')} · 温度 {float(row.get('temperature_c', 0)):.1f}°C",
                "risk_prob": prob,
                "risk_level": "极高风险" if prob >= 70 else ("高风险" if prob >= 45 else "中风险"),
                "needs_approval": prob >= 60,
                "estimated_saved_cny": 4500,
                "facts": f"当前振动 {float(row.get('vibration_mm_s', 0)):.2f} mm/s，主轴温度 {float(row.get('temperature_c', 0)):.1f}°C，油压 {float(row.get('oil_pressure_bar', 0)):.2f} bar",
                "clues": "多传感器协同偏离正常工况，符合磨损劣化前兆模式",
                "action": "建议安排今晚换班窗口优先点检主轴轴承与润滑油路，防止非计划停机",
                "status": "pending",
                "receipt_id": None,
                "decided_at": None,
            })

    else:
        # Retail stockout or generic tabular dataset
        for col in ("on_hand", "sales_qty", "lead_time_days", "price", "unit_cost"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").abs().fillna(0.0)
        on_hand = df.get("on_hand", pd.Series(30.0, index=df.index)).to_numpy(dtype=float)
        sales = np.maximum(1.0, df.get("sales_qty", pd.Series(8.0, index=df.index)).to_numpy(dtype=float))
        lt = np.maximum(1.0, df.get("lead_time_days", pd.Series(3.0, index=df.index)).to_numpy(dtype=float))
        cover_days = on_hand / sales
        score = np.clip(95.0 - (cover_days / lt) * 38.0, 8.0, 96.0)
        df["_risk_prob"] = np.round(score, 1)
        df["_cover"] = np.round(cover_days, 1)
        key_cols = [c for c in ("store_id", "sku_id") if c in df.columns]
        latest = df.groupby(key_cols, as_index=False).last() if key_cols else df
        ranked = latest.sort_values("_risk_prob", ascending=False).head(top_k)
        for idx, (_, row) in enumerate(ranked.iterrows(), start=1):
            prob = float(row["_risk_prob"])
            rec_qty = int(max(20, np.ceil(float(row.get("sales_qty", 10)) * (float(row.get("lead_time_days", 3)) + 4) - float(row.get("on_hand", 0)))))
            margin = max(8.0, float(row.get("price", 30)) - float(row.get("unit_cost", 16)))
            saved = round(max(1.0, float(row.get("sales_qty", 10)) * 3 - float(row.get("on_hand", 0))) * margin, 0)
            entity_label = " / ".join(str(row[c]) for c in key_cols) if key_cols else f"记录-{idx}"
            cases.append({
                "case_id": f"CASE-{idx:02d}",
                "entity": entity_label,
                "subtitle": f"{row.get('sku_name', '')} {row.get('category', '')}".strip() or "核心 SKU",
                "risk_prob": prob,
                "risk_level": "极高风险" if prob >= 70 else ("高风险" if prob >= 45 else "中风险"),
                "needs_approval": rec_qty >= 50 or prob >= 65,
                "estimated_saved_cny": saved,
                "facts": f"当前库存 {int(row.get('on_hand', 0))} 件，日均销量 {float(row.get('sales_qty', 0)):.1f} 件，仅够覆盖 {float(row['_cover']):.1f} 天（提前期 {int(row.get('lead_time_days', 3))} 天）",
                "clues": "库存覆盖天数低于供应商补货提前期，存在未来 3 日断货风险",
                "action": f"建议今日发起补货 {rec_qty} 件（预计挽回断货毛利 ¥{saved:,.0f}）",
                "status": "pending",
                "receipt_id": None,
                "decided_at": None,
            })

    advisor_engine, advisor_fallback = enrich_cases_with_llm(cases, meta, business_note)

    total_saved = round(sum(c["estimated_saved_cny"] for c in cases), 0)
    high_cnt = sum(1 for c in cases if c["risk_level"] in ("极高风险", "高风险"))

    record = {
        "id": delivery_id,
        "build_id": build_id,
        "expert_name": meta["name"],
        "created_at": now_iso(),
        "filename": filename,
        "business_note": business_note,
        "directives_applied": directives,
        "rows_processed": len(df),
        "status": "completed",
        "inference_engine": inference_engine,
        "advisor_engine": advisor_engine,
        "advisor_fallback": advisor_fallback,
        "safety_notice": None,
        "pii_dropped": pii_dropped,
        "summary": {
            "total_rows": len(df),
            "flagged": len(cases),
            "high_risk": high_cnt,
            "estimated_saved_cny": total_saved,
        },
        "cases": cases,
    }
    write_json(deliveries_dir / f"{delivery_id}.json", record)
    return record


def list_deliveries(build_id: str) -> list[dict[str, Any]]:
    deliveries_dir = builder_engine.BUILDER_DIR / build_id / "deliveries"
    if not deliveries_dir.is_dir():
        return []
    out = []
    for p in sorted(deliveries_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:15]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({
                "id": d["id"],
                "created_at": d["created_at"],
                "filename": d["filename"],
                "status": d["status"],
                "rows_processed": d["rows_processed"],
                "flagged": d["summary"]["flagged"],
            })
        except (OSError, ValueError, KeyError):
            continue
    return out


def get_delivery(build_id: str, delivery_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{32}", delivery_id):
        raise ValueError("无效的批次 ID")
    path = builder_engine.BUILDER_DIR / build_id / "deliveries" / f"{delivery_id}.json"
    if not path.is_file():
        raise FileNotFoundError("找不到该执行批次")
    return json.loads(path.read_text(encoding="utf-8"))


def decide_case(build_id: str, delivery_id: str, case_id: str, decision: str) -> dict[str, Any]:
    if decision not in ("approved", "escalated", "ignored"):
        raise ValueError("审批动作无效")
    record = get_delivery(build_id, delivery_id)
    found = None
    for item in record["cases"]:
        if item["case_id"] == case_id:
            item["status"] = decision
            item["decided_at"] = now_iso()
            if not item.get("receipt_id"):
                short = hashlib.sha256(f"{delivery_id}:{case_id}".encode()).hexdigest()[:6].upper()
                item["receipt_id"] = f"RCP-{datetime.now().strftime('%m%d')}-{short}"
            found = item
            break
    if not found:
        raise KeyError("未找到该待办案件")
    path = builder_engine.BUILDER_DIR / build_id / "deliveries" / f"{delivery_id}.json"
    write_json(path, record)
    return record


def export_delivery_csv(build_id: str, delivery_id: str) -> bytes:
    """Export today's action list as UTF-8 BOM CSV for direct opening in Windows Excel."""
    record = get_delivery(build_id, delivery_id)
    status_zh = {"pending": "待审批", "approved": "已批准执行", "escalated": "已转人工复核", "ignored": "已忽略"}
    rows = []
    for c in record["cases"]:
        rows.append({
            "案件编号": c["case_id"],
            "业务实体": c["entity"],
            "概要": c["subtitle"],
            "风险等级": c["risk_level"],
            "风险分(%)": c["risk_prob"],
            "观测事实": c["facts"],
            "关联线索": c["clues"],
            "建议处置动作": c["action"],
            "预计挽损(元)": c["estimated_saved_cny"],
            "审批状态": status_zh.get(c["status"], c["status"]),
            "回执编号": c.get("receipt_id") or "",
        })
    df = pd.DataFrame(rows)
    return ("\ufeff" + df.to_csv(index=False)).encode("utf-8")
