# AgentOS 详细架构与数据流流程图

> 本文档存放 AgentOS 完整版 Mermaid 交互流程图，供研发与代码走查使用；科研论文风格总览图与快速上手指南请返回 [README.md](../README.md)。

## 系统端到端详细流程图

```mermaid
flowchart TB
    subgraph INPUT["1. 企业输入层"]
        D1["企业原始数据<br/>Olist 官方 9 表 / 零售 / 工业 / 自有 CSV"]
        D2["自然语言业务说明<br/>业务目标 · 关注风险 · 审批边界"]
    end

    subgraph BUILDER["2. 离线构建工厂 (/builder · builder_engine.py)"]
        S1["Stage 1 · 数据处理 Agent<br/>多表防膨胀语义关联 · 脏数据清洗<br/>PII 脱敏 · 生成确定性清洗管线"]
        S2["Stage 2 · 业务编排 Agent<br/>内置极速编排 或 本机 Codex CLI 原生多 Agent<br/>(knowledge_analyst / metric_designer / expert_reviewer)"]
        SK["预置 SOTA Skill 库 (10 个 · sota_skills.py)<br/>语义层 / PII 脱敏 / HistGBDT 分类与回归 / IsolationForest<br/>TF-IDF 差评聚类 / Holt 时序 / ROP 安全库存 / PSI 漂移"]
        S3["Stage 3 · 3 个运行期子 Agent 装配与离线拟合<br/>按时间严格切分 50% 开发 / 25% 验证 / 25% 留出"]
        S4["Stage 4 · 独立盲测门禁 (Eval Gate)<br/>ROC-AUC / PR-AUC / MAE / Top-K vs 朴素基线<br/>5 项合规与防泄露门禁校验"]
    end

    subgraph FROZEN["3. 冻结交付包 (agentos-frozen-*.zip)"]
        FZ["自包含冻结产物（彻底脱离 Codex 独立运行）<br/>manifest.json · cleaning_pipeline.json · agent_graph.json<br/>business_knowledge.json · skills/gbdt_model.joblib · checksums.json"]
    end

    subgraph DELIVER["4. 独立客户交付页 (/deliver · delivery_runtime.py)"]
        NEW["客户上传今日新批次 CSV + 今日业务说明"]
        A1["Agent 1 · 前置门禁<br/>字段清洗 · PII 剥离 · 缺列/缺失率 >20% 安全熔断"]
        A2["Agent 2 · 批处理排序<br/>SHA-256 验真加载 gbdt_model.joblib<br/>执行真实 predict_proba + 送达天数回归"]
        A3["Agent 3 · 证据研判<br/>OpenAI 兼容 LLM 深度研判 (DeepSeek/千问/OpenAI/Ollama)<br/>异常或未配置时自动降级确定性模板兜底"]
        A4["Step 4 · 人机协同<br/>人工批准 / 转人工复核 · 唯一回执落盘<br/>导出 Excel (.csv) · 企微/钉钉晨报预览"]
    end

    D1 --> S1
    D2 --> S2
    S1 -->|"清洗规范表 + 脱敏统计摘要 + 业务知识卡"| S2
    S2 <-->|"选型与参数映射"| SK
    S2 --> S3
    SK -->|"挂载 SOTA 算法"| S3
    S3 --> S4
    S4 -->|"5 项门禁全部通过"| FZ
    FZ -->|"加载冻结配置与校验模型"| A1
    NEW --> A1
    A1 -->|"放行 (异常则安全熔断阻断)"| A2
    A2 -->|"Top-K 高危候选"| A3
    A3 -->|"事实 + 线索 + 深度研判 + 建议动作"| A4
```
