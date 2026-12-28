# AgentOS 系统架构、数据处理流程与使用说明

> **项目定位**：面向企业业务数据的**数据价值转换与专属智能体构建平台（v3.0）**。  
> **核心目标**：从企业原始多表/脏数据与自然语言业务说明出发，经由离线构建工厂自动完成数据治理、预置 SOTA 算法选型与训练、严格留出盲测与防篡改封存，最终交付一个**脱离构建平台、可独立部署运行的专属多智能体系统**。

---

## 1. 系统总体架构流程图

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

---

## 2. 当前完整数据处理流程

系统的数据处理严格分为**「离线构建期（训练与盲测）」**和**「独立交付期（线上新数据推理）」**两条独立链路，确保构建态与运行态解耦、零数据泄露、零原始明细外传。

### 2.1 离线构建期数据处理流程（`/builder`）

以主力公开基准 **Olist 完整 9 张官方表（155 万原始行 / 122 MB）** 为例：

1. **多表语义层与防膨胀聚合（`olist_pipeline.py`）**
   * 读取 `orders`、`order_items`、`order_payments`、`order_reviews`、`products`、`sellers`、`customers`、`geolocation`、`product_category_name_translation` 共 9 张表；
   * **防 1:N 金额膨胀**：先按 `order_id` 对多商品行（`order_items`）和多笔分期支付（`order_payments`）预聚合，再关联至订单主表；对超 100 万行的 `geolocation` 表先按邮编前缀取中位数质心，再计算卖家→客户 Haversine 跨州公里数。
   * *(若上传单张自有脏 CSV，则由 `builder_engine.py` 自动完成列名标准化、混合日期归一化、重复行去重、物理负值修正与实体因果前向缺失填补。)*
2. **PII 隐私与商业敏感信息脱敏**
   * 自动剥离 `customer_unique_id`、`customer_id`、精细经纬度与原始邮编前缀；
   * 对自由文本评论 `review_comment_message` 执行正则脱敏（替换邮箱、电话/长编号、URL）；
   * 生成确定性清洗契约 `cleaning_pipeline.json` 一并打入冻结包。
3. **严格下单时点特征工程与时间切分（Point-in-Time）**
   * 仅使用下单/支付审批时点之前已知的特征（运费占比、单位重量运费、商品体积、跨州距离、承诺送达天数、每日所需运输速度，以及严格按时间滚动计算的卖家/州/路线历史逾期率）；**严禁使用实际发货日、签收日和评价分作为输入特征**。
   * 按 `order_purchase_timestamp` 严格切分 **50% 开发集 / 25% 验证集 / 25% 留出盲测集**。
4. **编排选型（本地极速 / Codex 原生多 Agent）**
   * **隐私边界**：仅把字段 Schema、聚合统计摘要、业务说明和 10 个预置 SOTA Skill 目录传给业务编排 Agent，原始明细行永远不出本地；
   * 选择 `Codex 多 Agent` 时，通过本机 `codex.cmd`（`gpt-6-luna`，只读沙箱）真实拉起 `knowledge_analyst`、`metric_designer`、`expert_reviewer` 三个子角色协同，产出结构化 `codex_plan.json` 并落盘 `codex.jsonl` 交接轨迹。
5. **模型训练、独立盲测门禁与模型封存**
   * 本地 `scikit-learn` 真实训练 `HistGradientBoostingClassifier`（逾期分类）与 `HistGradientBoostingRegressor`（送达天数回归）及 `TfidfVectorizer`（差评主题聚类）；
   * 在未见留出集上对比朴素基线并执行 5 项 Eval Gate 门禁（时间防泄露、超越基线、PII 零泄露、四层证据边界、PSI 分布漂移）；
   * 通过后将训练好的模型对象、类别编码映射表与训练中位数序列化为 `skills/gbdt_model.joblib`，全量计算 SHA-256 写入 `checksums.json`，打包为 `agentos-frozen-<id>.zip`。

### 2.2 独立交付期数据处理流程（`/deliver`）

客户拿到冻结系统后，日常只需上传新批次 CSV 并选填今日业务说明：

1. **Agent 1 · 前置门禁（确定性清洗 + 防幻觉熔断）**
   * 自动标准化列名并剥离任何误带入的 PII 列；
   * 校验冻结契约必需字段是否存在、关键列缺失率是否 ≤ 20%；**一旦缺列或缺失率超 20%，立即触发安全熔断**，标黄提示补数并跳过下游推理，杜绝模型胡乱猜测。
2. **Agent 2 · 批处理风险排序（真实冻结模型推理）**
   * 读取 `checksums.json` 校验 `skills/gbdt_model.joblib` 的 SHA-256 指纹（防篡改），验证通过后用 `joblib.load()` 加载模型；
   * 自动补齐衍生特征并调用真实 **`classifier.predict_proba(X_new)`** 与 **`regressor.predict(X_new)`**，结合用户今日业务说明（金额阈值/关键词/大促严格模式）筛出 **Top-K** 高优待办。
3. **Agent 3 · 证据研判（OpenAI 兼容 LLM + 自动降级兜底）**
   * 仅将筛出的 Top-K 脱敏摘要 + 冻结业务知识卡 + 用户今日业务说明，一次性发给配置的 OpenAI 兼容接口（支持 DeepSeek / 通义千问 / OpenAI / 本地 Ollama）；
   * 强制约束模型仅引用真实 `facts` 与 `clues`，输出定制化处置建议与深度研判说明；
   * 若未开启 LLM 或网络/接口异常，**自动静默降级为确定性结构化模板**，保障业务不断流。
4. **Step 4 · 人机协同审批与交付导出**
   * 业务员可在主列表一键「批准」，或点开右侧详情抽屉核对「观测事实 / 关联线索 / LLM 深度研判 / 建议动作」后执行批准、转人工复核或忽略；
   * 每次审批生成唯一回执编号（如 `RCP-1227-CFDC0E`）持久化落盘，并支持一键导出 Windows Excel 友好的 UTF-8 BOM CSV 清单与企微/钉钉晨报预览。

---

## 3. 代码结构与核心模块

项目主程序位于 `agentos/`，后端基于 Python 3.11+ 标准库 + `numpy / pandas / scipy / scikit-learn / joblib`，前端为纯原生 HTML/CSS/JS（零构建依赖，采用三层 Design Token）：

| 模块路径 | 核心职责 |
| :--- | :--- |
| `agentos/app.py` | HTTP 服务入口，提供 `/builder`、`/deliver`、`/api/builder/*`、`/api/deliver/*` 及历史 `/discover`、`/studio` 路由 |
| `agentos/builder_engine.py` | 离线构建流水线引擎：串联清洗、本地/Codex 多 Agent 编排、拟合、Eval Gate 及 `.zip` + `.joblib` 冻结打包 |
| `agentos/olist_pipeline.py` | Olist 官方 9 表多表语义层、PII 脱敏、Point-in-Time 特征工程、GBDT 分类/回归与 TF-IDF 差评归因 |
| `agentos/sota_skills.py` | 预置 10 大 SOTA Skill 库注册表与可执行算法实现（含零售断货、工业 CNC 演示数据生成） |
| `agentos/delivery_runtime.py` | 独立交付运行引擎：SHA-256 验真加载 `.joblib` 推理、OpenAI 兼容 LLM 研判与自动降级、缺数熔断、审批回执与 CSV 导出 |
| `agentos/factory.py` | 本机 Codex CLI 原生多 Agent 协作桥接（只读沙箱、严格 Schema 校验、`codex.jsonl` 轨迹恢复） |
| `agentos/download_olist.py` | 一键从公开镜像下载完整 Olist 9 张官方表至 `agentos/data/olist/` |
| `agentos/web/tokens.css` | 三层 Design Token（Primitive → Semantic → Component），纯炭黑 `#09090B` + Swiss 极简灰阶 + Emerald/Amber/Rose 信号色 |
| `agentos/web/builder.*` | 构建工厂前端：全宽主舞台、顶栏历史切换、右侧新建抽屉、点阵 5 步动态进度画布、右侧详情抽屉 |
| `agentos/web/deliver.*` | 客户交付前端：点阵 4 步多智能体运行画布、拖拽上传/模拟导入、单行待办 + 证据审批抽屉、Agent 3 模型配置抽屉、晨报预览 |

---

## 4. 公开基准实测结果（Olist 完整 9 表）

* **数据规模**：9 张官方表共 **1,550,922 行** → 防膨胀语义关联后 **96,470 笔**完整交付订单（留出盲测集约 24,118 笔真实订单）。
* **逾期风险分类**：**ROC-AUC `0.6793`**（vs 朴素地理基线 `0.4318`）；**PR-AUC `0.1119`**（vs 基线 `0.0606`）；每日 Top-8 命中提升 **`+30.7%`**。
* **精准送达天数回归**：**MAE `6.85` 天**（vs Olist 官方静态预估 `12.64` 天，**误差直降 45.8%**）。
* **冻结模型交付**：导出包 `226.9 KB`（其中 `skills/gbdt_model.joblib` 为 `212.9 KB`），交付端 SHA-256 验真加载并执行真实 `predict_proba` 与送达天数回归预测。
* **Codex 原生协同**：已实测跑通本机 `codex.cmd`（`gpt-6-luna`）3 角色协同构建，自动生成业务知识卡与 3 个运行期子 Agent 规格并留存完整 `codex.jsonl` 轨迹。

---

## 5. 他人如何克隆并上手使用（支持零 Codex 依赖运行）

> **重要说明：本项目并不强依赖 Codex CLI。**  
> 他人从 GitHub 克隆代码后，即使**没有安装 Codex CLI、也没有任何大模型 API Key**，依然可以用默认模式完整跑通 Olist 9 表构建、真实 `scikit-learn` 模型训练/封存与交付页真实推理。

### 5.1 三种运行模式对比（按需选择）

| 使用模式 | 是否需要 Codex CLI | 是否需要外部 LLM Key | 适用场景与体验 |
| :--- | :---: | :---: | :--- |
| **模式 A：零门槛本地模式（默认推荐）** | 不需要 | 不需要 | 只需 Python 环境，12 秒跑通 Olist 9 表全流程、真实 GBDT 模型封存推理、缺数熔断与审批导出 |
| **模式 B：构建期 Codex 原生多 Agent** | **需要**（`codex login`） | 不需要 | 在 `/builder` 体验 3 角色原生协同选型、动态生成知识卡与子 Agent 规格并留存 `codex.jsonl` |
| **模式 C：交付期 Agent 3 外部 LLM** | 不需要 | **需要**（或本地 Ollama） | 在 `/deliver` 接入 DeepSeek / 通义千问 / OpenAI / Ollama，对 Top-K 重点案件做自由语义深度研判 |

---

### 5.2 数据集获取与目录说明（不随 Git 上传）

由于完整 Olist 9 张表体积约 122 MB，已通过 `.gitignore` 排除在 Git 仓库之外。他人克隆项目后可通过以下**任意一种方式**获取数据：

* **方式 1（推荐 · 一键脚本自动下载）**：
  ```powershell
  cd <仓库目录>\agentos
  python download_olist.py
  ```
  脚本会自动从公开 GitHub 镜像拉取全部 9 张表至 `agentos/data/olist/`。
* **方式 2（手动从 Kaggle 官方下载，适合镜像受限时）**：
  1. 打开 Kaggle 官方数据页：<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce> 下载压缩包；
  2. 解压后，将以下 **9 个 CSV 文件** 直接放入 `agentos/data/olist/` 目录：
     * `olist_orders_dataset.csv`
     * `olist_order_items_dataset.csv`
     * `olist_order_payments_dataset.csv`
     * `olist_order_reviews_dataset.csv`
     * `olist_products_dataset.csv`
     * `olist_sellers_dataset.csv`
     * `olist_customers_dataset.csv`
     * `olist_geolocation_dataset.csv`
     * `product_category_name_translation.csv`
* **免下载快速体验**：另外两个内置场景（`零售供应链 · SKU 断货预警`、`智能制造 · CNC 设备维护`）以及「上传自有 CSV」均**不依赖 Olist 数据**，可直接启动运行。

---

### 5.3 环境安装与启动（通用步骤）

1. **基础环境（所有模式必需）**：Python 3.11+，安装科学计算依赖并拉取公开数据集：
   ```powershell
   git clone <你的GitHub仓库地址>
   cd <仓库目录>\agentos

   # 安装依赖（joblib 随 scikit-learn 自动安装）
   pip install numpy pandas scipy scikit-learn

   # 一键拉取完整 Olist 9 张官方表（约 122 MB，保存至 agentos/data/olist/）
   python download_olist.py

   # 启动本地 Web 服务并自动在浏览器打开构建工厂（http://127.0.0.1:8766/builder）
   python app.py serve --open
   # Windows 也可直接双击 agentos\启动工作台.cmd 一键启动
   ```

2. **可选：如要启用「模式 B · Codex 原生多 Agent」**
   * 需安装 Node.js 18+ 及 Codex CLI，并确认已完成登录：
     ```powershell
     npm install -g @openai/codex
     codex login
     codex login status
     ```
   * 如当前账号使用的模型名称与默认 `gpt-6-luna` 不同，可直接修改 `agentos/factory.py` 第 14 行的 `MODEL = "..."` 常量（以及 `agentos/runtime/.codex/config.toml`）为账号可用模型。

3. **可选：如要启用「模式 C · 交付期 Agent 3 外部 LLM」**
   * 无需 Codex CLI；启动服务后在 `/deliver` 页面右上角 `更多 ▾ → Agent 3 模型配置` 中一键选择 DeepSeek / 通义千问 / OpenAI / 本地 Ollama 并测试连通即可（或提前设置环境变量 `AGENTOS_LLM_BASE_URL`、`AGENTOS_LLM_API_KEY`、`AGENTOS_LLM_MODEL`）。密钥仅保存在本地 `agentos/runs/llm_config.json`（已被 `.gitignore` 忽略）。

---

### 5.4 端到端实操示例（以当前 Olist 电商 9 表为例）

下面演示一位新用户克隆项目后，如何用 **Olist 真实电商 9 表** 在 2 分钟内完整走通「构建 → 冻结 → 客户使用」闭环：

#### 第一步：在构建工厂构建并冻结 Olist 履约专家（`/builder`）
1. 浏览器打开 `http://127.0.0.1:8766/builder`，点击右上角 **「+ 新建构建」** 打开右侧配置抽屉。
2. **数据来源**保持默认 **`Olist 电商 9 表（公开基准）`**（自动读取 `agentos/data/olist/` 下的 9 张 CSV，共 155 万原始行）。
3. **业务说明**保持默认（或改成你自己的要求，例如：*“在下单时点预测高逾期风险订单与送达天数，结合卖家历史逾期率与差评主题输出分级处置建议，高金额订单转人工审批”*）。
4. **编排方式**：
   * 未装 Codex CLI 的用户直接点 **「开始构建与盲测」**（默认 `内置编排 + SOTA`）；
   * 已登录 Codex CLI 的用户可展开「高级选项」切换为 **`Codex 多 Agent`** 再点击开始。
5. **观察结果**：
   * 顶部 5 步点阵流水线实时推进并显示耗时与事件播报（本地模式约 12 秒完成）；
   * 完成后主屏呈现 Olist 盲测成绩：**送达预测误差 MAE 直降 45.8%（6.85 天 vs 官方 12.64 天）**、**ROC-AUC `0.6793` vs 基线 `0.4318`**、**5/5 门禁通过**；
   * 点击流水线任意节点（如「数据处理 Agent」看 9 表防膨胀映射、「预置 SOTA Skills」看已装配的 7 个算法、「3 个运行期子 Agent」看 Codex 协作结果与 `.jsonl` 轨迹）；
   * 后台已自动封存冻结包 `agentos-frozen-*.zip`（含 `skills/gbdt_model.joblib` 与 `checksums.json`）。

#### 第二步：进入独立客户交付页处理今日新订单（`/deliver`）
1. 在 `/builder` 右上角点击 **「客户交付页 ↗」**（或直接打开 `http://127.0.0.1:8766/deliver`），系统自动加载刚刚冻结的 Olist 专家版本。
2. **测试正常新订单批次**：
   * 点击左侧 **「模拟导入新数据」**（自动从 Olist 最新留出段抽取 `olist_today_new_orders.csv` 共 45 笔未见真实订单）；
   * 在「今日业务说明」下方点一下快捷胶囊 **`大促爆单，优先排查超 R$200 订单`**，点击 **「开始专家诊断」**；
   * 顶部 4 步多智能体画布依次点亮绿灯：前置门禁放行 45 行 → Agent 2 经 SHA-256 验真加载 `gbdt_model.joblib` 筛出 Top 8 高风险订单 → Agent 3 输出证据与处置建议（若已配外部 LLM 则显示 `LLM · <模型名>`）；
   * 点击第一条高危订单（例如 `订单 93d7e1f0c5…`），右侧抽屉清晰展示：**观测事实**（*跨州距离 85 km，承诺送达 2.3 天，冻结回归模型预计送达 12.5 天，金额 R$217*）+ **关联线索** + **建议处置动作**；
   * 点击 **「批准执行」**，实时生成唯一审计回执（如 `RCP-1227-CFDC0E`），画布第 4 步同步更新为 `已审批 1/8 条`；点击右上角 **「导出待办 Excel」** 或 **「晨报预览」** 即可查看最终业务交付件。
3. **测试防幻觉安全熔断**：
   * 点击左侧 **「测试缺数熔断」**（加载故意缺失 `geo_distance_km` 且大面积空值的 `olist_today_dirty_sample.csv`）；
   * 观察画布第 1 步 `前置门禁` 亮琥珀色 **「触发缺数熔断」**，下游 3 个节点自动标为 **「已跳过」**，页面提示补数，验证系统绝不在缺数时胡乱猜测。

---

## 6. 当前工程边界与后续演进

1. **运行期工作流拓扑**：当前交付端采用固定的 4 步安全串联骨架（前置门禁 → 批处理排序 → 证据研判 → 人工审批），Agent 名称、职责、Skills 装配与模型权重均由构建期动态生成；后续可扩展为按 `agent_graph.json` 动态调度任意 DAG 节点与条件分支。
2. **未知多表自动语义建模**：当前 Olist 9 表具备完整多表防膨胀管道，自有上传暂支持单表自动清洗建模；后续计划扩展任意多表主外键自动发现与跨表语义层。
3. **线上反馈闭环与权威榜单**：后续可将交付页的审批结果与事后真实履约标签自动回流至 `/builder` 触发漂移复评与版本迭代，并接入 `RelBench` / `ERP-Bench` 做持续公开评测。
