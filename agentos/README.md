# AgentOS 数据价值工作台

## 从数据开始

在首页或 Studio 点击「从数据开始」。自主构建需要本机已登录的 Codex CLI、支持 Zstandard 的 tar。安装 scikit-learn 可增加原始字段和节点特征的决策树对照。

1. 下载合成示例或上传 UTF-8 CSV。使用一张每日快照表，含一个 YYYY-MM-DD 日期列、对象标识及有变化的数值字段。可选择的事件包括归零、出现正值、超过开发集第 90 分位或低于第 10 分位。至少 45 个日期，每天每对象一行，至多 5 万行、64 列、8 MB。列名用中英文标识符。请剔除事后才可见的字段。
2. 确认允许发送字段名及开发统计。默认由 Codex 协调知识、指标和专家审阅角色，可切换单 Agent。按日期切分约 50% 开发、25% 验证和 25% 留出。模型选择对象、目标、未来 1–7 日事件窗口、计算图和朴素对照。计算节点支持受限算术、均值、滞后、极值和绝对值。
3. 按每日五个复核席位对照。最多三次调用，验证未胜过对照时可修订节点。留出结果不反馈给模型。研究版可以在独立验证页上传构建期以后的快照，查看最后一天的排序和证据。
4. 通过验证及留出对照后可批准只读影子运行。保持服务器运行，通过界面提交后续日快照，或先写临时文件再原子改名为 CSV 放入版本的 `runs/discovery/<版本>/inbox/`。调度器处理后给文件追加接收或拒收后缀。异常暂停后可重新批准并提交更正批次。有兼容旧版本时可回滚。当前适合本机单租户，计算结果、对象标识、影子快照及审计记录保留在本机 runs 目录。

解压专家包后用 Python 3.11+ 标准库执行 `python -I src/agentos-run --package . --input snapshot.csv --output out`。输入需包含完整历史窗口，结果见 `out/decisions.json`。包内 YAML 使用 JSON 兼容格式。

运行 `python -m unittest test_discovery` 回归。浏览器验收需 Chrome 和 websocket-client，`python browser_acceptance.py --discovery` 查验已有版本，`--discovery-build` 会用合成表发起真实构建。运行 `python expert_acceptance.py <版本>` 验收合成样例包与吞吐。独立验收方使用 `python expert_audit.py --version <版本> --input future.csv --ledger <独立台账目录>` 复评新数据。需包含 14 天预热期和至少四个完整标签窗口，固定台账内相同快照只接收一次。台账与未公开测试集由验收方保管。

## 本地启动

需要 Python 3.12 或更新版本。应用使用 Python 标准库，公开样本已放在 `data/`。

```powershell
cd 'D:\Project\数据转换\agentos'
python app.py serve
```

打开 http://127.0.0.1:8766 。Windows 也可以双击 `启动工作台.cmd`，脚本会自动打开浏览器。工作台运行期间请保留启动窗口。端口占用时可运行 `python app.py serve --port 0 --open`，由系统选择端口。

首次打开会运行本地订单履约样本。切换异常场景后点击「运行转换」。两个场景均可导入符合界面字段要求的 UTF‑8 CSV。工作区仅监听回环地址，运行记录存放在 `runs/`。完整运行包含数据画像、口径与数值、知识卡、专家规格、交接记录，以及可下载的 Skill 包。

## 模型和 Codex 模式

| 模式 | 数据 | 模型 |
| --- | --- | --- |
| 本地规则 | 公开样本或本地 CSV | 无 |
| Codex 多 Agent | 公开样本摘要 | GPT‑6 Luna，标准档，低推理强度 |

Codex 模式需要可用的 Codex CLI 和有效登录。测试目标为 CLI 0.163.0。运行 `codex login status` 查看登录状态。主线程和三个子角色均固定为 `gpt-6-luna`。模型不可用时运行会显示错误。Codex 保存本次会话以支持子线程，工作台保存原生 JSONL 与已提取的协作事件。通信页展示任务派发、子线程回传及父线程汇总。没有可读正文的消息只保留其可见记录。每次允许一个 Codex 运行，单次时限为六分钟。

[Codex 模型说明](https://learn.chatgpt.com/docs/models) · [Codex 模型积分费率](https://learn.chatgpt.com/docs/pricing?codex-pricing-plans=individual)

## 命令行和场景复用

```powershell
python app.py analyze fulfillment
python app.py analyze anomaly --csv .\cpu-export.csv
python app.py analyze anomaly --codex
```

从本应用目录启动 Codex 可显式使用 `$agentos-fulfillment` 或 `$agentos-anomaly`。导出的 ZIP 包含 `.agents/skills/` 和 `.codex/agents/`，可解压到该应用目录使用。解压同名场景包会替换该场景已安装版本。包内证据为运行快照，Skill 对新输入会重新执行分析。专家定义中的新 KPI 带有补数要求，可计算的业务指标由程序生成。

## 数据与解释边界

- **Olist 订单履约**。原作者 Olist，CC BY‑NC‑SA 4.0。本地样本经公开教学镜像取得，裁剪为 6 列，去除了客户 ID，保留 99,441 订单记录。用于本地研究验证。订单归到购买月，逾期以自然日比较。交接时间可指出优先排查的环节，判责需要其他业务日志。 [原始数据卡](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) · [下载镜像](https://github.com/labzinho/dataset-olist)
- **NAB CPU 异常**。Numenta NAB 的 `realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv`，4,032 个观测点。保留该序列的标注窗口和仓库 MIT 许可文本。应用用时间留出段做简单窗口命中比较，真实根因需要关联部署、值班记录及多指标。 [原始仓库](https://github.com/numenta/NAB) · [原始数据](https://raw.githubusercontent.com/numenta/NAB/master/data/realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv)
- **本地 CSV**。应用存储汇总结果、证据和 SHA‑256，以及最多 12 条优先复核记录。复核记录包含订单 ID 与两类送达日期，或告警时间与 CPU 值。原始上传表留在单次运行的内存中，Skill 导出只包含聚合证据。自带数据要先核对列含义、单位和时区。异常场景当前接受 0–100 的 CPU 百分数与无时区的同一参考时间，导入文件无标注窗口。

[详细研发与试点计划](./开发计划.md)

## AgentOS v2 Studio

启动后打开 `http://127.0.0.1:8766/studio`，或从原工作台右上角进入。

1. 在「离线构建」选择场景、训练与验证来源以及构建方式。内置案例按完成时间或采样时间分为约 50% 训练、20% 验证、30% 测试。自有 CSV 应分成三份，时间区间不重叠。Codex 构建使用 GPT‑6 Luna，模型收到训练阶段的汇总证据。
2. 构建完成后选择「发布版本」。执行图上的节点支持查看工具、端口、触发条件、超时、预算和降级。构建交接与最终执行图分别显示。下载包包含契约、Skill、Agent 配置和验证记录。
3. 在「在线测试」选择已发布版本和独立测试集。可以暂停、继续和停止。停止会等待正在执行的输入单元收尾。时序按输入点处理，履约按已完成订单批次累积。页面重连时从最近收到的序号续读。服务退出后的中断运行保留事件记录，可以重新发起一次测试。启用 Codex 的版本对每次回放最多发起 3 次研判调用。
4. 在「基准排行榜」查看 TSB‑AD‑U Eval‑350 的公开对照及 NAB 因果回放结果。下载的 JSON 包含冻结版本、基线复现、逐序列分数、覆盖率和失败记录。官方公开对照采用工具链发布的原始 350 序列结果表。

基准评测使用独立入口。本机复现环境为 Python 3.12.7、NumPy 1.26.4、pandas 2.2.2、SciPy 1.13.1、scikit-learn 1.5.1、statsmodels 0.14.2、Torch 2.6.0 和 hurst 0.0.5。基准缓存来源与哈希见 `runs/benchmark-cache/sources.json`。

```powershell
python benchmark_fetch.py
python -m pip install --no-deps --target runs/benchmark-cache/deps hurst==0.0.5
python benchmark.py prepare
python benchmark.py develop
python benchmark.py freeze --version <已发布的验证候选版本>
python benchmark.py final
```

最终批次可在同一冻结版本下从检查点续跑。结果公开后，程序会拒绝重新使用该批次选型。TSB‑AD‑U 榜采用官方批量归一化并按序列训练前缀初始化。NAB 榜沿时间顺序运行，使用各序列前 20% 暖机，阈值倍数仅由开发序列选定。两套协议的排名分别解读。

NAB 本地榜的排序分为 `2 × 命中窗口 ÷ (命中窗口 + 完整窗口 + 窗口外告警点)`。两条方法使用同一切分，表中同时报告窗口召回、窗口外告警、命中延迟和本机耗时。

发布后运行 `python benchmark_reproduce.py`，可按逐序列结果复算分数与名次。添加 `--rerun` 会在独立目录使用同一个冻结版本重跑整套基准，并比较分数和覆盖率。

[技术总监评审标准及迭代记录](./评审记录.md)

## 电商订单与售后处置

在 Studio 选「电商订单与售后处置」，以合成案例构建并发布，然后在「在线测试」运行留出案例。运行时可查看订单快照及物流、退换货和取消申请的规则结论。测试结束后可批准或拒绝待审批动作。批准写入该次运行的模拟工单。同一订单与动作在同一次运行内共用回执。Codex 构建版本在缺少证据时可调用售后研判 Agent，研判建议随案件显示，由业务策略和审批控制执行。

CSV 字段为 `case_id,order_id,timestamp,intent,order_status,promised_date,delivered_date,customer_confirmed`。训练、验证和测试按时间和订单分开。日期格式为 `YYYY-MM-DD`，观测时间使用同一业务时区。请求类型支持 `delivery,return,exchange,cancel,other`，订单状态支持 `pending,shipped,delivered,cancelled,unknown`，客户确认填 `yes` 或 `no`。验证和测试可选 `expected` 结果列，取值见 [零售处置结果](./retail.py)。上传的结果列在对应分区执行结束后用于评分。

已有 Python 方法可通过适配器嵌入计算节点。部署者设置 `AGENTOS_RETAIL_METHOD_SCRIPT` 指向其信任的本地 Python 适配脚本，启动工作台后选择「已安装方法」。脚本从标准输入读取 JSON，包含 `order`（省略案件和订单标识）和 `policy`，在标准输出返回 JSON，例如 `{"decision":"manual_review"}`。脚本可复用已有模型、规则或服务，工作流检查它的处置结论和客户确认。脚本最多运行 10 秒，脚本哈希随发布包冻结，错误及版本不一致在回放中转人工。可用 `python retail.py <csv> --method installed` 单独运行同一入口。脚本作为部署者安装的本地程序运行。

运行 `python -m unittest test_retail test_app test_studio test_benchmark` 重跑回归，运行 `python browser_acceptance.py --retail` 复验零售发布、实时回放、审批和小屏布局。浏览器验收结果写入 `runs/reviews/browser-retail/`。
