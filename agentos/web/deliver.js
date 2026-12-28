(() => {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  let buildId = null;
  let expertMeta = null;
  let currentCsv = "";
  let currentFilename = "";
  let activeRecord = null;
  let activeFilter = "all";
  let activeDrawerCaseId = null;
  let llmConfig = { enabled: false, base_url: "", model: "", has_api_key: false, api_key_preview: "" };

  const LLM_PRESETS = {
    deepseek: { base_url: "https://api.deepseek.com/v1", model: "deepseek-chat" },
    qwen: { base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1", model: "qwen-plus" },
    openai: { base_url: "https://api.openai.com/v1", model: "gpt-4o-mini" },
    ollama: { base_url: "http://127.0.0.1:11434/v1", model: "qwen2.5:7b" },
  };

  const ICO_CHEVRON = `<svg class="ico-sm" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg>`;
  const ICO_CHECK = `<svg class="ico-sm" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`;
  const ICO_SHIELD = `<svg class="ico-sm" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>`;
  const ICO_CPU = `<svg class="ico-sm" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/></svg>`;
  const ICO_LAYERS = `<svg class="ico-sm" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>`;
  const ICO_USER_CHECK = `<svg class="ico-sm" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="8.5" cy="7" r="4"/><polyline points="17 11 19 13 23 9"/></svg>`;

  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));

  async function api(url, options) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `请求失败 (${res.status})`);
    return data;
  }

  function openDrawer(eyebrow, title, html) {
    $("#drawer-eyebrow").textContent = eyebrow;
    $("#drawer-title").textContent = title;
    $("#drawer-body").innerHTML = html;
    $("#drawer-backdrop").hidden = false;
  }

  function closeDrawer() {
    $("#drawer-backdrop").hidden = true;
    activeDrawerCaseId = null;
  }

  function setLoadedFile(name, text) {
    currentCsv = text;
    currentFilename = name;
    const rows = Math.max(0, text.trim().split(/\r?\n/).length - 1);
    $("#dropzone").classList.add("loaded");
    $("#drop-title").textContent = name;
    $("#drop-sub").textContent = `已加载 ${rows} 条记录`;
    $("#error-box").hidden = true;
  }

  function renderQuickNotes(taskType) {
    const map = {
      olist_fulfillment: ["大促爆单，优先排查超 R$200 订单", "重点关注东北部州延迟风险"],
      equipment_pdm: ["重点关注 A区精加工 高温与振动", "按停机风险从高到低排班"],
      stockout_warning: ["周末大促优先保障生鲜乳品", "聚焦库存不足 3 天高毛利 SKU"],
    };
    const items = map[taskType] || map.olist_fulfillment;
    $("#quick-notes").innerHTML = items.map((t) => `<button type="button" class="q-pill">${esc(t)}</button>`).join("");
    $$(".q-pill").forEach((btn) => btn.addEventListener("click", () => { $("#business-note").value = btn.textContent; }));
  }

  function getWorkflowNodes(rec) {
    const subs = expertMeta?.agent_graph?.sub_agents || [];
    const guardAgent = subs[2] || { name: "合规与漂移守卫", responsibility: "执行清洗契约、PII 脱敏与缺数熔断检查。", skills: [], runtime_budget: "前置确定性门禁" };
    const riskAgent = subs[0] || { name: "风险预测专家", responsibility: "批量运行冻结 SOTA 模型并输出风险排序。", skills: [], runtime_budget: "纯确定性批处理" };
    const advAgent = subs[1] || { name: "归因与处置顾问", responsibility: "生成可核验证据、处置建议与审批分级。", skills: [], runtime_budget: "受控 Top-K 研判" };

    const shortName = (n) => String(n || "").replace(/^子\s*Agent\s*\d+\s*·\s*/, "");
    const isDirty = rec && rec.status === "needs_data";
    const isDone = rec && rec.status === "completed";
    const decidedCnt = isDone ? (rec.cases || []).filter((c) => c.status !== "pending").length : 0;
    const totalCases = isDone ? (rec.cases || []).length : 0;

    return [
      {
        id: "guard",
        role: "Agent 1 · 前置门禁",
        title: shortName(guardAgent.name),
        icon: ICO_SHIELD,
        status: isDirty ? "blocked" : isDone ? "done" : "idle",
        meta: isDirty ? "触发缺数熔断" : isDone ? `已放行 ${rec.rows_processed} 行` : "清洗 · PII · 漂移",
        agent: guardAgent,
        trace: isDirty ? rec.safety_notice : isDone ? `本次批次 ${rec.filename}（${rec.rows_processed} 行）通过冻结清洗契约与缺失率门禁。` : "等待上传数据批次。",
      },
      {
        id: "risk",
        role: "Agent 2 · 批处理排序",
        title: shortName(riskAgent.name),
        icon: ICO_CPU,
        status: isDirty ? "skipped" : isDone ? "done" : "idle",
        meta: isDirty ? "已跳过" : isDone ? `筛出 Top ${rec.summary.flagged}` : "SOTA 风险打分",
        agent: riskAgent,
        trace: isDirty
          ? "上游门禁阻断，跳过推理防止幻觉。"
          : isDone
            ? `推理引擎：${rec.inference_engine || "frozen_sklearn_gbdt"}。完成 ${rec.rows_processed} 条记录真实打分，筛出 ${rec.summary.flagged} 条高优待办（其中 ${rec.summary.high_risk} 条高危）。`
            : "等待前置门禁放行。",
      },
      {
        id: "advisor",
        role: "Agent 3 · 证据研判",
        title: shortName(advAgent.name),
        icon: ICO_LAYERS,
        status: isDirty ? "skipped" : isDone ? "done" : "idle",
        meta: isDirty
          ? "已跳过"
          : isDone
            ? (rec.advisor_engine && rec.advisor_engine.startsWith("llm_advisor")
              ? `LLM · ${rec.advisor_engine.replace(/^llm_advisor\s*\(|\)$/g, "")}`
              : `挽损 ¥${Number(rec.summary.estimated_saved_cny).toLocaleString("zh-CN")}`)
            : (llmConfig.enabled && llmConfig.model ? `LLM 就绪 · ${llmConfig.model}` : "确定性模板就绪"),
        agent: advAgent,
        trace: isDirty
          ? "上游门禁阻断，未生成处置建议。"
          : isDone
            ? `研判引擎：${rec.advisor_engine || "deterministic_template"}。${rec.advisor_fallback ? rec.advisor_fallback + " " : ""}已为 ${totalCases} 条案件生成「观测事实 + 关联线索」与处置建议。`
            : "等待高优候选清单。",
      },
      {
        id: "human",
        role: "Step 4 · 人机协同",
        title: "人工审批与回执",
        icon: ICO_USER_CHECK,
        status: isDirty ? "skipped" : isDone && decidedCnt > 0 ? "done" : "idle",
        meta: isDirty ? "待补数重跑" : isDone ? `已审批 ${decidedCnt}/${totalCases} 条` : "审批落盘留痕",
        agent: {
          name: "人工审批与审计回执",
          responsibility: "高风险与高价值处置动作强制由业务负责人拍板，生成唯一回执编号并支持导出 Excel 清单。",
          skills: [],
          runtime_budget: "100% 人工可控 · 审计留痕",
        },
        trace: isDone ? `当前已完成 ${decidedCnt}/${totalCases} 条待办审批，可随时点击任意行补充审批或导出 CSV。` : "等待待办清单生成。",
      },
    ];
  }

  function renderWorkflow(rec) {
    const nodes = getWorkflowNodes(rec);
    $("#wf-state-label").textContent = !rec
      ? "就绪 · 等待数据输入"
      : rec.status === "needs_data"
        ? "已在前置门禁安全熔断"
        : `已完成 · ${rec.rows_processed} 行 → ${rec.summary.flagged} 条待办`;

    $("#wf-track").innerHTML = nodes.map((n, idx) => `
      <button type="button" class="wf-node" data-status="${esc(n.status)}" data-wf-idx="${idx}">
        <div class="wf-node-top">
          <span class="wf-icon">${n.icon}</span>
          <span class="wf-dot"></span>
        </div>
        <span class="wf-role">${esc(n.role)}</span>
        <strong>${esc(n.title)}</strong>
        <small>${esc(n.meta)}</small>
      </button>
      ${idx < nodes.length - 1 ? `<div class="wf-edge" aria-hidden="true"></div>` : ""}
    `).join("");

    $$("[data-wf-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const node = nodes[Number(btn.dataset.wfIdx)];
        if (!node) return;
        const skills = node.agent.skills || [];
        openDrawer(node.role, node.title, `
          <div class="d-box ${node.status === "done" ? "signal-ok" : "signal-emphasis"}">
            <h4>本次运行状态</h4>
            <p>${esc(node.trace)}</p>
          </div>
          <div class="d-box">
            <h4>冻结职责定义</h4>
            <p>${esc(node.agent.responsibility)}</p>
            <div class="meta-text" style="margin-top:6px;">${esc(node.agent.runtime_budget || "")}</div>
          </div>
          ${skills.length ? `
            <div class="d-box">
              <h4>已挂载的冻结 SOTA Skills</h4>
              <div class="pill-list">${skills.map((s) => `<span class="tag">${esc(s)}</span>`).join("")}</div>
            </div>` : ""}
          ${node.id === "advisor" ? `
            <div>
              <button type="button" class="btn-outline" id="drawer-open-llm">配置 Agent 3 外部 LLM 接口</button>
            </div>` : ""}
        `);
        if (node.id === "advisor") {
          $("#drawer-open-llm")?.addEventListener("click", () => {
            closeDrawer();
            openLlmDrawer();
          });
        }
      });
    });
  }

  function openLlmDrawer() {
    $("#llm-enabled").checked = Boolean(llmConfig.enabled);
    $("#llm-base-url").value = llmConfig.base_url || "";
    $("#llm-model").value = llmConfig.model || "";
    $("#llm-api-key").value = "";
    $("#llm-key-status").textContent = llmConfig.has_api_key
      ? `当前已保存密钥：${llmConfig.api_key_preview}（留空则保持不变）`
      : "当前未保存 API Key（本地 Ollama 可留空）";
    $("#llm-feedback").hidden = true;
    $("#llm-drawer-backdrop").hidden = false;
  }

  function closeLlmDrawer() {
    $("#llm-drawer-backdrop").hidden = true;
  }

  function showLlmFeedback(msg, isError = false) {
    const el = $("#llm-feedback");
    el.hidden = false;
    el.className = isError ? "llm-feedback error" : "llm-feedback";
    el.textContent = msg;
  }

  async function saveLlmConfig() {
    $("#llm-save-btn").disabled = true;
    try {
      llmConfig = await api("/api/deliver/llm-config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          enabled: $("#llm-enabled").checked,
          base_url: $("#llm-base-url").value,
          model: $("#llm-model").value,
          api_key: $("#llm-api-key").value,
        }),
      });
      $("#llm-api-key").value = "";
      $("#llm-key-status").textContent = llmConfig.has_api_key
        ? `当前已保存密钥：${llmConfig.api_key_preview}`
        : "当前未保存 API Key";
      renderWorkflow(activeRecord);
      showLlmFeedback(llmConfig.enabled ? `已保存并启用 Agent 3 LLM（${llmConfig.model}）` : "已保存（当前使用确定性模板模式）");
    } catch (err) {
      showLlmFeedback(err.message, true);
    } finally {
      $("#llm-save-btn").disabled = false;
    }
  }

  async function testLlmConfig() {
    $("#llm-test-btn").disabled = true;
    showLlmFeedback("正在测试模型连通性...");
    try {
      const res = await api("/api/deliver/llm-config/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          base_url: $("#llm-base-url").value,
          model: $("#llm-model").value,
          api_key: $("#llm-api-key").value,
        }),
      });
      showLlmFeedback(`连通成功 · 模型 ${res.model} 回复：${res.reply}`);
    } catch (err) {
      showLlmFeedback(err.message, true);
    } finally {
      $("#llm-test-btn").disabled = false;
    }
  }

  function openSpecsDrawer() {
    if (!expertMeta) return;
    const subs = expertMeta.agent_graph?.sub_agents || [];
    openDrawer("冻结系统说明", "已冻结的数字专家能力与边界", `
      <div class="d-box signal-emphasis">
        <h4>版本与校验指纹</h4>
        <p class="mono">版本 ${esc(buildId.slice(0, 10))} · SHA256 ${esc((expertMeta.sha256 || "").slice(0, 16))}…</p>
        <div class="meta-text">冻结时间：${esc((expertMeta.frozen_at || "").replace("T", " "))}</div>
      </div>
      ${subs.map((sa) => `
        <div class="d-box">
          <div class="d-box-title">${esc(sa.name)}</div>
          <p>${esc(sa.responsibility)}</p>
          <div class="meta-text">${esc(sa.runtime_budget)}</div>
        </div>
      `).join("")}
    `);
  }

  async function decide(caseId, decision) {
    try {
      const updated = await api(`/api/deliver/${buildId}/runs/${activeRecord.id}/decide`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ case_id: caseId, decision }),
      });
      renderRecord(updated);
      if (activeDrawerCaseId === caseId) {
        const c = updated.cases.find((x) => x.case_id === caseId);
        if (c) openCaseDrawer(c);
      }
    } catch (err) {
      $("#error-box").hidden = false;
      $("#error-box").textContent = err.message;
    }
  }

  function openCaseDrawer(c) {
    activeDrawerCaseId = c.case_id;
    const statusLabel = { approved: "已批准执行", escalated: "已转人工复核", ignored: "已忽略", pending: "待审批" };
    openDrawer(`${c.case_id} · ${c.risk_level}（${c.risk_prob}%）`, c.entity, `
      <div class="d-box">
        <h4>案件概要</h4>
        <p class="d-box-title">${esc(c.subtitle)}</p>
        <div class="meta-text">预计挽损 ¥${Number(c.estimated_saved_cny || 0).toLocaleString("zh-CN")}${c.receipt_id ? ` · 回执 ${esc(c.receipt_id)}（${esc(statusLabel[c.status])}）` : ""}</div>
      </div>
      <div class="d-box">
        <h4>观测事实</h4>
        <p>${esc(c.facts)}</p>
      </div>
      <div class="d-box">
        <h4>关联线索</h4>
        <p>${esc(c.clues)}</p>
      </div>
      ${c.advisor_note ? `
        <div class="d-box signal-ok">
          <h4>Agent 3 深度研判（LLM）</h4>
          <p>${esc(c.advisor_note)}</p>
        </div>` : ""}
      <div class="d-box signal-emphasis">
        <h4>建议处置动作</h4>
        <p class="d-box-title">${esc(c.action)}</p>
      </div>
      <div class="drawer-actions">
        <button type="button" class="btn-decide approve" data-d-act="approved">${ICO_CHECK}<span>批准执行</span></button>
        <button type="button" class="btn-decide escalate" data-d-act="escalated">转人工复核</button>
        <button type="button" class="btn-decide" data-d-act="ignored">忽略</button>
      </div>
    `);
    $$("[data-d-act]").forEach((btn) => {
      btn.addEventListener("click", () => decide(c.case_id, btn.dataset.dAct));
    });
  }

  async function refreshBatches() {
    const items = await api(`/api/deliver/${buildId}/runs`);
    $("#batch-count").textContent = String(items.length);
    if (!items.length) {
      $("#batch-list").innerHTML = `<p class="meta-text">暂无执行记录</p>`;
      return;
    }
    $("#batch-list").innerHTML = items.slice(0, 6).map((b) => `
      <button type="button" class="batch-item ${activeRecord && b.id === activeRecord.id ? "active" : ""}" data-batch="${esc(b.id)}">
        <div class="batch-top">
          <span>${esc(b.filename)}</span>
          <span>${b.status === "needs_data" ? "熔断" : `${b.flagged} 条`}</span>
        </div>
        <div class="meta-text">${b.rows_processed} 行 · ${esc((b.created_at || "").slice(5, 16).replace("T", " "))}</div>
      </button>
    `).join("");

    $$(".batch-item").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const rec = await api(`/api/deliver/${buildId}/runs/${btn.dataset.batch}`);
        renderRecord(rec);
        await refreshBatches();
      });
    });
  }

  function renderCases() {
    if (!activeRecord) return;
    const statusLabel = { approved: "已批准", escalated: "转人工", ignored: "已忽略" };
    const filtered = (activeRecord.cases || []).filter((c) => activeFilter === "all" || c.status === activeFilter);
    if (!filtered.length) {
      $("#cases-list").innerHTML = `<p class="meta-text">当前筛选下暂无待办。</p>`;
      return;
    }
    $("#cases-list").innerHTML = filtered.map((c) => `
      <div class="case-row ${esc(c.status)}" data-row-case="${esc(c.case_id)}">
        <span class="risk-pill ${c.risk_level.includes("高") ? "" : "mid"}">${c.risk_prob}%</span>
        <div class="entity-cell">
          <strong>${esc(c.entity)}</strong>
          <small>${esc(c.subtitle)}</small>
        </div>
        <div class="action-cell">${esc(c.action)}</div>
        <div class="row-controls">
          ${c.status === "pending"
            ? `<button type="button" class="btn-approve-sm" data-quick-approve="${esc(c.case_id)}">批准</button>`
            : `<span class="receipt-pill ${esc(c.status)}">${esc(statusLabel[c.status] || c.status)} · ${esc(c.receipt_id || "")}</span>`}
          <span class="detail-link"><span>详情</span>${ICO_CHEVRON}</span>
        </div>
      </div>
    `).join("");

    $$("[data-quick-approve]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        decide(btn.dataset.quickApprove, "approved");
      });
    });

    $$("[data-row-case]").forEach((row) => {
      row.addEventListener("click", () => {
        const c = activeRecord.cases.find((x) => x.case_id === row.dataset.rowCase);
        if (c) openCaseDrawer(c);
      });
    });
  }

  function renderRecord(rec) {
    activeRecord = rec;
    renderWorkflow(rec);
    $("#welcome-state").hidden = true;
    $("#open-briefing").disabled = rec.status !== "completed";

    if (rec.status === "needs_data") {
      $("#safety-alert").hidden = false;
      $("#safety-text").textContent = rec.safety_notice;
      $("#result-area").hidden = true;
      $("#export-csv-top").hidden = true;
      return;
    }

    $("#safety-alert").hidden = true;
    $("#result-area").hidden = false;
    $("#kpi-total").textContent = String(rec.summary.total_rows);
    $("#kpi-flagged").textContent = String(rec.summary.flagged);
    $("#kpi-high-sub").textContent = rec.summary.high_risk ? `${rec.summary.high_risk} 条为高/极高风险` : "";
    $("#kpi-saved").textContent = `¥${Number(rec.summary.estimated_saved_cny || 0).toLocaleString("zh-CN")}`;
    $("#export-csv-top").hidden = false;
    $("#export-csv-top").href = `/api/deliver/${buildId}/runs/${rec.id}/csv`;

    if (rec.business_note) {
      $("#note-banner").hidden = false;
      $("#note-banner").innerHTML = `<strong>今日业务说明：</strong>${esc(rec.business_note)}`;
    } else {
      $("#note-banner").hidden = true;
    }

    renderCases();
  }

  function openBriefingModal() {
    if (!activeRecord) return;
    const top3 = (activeRecord.cases || []).slice(0, 3);
    $("#briefing-body").innerHTML = `
      <div class="chat-title">${esc(activeRecord.expert_name)} · 今日预警晨报</div>
      <div class="meta-text">扫描 ${activeRecord.summary.total_rows} 条 · 待办 ${activeRecord.summary.flagged} 条 · 预计挽损 ¥${Number(activeRecord.summary.estimated_saved_cny).toLocaleString("zh-CN")}</div>
      ${top3.map((c, i) => `
        <div class="chat-item ${c.risk_level.includes("高") ? "" : "mid"}">
          <strong>${i + 1}. ${esc(c.entity)}（${c.risk_prob}%）</strong>
          <div class="chat-fact">${esc(c.facts)}</div>
          <div class="chat-act">${esc(c.action)}</div>
        </div>
      `).join("")}
    `;
    $("#briefing-modal").hidden = false;
  }

  async function runDiagnosis() {
    $("#error-box").hidden = true;
    if (!currentCsv) {
      $("#error-box").hidden = false;
      $("#error-box").textContent = "请先上传 CSV 文件，或点击「模拟导入新数据」";
      return;
    }
    $("#run-btn").disabled = true;
    $("#run-btn-text").textContent = "诊断中...";
    try {
      const rec = await api(`/api/deliver/${buildId}/runs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          csv: currentCsv,
          filename: currentFilename || "uploaded.csv",
          business_note: $("#business-note").value,
        }),
      });
      activeFilter = "all";
      $$(".filter-btn").forEach((b) => b.classList.toggle("active", b.dataset.filter === "all"));
      renderRecord(rec);
      await refreshBatches();
    } catch (err) {
      $("#error-box").hidden = false;
      $("#error-box").textContent = err.message;
    } finally {
      $("#run-btn").disabled = false;
      $("#run-btn-text").textContent = "开始专家诊断";
    }
  }

  async function loadSample(dirty) {
    $("#error-box").hidden = true;
    try {
      const data = await api(`/api/deliver/${buildId}/sample?dirty=${dirty ? "1" : "0"}`);
      setLoadedFile(data.filename, data.csv);
      await runDiagnosis();
    } catch (err) {
      $("#error-box").hidden = false;
      $("#error-box").textContent = err.message;
    }
  }

  async function init() {
    const match = window.location.pathname.match(/^\/deliver\/([0-9a-f]{32})$/);
    buildId = match ? match[1] : (await api("/api/deliver/latest")).build_id;
    expertMeta = await api(`/api/deliver/${buildId}/meta`);
    llmConfig = await api("/api/deliver/llm-config").catch(() => llmConfig);
    $("#expert-name").textContent = expertMeta.name;
    $("#expert-meta").textContent = `版本 ${buildId.slice(0, 8)} · 每日 Top ${expertMeta.top_k}`;
    $("#download-zip").hidden = false;
    $("#download-zip").href = `/api/builder/runs/${buildId}/bundle`;
    renderQuickNotes(expertMeta.schema?.task_type);
    renderWorkflow(null);

    const dropzone = $("#dropzone");
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", async (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) setLoadedFile(file.name, await file.text());
    });
    $("#file-input").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (file) setLoadedFile(file.name, await file.text());
    });

    $("#load-clean-sample").addEventListener("click", () => loadSample(false));
    $("#load-dirty-sample").addEventListener("click", () => loadSample(true));
    $("#run-btn").addEventListener("click", runDiagnosis);
    $("#open-llm-drawer").addEventListener("click", () => {
      $(".more-menu")?.removeAttribute("open");
      openLlmDrawer();
    });
    $("#llm-drawer-close").addEventListener("click", closeLlmDrawer);
    $("#llm-drawer-backdrop").addEventListener("click", (e) => {
      if (e.target === $("#llm-drawer-backdrop")) closeLlmDrawer();
    });
    $("#llm-save-btn").addEventListener("click", saveLlmConfig);
    $("#llm-test-btn").addEventListener("click", testLlmConfig);
    $$("[data-llm-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = LLM_PRESETS[btn.dataset.llmPreset];
        if (!p) return;
        $("#llm-base-url").value = p.base_url;
        $("#llm-model").value = p.model;
        $("#llm-enabled").checked = true;
      });
    });

    $("#open-specs-drawer").addEventListener("click", () => {
      $(".more-menu")?.removeAttribute("open");
      openSpecsDrawer();
    });

    $("#drawer-close").addEventListener("click", closeDrawer);
    $("#drawer-backdrop").addEventListener("click", (e) => { if (e.target === $("#drawer-backdrop")) closeDrawer(); });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeDrawer();
        closeLlmDrawer();
        $("#briefing-modal").hidden = true;
      }
    });

    $$(".filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeFilter = btn.dataset.filter;
        $$(".filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderCases();
      });
    });

    $("#open-briefing").addEventListener("click", openBriefingModal);
    $("#close-briefing").addEventListener("click", () => { $("#briefing-modal").hidden = true; });
    $("#briefing-modal").addEventListener("click", (e) => { if (e.target === $("#briefing-modal")) $("#briefing-modal").hidden = true; });

    await refreshBatches();
    const batches = await api(`/api/deliver/${buildId}/runs`);
    if (batches.length) {
      const rec = await api(`/api/deliver/${buildId}/runs/${batches[0].id}`);
      renderRecord(rec);
    }
  }

  init().catch((err) => {
    $("#expert-name").textContent = "未找到已冻结的专家系统";
    $("#error-box").hidden = false;
    $("#error-box").textContent = err.message;
  });
})();
