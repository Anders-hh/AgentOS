(() => {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  let meta = { presets: [], skills: [] };
  let uploadedCsv = null;
  let activeRun = null;
  let pollTimer = null;
  let clockTimer = null;

  const ICO_CHEVRON = `<svg class="ico-sm" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg>`;
  const ICO_CHECK = `<svg class="ico-sm" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`;
  const ICO_SHIELD = `<svg class="ico-sm" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>`;

  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));

  async function api(url, options) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `请求失败 (${res.status})`);
    return data;
  }

  function openCreateDrawer() {
    $("#create-drawer-backdrop").hidden = false;
  }

  function closeCreateDrawer() {
    $("#create-drawer-backdrop").hidden = true;
  }

  function openDrawer(eyebrow, title, html) {
    $("#drawer-eyebrow").textContent = eyebrow;
    $("#drawer-title").textContent = title;
    $("#drawer-body").innerHTML = html;
    $("#drawer-backdrop").hidden = false;
  }

  function closeDrawer() {
    $("#drawer-backdrop").hidden = true;
  }

  function renderPresetOptions() {
    const sel = $("#preset-select");
    sel.innerHTML = meta.presets.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join("")
      + `<option value="__custom__">上传自有 CSV 文件</option>`;
    applyPresetChoice();
  }

  function applyPresetChoice() {
    const val = $("#preset-select").value;
    if (val === "__custom__") {
      $("#custom-upload").hidden = false;
      return;
    }
    $("#custom-upload").hidden = true;
    uploadedCsv = null;
    const p = meta.presets.find((x) => x.id === val);
    if (p) {
      $("#brief").value = p.default_brief;
      $("#top-k").value = p.top_k;
    }
  }

  async function refreshHistory() {
    const runs = await api("/api/builder/runs");
    const sel = $("#history-select");
    if (!runs.length) {
      sel.innerHTML = `<option value="">暂无构建记录</option>`;
      return runs;
    }
    sel.innerHTML = runs.slice(0, 15).map((r) => {
      const ts = (r.created_at || "").slice(5, 16).replace("T", " ");
      const tag = r.frozen ? "已冻结" : r.status;
      return `<option value="${esc(r.id)}">${esc(r.name)} · ${esc(tag)} (${esc(ts)})</option>`;
    }).join("");
    if (activeRun) sel.value = activeRun.id;
    return runs;
  }

  function showStageDrawer(kind) {
    if (!activeRun) return;
    const run = activeRun;

    if (kind === "data") {
      const c = run.cleaning;
      if (!c) return openDrawer("Stage 1", "数据处理 Agent", `<p class="meta-text">正在清洗数据...</p>`);
      openDrawer("Stage 1 · 数据处理 Agent", "数据清洗、语义层与业务知识", `
        <div class="d-box signal-emphasis">
          <div class="d-box-title">原始 ${Number(c.raw_rows).toLocaleString("zh-CN")} 行 → 规范 ${Number(c.clean_rows).toLocaleString("zh-CN")} 行 · 修复 ${c.total_issues_fixed} 项</div>
          <div class="meta-text">时间范围：${esc(c.date_range.from)} 至 ${esc(c.date_range.through)}（${c.date_range.days} 天）</div>
        </div>
        ${c.tables ? `
          <div>
            <div class="drawer-subtitle">关联关系表（${c.tables.length} 张）</div>
            <table>
              <thead><tr><th>表名</th><th>行数</th><th>语义角色</th></tr></thead>
              <tbody>
                ${c.tables.map((t) => `<tr><td class="mono">${esc(t.table)}</td><td class="mono">${Number(t.rows).toLocaleString("zh-CN")}</td><td>${esc(t.role)}</td></tr>`).join("")}
              </tbody>
            </table>
          </div>` : ""}
        <div>
          <div class="drawer-subtitle">清洗与脱敏明细</div>
          ${c.issues_fixed.map((i) => `<div class="d-box"><strong>${esc(i.type)}（${i.count}）</strong><div class="meta-text">${esc(i.detail)}</div></div>`).join("")}
        </div>
        <div>
          <div class="drawer-subtitle">沉淀的业务知识卡</div>
          ${(run.knowledge || []).map((k) => `<div class="d-box"><strong>${esc(k.id)} · ${esc(k.title)}</strong> <span class="tag">${esc(k.tag)}</span><p>${esc(k.summary)}</p></div>`).join("")}
        </div>
        <details class="d-box">
          <summary class="d-box-title">确定性清洗管线 JSON</summary>
          <pre class="code-block">${esc(JSON.stringify(c.cleaning_pipeline, null, 2))}</pre>
        </details>
      `);
      return;
    }

    if (kind === "skills") {
      const selected = new Set(run.selected_skills || []);
      const mounted = meta.skills.filter((s) => selected.has(s.id));
      const others = meta.skills.filter((s) => !selected.has(s.id));
      openDrawer("Stage 2 · 预置 SOTA Skill 库", `已装配 ${mounted.length} / ${meta.skills.length} 个`, `
        ${mounted.map((sk) => `
          <div class="d-box signal-ok">
            <div class="row-between"><strong>${esc(sk.name)}</strong><span class="tag ok">已装配</span></div>
            <div class="mono-meta">${esc(sk.algorithm)} · ${esc(sk.category)}</div>
            <p>${esc(sk.description)}</p>
            <div class="mono-meta">参考：${esc(sk.paper_ref)}</div>
          </div>
        `).join("")}
        ${others.length ? `
          <details class="d-box">
            <summary class="d-box-title">其余 ${others.length} 个未启用预置 Skill</summary>
            <div class="pill-list">
              ${others.map((sk) => `<span class="tag">${esc(sk.name)}</span>`).join("")}
            </div>
          </details>` : ""}
      `);
      return;
    }

    if (kind === "agents") {
      const skillName = (id) => (meta.skills.find((s) => s.id === id) || {}).name || id;
      const ba = run.business_agent;
      const cx = run.codex;
      openDrawer("Stage 3 · 运行期多 Agent 拓扑", "业务编排与 3 个子 Agent", `
        ${ba ? `
          <div class="d-box ${cx?.enabled ? "signal-ok" : "signal-emphasis"}">
            <div class="row-between">
              <strong>业务编排 Agent（${esc(ba.engine)}）</strong>
              ${cx?.enabled ? `<span class="tag ok">Codex 真实协同</span>` : ""}
            </div>
            <p>${esc(ba.objective)}</p>
            <div class="meta-text">${esc(ba.privacy_boundary)}</div>
            ${cx?.enabled ? `<div style="margin-top:8px;"><a class="text-link" href="/api/builder/runs/${run.id}/trace" download>下载 Codex 原始多 Agent 轨迹 (.jsonl) ↓</a></div>` : ""}
          </div>` : ""}
        ${(run.sub_agents || []).map((sa) => `
          <div class="d-box">
            <div class="d-box-title">${esc(sa.name)}</div>
            <p>${esc(sa.responsibility)}</p>
            <div class="pill-list">${(sa.skills || []).map((sid) => `<span class="tag">${esc(skillName(sid))}</span>`).join("")}</div>
            <div class="meta-text">${esc(sa.runtime_budget)}</div>
          </div>
        `).join("")}
      `);
      return;
    }

    if (kind === "gate") {
      const ev = run.evaluation;
      if (!ev) return;
      openDrawer("Stage 4 · 独立盲测门禁", ev.verdict, `
        <p class="meta-text">${esc(ev.baseline_desc)}${ev.benchmark_ref ? " · " + esc(ev.benchmark_ref) : ""}</p>
        ${ev.gate_checks.map((c) => `
          <div class="d-box ${c.passed ? "signal-ok" : ""}">
            <div class="row-between"><strong>${esc(c.name)}</strong><span class="tag ${c.passed ? "ok" : "danger"}">${c.passed ? "通过" : "未通过"}</span></div>
            <div class="meta-text">${esc(c.detail)}</div>
          </div>
        `).join("")}
      `);
      return;
    }

    if (kind === "export") {
      const ex = run.export;
      if (!ex) return;
      openDrawer("Stage 5 · 冻结导出系统", ex.archive, `
        <div class="d-box signal-ok">
          <div class="d-box-title">${esc(ex.archive)}（${ex.size_kb} KB · ${ex.files_count} 个受校验文件）</div>
          <div class="mono-meta">SHA256: ${esc(ex.sha256)}</div>
        </div>
        <div class="hero-actions">
          <a class="btn-solid" href="/deliver/${run.id}" target="_blank" rel="noopener">打开客户交付页</a>
          <a class="btn-outline" href="/api/builder/runs/${run.id}/bundle" download>下载冻结包 (.zip)</a>
        </div>
      `);
      return;
    }

    if (kind === "timeline") {
      openDrawer("全链路审计", "Agent 协作交接日志", (run.timeline || []).map((ev) => `
        <div class="d-box">
          <div class="row-between"><strong>${esc(ev.actor)} → ${esc(ev.target)}</strong><span class="mono-meta">${esc((ev.time || "").slice(11, 19))}</span></div>
          <p>${esc(ev.message)}</p>
          ${ev.detail ? `<div class="meta-text">${esc(ev.detail)}</div>` : ""}
        </div>
      `).join(""));
    }
  }

  function showAlertDrawer(alert) {
    openDrawer("盲测样本证据", alert.entity, `
      <div class="d-box">
        <div class="row-between">
          <strong>${esc(alert.subtitle || alert.entity)}</strong>
          <span class="prob-badge">${alert.risk_prob}%</span>
        </div>
        <div class="meta-text">日期：${esc(alert.day)}${alert.estimated_saved_cny != null ? ` · 预计挽损 ¥${Number(alert.estimated_saved_cny).toLocaleString("zh-CN")}` : ""}</div>
      </div>
      <div class="d-box">
        <h4>可核验定量证据</h4>
        <ul class="evidence-ul">
          ${(alert.evidence || []).map((e) => `<li>${esc(e)}</li>`).join("")}
        </ul>
      </div>
      <div class="d-box signal-emphasis">
        <h4>建议处置动作</h4>
        <p class="d-box-title">${esc(alert.action)}</p>
      </div>
    `);
  }

  function renderRun(run) {
    activeRun = run;
    $("#empty-stage").hidden = true;
    $("#workspace").hidden = false;

    $("#build-title").textContent = run.name;
    const badge = $("#build-status-badge");
    badge.className = `status-pill ${run.status}`;
    badge.innerHTML = `<span class="signal-dot"></span>${run.status === "completed" ? "已冻结" : run.status === "failed" ? "构建失败" : "运行中"}`;

    if (run.status === "completed" && run.export) {
      $("#bundle-hash").hidden = false;
      $("#bundle-hash").textContent = `SHA256 ${run.export.sha256.slice(0, 10)}`;
      $("#open-deliver").hidden = false;
      $("#open-deliver").href = `/deliver/${run.id}`;
      $("#download-bundle").hidden = false;
      $("#download-bundle").href = `/api/builder/runs/${run.id}/bundle`;
      const passedCnt = (run.evaluation?.gate_checks || []).filter((c) => c.passed).length;
      const totalCnt = (run.evaluation?.gate_checks || []).length;
      $("#hero-actions").innerHTML = `
        <button type="button" class="gate-pill-btn" id="open-gate-pill">${ICO_SHIELD}<span>${passedCnt}/${totalCnt} 门禁通过</span>${ICO_CHEVRON}</button>
      `;
      $("#open-gate-pill").addEventListener("click", () => showStageDrawer("gate"));
    } else {
      $("#bundle-hash").hidden = true;
      $("#open-deliver").hidden = true;
      $("#download-bundle").hidden = true;
      $("#hero-actions").innerHTML = run.status === "failed" && run.error
        ? `<span class="tag danger">${esc(run.error.slice(0, 90))}</span>`
        : "";
    }

    // Update 5-step pipeline canvas nodes, edges & dynamic live progress
    const orderedStages = ["data_agent", "sota_skills", "sub_agents", "eval_gate", "freeze_export"];
    const edges = $$(".pipe-edge");
    let doneCount = 0;
    let runningCount = 0;

    orderedStages.forEach((stage, idx) => {
      const st = (run.stages || {})[stage] || "pending";
      if (st === "done") doneCount += 1;
      if (st === "running") runningCount += 1;
      const node = $(`.pipe-node[data-stage="${stage}"]`);
      const icon = $(`[data-dot="${stage}"]`);
      const sig = $(`[data-signal="${stage}"]`);
      if (node) node.dataset.status = st;
      if (icon) icon.dataset.status = st;
      if (sig) sig.dataset.status = st;
      if (idx > 0 && edges[idx - 1]) {
        edges[idx - 1].dataset.done = (run.stages || {})[orderedStages[idx - 1]] === "done" ? "true" : "false";
      }
    });

    // Reset or populate each node's factual caption (prevents stale text from previous runs!)
    const stOf = (k) => (run.stages || {})[k] || "pending";
    $("#meta-data-agent").textContent = run.cleaning
      ? `${Number(run.cleaning.clean_rows).toLocaleString("zh-CN")} 行规范数据`
      : stOf("data_agent") === "running" ? "清洗与语义关联中..." : "待执行";
    $("#meta-skills").textContent = run.business_agent
      ? `已装配 ${run.business_agent.selected_count} 个 SOTA`
      : stOf("sota_skills") === "running" ? (run.mode === "codex" ? "Codex 多 Agent 选型中..." : "SOTA 选型与拟合中...") : "待执行";
    $("#meta-sub").textContent = (run.sub_agents || []).length
      ? "3 个子 Agent 已装配"
      : stOf("sub_agents") === "running" ? "装配运行期子 Agent..." : "待执行";
    $("#meta-eval").textContent = run.evaluation
      ? (run.evaluation.sota.roc_auc != null ? `AUC ${run.evaluation.sota.roc_auc} · MAE -${run.evaluation.mae_reduction_pct}%` : `命中 ${(run.evaluation.sota.precision * 100).toFixed(1)}%`)
      : stOf("eval_gate") === "running" ? "留出集盲测中..." : "待执行";
    $("#meta-export").textContent = run.export
      ? `${run.export.size_kb} KB · 可交付`
      : stOf("freeze_export") === "running" ? "封存模型与校验中..." : "待执行";

    // Live progress bar & latest event ticker while running
    clearInterval(clockTimer);
    if (run.status === "running") {
      const pct = Math.min(94, Math.round(((doneCount + runningCount * 0.45) / orderedStages.length) * 100));
      $("#live-progress-wrap").hidden = false;
      $("#live-progress-fill").style.width = `${Math.max(8, pct)}%`;
      $("#live-pct").textContent = `${Math.max(8, pct)}%`;
      const lastEv = (run.timeline || [])[run.timeline.length - 1];
      $("#live-ticker-text").textContent = lastEv
        ? `${lastEv.actor} → ${lastEv.target}：${lastEv.message}`
        : "正在启动构建流水线...";
      const startedMs = run.created_at ? Date.parse(run.created_at) : Date.now();
      const tickElapsed = () => {
        const sec = Math.max(0, (Date.now() - startedMs) / 1000);
        $("#live-elapsed").hidden = false;
        $("#live-elapsed").textContent = `已耗时 ${sec.toFixed(1)}s`;
      };
      tickElapsed();
      clockTimer = setInterval(tickElapsed, 200);
    } else {
      $("#live-progress-wrap").hidden = true;
      $("#live-elapsed").hidden = true;
    }

    const ev = run.evaluation;
    if (!ev) {
      $("#metrics-row").innerHTML = "";
      $("#compare-card").innerHTML = `<p class="meta-text">正在计算留出集盲测成绩...</p>`;
      $("#preview-list").innerHTML = "";
      return;
    }

    const isOlist = ev.sota.roc_auc != null;
    $("#metrics-row").innerHTML = isOlist ? `
      <div class="metric-card">
        <small>送达天数预测误差降幅</small>
        <strong>-${ev.mae_reduction_pct}%</strong>
        <span class="metric-delta">MAE ${ev.sota.mae_days} 天 vs 官方 ${ev.naive.mae_days} 天</span>
      </div>
      <div class="metric-card">
        <small>逾期风险识别（ROC-AUC）</small>
        <strong>${ev.sota.roc_auc}</strong>
        <span class="metric-delta">PR-AUC ${ev.sota.pr_auc} vs 基线 ${ev.naive.pr_auc}</span>
      </div>
      <div class="metric-card">
        <small>预计每周挽回履约损失</small>
        <strong>¥${Number(ev.roi.weekly_saved_cny).toLocaleString("zh-CN")}</strong>
        <span class="metric-delta">每周省人工 ${ev.roi.hours_saved_week} 小时</span>
      </div>
    ` : `
      <div class="metric-card">
        <small>留出盲测命中率（Top-${ev.top_k}）</small>
        <strong>${(ev.sota.precision * 100).toFixed(1)}%</strong>
        <span class="metric-delta">较传统基线提升 +${ev.lift_pct}%</span>
      </div>
      <div class="metric-card">
        <small>预计每周挽回业务损失</small>
        <strong>¥${Number(ev.roi.weekly_saved_cny).toLocaleString("zh-CN")}</strong>
        <span class="metric-delta">月度累计约 ¥${Number(ev.roi.monthly_saved_cny).toLocaleString("zh-CN")}</span>
      </div>
      <div class="metric-card">
        <small>每周节省人工排查耗时</small>
        <strong>${ev.roi.hours_saved_week} h</strong>
        <span class="metric-delta">提前 ${ev.roi.horizon_days} 天预警</span>
      </div>
    `;

    const sotaBar = isOlist ? Math.min(100, ev.sota.roc_auc * 100) : Math.min(100, ev.sota.precision * 100);
    const naiveBar = isOlist ? Math.min(100, ev.naive.roc_auc * 100) : Math.min(100, ev.naive.precision * 100);
    $("#compare-card").innerHTML = `
      <div class="row-between">
        <h2 class="section-title">基线对照 · AgentOS 冻结专家 vs 传统基线</h2>
        <button type="button" class="text-link" id="open-gate-inline"><span>门禁细则</span>${ICO_CHEVRON}</button>
      </div>
      <div class="compare-bars">
        <div>
          <div class="bar-head">
            <span class="bar-legend"><span class="legend-dot"></span>AgentOS 冻结专家</span>
            <span class="mono">${isOlist ? `ROC-AUC ${ev.sota.roc_auc}` : `${(ev.sota.precision * 100).toFixed(1)}%`}</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${sotaBar}%"></div></div>
        </div>
        <div>
          <div class="bar-head">
            <span class="bar-legend"><span class="legend-dot muted"></span>传统朴素基线</span>
            <span class="mono">${isOlist ? `ROC-AUC ${ev.naive.roc_auc}` : `${(ev.naive.precision * 100).toFixed(1)}%`}</span>
          </div>
          <div class="bar-track"><div class="bar-fill muted-bar" style="width:${naiveBar}%"></div></div>
        </div>
      </div>
    `;
    $("#open-gate-inline").addEventListener("click", () => showStageDrawer("gate"));

    const samples = (ev.sample_alerts || []).slice(0, 6);
    $("#preview-list").innerHTML = samples.map((a, idx) => `
      <button type="button" class="list-row" data-alert-idx="${idx}">
        <div class="list-entity">
          <strong>${esc(a.entity)}</strong>
          <small>${esc(a.subtitle || a.day)}</small>
        </div>
        <span class="prob-badge">${a.risk_prob}%</span>
        <span class="list-action">${esc(a.action)}</span>
        <span class="list-cta"><span>详情</span>${ICO_CHEVRON}</span>
      </button>
    `).join("");

    $$("[data-alert-idx]").forEach((btn) => {
      btn.addEventListener("click", () => showAlertDrawer(samples[Number(btn.dataset.alertIdx)]));
    });
  }

  async function loadRun(runId) {
    clearTimeout(pollTimer);
    try {
      const run = await api(`/api/builder/runs/${runId}`);
      renderRun(run);
      await refreshHistory();
      if (run.status === "running") {
        pollTimer = setTimeout(() => loadRun(runId), 450);
      } else {
        $("#run-btn").disabled = false;
        $("#run-btn-text").textContent = "开始构建与盲测";
      }
    } catch (err) {
      $("#form-error").hidden = false;
      $("#form-error").textContent = err.message;
      $("#run-btn").disabled = false;
      $("#run-btn-text").textContent = "开始构建与盲测";
    }
  }

  async function startRun() {
    $("#form-error").hidden = true;
    const choice = $("#preset-select").value;
    if (choice === "__custom__" && !uploadedCsv) {
      $("#form-error").hidden = false;
      $("#form-error").textContent = "请先选择本地 CSV 文件";
      return;
    }
    $("#run-btn").disabled = true;
    $("#run-btn-text").textContent = "正在启动...";
    try {
      const res = await api("/api/builder/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          preset_id: choice === "__custom__" ? null : choice,
          csv: choice === "__custom__" ? uploadedCsv : null,
          brief: $("#brief").value,
          mode: $("#mode").value,
          top_k: Number($("#top-k").value || 8),
        }),
      });
      closeCreateDrawer();
      await loadRun(res.id);
    } catch (err) {
      $("#form-error").hidden = false;
      $("#form-error").textContent = err.message;
      $("#run-btn").disabled = false;
      $("#run-btn-text").textContent = "开始构建与盲测";
    }
  }

  async function init() {
    meta = await api("/api/builder/meta");
    renderPresetOptions();

    $("#preset-select").addEventListener("change", applyPresetChoice);
    $("#history-select").addEventListener("change", (e) => {
      if (e.target.value) loadRun(e.target.value);
    });

    $("#open-create-btn").addEventListener("click", openCreateDrawer);
    $("#empty-create-btn").addEventListener("click", openCreateDrawer);
    $("#create-drawer-close").addEventListener("click", closeCreateDrawer);
    $("#create-drawer-backdrop").addEventListener("click", (e) => {
      if (e.target === $("#create-drawer-backdrop")) closeCreateDrawer();
    });

    $("#csv-file").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      uploadedCsv = await file.text();
      $("#file-label").textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    });

    $("#run-btn").addEventListener("click", startRun);
    $("#open-timeline-btn").addEventListener("click", () => showStageDrawer("timeline"));
    $("#drawer-close").addEventListener("click", closeDrawer);
    $("#drawer-backdrop").addEventListener("click", (e) => { if (e.target === $("#drawer-backdrop")) closeDrawer(); });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeDrawer();
        closeCreateDrawer();
      }
    });

    $$("[data-drawer]").forEach((btn) => btn.addEventListener("click", () => showStageDrawer(btn.dataset.drawer)));
    $$("[data-open-drawer]").forEach((btn) => btn.addEventListener("click", () => showStageDrawer(btn.dataset.openDrawer)));

    const runs = await refreshHistory();
    if (runs.length) await loadRun(runs[0].id);
  }

  init().catch((err) => {
    $("#form-error").hidden = false;
    $("#form-error").textContent = err.message;
  });
})();
