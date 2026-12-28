"use strict";
const byId = id => document.getElementById(id);
const fmt = value => value == null ? "—" : typeof value === "number" ? value.toLocaleString("zh-CN") : value;
const statuses = {running:"运行中",completed:"已完成",failed:"失败"};
let scenarios = {}, active = null, tab = "metrics", selectedRun = 0, historyRecords = [];

function elt(tag, content, cls) {
  const node = document.createElement(tag);
  if (content != null) node.textContent = content;
  if (cls) node.className = cls;
  return node;
}
function panel(title, ...children) {
  const node = elt("section", null, "panel");
  node.append(elt("h2", title), ...children);
  return node;
}
function table(rows, headings = ["项目", "结果"]) {
  const box = elt("div", null, "table-scroll"), body = elt("tbody"), header = elt("tr");
  for (const title of headings) header.append(elt("th", title));
  const head = elt("thead");
  head.append(header);
  for (const [key, value] of rows) {
    const row = elt("tr");
    row.append(elt("td", key), elt("td", fmt(value)));
    body.append(row);
  }
  const result = elt("table");
  result.append(head, body);
  box.append(result);
  return box;
}
function link(url, title, cls) {
  const node = elt("a", title, cls);
  node.href = url;
  return node;
}
async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求失败");
  return data;
}
function syncForm() {
  const custom = byId("input").value === "csv";
  byId("upload").hidden = !custom;
  byId("mode").options[1].disabled = custom;
  if (custom) byId("mode").value = "local";
  byId("fields").textContent = scenarios[byId("scenario").value]?.fields.join(", ") || "";
  byId("mode-note").textContent = byId("mode").value === "codex"
    ? "GPT‑6 Luna · 标准档。使用已登录的 Codex CLI，发送公开数据的汇总指标和证据。"
    : "在本机执行数据处理和场景规则。";
}
function plot(canvas, points) {
  const w = canvas.clientWidth, h = canvas.clientHeight, scale = window.devicePixelRatio || 1;
  if (!w || !h) return;
  canvas.width = w * scale;
  canvas.height = h * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  ctx.font = "11px sans-serif";
  const left = 47, top = 12, right = w - 15, bottom = h - 29;
  const upper = Math.max(10, Math.ceil(Math.max(...points.map(p => p.y ?? 0)) / 10) * 10);
  const positions = points.map(p => Date.parse(p.x.replace(" ", "T")));
  const first = positions[0], span = positions.at(-1) - first || 1;
  const x = i => left + (right - left) * ((positions[i] - first) / span);
  const y = value => bottom - (bottom - top) * value / upper;
  for (let i = 0; i <= 4; i++) {
    const height = top + (bottom - top) * i / 4;
    ctx.strokeStyle = "#dce7eb";
    ctx.beginPath(); ctx.moveTo(left, height); ctx.lineTo(right, height); ctx.stroke();
    ctx.fillStyle = "#526676";
    ctx.fillText((upper * (4 - i) / 4).toFixed(1), 4, height + 4);
  }
  ctx.strokeStyle = "#087b71"; ctx.lineWidth = 2;
  ctx.beginPath();
  points.forEach((p,i) => i ? ctx.lineTo(x(i),y(p.y)) : ctx.moveTo(x(i),y(p.y)));
  ctx.stroke();
  points.forEach((p,i) => {
    if (!p.flag && points.length > 30) return;
    ctx.fillStyle = p.flag ? "#b44b39" : "#087b71";
    ctx.beginPath(); ctx.arc(x(i), y(p.y), p.flag ? 4 : 3, 0, 2*Math.PI); ctx.fill();
  });
  for (const i of new Set([0, Math.floor(points.length / 2), points.length - 1])) {
    const label = points[i].x.slice(0, 10);
    ctx.fillStyle = "#526676";
    ctx.fillText(label, Math.min(x(i), right - ctx.measureText(label).width), h - 8);
  }
}
function metrics(report, box) {
  const grid = elt("div", null, "grid");
  for (const m of report.metrics) {
    const tile = elt("article", null, "tile");
    tile.append(elt("h2",m.label), elt("p",m.value == null ? "—" : fmt(m.value) + " " + m.unit,"value"),
      elt("p",m.formula,"formula"),
      elt("small",m.numerator == null ? ("样本数 " + fmt(m.denominator))
        : ("分子 " + fmt(m.numerator) + " / 分母 " + fmt(m.denominator))));
    grid.append(tile);
  }
  box.append(grid);
  if (report.trend.length) {
    const canvas = elt("canvas", null, "chart");
    canvas.setAttribute("role","img");
    canvas.setAttribute("aria-label",report.chart);
    box.append(panel(report.chart, canvas));
    requestAnimationFrame(() => plot(canvas, report.trend));
    if (report.scenario === "fulfillment") {
      const details = elt("details");
      details.append(elt("summary","查看每月分子与分母"), table(
        report.trend.map(p => [p.x, fmt(p.y) + "% · " + fmt(p.n) + " / " + fmt(p.d)]),
        ["购买月", "逾期率与样本数"]));
      box.lastChild.append(details);
    }
  }
  box.append(panel(report.evaluation.title,table(report.evaluation.rows.map(row => [row.label,row.value]))));
}
function profile(report, box) {
  const p = report.profile;
  box.append(panel("输入与校验",
    table([["数据行",p.rows],["结构错误行",p.malformed],...Object.entries(p.issues)]),
    elt("p","输入 SHA-256 " + p.sha256,"checksum")));
  box.append(panel("字段空值", table(Object.entries(p.missing),["字段","空值行"])));
  if (Object.keys(p.status).length) box.append(panel("唯一订单状态分布",table(Object.entries(p.status))));
}
function knowledge(report, box) {
  for (const k of report.knowledge) {
    box.append(panel(k.id + " · " + k.title, elt("p",k.rule),
      table([["数据证据",k.evidence],["业务处理",k.action]])));
  }
}
function expert(run, box) {
  const e = run.expert;
  if (!e) {
    box.append(panel("专家定义",elt("p",run.status === "running" ? "等待运行结果。" : "当前运行没有可交付的专家定义。","muted")));
    return;
  }
  const steps = elt("ol"), limits = elt("ul");
  e.workflow.forEach(text => steps.append(elt("li",text)));
  e.boundaries.forEach(text => limits.append(elt("li",text)));
  box.append(panel(e.expert_name, elt("p",e.description),
    elt("p", e.generation_mode === "codex" ? "Codex 多 Agent · " + e.model : "本地规则 · 场景模板", "muted"),
    elt("h3","业务处理流程"),steps,elt("h3","适用边界"),limits,
    link("/api/runs/" + run.id + "/skill", "下载 Skill 与专家定义", "download")));
  const queue = run.report?.queue;
  if (queue) {
    box.append(panel(queue.title,
      elt("p", "显示 " + fmt(queue.rows.length) + " / " + fmt(queue.total) + " 条", "muted"),
      table(queue.rows.map(row => [row.label,row.value]),["复核对象","数据证据与建议"])));
  }
  if (e.candidate_kpis.length) box.append(panel("待补数据的候选 KPI",
    ...e.candidate_kpis.map(m => table([["指标",m.name],["公式",m.formula],["所需字段",m.required_fields]]))));
}
function trace(run, box) {
  const flow = elt("div",null,"flow");
  ["接入 → 数据处理","数据处理 → 知识提取","知识与 KPI → 专家生成","专家生成 → 场景交付"]
    .forEach(text => flow.append(elt("span",text)));
  const events = panel("运行交接",flow);
  const edges = elt("div",null,"flow");
  const observed = new Set();
  for (const event of run.events) {
    const targets = event.ref === "Codex 会话记录" ? [event.target]
      : event.type === "Codex JSONL" ? event.payload?.["目标"] || [] : [];
    for (const target of targets) observed.add(event.sender + " → " + target);
    const entry = elt("details",null,"trace-entry");
    const title = elt("summary");
    title.append(elt("time",event.time.slice(11,19)),document.createTextNode(
      event.sender + " → " + event.target + " · " + event.type));
    entry.append(title,elt("pre",JSON.stringify({引用:event.ref,内容:event.payload},null,2)));
    events.append(entry);
  }
  if (observed.size) {
    for (const edge of observed) edges.append(elt("span",edge));
    flow.after(elt("h3","实际观察到的 Codex 协作"),edges);
  }
  if (run.events.some(e => e.type === "Codex JSONL"))
    events.append(link("/api/runs/" + run.id + "/trace","下载原生 JSONL 日志","download"));
  box.append(events);
}
function render() {
  const run = active, report = run?.report;
  const box = byId("content");
  box.replaceChildren();
  if (!run) {
    box.append(panel("选择场景并运行",elt("p","运行结果将展示数据口径、指标、知识证据与专家交接。","muted")));
    return;
  }
  byId("title").textContent = report?.title || scenarios[run.scenario]?.title || run.scenario;
  byId("status").textContent = statuses[run.status];
  byId("status").className = "pill " + run.status;
  byId("run-error").textContent = run.error || "";
  const source = byId("source");
  source.replaceChildren();
  if (report?.url) source.append(link(report.url,report.source));
  else source.textContent = report?.source || "";
  if (tab === "expert") return expert(run,box);
  if (tab === "trace") return trace(run,box);
  if (!report) return;
  ({profile,metrics,knowledge})[tab](report,box);
}
function renderHistory() {
  const history = byId("history");
  history.replaceChildren();
  for (const run of historyRecords.slice(0,8)) {
    const node = elt("button",null,run.id === active?.id ? "selected" : "");
    node.append(elt("span",scenarios[run.scenario]?.title || run.scenario),
      elt("small",statuses[run.status] + " · " + (run.mode === "codex" ? "Codex" : "本地") + " · " + run.id.slice(0,8)));
    node.addEventListener("click",() => loadRun(run.id).catch(showError));
    history.append(node);
  }
}
function selectTab(value) {
  const button = [...byId("steps").querySelectorAll("[data-tab]")].find(el => el.dataset.tab === value);
  if (!button) return;
  tab = value;
  byId("steps").querySelector("[aria-current]").removeAttribute("aria-current");
  button.setAttribute("aria-current","page");
  if (active) history.replaceState(null,"","#" + active.id + "/" + tab);
  render();
}
async function list() {
  historyRecords = await api("/api/runs");
  renderHistory();
}
async function loadRun(id) {
  const generation = ++selectedRun;
  for (;;) {
    const data = await api("/api/runs/" + id);
    if (generation !== selectedRun) return;
    const changed = !active || active.id !== data.id || active.status !== data.status
      || active.events.length !== data.events.length;
    active = data;
    if (changed) {
      history.replaceState(null,"","#" + id + "/" + tab);
      render();
    }
    renderHistory();
    if (data.status !== "running") { await list(); return; }
    await new Promise(resolve => setTimeout(resolve,1400));
  }
}
function showError(error) { byId("form-error").textContent = error.message; }
async function start(body) {
  byId("form-error").textContent = "";
  const created = await api("/api/runs",body);
  await list();
  await loadRun(created.id);
}
byId("run-form").addEventListener("submit",async event => {
  event.preventDefault();
  const button = byId("run");
  button.disabled = true;
  try {
    const body = {scenario:byId("scenario").value, mode:byId("mode").value};
    if (byId("input").value === "csv") {
      const file = byId("file").files[0];
      if (!file) throw new Error("请选择一个 CSV 文件");
      if (file.size > 30 * 1024 * 1024) throw new Error("CSV 大于 30 MB");
      body.csv = new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
    }
    await start(body);
  } catch (error) { showError(error); }
  finally { button.disabled = false; }
});
byId("steps").addEventListener("click",event => {
  if (event.target.dataset.tab) selectTab(event.target.dataset.tab);
});
["scenario","input","mode"].forEach(id => byId(id).addEventListener("change",syncForm));
window.addEventListener("resize",() => {
  const chart = document.querySelector("canvas");
  if (chart && active?.report) plot(chart,active.report.trend);
});
(async () => {
  scenarios = await api("/api/scenarios");
  syncForm();
  render();
  await list();
  const match = location.hash.match(/^#([a-f0-9]{32})\/(profile|metrics|knowledge|expert|trace)$/);
  if (match) {
    selectTab(match[2]);
    await loadRun(match[1]);
    return;
  }
  const prior = historyRecords.find(run => run.scenario === "fulfillment" && run.status === "completed");
  if (prior) await loadRun(prior.id);
  else await start({scenario:"fulfillment",mode:"local"});
})().catch(showError);

