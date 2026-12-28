"use strict";
const $ = id => document.getElementById(id);
const modeLabels = {local: "本地规则", codex: "Codex 多 Agent"};
const statusLabels = {running: "构建中", completed: "构建完成", failed: "构建失败"};
const nodeKinds = {agent: "Codex Agent", python: "Python 执行", api: "接口适配器", human: "人工审批"};
const scenarios = {};
let currentBuild, currentVersion, selectedNode;

function element(tag, value, className) {
  const el = document.createElement(tag);
  if (value != null) el.textContent = value;
  if (className) el.className = className;
  return el;
}

async function request(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
  };
  const response = await fetch("/api/studio/" + path, options);
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "请求失败");
  return data;
}

function facts(values) {
  const dl = element("dl", null, "facts");
  for (const [key, value] of values) {
    const item = element("div");
    const display = value == null ? "—" : typeof value === "object" ? JSON.stringify(value)
      : typeof value === "number" ? value.toLocaleString("zh-CN", {maximumFractionDigits:4}) : String(value);
    item.append(element("dt", key), element("dd", display));
    dl.append(item);
  }
  return dl;
}

function syncControls() {
  const uploaded = $("source").value === "upload";
  const retail = $("scenario").value === "retail";
  $("retail-policy").hidden = !retail;
  $("return-days").disabled = !retail;
  $("source").options[0].textContent = retail ? "合成零售案例 · 按时间切分" : "公开样本 · 按时间切分";
  $("upload").hidden = !uploaded;
  $("share-row").hidden = !uploaded || $("mode").value !== "codex";
  $("detector").hidden = $("detector-label").hidden = $("scenario").value !== "anomaly";
  $("required-fields").textContent = (scenarios[$("scenario").value]?.fields || []).join(" · ");
}

function renderRuntime(manifest) {
  const host = $("runtime-graph"), inspector = $("node-inspector");
  host.replaceChildren();
  inspector.replaceChildren();
  if (!manifest) return host.append(element("p", "完成构建后显示执行图。", "muted"));
  const graph = element("div", null, "graph");
  if (!manifest.nodes.some(node => node.id === selectedNode)) selectedNode = manifest.nodes[0].id;
  for (const node of manifest.nodes) {
    const stage = element("div", null, "graph-stage");
    const button = element("button", node.title, "graph-node");
    button.type = "button";
    button.dataset.kind = node.kind;
    button.setAttribute("aria-pressed", String(selectedNode === node.id));
    button.append(element("small", nodeKinds[node.kind]));
    button.onclick = () => {
      selectedNode = node.id;
      graph.querySelectorAll("button").forEach(item => item.setAttribute("aria-pressed", String(item === button)));
      renderNode(node);
    };
    stage.append(button);
    graph.append(stage);
  }
  host.append(graph, element("p", manifest.edges.map(edge =>
    `${edge.from} → ${edge.to} [${edge.contract}]`).join(" · "), "edges"));
  renderNode(manifest.nodes.find(node => node.id === selectedNode));
}

function renderNode(node) {
  $("node-inspector").replaceChildren(element("h3", node.title),
    facts([["工具", node.tool], ["输入", node.inputs.join(" · ")], ["输出", node.output],
      ["触发条件", node.trigger], ["Agent 角色", node.role], ["超时", node.timeout_s ? node.timeout_s + " 秒" : null],
      ["重试次数", node.retries], ["预算", node.budget], ["降级", node.fallback],
      ["证据类型", node.evidence.join(" · ") || null], ["权限", node.permission], ["方法版本", node.method_version],
      ["方法 SHA-256", node.method_sha256]]));
}

function renderBuildGraph(build) {
  const host = $("build-graph"), events = $("build-events");
  events.replaceChildren();
  host.replaceChildren();
  $("build-event-count").textContent = "查看已记录交接 · " + (build?.events.length || 0) + " 条";
  if (!build) return;
  const graph = element("div", null, "graph");
  const roleGroups = build.mode === "codex"
    ? [["构建协调 Agent"], ["知识审阅 Agent", "指标审阅 Agent"], ["流程审阅 Agent"], ["工作流校验"]]
    : [["训练集"], ["本地规则设计"], ["工作流校验"]];
  for (const group of roleGroups) {
    const stage = element("div", null, "graph-stage");
    for (const role of group) {
      const block = element("div", role, "graph-node");
      block.dataset.kind = role.endsWith("Agent") ? "agent" : "python";
      stage.append(block);
    }
    graph.append(stage);
  }
  host.append(graph);
  for (const event of build.events || []) {
    const entry = element("details");
    entry.append(element("summary", `${event.sender} → ${event.target} · ${event.type}`),
      element("pre", JSON.stringify(event.payload, null, 2)));
    events.append(entry);
  }
}

function render() {
  const build = currentBuild, ver = currentVersion;
  const context = $("context"), status = $("build-state");
  status.dataset.state = build?.status || "";
  status.textContent = ver ? "已发布" : statusLabels[build?.status] || "未开始";
  $("publish").hidden = ver != null || build?.status !== "completed";
  context.replaceChildren(element("h2", ver ? "已发布工作流" : "构建摘要"));
  const manifest = ver?.manifest || build?.manifest;
  const split = manifest?.dataset || build?.dataset;
  if (split) {
    context.append(facts([["训练集", split.train.count.toLocaleString("zh-CN") + " 条"],
      ["验证集", split.validation.count.toLocaleString("zh-CN") + " 条"],
      ["设计方式", modeLabels[ver?.mode || build?.mode]],
      ["版本", ver?.id.slice(0, 8)]]));
    const manifestDetails = element("details", null, "manifest-details");
    manifestDetails.append(element("summary", "切分与复现信息"), facts([
      ["训练截止", split.train.last.replace("T", " ")], ["验证开始", split.validation.first.replace("T", " ")],
      ["训练集 SHA-256", split.train.sha256], ["验证集 SHA-256", split.validation.sha256],
      ["完整版本标识", ver?.id], ["工作流 SHA-256", ver?.manifest_sha256],
      ["Python", manifest?.tools.python], ["模型", manifest?.model?.id],
    ]));
    context.append(manifestDetails);
    if (build?.validation) {
      const result = element("details");
      result.append(element("summary", "查看验证结果"), element("pre", JSON.stringify(build.validation, null, 2)));
      context.append(result);
    }
    if (ver) {
      const download = element("a", "下载已发布工作流与 Skill ↗");
      download.href = "/api/studio/versions/" + ver.id + "/bundle";
      context.append(download);
    }
  } else {
    context.append(element("p", "选择训练集与验证集后开始构建。", "muted"));
  }
  renderBuildGraph(build);
  renderRuntime(manifest);
}

async function renderVersions() {
  const list = $("versions");
  list.replaceChildren();
  const versions = await request("versions");
  const select = $("replay-version");
  const previous = select.value;
  select.replaceChildren();
  for (const ver of versions) {
    const option = element("option", `${scenarios[ver.scenario]?.title || ver.scenario} · ${ver.id.slice(0, 8)}`);
    option.value = ver.id;
    option.dataset.mode = ver.mode;
    option.dataset.scenario = ver.scenario;
    select.append(option);
    const button = element("button", `${scenarios[ver.scenario]?.title || ver.scenario} · ${ver.id.slice(0, 8)}`, "version-item");
    button.type = "button";
    button.dataset.versionId = ver.id;
    button.onclick = () => showVersion(ver).catch(error => { $("notice").textContent = error.message; });
    list.append(button);
  }
  if (versions.some(ver => ver.id === previous)) select.value = previous;
  syncReplayControls();
  if (!list.children.length) list.append(element("p", "暂无已发布版本。", "muted"));
}

async function showVersion(version) {
  currentBuild = await request("builds/" + version.build_id);
  currentVersion = version;
  history.replaceState(null, "", "#build/" + version.id);
  render();
}

async function readCsv(id) {
  const file = $(id).files[0];
  if (!file) throw Error("请选择训练集和验证集文件");
  if (file.size > 12 * 1024 * 1024) throw Error("单个 CSV 不能超过 12 MB");
  return new TextDecoder("utf-8", {fatal:true}).decode(await file.arrayBuffer());
}

$("build-form").addEventListener("submit", async event => {
  event.preventDefault();
  const button = $("build-submit");
  button.disabled = true;
  $("notice").textContent = "";
  try {
    const body = {
      scenario: $("scenario").value, source: $("source").value, mode: $("mode").value,
      detector: $("detector").value, share_training_summary: $("share").checked
    };
    if (body.scenario === "retail") {
      body.return_days = $("return-days").valueAsNumber;
      body.method = $("retail-method").value;
    }
    if (body.source === "upload") {
      [body.train_csv, body.validation_csv] = await Promise.all([readCsv("train"), readCsv("validation")]);
    }
    const {id} = await request("builds", body);
    currentVersion = null;
    do {
      currentBuild = await request("builds/" + id);
      render();
      if (currentBuild.status === "running") await new Promise(resolve => setTimeout(resolve, 1000));
    } while (currentBuild.status === "running");
    if (currentBuild.status === "failed") throw Error(currentBuild.error);
  } catch (error) { $("notice").textContent = error.message; }
  finally { button.disabled = false; }
});

$("publish").addEventListener("click", async () => {
  const button = $("publish");
  button.disabled = true;
  $("notice").textContent = "";
  try {
    currentVersion = await request("versions", {build_id: currentBuild.id});
    history.replaceState(null, "", "#build/" + currentVersion.id);
    render();
    await renderVersions();
  } catch (error) { $("notice").textContent = error.message; }
  finally { button.disabled = false; }
});

["source", "mode", "scenario"].forEach(id => $(id).addEventListener("change", syncControls));
request("scenarios").then(async data => {
  Object.assign(scenarios, data);
  syncControls();
  render();
  await renderVersions();
  await routeStudio();
}).catch(error => { $("notice").textContent = error.message; });

async function routeStudio() {
  const route = location.hash.slice(1).split("/");
  if (route[0] === "board") {
    showTab("board", false);
  } else if (route[0] === "replay") {
    showTab("replay", false);
    if (/^[0-9a-f]{32}$/.test(route[1] || "")) await showReplay(route[1]);
  } else {
    showTab("build", false);
    if (/^[0-9a-f]{32}$/.test(route[1] || "")) await showVersion(await request("versions/" + route[1]));
  }
}
window.addEventListener("hashchange", () => routeStudio().catch(showReplayError));

const replayLabels = {queued:"排队中", running:"测试中", paused:"已暂停", stopping:"正在停止",
  stopped:"已停止", completed:"测试完成", failed:"运行失败"};
let replayStream, replayState, replayVersion, lastSequence = 0, activeNode, replaySelection = 0;
let trendPoints = [], lastResult, lastReview, repaintPending = false;
let recentEvents = [], reviewEvents = [], feedDirty = false, eventDeliveryLag = [];

function syncReplayControls() {
  const uploaded = $("replay-source").value === "upload";
  const version = $("replay-version").selectedOptions[0];
  $("test-upload").hidden = !uploaded;
  $("test-share-row").hidden = !uploaded || version?.dataset.mode !== "codex";
  $("replay-source").options[0].textContent = version?.dataset.scenario === "retail"
    ? "合成零售案例 · 留出测试段" : "公开样本 · 留出测试段";
  $("replay-submit").disabled = !$("replay-version").value;
}

function showTab(name, updateUrl = true) {
  const attached = name === "build" ? currentVersion?.id : name === "replay" ? replayState?.id : null;
  if (updateUrl) history.replaceState(null, "", "#" + name + (attached ? "/" + attached : ""));
  for (const key of ["build", "replay", "board"]) {
    $(key + "-view").hidden = key !== name;
    $("open-" + key).setAttribute("aria-pressed", String(key === name));
  }
  if (name === "replay") {
    renderHistory().catch(showReplayError);
    renderReplay();
  }
  if (name === "board") renderLeaderboard();
}

$("open-build").onclick = () => showTab("build");
$("open-replay").onclick = () => showTab("replay");
$("open-board").onclick = () => showTab("board");
$("board-refresh").onclick = renderLeaderboard;
$("replay-version").onchange = syncReplayControls;
$("replay-source").onchange = syncReplayControls;

function showReplayError(error) { $("replay-error").textContent = error.message; }

function drawTrend() {
  const canvas = $("replay-trend"), width = canvas.clientWidth;
  if (width < 2) return;
  canvas.width = width * devicePixelRatio;
  canvas.height = 185 * devicePixelRatio;
  const ctx = canvas.getContext("2d");
  ctx.scale(devicePixelRatio, devicePixelRatio);
  if (!trendPoints.length) {
    ctx.fillStyle = "#4d6075";
    ctx.fillText("收到首条测试结果后绘制曲线", 20, 30);
    return;
  }
  const values = trendPoints.map(p => p.value);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const delta = Math.max(.000001, max - min);
  const left = 54, top = 14, bottom = 155;
  for (let step = 0; step < 4; step++) {
    const y = top + (bottom - top) * step / 3;
    ctx.strokeStyle = "#d5dce6";
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - 8, y); ctx.stroke();
    ctx.fillStyle = "#4d6075";
    ctx.fillText((max - (max - min) * step / 3).toFixed(2), 5, y + 4);
  }
  const x = i => left + i * (width - left - 10) / Math.max(1, values.length - 1);
  const y = v => bottom - (bottom - top) * (v - min) / delta;
  ctx.strokeStyle = "#2348b5";
  ctx.lineWidth = 2;
  ctx.beginPath();
  values.forEach((value, i) => i ? ctx.lineTo(x(i), y(value)) : ctx.moveTo(x(i), y(value)));
  ctx.stroke();
  ctx.fillStyle = "#a32c37";
  trendPoints.forEach((point, i) => {
    if (!point.alert) return;
    ctx.beginPath(); ctx.arc(x(i), y(point.value), 3.5, 0, Math.PI * 2); ctx.fill();
  });
  ctx.fillStyle = "#4d6075";
  ctx.fillText(replayState?.scenario === "anomaly" ? "最近时序值 · 红点为告警" : "累计送达逾期率 (%)", left, 179);
}

function renderReplay() {
  repaintPending = false;
  const state = replayState, status = state?.status || "";
  $("replay-state").textContent = replayLabels[status] || "未开始";
  $("replay-state").dataset.state = status;
  for (const button of $("replay-controls").querySelectorAll("button")) {
    button.disabled = !(button.dataset.action === "pause" && status === "running"
      || button.dataset.action === "resume" && status === "paused"
      || button.dataset.action === "stop" && ["queued", "running", "paused"].includes(status));
  }
  const retail = state?.scenario === "retail";
  const labels = retail ? "需人工研判" : state?.scenario === "fulfillment" ? "逾期订单" : "告警点";
  const result = state?.evaluation;
  const evaluation = retail && result
    ? result.labeled ? result.correct + " / " + result.labeled : "缺少标注"
    : result;
  $("retail-cases").hidden = !retail;
  $("replay-trend").hidden = retail;
  $("replay-kpis").replaceChildren(facts([["已处理 / 总量", state ? state.seen + " / " + state.dataset.count : null],
    [labels, state?.alerts], ["Agent 调用", state?.agent_calls], ["运行耗时", state?.duration_s],
    [retail ? "合成或留出标签命中" : "结束后评测", evaluation],
    ...(retail && result?.method_failures ? [["方法失败", result.method_failures]] : [])]));
  const nodes = $("replay-nodes");
  nodes.replaceChildren();
  for (const node of replayVersion?.manifest.nodes || []) {
    const stage = element("div", null, "graph-stage");
    const box = element("div", node.title, "graph-node" + (activeNode === node.id ? " active" : ""));
    box.dataset.kind = node.kind;
    stage.append(box);
    nodes.append(stage);
  }
  $("latest-result").replaceChildren();
  if (lastResult) {
    $("latest-result").append(facts(retail
      ? [["最近案件", lastResult.case_id], ["订单", lastResult.order_id], ["建议", lastResult.recommendation]]
      : lastResult.metrics
      ? lastResult.metrics.map(m => [m.name, m.value == null ? null : m.value + (m.n != null ? " · " + m.n + "/" + m.d : "")])
      : [["采样时间", lastResult.timestamp], ["输入值", lastResult.value], ["参考中心", lastResult.center],
        ["偏差", lastResult.deviation], ["告警", lastResult.alert ? "触发" : "正常"]]));
  }
  const review = $("latest-review");
  review.hidden = lastReview == null;
  if (lastReview) {
    review.replaceChildren(element("h3", lastReview.source === "codex" ? "已验证的 Agent 研判" : "已验证的规则建议"),
      element("p", lastReview.recommendation),
      element("p", "证据 " + lastReview.evidence_ids.join(" · "), "muted"));
  }
  if (feedDirty) renderFeed();
  if (state?.error) $("replay-error").textContent = state.error;
  if (!retail) drawTrend();
}

function queueReplayPaint() {
  if (!repaintPending) {
    repaintPending = true;
    requestAnimationFrame(renderReplay);
  }
}

function receiveReplay(event) {
  if (event.seq <= lastSequence) return;
  lastSequence = event.seq;
  if (replayState.status === "running" && event.node === "compute") {
    eventDeliveryLag.push(Math.max(0, Date.now() - Date.parse(event.time)));
    if (eventDeliveryLag.length > 500) eventDeliveryLag.shift();
  }
  if (event.node) activeNode = event.node;
  if (!event.node && event.kind === "status") replayState.status = event.payload;
  if (event.node === "compute" && event.kind === "result") {
    lastResult = event.payload;
    if (replayState.scenario === "retail") {
      replayState.seen = lastResult.processed;
      replayState.alerts = lastResult.manual_count;
    } else if (lastResult.metrics) {
      replayState.seen = lastResult.processed;
      replayState.alerts = lastResult.late;
      const rate = lastResult.metrics.find(m => m.id === "late_rate").value;
      if (rate != null) trendPoints.push({value: rate});
    } else {
      replayState.seen++;
      if (lastResult.alert) replayState.alerts++;
      trendPoints.push({value: lastResult.value, alert: lastResult.alert});
    }
    if (trendPoints.length > 160) trendPoints.shift();
  }
  if (event.node === "review" && event.kind === "started" && event.payload.codex) replayState.agent_calls++;
  if (event.node === "verify" && event.kind === "result") lastReview = event.payload;
  recentEvents.unshift(event);
  if (recentEvents.length > 150) recentEvents.pop();
  if (event.node === "evidence" || event.node === "review" || event.node === "verify") {
    reviewEvents.unshift(event);
    if (reviewEvents.length > 150) reviewEvents.pop();
  }
  feedDirty = true;
  queueReplayPaint();
}

function renderFeed() {
  feedDirty = false;
  const translated = {input:"输入", validated:"校验通过", result:"结果", handoff:"交接",
    started:"启动", degraded:"降级", status:"状态", usage:"模型用量"};
  const feed = $("live-events");
  const kept = new Map([...feed.children].map(item => [Number(item.dataset.seq), item]));
  const entries = $("event-filter").value === "review" ? reviewEvents : recentEvents;
  for (const [index, event] of entries.entries()) {
    let entry = kept.get(event.seq);
    if (!entry) {
      const nodeName = replayVersion?.manifest.nodes.find(node => node.id === event.node)?.title;
      const summary = element("summary");
      summary.append(element("span", "#" + event.seq), document.createTextNode(
        (nodeName ? nodeName + " · " : "") + (translated[event.kind] || event.kind)));
      entry = element("details");
      entry.dataset.seq = event.seq;
      entry.append(summary, element("pre", JSON.stringify(event.payload, null, 2)));
    }
    if (feed.children[index] !== entry) feed.insertBefore(entry, feed.children[index] || null);
  }
  while (feed.children.length > entries.length) feed.lastElementChild.remove();
}

async function showReplay(id) {
  const selection = ++replaySelection;
  if (replayStream) replayStream.close();
  const state = await request("replays/" + id);
  const version = await request("versions/" + state.version_id);
  if (selection !== replaySelection) return;
  replayVersion = version;
  history.replaceState(null, "", "#replay/" + id);
  replayState = {...state, seen:0, alerts:0, agent_calls:0, evaluation:null};
  lastSequence = 0;
  activeNode = lastResult = lastReview = null;
  trendPoints = [];
  recentEvents = [];
  reviewEvents = [];
  eventDeliveryLag = [];
  $("live-events").replaceChildren();
  $("case-list").replaceChildren();
  renderReplay();
  const stream = new EventSource("/api/studio/replays/" + id + "/events");
  replayStream = stream;
  stream.onmessage = event => {
    if (replayStream === stream) receiveReplay(JSON.parse(event.data));
  };
  stream.addEventListener("terminal", async () => {
    stream.close();
    if (replayStream !== stream) return;
    try {
      const finished = await request("replays/" + id);
      if (selection !== replaySelection) return;
      replayState = finished;
      renderReplay();
      if (finished.scenario === "retail") {
        const cases = await request("replays/" + id + "/cases");
        if (selection !== replaySelection) return;
        renderCases(id, cases, finished.status === "completed");
      }
      await renderHistory();
    } catch (error) { showReplayError(error); }
  });
}

function renderCases(runId, cases, canDecide) {
  const labels = {none: "无需审批", waiting: "待审批", confirmation_required: "缺少客户确认",
    approved: "已批准", rejected: "已拒绝"};
  const host = $("case-list");
  host.replaceChildren();
  for (const item of cases) {
    const line = element("article", null, "review-result");
    line.dataset.approval = item.approval;
    line.append(element("h3", item.case_id + " · " + item.order_id),
      element("p", item.recommendation),
      element("p", item.receipt ? "模拟工单 " + item.receipt.ticket_id : labels[item.approval] || item.approval, "muted"));
    if (item.method_degraded) line.append(element("p", "方法不可用或返回结果未通过政策校验，已转人工。", "muted"));
    if (item.agent_followup) line.append(element("p", "Agent 复核建议 · " + item.agent_followup, "muted"));
    if (canDecide && item.approval === "waiting") {
      const controls = element("div", null, "action-row");
      for (const [decision, label] of [["approve", "批准生成模拟工单"], ["reject", "拒绝"]]) {
        const button = element("button", label);
        button.onclick = async () => {
          for (const control of controls.children) control.disabled = true;
          try {
            await request("replays/" + runId + "/decisions", {case_id: item.case_id, decision});
            if (replayState?.id === runId) await showReplay(runId);
          } catch (error) {
            showReplayError(error);
            for (const control of controls.children) control.disabled = false;
          }
        };
        controls.append(button);
      }
      line.append(controls);
    }
    host.append(line);
  }
}

async function renderHistory() {
  const host = $("replay-history");
  const runs = await request("replays");
  host.replaceChildren();
  for (const run of runs) {
    const button = element("button", `${replayLabels[run.status] || run.status} · ${run.id.slice(0, 8)}`, "version-item");
    button.onclick = () => showReplay(run.id).catch(showReplayError);
    host.append(button);
  }
  if (!host.children.length) host.append(element("p", "暂无在线测试。", "muted"));
}

$("replay-form").addEventListener("submit", async event => {
  event.preventDefault();
  $("replay-submit").disabled = true;
  $("replay-error").textContent = "";
  try {
    const body = {version_id: $("replay-version").value, source: $("replay-source").value,
      speed: $("speed").value, share_test_summary: $("test-share").checked};
    if (body.source === "upload") body.test_csv = await readCsv("test");
    const {id} = await request("replays", body);
    await showReplay(id);
    await renderHistory();
  } catch (error) { showReplayError(error); }
  finally { syncReplayControls(); }
});
$("replay-controls").addEventListener("click", async event => {
  const action = event.target.dataset.action;
  if (!action || !replayState) return;
  try { await request("replays/" + replayState.id + "/control", {action}); }
  catch (error) { showReplayError(error); }
});
window.addEventListener("resize", drawTrend);
$("event-filter").onchange = renderFeed;

function rankTable(board, nab) {
  const groups = nab
    ? ["名次", "方法", "F1", "覆盖", "窗口命中", "窗口外告警", "中位延迟 / 秒", "每千点 / 毫秒", "模型 token"]
    : ["名次", "方法", "VUS-PR", "覆盖", "来源"];
  const table = element("table", null, "rank-table"), head = element("thead"), body = element("tbody");
  const titleRow = element("tr");
  for (const label of groups) {
    const th = element("th", label);
    th.scope = "col";
    titleRow.append(th);
  }
  head.append(titleRow);
  for (const result of board.rows) {
    const row = element("tr");
    row.dataset.origin = result.origin;
    const cells = [result.rank ?? "—", result.method, result.score.toFixed(4), result.coverage + " / " + result.total];
    if (nab) cells.push(result.hits + " / " + result.windows, result.outside_alerts,
      result.median_delay_s?.toFixed(1) ?? "—", result.ms_per_1000_points.toFixed(2),
      result.input_tokens + result.output_tokens);
    else cells.push(result.origin === "official" ? "官方公开结果" : "本机复现");
    for (const value of cells) row.append(element("td", value));
    if (result.source) {
      const source = element("a", "官方公开结果 ↗");
      source.href = result.source;
      row.lastElementChild.replaceChildren(source);
    }
    body.append(row);
  }
  table.append(head, body);
  const wrapper = element("div", null, "rank-scroll");
  wrapper.append(table);
  return wrapper;
}

async function renderLeaderboard() {
  const host = $("board-panels");
  try {
    const data = await request("leaderboard");
    host.replaceChildren();
    if (data.status !== "final") {
      const panel = element("section", null, "surface");
      panel.append(element("h2", data.status === "evaluating" ? "最终批次已启动" : "等待最终批次"),
        element("p", data.series_with_checkpoints == null ? "整批评测结束后发布名次、覆盖率和复现记录。"
          : "TSB‑AD‑U 已保存 " + data.series_with_checkpoints + " / 350 条序列的评测进度。", "muted"));
      host.append(panel);
      return;
    }
    const download = element("a", "下载完整评测与逐序列结果 ↗");
    download.href = "/api/studio/leaderboard/report";
    host.append(download);
    for (const name of ["tsb", "nab"]) {
      const board = data[name], panel = element("section", null, "surface");
      panel.append(element("h2", board.name), element("p", board.metric, "muted"));
      if (board.baseline) {
        const b = board.baseline;
        panel.append(element("p", "基线 " + b.method + " · 官方 " + b.reference.toFixed(4) +
          " · 复现 " + (b.reproduced?.toFixed(4) ?? "—") + " · " + (b.pass ? "通过" : "尚无可比名次"), "rank-note"));
        if (b.historical_source) {
          const source = element("a", "查看 IForest 原始配置 ↗");
          source.href = b.historical_source.files["paper-model-wrapper.py"].url;
          panel.append(source);
        }
      }
      panel.append(rankTable(board, name === "nab"),
        element("p", "失败记录 " + board.failures.length + " 条，详情见完整评测。", "rank-note"));
      host.append(panel);
    }
  } catch (error) { host.replaceChildren(element("p", error.message, "error")); }
}
