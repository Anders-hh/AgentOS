const byId = id => document.getElementById(id);
const base = "/api/studio/discovery";
const names = {running:"构建中", ready:"可申请影子运行", research:"保留基线", failed:"构建失败", declined:"证据不足"};
let current;
let page = "ideas";
let timer;
let shadowResponse = "";
let shadowRequest = 0;

function add(parent, tag, text, style = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = style;
  parent.append(node);
  return node;
}

async function request(path = "", body) {
  const response = await fetch(base + path, body ? {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
  } : {});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "请求失败");
  return result;
}

function warn(error) {
  byId("error").textContent = error.message;
}

async function upload(input) {
  const file = input.files[0];
  if (!file || file.size > 8000000) throw new Error("请选择 8 MB 内的 CSV");
  return new TextDecoder("utf-8", {fatal:true}).decode(await file.arrayBuffer());
}

function render(state) {
  byId("empty").hidden = true;
  byId("detail").hidden = false;
  byId("name").textContent = state.name;
  byId("state").textContent = names[state.status];
  byId("reason").textContent = state.error || state.design?.reason || "正在准备开发分区…";
  byId("download").hidden = !state.archive;
  byId("download").href = base + "/" + state.version + "/bundle";
  const ideas = byId("ideas"), flow = byId("flow"), evaluation = byId("metrics");
  byId("preview").hidden = !state.archive;
  byId("ranked").replaceChildren();
  byId("preview").reset();
  for (const panel of [ideas, flow, evaluation, byId("events")]) panel.replaceChildren();
  for (const event of state.events) {
    const cost = event.usage ? " · 输入 " + event.usage.input_tokens + " / 输出 " + event.usage.output_tokens + " tokens" : "";
    add(byId("events"), "div", event.elapsed + "s · " + event.stage + cost + (event.reason || ""), "line");
  }
  if (state.status === "declined" || state.status === "failed") {
    add(ideas, "p", "本次未发布专家包。可根据上面的原因补充数据后重新构建。");
  }
  if (state.profile) {
    const evidence = add(ideas, "details", "");
    add(evidence, "summary", "开发字段证据 · " + state.profile.rows + " 行 · " + state.profile.from + " 至 " + state.profile.through);
    for (const [key, field] of Object.entries(state.profile.fields)) {
      add(evidence, "div", key + " · " + field.type + " · 唯一值 " + field.distinct + " · 缺失 " + field.missing +
          (field.first_row ? " · 首见于日期排序后第 " + field.first_row + " 行" : "") +
          (field.min === undefined ? "" : " · 范围 " + field.min + " – " + field.max), "line");
    }
  }
  for (const [index, item] of (state.design?.candidates || []).entries()) {
    const card = add(ideas, "div", "", "card");
    const prefix = state.status === "declined" ? "待补证据 · " : index ? "备选 · " : "首选 · ";
    add(card, "h2", prefix + item.name);
    add(card, "p", item.action);
    add(card, "code", item.fields.join(" · "));
    add(card, "p", item.evidence);
    const detail = add(card, "details", "");
    add(detail, "summary", "验证方法、局限与成本");
    for (const value of [item.validation, item.limitations, item.cost]) add(detail, "p", value);
  }
  const graph = state.graph;
  if (!graph) {
    flow.textContent = evaluation.textContent = "暂无通过契约的计算图";
    return;
  }
  add(flow, "h2", "输入校验 · " + graph.keys.join(" / ") + " × " + graph.clock);
  add(flow, "p", "缺失转补数 · " + graph.required.join("、"));
  for (const node of graph.nodes) {
    const card = add(flow, "div", "", "card");
    add(card, "small", graph.dependencies[node.id].join(" + ") + " → " + node.id);
    add(card, "code", node.id + " = " + node.expression);
    add(card, "p", node.reason);
  }
  if (graph.models?.derived) {
    add(flow, "p", graph.models.derived.library + " · 训练样本 " + graph.models.derived.samples +
        " · 验证选型 " + (graph.selected === "derived" ? "节点特征决策树" : "直接评分"));
  }
  add(flow, "p", "按最终评分降序复核 · 朴素对照公式");
  add(flow, "code", graph.baseline);
  if (!state.metrics) return;
  add(evaluation, "h2", state.verdict);
  const conditions = {zero:"为零", positive:"为正", above_p90:"大于 " + graph.threshold,
                      below_p10:"小于 " + graph.threshold};
  add(evaluation, "p", "开发 / 验证 / 留出行数 " + state.partitions.join(" / ") +
      " · 未来 " + graph.horizon + " 日内 " + graph.target + " " + conditions[graph.event]);
  for (const [key, title] of [["validation","开发验证"],["holdout","时间留出"]]) {
    const result = state.metrics[key];
    const card = add(evaluation, "div", "", "card");
    add(card, "h2", title + " · 每日复核 " + result.k + " 条");
    for (const [field, label] of [["score","专家"],["baseline","生成的朴素对照"],["raw","原始字段决策树"],
                                  ["direct","图直接评分"],["derived","节点特征决策树"]]) {
      const value = result[field];
      if (!value) continue;
      add(card, "p", label + " · 命中 " + value.hits + "/" + result.slots + " · 精确率 " +
          (value.precision * 100).toFixed(1) + "% · 召回 " + (value.recall === null ? "无阳性" : (100 * value.recall).toFixed(1) + "%"));
    }
    add(card, "p", "可评估 " + result.evaluated + " · 阳性 " + result.positive + " · 未知 " + result.unknown + " · 分区弃权 " + result.abstentions);
  }
  add(evaluation, "p", "切换基线后 " + state.changed + " 条得分变化 · 独立复跑一致 " + (state.replayed || 0) + " 行");
  add(evaluation, "small", "以上为开发证据，实际业务收益待试点验证。");
  if (graph.through) add(evaluation, "small", "构建快照截止 " + graph.through);
}

byId("preview").onsubmit = async event => {
  event.preventDefault();
  const version = current.version;
  const panel = byId("ranked");
  panel.textContent = "计算中…";
  try {
    const result = await request("/" + version + "/preview", {csv:await upload(byId("sample"))});
    if (current.version !== version) return;
    panel.replaceChildren();
    add(panel, "h2", result.through + " · 输入 " + result.rows + " 行 · 当日弃权 " + result.missing);
    for (const row of [...result.ranked, ...result.examples]) {
      const card = add(panel, "details", "");
      add(card, "summary", row.key.join(" / ") + " · " + (row.reason || "得分 " + row.score.toFixed(4)));
      add(card, "p", row.evidence_refs.fields.join("、"));
      add(card, "code", JSON.stringify(row.trace, null, 2));
    }
  } catch (error) { panel.textContent = error.message; }
};

async function refreshShadow() {
  const version = current.version;
  const requestId = ++shadowRequest;
  const status = await request("/" + version + "/shadow");
  if (requestId !== shadowRequest || version !== current.version || page !== "ops") return;
  const snapshot = JSON.stringify([version, status]);
  if (snapshot === shadowResponse) return;
  shadowResponse = snapshot;
  const route = status.route;
  const active = route?.current === version;
  byId("activate").disabled = current.status !== "ready" || (active && !route.paused);
  byId("pause").disabled = !active || route.paused;
  byId("rollback").disabled = !active || !route.previous;
  byId("increment").hidden = !active || route.paused;
  byId("route").textContent = current.status !== "ready" ? "仅通过开发对照的候选可以启用。可在独立验证页复跑。" :
      !active ? "尚未启用，批准后按日期处理新增快照" : route.paused ? "已暂停" : "只读运行中 · 已处理到 " + (route.watermark || "等待输入");
  const target = byId("online");
  const expanded = new Set(Array.from(target.querySelectorAll("details[open]"), node => node.dataset.row));
  target.replaceChildren();
  if (active) {
    add(target, "p", "自动接收目录 · 请将完整日快照保存为 CSV");
    add(target, "code", "runs/discovery/" + version + "/inbox/");
    if (status.feedback.length) {
      add(target, "h2", "到期复核命中");
      for (const item of status.feedback) {
        add(target, "div", item.stamp + " · " + item.hits + "/" + item.total + " · 未知 " + item.unknown);
      }
    }
  }
  add(target, "h2", "调度记录");
  for (const text of status.events) add(target, "div", text, "line");
  for (const row of status.results) {
    const detail = add(target, "details", "");
    detail.dataset.row = JSON.stringify([version, row.day, row.key]);
    detail.open = expanded.has(detail.dataset.row);
    add(detail, "summary", row.day + " · " + row.key.join(" / ") + " · " + row.kind + " · " + (row.score?.toFixed(3) ?? row.reason));
    add(detail, "code", JSON.stringify(row.trace, null, 2));
  }
}

function tab(key) {
  page = key;
  for (const button of document.querySelectorAll("[data-view]")) {
    const selected = button.dataset.view === key;
    button.setAttribute("aria-pressed", selected);
    byId(button.dataset.view).hidden = !selected;
  }
  if (key === "ops") refreshShadow().catch(warn);
}

async function load() {
  const list = await request();
  const version = location.hash.slice(1) || list[0]?.version;
  const nav = byId("versions");
  nav.replaceChildren();
  for (const record of list) {
    const button = add(nav, "button", record.name);
    add(button, "small", names[record.status] + " · " + new Date(record.created * 1000).toLocaleString());
    button.setAttribute("aria-pressed", record.version === version);
    button.onclick = () => { location.hash = record.version; };
  }
  if (!version) return;
  const result = await request("/" + version);
  if (location.hash && location.hash.slice(1) !== version) return;
  if (current?.version !== version) {
    shadowResponse = "";
    byId("online").replaceChildren();
    byId("increment").reset();
    byId("increment").hidden = true;
    byId("route").textContent = "";
    for (const id of ["activate", "pause", "rollback"]) byId(id).disabled = true;
  }
  const wasOpen = current?.version === version && byId("ideas").querySelector("details")?.open;
  current = result;
  render(current);
  if (wasOpen && byId("ideas").querySelector("details")) byId("ideas").querySelector("details").open = true;
  document.querySelector("[data-view=ops]").disabled = !current.archive;
  tab(page === "ops" && !current.archive ? "ideas" : page);
  clearTimeout(timer);
  if (current.status === "running") timer = setTimeout(() => load().catch(warn), 1600);
}

byId("build").onsubmit = async event => {
  event.preventDefault();
  byId("error").textContent = "";
  const submit = event.submitter;
  submit.disabled = true;
  try {
    const result = await request("", {csv:await upload(byId("source")), consent:byId("consent").checked,
                                      single:byId("single").checked});
    location.hash = result.version;
  } catch (error) { warn(error); }
  finally { submit.disabled = false; }
};

async function action(name) {
  byId("error").textContent = "";
  const path = "/" + current.version + "/shadow";
  const body = {action:name};
  if (name === "enqueue") body.csv = await upload(byId("batch"));
  await request(path, body);
  await refreshShadow();
}

for (const id of ["activate", "pause", "rollback"]) byId(id).onclick = () => action(id).catch(warn);
byId("increment").onsubmit = event => { event.preventDefault(); action("enqueue").catch(warn); };
for (const button of document.querySelectorAll("[data-view]")) button.onclick = () => tab(button.dataset.view);
byId("legacy").ontoggle = async event => {
  if (!event.target.open) return;
  const panel = byId("legacy-list");
  try {
    const versions = await request("/legacy");
    panel.replaceChildren();
    if (!versions.length) panel.textContent = "请先在 Studio 发布本地示例。";
    for (const entry of versions) {
      const button = add(panel, "button", "回放 · " + entry.name);
      button.onclick = async () => {
        button.disabled = true;
        try {
          const run = await request("/legacy/" + entry.version, {});
          location.assign("/studio#replay/" + run.id);
        } catch (error) { button.disabled = false; warn(error); }
      };
    }
  } catch (error) { warn(error); }
};
window.onhashchange = () => { page = "ideas"; load().catch(warn); };
setInterval(() => { if (page === "ops" && !document.hidden) refreshShadow().catch(warn); }, 3000);
load().catch(warn);
