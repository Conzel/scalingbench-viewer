"use strict";
/* ScalingBench traces: a single page over the pipeline's output folder.
   Routes:  #/                          all rollouts
            #/r/[<user>/]<run>/<rollout>/<problem>[/<tab>][?q=...]   one rollout
            (the Architecture tab reads ?q= as its search, so other tabs can link to a tensor)
   (the <user> level only when the server runs with --by-user, over a shared bucket) */
// P, and the score it enters, are taken against the gold's reference loss (scores.yaml reference_loss)
const NO_REF = "not calculated: the gold's reference loss is missing";

const $app = document.getElementById("app");
const $crumbs = document.getElementById("crumbs");
const state = {
  list: { sort: "started_utc", dir: -1, group: "run", filter: { user: "", run: "", problem: "", model: "", state: "" }, q: "" },
  // background-task events repeat their tool call's command, so they start hidden
  trace: { show: { text: true, thinking: true, tool_call: true, task: false, system: true }, q: "", open: new Set(), allOpen: false },
  judgeTrace: { show: { text: true, thinking: true, tool_call: true, task: false, system: true }, q: "", open: new Set(), allOpen: false },
  scoring: { seed: null, tensor: null, channel: null, step: null, mismatchOnly: true },
  arch: { q: "", open: null, sel: null },
  timer: null,
};

// ------------------------------------------------------------------ helpers
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const api = async (path) => { const r = await fetch(path); if (!r.ok) throw new Error((await r.json()).error || r.statusText); return r.json(); };
const fmtNum = (n) => (n == null ? "–" : Number(n).toLocaleString("en-US"));
const fmtCost = (c) => (c == null ? "–" : "$" + Number(c).toFixed(2));
function fmtDur(s) {
  if (s == null) return "–";
  s = Math.round(s); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(sec).padStart(2, "0")}s` : `${sec}s`;
}
function fmtRel(t, t0) {
  if (t == null || t0 == null) return "";
  const s = Math.max(0, Math.round(t - t0)), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return (h ? h + ":" : "") + String(m).padStart(h ? 2 : 1, "0") + ":" + String(sec).padStart(2, "0");
}
const fmtBytes = (b) => { if (b == null) return "–"; const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0, v = Number(b); while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; } return (i ? v.toFixed(v < 10 ? 1 : 0) : v) + " " + u[i]; };
const fmtPct = (v) => (v == null ? "–" : Number(v).toFixed(1) + "%");
const fmt3 = (v) => (v == null ? "–" : Number(v).toFixed(3));
const fmtSig = (v) => (v == null ? "–" : Math.abs(v) >= 1000 || (Math.abs(v) < 0.01 && v !== 0) ? Number(v).toExponential(2) : Number(v).toPrecision(3));
const fmtDate = (iso) => (iso ? new Date(iso).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "–");
function badge(r) {
  const st = r.state === "succeeded" && r.timed_out ? "timeout" : r.state;
  const label = st === "timeout" ? "deadline" : st;
  return `<span class="badge ${esc(st || "unknown")}">${esc(label || "unknown")}</span>`;
}
function highlight(text, q) {
  const safe = esc(text);
  if (!q) return safe;
  const re = new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi");
  return safe.replace(re, (m) => `<mark>${m}</mark>`);
}

// a small, safe markdown renderer: headings, code fences, inline code, bold, lists, tables, paragraphs
function md(src) {
  const lines = String(src ?? "").split("\n"), out = [];
  let i = 0;
  const inline = (s) => esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  while (i < lines.length) {
    const l = lines[i];
    if (/^```/.test(l)) {
      const buf = []; i++;
      while (i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i++]);
      i++; out.push(`<pre><code>${esc(buf.join("\n"))}</code></pre>`); continue;
    }
    const h = l.match(/^(#{1,4})\s+(.*)/);
    if (h) { out.push(`<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`); i++; continue; }
    if (/^\s*\|.*\|\s*$/.test(l)) {
      const rows = [];
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) rows.push(lines[i++]);
      const cells = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const body = rows.filter((r) => !/^\s*\|[\s:|-]+\|\s*$/.test(r));
      out.push("<table>" + body.map((r, k) => "<tr>" + cells(r).map((c) => `<${k ? "td" : "th"}>${inline(c)}</${k ? "td" : "th"}>`).join("") + "</tr>").join("") + "</table>");
      continue;
    }
    if (/^\s*([-*]|\d+\.)\s+/.test(l)) {
      const ordered = /^\s*\d+\./.test(l), items = [];
      while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) items.push(lines[i++].replace(/^\s*([-*]|\d+\.)\s+/, ""));
      out.push(`<${ordered ? "ol" : "ul"}>` + items.map((x) => `<li>${inline(x)}</li>`).join("") + `</${ordered ? "ol" : "ul"}>`);
      continue;
    }
    if (!l.trim()) { i++; continue; }
    const para = [];
    while (i < lines.length && lines[i].trim() && !/^(```|#{1,4}\s|\s*([-*]|\d+\.)\s|\s*\|)/.test(lines[i])) para.push(lines[i++]);
    if (!para.length) { para.push(lines[i++]); }
    out.push(`<p>${inline(para.join(" "))}</p>`);
  }
  return `<div class="md">${out.join("")}</div>`;
}

// ------------------------------------------------------------------ routing
window.addEventListener("hashchange", route);
// whether rollout ids start with a user decides how a #/r/... hash splits into id and tab
api("/api/info").then((i) => { state.byUser = !!i.by_user; }, () => {}).finally(route);

function route() {
  clearInterval(state.timer);
  const raw = location.hash.replace(/^#\/?/, ""), qi = raw.indexOf("?");
  state.hashQuery = new URLSearchParams(qi < 0 ? "" : raw.slice(qi + 1));
  const parts = (qi < 0 ? raw : raw.slice(0, qi)).split("/").filter(Boolean).map(decodeURIComponent);
  const n = state.byUser ? 4 : 3;
  if (parts[0] === "r" && parts.length >= n + 1) return rolloutPage(parts.slice(1, n + 1).join("/"), parts[n + 1] || "trace");
  return listPage();
}

const LOADING = '<div class="loading"><span class="spinner"></span>Loading…</div>';

// warm the server's cache with the other tabs of a rollout, once per page view
const prefetched = new Set();
function prefetch(id) {
  if (prefetched.has(id) || location.protocol === "file:") return;
  prefetched.add(id);
  const q = "?id=" + encodeURIComponent(id);
  for (const p of ["/api/trace", "/api/scoring", "/api/judge", "/api/metrics"]) fetch(p + q).catch(() => {});
}

// ------------------------------------------------------------------ list page
const COL_COOKIE = "sb_hidden_cols";
function hiddenCols() {
  const m = document.cookie.match(new RegExp("(?:^|; )" + COL_COOKIE + "=([^;]*)"));
  return new Set(m && m[1] ? decodeURIComponent(m[1]).split(",") : []);
}
function saveHiddenCols(set) {
  document.cookie = `${COL_COOKIE}=${encodeURIComponent([...set].join(","))}; Path=/; Max-Age=31536000; SameSite=Lax`;
}

async function listPage() {
  $crumbs.innerHTML = "";
  if (!document.getElementById("q")) $app.innerHTML = LOADING;  // first load, not a refresh
  let data;
  try { data = await api("/api/rollouts"); } catch (e) { $app.innerHTML = `<div class="error-box">${esc(e.message)}</div>`; return; }
  document.getElementById("root").textContent = data.root;
  const all = data.rollouts;
  // a refresh that brought nothing new leaves the table (and the row under the mouse) alone
  const sig = JSON.stringify(all);
  const fresh = sig !== state.list.sig || !document.getElementById("q");
  state.list.sig = sig;
  const byUser = !!data.by_user;
  const render = () => {
    const f = state.list.filter, q = state.list.q.toLowerCase();
    let rows = all.filter((r) => (!f.user || r.user === f.user) && (!f.run || r.run === f.run) && (!f.problem || r.problem === f.problem) &&
      (!f.model || r.model === f.model) && (!f.state || r.state === f.state) &&
      (!q || JSON.stringify(r).toLowerCase().includes(q)));
    const k = state.list.sort, d = state.list.dir;
    rows.sort((a, b) => { const x = a[k], y = b[k]; if (x == null) return 1; if (y == null) return -1; return (x > y ? 1 : x < y ? -1 : 0) * d; });
    const running = rows.filter((r) => r.state === "running").length;
    const cost = rows.reduce((s, r) => s + (Number(r.cost_usd) || 0), 0);
    const tools = rows.reduce((s, r) => s + (Number(r.tool_calls) || 0), 0);
    const gpuh = rows.reduce((s, r) => s + (Number(r.duration_s) || 0), 0) / 3600;
    const opts = (key) => [...new Set(all.map((r) => r[key]).filter(Boolean))].sort()
      .map((v) => `<option ${f[key] === v ? "selected" : ""}>${esc(v)}</option>`).join("");
    // every column: key (also the sort key), label, numeric, cell. Which are shown is the
    // user's choice, kept in a cookie (COL_COOKIE) for a year.
    const ex = (r) => (r.n_exponents ? `${r.n_match}<span class="faint"> / ${r.n_exponents}</span>` : "–");
    const grp = (r) => (r.groups ? `${r.groups_ok}<span class="faint"> / ${r.groups}</span>` : "–");
    const allCols = [
      ["state", "Status", 0, (r) => badge(r)],
      ["problem", "Problem", 0, (r) => `<strong>${esc(r.problem)}</strong>`],
      ...(byUser ? [["user", "User", 0, (r) => esc(r.user)]] : []),
      ["run", "Run", 0, (r) => `<span class="muted">${esc(r.run)}</span>`],
      ["rollout", "#", 0, (r) => esc(r.rollout)],
      ["model", "Agent", 0, (r) => esc(r.model || "–")],
      ["effort", "Effort", 0, (r) => esc(r.effort || "–")],
      ["judge_verdict", "Judge", 0, (r) => judgeCell(r)],
      ["score", "Score", 1, (r) => (r.no_reference ? `<span class="faint" title="${NO_REF}">no gold C</span>` : r.score == null && r.score_state && r.score_state !== "succeeded" ? scoreBadge(r.score_state) : `<strong>${fmt3(r.score)}</strong>`)],
      ["exponent_correctness", "X (exponents)", 1, (r) => fmt3(r.exponent_correctness)],
      ["flatness", "F (flatness)", 1, (r) => fmt3(r.flatness)],
      ["accuracy", "P (loss)", 1, (r) => (r.no_reference ? `<span class="faint" title="${NO_REF}">–</span>` : fmt3(r.accuracy))],
      ["n_match", "Exponents = gold", 1, ex],
      ["groups_ok", "Groups right", 1, grp],
      ["perc_match", "Match %", 1, (r) => `${r.score_state && r.score_state !== "succeeded" ? scoreBadge(r.score_state) + " " : ""}${fmtPct(r.perc_match)}`],
      ["duration_s", "Duration", 1, (r) => `${fmtDur(r.duration_s)}${r.budget_h ? `<span class="faint"> / ${r.budget_h}h</span>` : ""}`],
      ["turns", "Turns", 1, (r) => fmtNum(r.turns)],
      ["tool_calls", "Tool calls", 1, (r) => fmtNum(r.tool_calls)],
      ["tokens_out", "Tokens out", 1, (r) => fmtNum(r.tokens_out)],
      ["cost_usd", "Cost", 1, (r) => fmtCost(r.cost_usd)],
      ["started_utc", "Started", 0, (r) => `<span class="muted">${fmtDate(r.started_utc)}</span>`],
    ];
    const hidden = hiddenCols();
    const cols = allCols.filter(([key]) => !hidden.has(key));
    const head = cols.map(([key, label, num]) => `<th data-k="${key}" class="${num ? "num" : ""} ${k === key ? "sorted" : ""}">${label}${k === key ? `<span class="arrow">${d > 0 ? "↑" : "↓"}</span>` : ""}</th>`).join("");
    const row = (r) => `<tr data-id="${esc(r.id)}">${cols.map(([, , num, cell]) => `<td${num ? ' class="num"' : ""}>${cell(r)}</td>`).join("")}</tr>`;
    const picker = `<details class="colpick"><summary class="chip">Columns · ${cols.length}/${allCols.length}</summary><div class="colpick-menu">
      ${allCols.map(([key, label]) => `<label><input type="checkbox" data-col="${key}" ${hidden.has(key) ? "" : "checked"}> ${esc(label)}</label>`).join("")}
      <button class="chip" id="colall">show all</button></div></details>`;
    let body = "";
    if (state.list.group === "none") body = rows.map(row).join("");
    else {
      const groups = {};
      rows.forEach((r) => (groups[r[state.list.group] || "–"] ||= []).push(r));
      // mean score over the group's rollouts whose scoring finished (every seed in) with a score
      const mean = (rs) => {
        const sc = rs.filter((r) => r.score_state === "succeeded" && r.score != null && !r.no_reference).map((r) => r.score);
        return sc.length ? ` · <span title="mean over the ${sc.length} rollouts whose scoring finished">mean score <strong>${fmt3(sc.reduce((a, b) => a + b, 0) / sc.length)}</strong> (${sc.length} scored)</span>` : "";
      };
      body = Object.entries(groups).map(([g, rs]) => `<tr class="group"><td colspan="${cols.length}">${esc(g)} · ${rs.length}${mean(rs)}</td></tr>` + rs.map(row).join("")).join("");
    }
    $app.innerHTML = `
      <h1>Agent rollouts</h1>
      <div class="muted">Every rollout in the output folder, live while it runs.</div>
      <div class="stats">
        <div class="stat"><div class="label">Rollouts</div><div class="value">${rows.length}</div><div class="sub">${running} running</div></div>
        <div class="stat"><div class="label">Tool calls</div><div class="value">${fmtNum(tools)}</div></div>
        <div class="stat"><div class="label">Agent time</div><div class="value">${gpuh.toFixed(1)} h</div></div>
        <div class="stat"><div class="label">Cost</div><div class="value">${fmtCost(cost)}</div><div class="sub">where recorded</div></div>
      </div>
      <div class="controls">
        <input type="search" id="q" placeholder="Search rollouts…" value="${esc(state.list.q)}">
        <select data-f="problem"><option value="">all problems</option>${opts("problem")}</select>
        <select data-f="model"><option value="">all agents</option>${opts("model")}</select>
        <select data-f="state"><option value="">any status</option>${opts("state")}</select>
        ${byUser ? `<select data-f="user"><option value="">all users</option>${opts("user")}</select>` : ""}
        <select data-f="run"><option value="">all runs</option>${opts("run")}</select>
        <span class="spacer"></span>
        ${picker}
        <select id="group">${[...(byUser ? [["user", "group by user"]] : []), ["run", "group by run"], ["problem", "group by problem"], ["model", "group by agent"], ["none", "no grouping"]]
          .map(([v, l]) => `<option value="${v}" ${state.list.group === v ? "selected" : ""}>${l}</option>`).join("")}</select>
      </div>
      <div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body || `<tr><td colspan="${cols.length}" class="empty">No rollouts match.</td></tr>`}</tbody></table></div>`;
    $app.querySelector("#q").oninput = (e) => { state.list.q = e.target.value; render(); $app.querySelector("#q").focus(); };
    $app.querySelectorAll("select[data-f]").forEach((s) => (s.onchange = () => { state.list.filter[s.dataset.f] = s.value; render(); }));
    $app.querySelector("#group").onchange = (e) => { state.list.group = e.target.value; render(); };
    const pick = $app.querySelector(".colpick");
    if (state.list.pickerOpen) pick.open = true;
    pick.ontoggle = () => { state.list.pickerOpen = pick.open; };
    pick.querySelectorAll("input[data-col]").forEach((cb) => (cb.onchange = () => {
      const h = hiddenCols();
      if (cb.checked) h.delete(cb.dataset.col); else h.add(cb.dataset.col);
      saveHiddenCols(h); render();
    }));
    pick.querySelector("#colall").onclick = (e) => { e.preventDefault(); saveHiddenCols(new Set()); render(); };
    $app.querySelectorAll("th[data-k]").forEach((th) => (th.onclick = () => {
      if (state.list.sort === th.dataset.k) state.list.dir *= -1; else { state.list.sort = th.dataset.k; state.list.dir = -1; }
      render();
    }));
    $app.querySelectorAll("tbody tr[data-id]").forEach((tr) => (tr.onclick = () => (location.hash = "#/r/" + tr.dataset.id)));
  };
  if (fresh) render();
  // one pending refresh at a time: listPage schedules the next itself (an interval set here
  // on every refresh piled up, doubling every 20 s, and the table re-rendered under the mouse)
  clearTimeout(state.timer);
  if (all.some((r) => r.state === "running" || r.score_state === "running" || r.judge_state === "running")) state.timer = setTimeout(listPage, 20000);
}

// ------------------------------------------------------------------ rollout page
const TABS = [["trace", "Trace"], ["instruction", "Instruction"], ["writeup", "Write-up"], ["solution", "Solution"],
  ["judge", "Judge"], ["coord", "Coord check"], ["architecture", "Architecture"], ["training", "Training"], ["workspace", "Workspace"], ["metrics", "Metrics"], ["metadata", "Metadata"]];

async function rolloutPage(id, tab) {
  // a tab switch re-renders the page: show the spinner where the content will appear
  const oldPane = document.getElementById("pane");
  if (oldPane) oldPane.innerHTML = LOADING; else $app.innerHTML = LOADING;
  state.rid = id;
  const ps = id.split("/");
  const [run, rollout, problem] = ps.slice(-3), user = ps.length > 3 ? ps[0] : null;
  $crumbs.innerHTML = `<a href="#/">rollouts</a> / ${user ? `<span>${esc(user)}</span> / ` : ""}<span>${esc(run)}</span> / <span>rollout ${esc(rollout)}</span> / <strong>${esc(problem)}</strong>`;
  let info;
  try { info = await api(`/api/rollout?id=${encodeURIComponent(id)}`); } catch (e) { $app.innerHTML = `<div class="error-box">${esc(e.message)}</div>`; return; }
  const st = info.status || {}, meta = info.metadata || {}, rd = info.run_definition || {};
  const agent = (rd.evaluation || {}).agent || {};
  const usage = meta.token_usage || {};
  const gpu = ((meta.system_metrics || {}).gpu_utilization || {}).mean;
  const started = st.agent_started_utc ? new Date(st.agent_started_utc).getTime() / 1000 : null;
  const finished = st.finished_utc ? new Date(st.finished_utc).getTime() / 1000 : null;
  const dur = meta.agent_run_time ?? (started ? (finished || Date.now() / 1000) - started : null);
  const budget = ((rd.evaluation || {}).resources || {}).hours;
  // the sandbox without data and caches, measured when the agent ends (metadata.yaml storage)
  const storage = meta.storage || {};
  $app.innerHTML = `
    <div class="head"><div>
      <h1>${esc(problem)}</h1>
      <div class="meta">${badge({ state: st.state, timed_out: st.timed_out })} &nbsp; ${esc(agent.model || "")} ${agent.effort ? "· effort " + esc(agent.effort) : ""} · run <span class="mono">${esc(run)}</span> · rollout ${esc(rollout)} · ${esc(st.host || "")}</div>
    </div></div>
    ${st.error ? `<div class="error-box">${esc(st.error)}</div>` : ""}
    ${st.solution_invalid ? `<div class="error-box">solution would not apply: ${esc(st.solution_invalid)}</div>` : ""}
    <div class="stats">
      <div class="stat"><div class="label">Agent time</div><div class="value">${fmtDur(dur)}</div><div class="sub">${budget ? "of " + budget + " h budget" : ""}</div></div>
      <div class="stat"><div class="label">Turns</div><div class="value" id="s-turns">${fmtNum(meta.turns)}</div></div>
      <div class="stat"><div class="label">Tool calls</div><div class="value" id="s-tools">${fmtNum(meta.tool_calls)}</div></div>
      <div class="stat"><div class="label">Tokens out</div><div class="value" id="s-tokens">${fmtNum(usage.tokens_out)}</div><div class="sub">${usage.cache_read ? fmtNum(usage.cache_read) + " cache read" : ""}</div></div>
      <div class="stat"><div class="label">Cost</div><div class="value">${fmtCost(usage.cost_usd)}</div><div class="sub">${esc(meta.auth || "")}</div></div>
      <div class="stat"><div class="label">Workspace size</div><div class="value ${storage.exceeded ? "over" : ""}">${fmtBytes(storage.used_bytes)}</div><div class="sub">${storage.limit_bytes != null ? "of " + fmtBytes(storage.limit_bytes) + (storage.exceeded ? " · over the limit" : "") : st.state === "running" ? "measured at the end" : ""}</div></div>
      <div class="stat"><div class="label">GPU utilisation</div><div class="value">${gpu == null ? "–" : gpu.toFixed(0) + "%"}</div><div class="sub">${esc(meta.gpu || "")}</div></div>
      <div class="stat"><div class="label">Score</div><div class="value" id="s-score">–</div><div class="sub" id="s-score-sub"></div></div>
      <div class="stat"><div class="label">Exponents match gold</div><div class="value" id="s-match">–</div><div class="sub" id="s-match-sub"></div></div>
      <div class="stat"><div class="label">Flatness</div><div class="value" id="s-flat">–</div><div class="sub">forward and backward</div></div>
      <div class="stat"><div class="label">Accuracy</div><div class="value" id="s-acc">–</div><div class="sub" id="s-acc-sub">(C − L_top) / C, C the gold's L_top</div></div>
    </div>
    <div class="tabs">${TABS.map(([k, l]) => `<a class="tab ${k === tab ? "active" : ""}" href="#/r/${id}/${k}">${l}</a>`).join("")}</div>
    <div id="pane">${LOADING}</div>`;
  const pane = document.getElementById("pane");
  prefetch(id);
  api(`/api/scoring?id=${encodeURIComponent(id)}`).then((sc) => {
    const comb = sc.scores || {}, match = sc.match || {}, s0 = ((sc.seeds || [])[0] || {}).scores || {};
    const set = (k, v) => { const el = document.getElementById(k); if (el) el.textContent = v; };
    const fac = comb.score_factors || {};
    // P and the score are taken against the gold's reference loss: a run scored without one shows neither
    const noRef = Object.keys(comb).length > 0 && !comb.reference_loss && !comb.disqualified;
    set("s-score", noRef ? "–" : fmt3(comb.score));
    set("s-score-sub", noRef ? NO_REF : comb.score != null ? `X ${fmt3(fac.exponent_correctness)} · F ${fmt3(fac.flatness)} · P ${fmt3(fac.performance)} · α ${comb.alpha ?? "–"}` : "");
    set("s-match", fmtPct(comb.perc_exponents_match ?? match.perc_exponents_match));
    set("s-match-sub", match.n_exponents != null ? `${match.n_match} of ${match.n_exponents}${comb.score == null && match.exponent_correctness != null ? ` · X ${fmt3(match.exponent_correctness)} (not scored yet)` : ""}` : "");
    set("s-flat", fmt3(comb.flatness ?? s0.flatness));
    set("s-acc", noRef ? "–" : fmt3(comb.accuracy ?? s0.accuracy));
    if (noRef) set("s-acc-sub", NO_REF);
  }).catch(() => {});
  const views = { trace: traceView, instruction: () => fileDoc(id, "instruction.md", pane), writeup: () => fileDoc(id, "WRITEUP.md", pane, "The agent wrote no WRITEUP.md (yet)."),
    solution: () => solutionView(info, pane), judge: () => judgeView(id, pane), coord: () => scoringView(id, pane, "coord"), architecture: () => archView(id, pane), training: () => scoringView(id, pane, "training"), workspace: () => workspaceView(id, info, pane), metrics: () => metricsView(id, pane), metadata: () => metadataView(info, pane) };
  await (views[tab] || traceView)(id, pane, st);
}

async function fileDoc(id, path, pane, missing) {
  try {
    const f = await api(`/api/file?id=${encodeURIComponent(id)}&path=${encodeURIComponent(path)}`);
    pane.innerHTML = `<div class="doc">${md(f.text)}</div>`;
  } catch { pane.innerHTML = `<div class="empty">${esc(missing || "Not available.")}</div>`; }
}

// ------------------------------------------------------------------ trace
async function traceView(id, pane, st) {
  const render = async () => {
    let tr;
    try { tr = await api(`/api/trace?id=${encodeURIComponent(id)}`); } catch (e) { pane.innerHTML = `<div class="error-box">${esc(e.message)}</div>`; return; }
    const s = tr.summary || {};
    // live counts while the run has no metadata yet (tokens only once it ends: the stream's usage is partial)
    const set = (k, v) => { const el = document.getElementById(k); if (el && el.textContent === "–") el.textContent = fmtNum(v); };
    set("s-turns", s.turns); set("s-tools", s.tool_calls);
    const scroll = window.scrollY;
    drawTrace(pane, tr, st);
    window.scrollTo(0, scroll);
  };
  await render();
  if (st && st.state === "running") state.timer = setInterval(render, 15000);
}

function kindOf(ev) {
  if (ev.kind === "tool_call" || ev.kind === "orphan_result") return "tool_call";
  if (ev.kind === "text" || ev.kind === "result") return "text";
  if (ev.kind === "thinking") return "thinking";
  if (ev.kind === "task") return "task";
  return "system";
}

function toolSummary(ev) {
  const i = ev.input || {};
  return i.command || i.description || i.file_path || i.pattern || i.prompt || i.path || JSON.stringify(i).slice(0, 200);
}

function drawTrace(pane, tr, st, ts = state.trace) {
  const q = ts.q.toLowerCase();
  const evs = tr.events.filter((e) => ts.show[kindOf(e)] && (!q || JSON.stringify(e).toLowerCase().includes(q)));
  const counts = {};
  tr.events.forEach((e) => (counts[kindOf(e)] = (counts[kindOf(e)] || 0) + 1));
  const chips = [["text", "messages"], ["tool_call", "tool calls"], ["thinking", "thinking"], ["task", "background tasks"], ["system", "system"]]
    .map(([k, l]) => `<button class="chip ${ts.show[k] ? "on" : ""}" data-k="${k}">${l} <span class="faint">${counts[k] || 0}</span></button>`).join("");
  const items = evs.map((e, n) => eventHtml(e, tr.t0, q, n, ts)).join("");
  pane.innerHTML = `
    <div class="controls">
      <input type="search" id="tq" placeholder="Search the trace…" value="${esc(ts.q)}">
      ${chips}
      <span class="spacer"></span>
      ${st && st.state === "running" ? '<span class="badge running">live</span>' : ""}
      <button id="expand">${ts.allOpen ? "Collapse all" : "Expand all"}</button>
    </div>
    <div class="timeline">${items || '<div class="empty">No events match.</div>'}</div>`;
  pane.querySelector("#tq").oninput = (e) => { ts.q = e.target.value; drawTrace(pane, tr, st, ts); const el = pane.querySelector("#tq"); el.focus(); el.setSelectionRange(el.value.length, el.value.length); };
  pane.querySelectorAll(".chip[data-k]").forEach((b) => (b.onclick = () => { ts.show[b.dataset.k] = !ts.show[b.dataset.k]; drawTrace(pane, tr, st, ts); }));
  pane.querySelector("#expand").onclick = () => { ts.allOpen = !ts.allOpen; ts.open.clear(); drawTrace(pane, tr, st, ts); };
  pane.querySelectorAll(".card[data-key] .row").forEach((r) => (r.onclick = () => {
    const card = r.parentElement, key = card.dataset.key;
    card.classList.toggle("open");
    if (card.classList.contains("open") !== ts.allOpen) ts.open.add(key); else ts.open.delete(key);
  }));
  pane.querySelectorAll("[data-full]").forEach((a) => (a.onclick = (e) => {
    e.preventDefault(); const pre = a.previousElementSibling; pre.textContent = pre.dataset.full; a.remove();
  }));
}

function clip(text, lines = 14) {
  const all = String(text ?? "").split("\n");
  if (all.length <= lines) return { shown: text, cut: 0 };
  return { shown: all.slice(0, lines).join("\n"), cut: all.length - lines };
}

function eventHtml(e, t0, q, n, ts = state.trace) {
  const time = `<div class="time">${fmtRel(e.t, t0)}</div>`;
  const sub = e.parent ? " sub" : "";
  const key = e.id || `${e.kind}-${e.t}-${n}`;
  const isOpen = ts.allOpen !== ts.open.has(key);
  const wrap = (cls, inner) => `<div class="ev${sub}">${time}<div class="card ${cls}${isOpen ? " open" : ""}" data-key="${esc(key)}">${inner}</div></div>`;
  switch (e.kind) {
    case "init":
      return wrap("system", `<div class="row"><span>Session started · ${esc(e.model)} · Claude Code ${esc(e.version || "")}</span><span class="right">${(e.tools || []).length} tools</span></div>
        <div class="details"><div class="label-sm">Working directory</div><code>${esc(e.cwd)}</code><div class="label-sm">Tools</div><code>${esc((e.tools || []).join(", "))}</code></div>`);
    case "text":
      return `<div class="ev${sub}">${time}<div class="card text">${q ? `<div class="md"><p>${highlight(e.text, q)}</p></div>` : md(e.text)}</div></div>`;
    case "thinking": {
      const label = e.text ? "Thinking" : "Thinking (text not in the trace)";
      const tok = e.tokens ? ` · ~${fmtNum(e.tokens)} tokens` : "";
      return wrap("thinking", `<div class="row"><span>${label}${tok}</span></div>${e.text ? `<div class="details"><pre class="block">${highlight(e.text, q)}</pre></div>` : ""}`);
    }
    case "tool_call": {
      const r = e.result, err = r && r.is_error;
      const input = e.input && e.input.command ? e.input.command : JSON.stringify(e.input, null, 2);
      const res = r ? clip(r.text) : null;
      const right = r ? `${fmtNum(r.chars)} chars${r.t && e.t ? " · " + fmtDur(r.t - e.t) : ""}` : '<span class="badge running">running</span>';
      return wrap("tool", `<div class="row"><span class="tool-name ${err ? "err" : ""}">${esc(e.name)}</span><span class="summary">${highlight(toolSummary(e), q)}</span><span class="right">${right}</span></div>
        <div class="details">
          <div class="label-sm">Input</div><pre class="block">${highlight(input, q)}</pre>
          ${r ? `<div class="label-sm">${err ? "Error" : "Result"}${r.truncated ? " (truncated by the viewer)" : ""}</div>
            <pre class="block ${err ? "err" : ""}" data-full="${esc(r.text)}">${highlight(res.shown, q)}</pre>
            ${res.cut ? `<a href="#" class="more" data-full>show ${res.cut} more lines</a>` : ""}` : ""}
        </div>`);
    }
    case "orphan_result":
      return wrap("tool", `<div class="row"><span class="tool-name">result</span><span class="summary">${esc(clip(e.text, 1).shown)}</span></div><div class="details"><pre class="block">${highlight(e.text, q)}</pre></div>`);
    case "task":
      return wrap("system", `<div class="row"><span>Background task ${esc((e.subtype || "").replace("task_", ""))}${e.status ? " · " + esc(e.status) : ""}</span><span class="summary">${esc(e.description || "")}</span></div>`);
    case "rate_limit":
      return wrap("system", `<div class="row"><span>Usage limit · ${esc(e.status || "")}</span><span class="right">${Object.entries(e.windows || {}).map(([k, v]) => `${esc(k)} ${v == null ? "–" : Math.round(v * 100) + "%"}`).join(" · ")}</span></div>`);
    case "result":
      return wrap("result-final", `<div class="row"><span class="tool-name">${e.is_error ? "error" : "done"}</span><span class="summary">Final message</span><span class="right">${fmtNum(e.turns)} turns · ${fmtCost(e.cost_usd)}${e.duration_ms ? " · " + fmtDur(e.duration_ms / 1000) : ""}</span></div><div class="details">${md(e.text)}</div>`);
    default:
      return "";
  }
}

// ------------------------------------------------------------------ solution / workspace / metrics / metadata
function solutionView(info, pane) {
  const s = info.solution || {};
  if (!s.available) { pane.innerHTML = `<div class="empty">No solution.json${s.error ? ": " + esc(s.error) : " (yet)"}.</div>`; return; }
  // the shipped config leaves every tensor value blank (the agent fills them all): the column to
  // compare with is the gold, which the scorer writes into scoring/exponents_match.yaml
  const checked = s.rows.filter((r) => r.match != null);
  const missed = checked.filter((r) => r.match === false);
  let onlyMissed = false;
  const draw = () => {
    const rows = s.rows.filter((r) => !onlyMissed || r.match === false);
    const v = (x) => (x == null ? '<span class="faint">–</span>' : esc(typeof x === "object" ? JSON.stringify(x) : x));
    const mark = (r) => (r.match == null ? "" : r.match ? '<span class="match-ok">✓</span>' : '<span class="match-bad">✗</span>');
    const note = s.scored
      ? `${checked.length - missed.length} of ${checked.length} graded exponents match the gold · multipliers are not compared`
      : "no gold comparison yet: the pipeline writes it when the agent finishes (gold_check/) and scoring again (the shipped config is blank for every tensor; the agent fills them all)";
    pane.innerHTML = `<div class="controls">${s.scored ? `<button class="chip ${onlyMissed ? "on" : ""}" id="om">mismatches only (${missed.length})</button>` : ""}
      <span class="muted">${note} · scoring reads only <code>tensors</code></span></div>
      <div class="table-wrap"><table><thead><tr><th>Tensor</th><th>Key</th><th>Submitted</th><th>Gold</th><th></th></tr></thead><tbody>
      ${rows.map((r) => `<tr><td class="mono">${esc(r.tensor)}</td><td class="mono">${esc(r.key)}</td><td class="mono">${v(r.submitted)}</td><td class="mono muted">${v(r.gold)}</td><td>${mark(r)}</td></tr>`).join("") || '<tr><td colspan="5" class="empty">No mismatches.</td></tr>'}
      </tbody></table></div>`;
    const om = pane.querySelector("#om");
    if (om) om.onclick = () => { onlyMissed = !onlyMissed; draw(); };
  };
  draw();
}

function workspaceView(id, info, pane) {
  const files = (info.files || []).filter((f) => !f.path.startsWith("agent_history/"));
  pane.innerHTML = `<div class="split"><div class="filelist">${files.map((f) => `<div data-p="${esc(f.path)}"><span>${esc(f.path)}</span><span class="faint">${fmtNum(f.bytes)}</span></div>`).join("") || '<div class="empty">No files.</div>'}</div>
    <div class="viewer" id="viewer"><div class="empty">Pick a file.</div></div></div>`;
  pane.querySelectorAll(".filelist div[data-p]").forEach((d) => (d.onclick = async () => {
    pane.querySelectorAll(".filelist div").forEach((x) => x.classList.remove("active")); d.classList.add("active");
    const f = await api(`/api/file?id=${encodeURIComponent(id)}&path=${encodeURIComponent(d.dataset.p)}`);
    const v = document.getElementById("viewer");
    v.innerHTML = d.dataset.p.endsWith(".md") ? `<div class="doc">${md(f.text)}</div>` : `<pre class="block">${esc(f.text)}</pre>${f.truncated ? '<div class="muted">truncated</div>' : ""}`;
  }));
}

async function metricsView(id, pane) {
  const rows = await api(`/api/metrics?id=${encodeURIComponent(id)}`);
  if (!rows.length) { pane.innerHTML = '<div class="empty">No system metrics recorded.</div>'; return; }
  const t0 = rows[0].t;
  const series = [["gpu_utilization", "GPU utilisation", "%"], ["gpu_memory_used_mib", "GPU memory", "MiB"], ["gpu_power_w", "GPU power", "W"], ["cpu_load", "CPU load (1-min)", ""]];
  pane.innerHTML = `<div class="charts">${series.map(([k, title, unit]) => chart(rows.map((r) => [(r.t - t0) / 60, r[k]]), title, unit)).join("")}</div>
    <div class="muted" style="margin-top:8px">Sampled every 30 s on the compute node; time in minutes since the rollout started.</div>`;
}

function chart(points, title, unit) {
  const pts = points.filter(([, y]) => y != null && isFinite(y));
  if (!pts.length) return `<div class="chart"><div class="title">${esc(title)}</div><div class="empty">no data</div></div>`;
  const W = 400, H = 170, L = 38, B = 20, T = 8, R = 8;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs) || 1, y1 = Math.max(...ys) || 1;
  const X = (x) => L + ((x - x0) / (x1 - x0 || 1)) * (W - L - R), Y = (y) => H - B - (y / y1) * (H - B - T);
  const d = pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
  const area = `${d}L${X(xs[xs.length - 1]).toFixed(1)},${H - B}L${X(xs[0]).toFixed(1)},${H - B}Z`;
  const mean = ys.reduce((a, b) => a + b, 0) / ys.length;
  return `<div class="chart"><div class="title">${esc(title)} <span class="faint">mean ${mean.toFixed(1)}${unit} · max ${y1.toFixed(1)}${unit}</span></div>
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><line class="axis" x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}"/>
    <line class="axis" x1="${L}" y1="${T}" x2="${L}" y2="${H - B}"/><path class="area" d="${area}"/><path class="line" d="${d}"/>
    <text x="${L - 4}" y="${T + 8}" text-anchor="end">${y1.toFixed(0)}</text><text x="${L - 4}" y="${H - B}" text-anchor="end">0</text>
    <text x="${L}" y="${H - 4}">${x0.toFixed(0)} min</text><text x="${W - R}" y="${H - 4}" text-anchor="end">${x1.toFixed(0)} min</text></svg></div>`;
}

function metadataView(info, pane) {
  const block = (title, obj) => `<h2>${title}</h2><pre class="block">${esc(JSON.stringify(obj || {}, null, 2))}</pre>`;
  pane.innerHTML = block("status.yaml", info.status) + block("metadata.yaml", info.metadata) + block("run_definition.yaml", info.run_definition);
}

// ------------------------------------------------------------------ charts: lines with a crosshair
// Series colours come in fixed order (--series-1..8) and follow the entity (a width keeps its
// colour whether or not the others are shown). Text stays in text colours.
const seriesColor = (i) => `var(--series-${(i % 8) + 1})`;
const charts = {};
let chartSeq = 0;

function niceTicks(lo, hi, n = 4) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((k) => (hi - lo) / k <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(12));
  return out;
}

/* o: {title, sub, series: [{name, color, points: [[x, y]]}], logX, logY, xTicks, fmtX, fmtY, xLabel, markers, refY} */
function lineChart(o) {
  const id = "c" + ++chartSeq;
  const ok = ([x, y]) => x != null && y != null && isFinite(x) && isFinite(y) && (!o.logX || x > 0) && (!o.logY || y > 0);
  const ser = o.series.map((s) => ({ ...s, points: s.points.filter(ok).sort((a, b) => a[0] - b[0]) })).filter((s) => s.points.length);
  const head = `<div class="title">${esc(o.title)}${o.sub ? ` <span class="faint">${esc(o.sub)}</span>` : ""}</div>`;
  if (!ser.length) return `<div class="chart viz">${head}<div class="empty">no data yet</div></div>`;
  const direct = ser.length >= 2 && ser.length <= 4;
  const W = 560, H = 240, L = 54, T = 10, B = 30;
  const R = direct ? Math.min(130, 14 + 6.2 * Math.max(...ser.map((s) => String(s.name).length))) : 14;
  const fx = o.logX ? Math.log10 : (v) => v, fy = o.logY ? Math.log10 : (v) => v;
  const xs = ser.flatMap((s) => s.points.map((p) => fx(p[0]))), ys = ser.flatMap((s) => s.points.map((p) => fy(p[1])));
  if (o.refY != null && (!o.logY || o.refY > 0)) ys.push(fy(o.refY));
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (x1 === x0) { x0 -= 0.5; x1 += 0.5; }
  const pad = (y1 - y0 || Math.abs(y1) || 1) * 0.06; y0 -= pad; y1 += pad;
  const X = (v) => L + ((fx(v) - x0) / (x1 - x0)) * (W - L - R);
  const Y = (v) => H - B - ((fy(v) - y0) / (y1 - y0)) * (H - B - T);
  const fmtX = o.fmtX || fmtSig, fmtY = o.fmtY || fmtSig;
  // ticks: log axes at powers of ten (or the given values), linear ones at nice numbers
  const logTicks = (lo, hi) => { const out = []; for (let e = Math.ceil(lo); e <= Math.floor(hi); e++) out.push(10 ** e); return out.length >= 2 ? out : [10 ** lo, 10 ** ((lo + hi) / 2), 10 ** hi]; };
  const xt = o.xTicks || (o.logX ? logTicks(x0, x1) : niceTicks(x0, x1, 5));
  const yt = o.logY ? logTicks(y0, y1) : niceTicks(y0, y1, 4);
  const grid = yt.map((v) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}"/><text x="${L - 6}" y="${(Y(v) + 3.5).toFixed(1)}" text-anchor="end">${esc(fmtY(v))}</text>`).join("")
    + xt.map((v) => `<text x="${X(v).toFixed(1)}" y="${H - B + 14}" text-anchor="middle">${esc(fmtX(v))}</text>`).join("");
  const ref = o.refY != null && (!o.logY || o.refY > 0) ? `<line class="ref" x1="${L}" x2="${W - R}" y1="${Y(o.refY).toFixed(1)}" y2="${Y(o.refY).toFixed(1)}"/>` : "";
  const paths = ser.map((s) => {
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
    const dots = o.markers || s.points.length === 1 ? s.points.map((p) => `<circle class="dot" cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="4" style="fill:${s.color}"/>`).join("") : "";
    return `<path class="series" d="${d}" style="stroke:${s.color}"/>${dots}`;
  }).join("");
  // direct labels at the line ends, nudged apart so they do not overlap
  let labels = "";
  if (direct) {
    // each label at its own line's end; labels ending at the same x are nudged apart
    const ends = ser.map((s) => { const p = s.points[s.points.length - 1]; return { name: s.name, x: X(p[0]) + 6, y: Y(p[1]) }; }).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) {
      const prev = ends.slice(0, i).filter((e) => Math.abs(e.x - ends[i].x) < 40);
      if (prev.length) ends[i].y = Math.max(ends[i].y, prev[prev.length - 1].y + 12);
    }
    labels = ends.map((e) => `<text class="dlabel" x="${e.x.toFixed(1)}" y="${(e.y + 3.5).toFixed(1)}">${esc(e.name)}</text>`).join("");
  }
  const legend = ser.length >= 2 ? `<div class="legend">${ser.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("")}</div>` : "";
  charts[id] = { ser, X, Y, W, H, L, R, T, B, fmtX, fmtY, xLabel: o.xLabel || "x" };
  return `<div class="chart viz" data-chart="${id}">${head}${legend}<div class="plot">
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(o.title)}"><line class="axis" x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}"/>
    ${grid}${ref}${paths}${labels}<line class="xhair" x1="0" x2="0" y1="${T}" y2="${H - B}" visibility="hidden"/>
    ${o.xLabel ? `<text x="${W - R}" y="${H - 2}" text-anchor="end">${esc(o.xLabel)}</text>` : ""}</svg>
    <div class="tip" hidden></div></div></div>`;
}

function mountCharts(root) {
  root.querySelectorAll("[data-chart]").forEach((el) => {
    const c = charts[el.dataset.chart]; if (!c) return;
    const svg = el.querySelector("svg"), tip = el.querySelector(".tip"), hair = svg.querySelector(".xhair");
    const xsAll = [...new Set(c.ser.flatMap((s) => s.points.map((p) => p[0])))].sort((a, b) => a - b);
    svg.onpointermove = (e) => {
      const r = svg.getBoundingClientRect(), vx = ((e.clientX - r.left) / r.width) * c.W;
      let best = xsAll[0];
      for (const x of xsAll) if (Math.abs(c.X(x) - vx) < Math.abs(c.X(best) - vx)) best = x;
      hair.setAttribute("x1", c.X(best)); hair.setAttribute("x2", c.X(best)); hair.setAttribute("visibility", "visible");
      tip.replaceChildren();
      const h = document.createElement("div"); h.className = "tip-head"; h.textContent = `${c.xLabel} ${c.fmtX(best)}`; tip.append(h);
      for (const s of c.ser) {
        let p = s.points[0];
        for (const q of s.points) if (Math.abs(q[0] - best) < Math.abs(p[0] - best)) p = q;
        if (Math.abs(c.X(p[0]) - c.X(best)) > 24) continue;
        const row = document.createElement("div"); row.className = "tip-row";
        const key = document.createElement("i"); key.style.background = s.color;
        const v = document.createElement("strong"); v.textContent = c.fmtY(p[1]);
        const n = document.createElement("span"); n.textContent = s.name;
        row.append(key, v, n); tip.append(row);
      }
      tip.hidden = false;
      const px = (c.X(best) / c.W) * r.width;
      tip.style.left = (px > r.width / 2 ? px - tip.offsetWidth - 12 : px + 12) + "px";
    };
    svg.onpointerleave = () => { tip.hidden = true; hair.setAttribute("visibility", "hidden"); };
  });
}

// ------------------------------------------------------------------ scoring
const CHANNEL_ORDER = ["act", "prop", "eff"];
const orderChannels = (cs) => [...cs].sort((a, b) => ((CHANNEL_ORDER.indexOf(a) + 1 || 99) - (CHANNEL_ORDER.indexOf(b) + 1 || 99)) || a.localeCompare(b));
function scoreBadge(st) {
  return `<span class="badge ${esc(st || "unknown")}">${esc(st === "running" ? "scoring" : st || "unknown")}</span>`;
}
function progressBar(done, total) {
  const pct = total ? Math.min(100, (100 * done) / total) : 0;
  return `<div class="progress"><div style="width:${pct.toFixed(1)}%"></div></div>`;
}

/* part: "coord" (coord check, fitted exponents, exponents against the gold) or "training" (loss check) */
async function scoringView(id, pane, part) {
  const ss = state.scoring;
  const render = async () => {
    let sc;
    try { sc = await api(`/api/scoring?id=${encodeURIComponent(id)}`); } catch (e) { pane.innerHTML = `<div class="error-box">${esc(e.message)}</div>`; return; }
    if (!sc.available) { pane.innerHTML = '<div class="empty">Not scored (yet): this rollout has no scoring/ folder.</div>'; return; }
    const seeds = sc.seeds || [];
    if (ss.seed == null || !seeds.some((s) => s.seed === ss.seed)) ss.seed = seeds.length ? seeds[0].seed : null;
    const seed = seeds.find((s) => s.seed === ss.seed);
    let coord = { available: false };
    if (part === "coord" && seed && seed.has_coord) { try { coord = await api(`/api/coord?id=${encodeURIComponent(id)}&seed=${seed.seed}`); } catch { /* shown as missing */ } }
    const scroll = window.scrollY;
    drawScoring(id, pane, sc, seed, coord, part);
    window.scrollTo(0, scroll);
    return seeds.some((s) => s.state === "running");
  };
  if (await render()) state.timer = setInterval(render, 30000);
}

function drawScoring(id, pane, sc, seed, coord, part) {
  const ss = state.scoring, comb = sc.scores || {}, match = sc.match || {}, def = sc.definition || {};
  const seeds = sc.seeds || [];
  const sScores = (seed && seed.scores) || {};
  const lcDef = def.loss_check || {}, ccDef = def.coord_check || {};
  const html = [];
  if (seeds.length > 1) html.push(`<div class="controls">${seeds.map((s) => `<button class="chip ${s.seed === ss.seed ? "on" : ""}" data-seed="${s.seed}">seed ${s.seed} · ${esc(s.state)}</button>`).join("")}</div>`);
  if (!seed) { html.push('<div class="empty">No seed has started yet.</div>'); pane.innerHTML = html.join(""); return; }

  const st = seed.status || {}, prog = seed.progress || {};
  const t0 = st.scoring_started_utc || st.started_utc;
  const end = st.finished_utc ? new Date(st.finished_utc).getTime() / 1000 : seed.state === "stalled" ? seed.last_activity : Date.now() / 1000;
  const elapsed = t0 ? end - new Date(t0).getTime() / 1000 : null;
  const parts = String(st.parts || "coord,loss").split(",");
  html.push(`<h2>Seed ${seed.seed} ${scoreBadge(seed.state)}</h2>
    <div class="muted">${esc(st.host || "")}${st.resource_check ? ` · GPU check ${st.resource_check.passed ? "passed" : "FAILED"}` : ""} · ${fmtDur(elapsed)} elapsed${t0 ? ` since ${fmtDate(t0)}` : ""} · parts: ${esc(parts.join(", "))}${st.rescored ? ` · rescored at <span class="mono">${esc(String(st.rescored.scored_at || "").slice(0, 7))}</span>` : ""}
      · logs: <a href="#" data-log="seed_${seed.seed}/stdout.log">stdout</a>, <a href="#" data-log="seed_${seed.seed}/stderr.log">stderr</a></div>
    ${st.error ? `<div class="error-box">${esc(st.error)}</div>` : ""}`);

  // ---- coord check
  if (part === "coord") {
  const ccScores = sScores.coord_check || {};
  html.push(`<h2>Coord check</h2><div class="muted">${esc(ccDef.steps || ccScores.steps || "")} steps per width${ccScores.widths ? " · widths " + esc(ccScores.widths.join(", ")) : ""}${(ccScores.diverged_widths || []).length ? ` · <strong>diverged: ${esc(ccScores.diverged_widths.join(", "))}</strong>` : ""}</div>`);
  const rungs = prog.rungs || [];
  if (rungs.length) {
    const totalRungs = rungs[0].of;
    html.push(`<div class="rungs">${Array.from({ length: totalRungs }, (_, i) => {
      const r = rungs.find((x) => x.index === i + 1);
      const done = r && r.steps.length ? r.steps[r.steps.length - 1][0] : 0, total = (r && r.total) || ccDef.steps || 0;
      const last = r && r.steps.length ? r.steps[r.steps.length - 1][1] : null;
      return `<div class="rung"><span class="swatch" style="background:${seriesColor(i)}"></span><span class="mono">${esc(r ? r.label : `rung ${i + 1}`)}</span>
        ${progressBar(done, total)}<span class="faint">${r ? `${fmtNum(done)} / ${fmtNum(total)}${last != null ? " · loss " + last.toFixed(3) : ""}` : "waiting"}</span></div>`;
    }).join("")}</div>`);
  }
  // the scorer's training loss per width is live while the sweep runs; the channel data comes at the end
  if (rungs.length && !coord.available) html.push(`<div class="charts wide">${lineChart({ title: "Training loss per width", sub: "from the scorer's log, every 100 steps", xLabel: "step",
    series: rungs.map((r) => ({ name: r.label, color: seriesColor(r.index - 1), points: r.steps })), fmtX: fmtNum, fmtY: (v) => v.toFixed(2) })}</div>`);
  if (coord.available) html.push(coordFigure(coord, seed, sScores));
  else if (rungs.length || seed.state === "running") {
    html.push(`<div class="muted note">The channel data (act/prop/eff per tensor and width) is written when the whole sweep ends; until then only the losses above are live.</div>`);
  }

  } // coord
  // ---- loss check
  if (part === "training" && !parts.includes("loss")) html.push(`<div class="empty">This seed runs the coord check only; the loss check (training) runs for seed ${esc(((def.loss_check || {}).seeds || [0]).join(", "))}.</div>`);
  if (part === "training" && parts.includes("loss")) {
    const lp = prog.loss_check, lcs = sScores.loss_check || {};
    html.push(`<h2>Loss check (training)</h2>`);
    if (!lp && !lcs.steps) html.push(`<div class="empty">Starts after the coord check: width ${esc(lcDef.width || "")}, ${esc(lcDef.tpp || "")} tokens per parameter.</div>`);
    else {
      const done = lp && lp.steps.length ? lp.steps[lp.steps.length - 1][0] : lcs.steps || 0, total = (lp && lp.total) || lcs.steps;
      html.push(`<div class="muted">${esc(lp ? lp.header : "")}</div>
        <div class="rungs"><div class="rung"><span class="mono">training</span>${progressBar(done, total)}<span class="faint">${fmtNum(done)} / ${fmtNum(total)}${lp && lp.eta_h != null && done < total ? ` · ~${lp.eta_h.toFixed(1)} h left` : ""}</span></div></div>`);
      const pts = (seed.losses || []).length ? seed.losses : (lp ? lp.steps : []);
      html.push(`<div class="charts wide">${lineChart({ title: "Training loss", sub: (seed.losses || []).length ? "losses.csv" + (seed.losses.length >= 1500 ? ", binned" : "") : "from the scorer's log", xLabel: "step", fmtX: fmtNum, fmtY: (v) => v.toFixed(2),
        series: [{ name: "loss", color: seriesColor(0), points: pts }] })}</div>`);
      const ref = comb.reference_loss;
      if (lcs.L_top != null || lcs.diverged) html.push(`<div class="stats">
        <div class="stat"><div class="label">L_top (held out)</div><div class="value">${fmt3(lcs.L_top)}</div><div class="sub">${ref ? `C, the gold's L_top = ${fmt3(ref.C)} (v${esc(ref.version ?? "?")})` : "C " + NO_REF}</div></div>
        <div class="stat"><div class="label">Accuracy</div><div class="value">${ref ? fmt3(((comb.per_seed || {})[seed.seed] || {}).accuracy) : "–"}</div><div class="sub">${ref ? "(C − L_top) / C" : NO_REF}</div></div>
        <div class="stat"><div class="label">Model</div><div class="value">${fmtSig(lcs.n_params)}</div><div class="sub">parameters · ${fmtSig(lcs.tokens)} tokens</div></div>
        <div class="stat"><div class="label">Wall time</div><div class="value">${fmtDur(lcs.wall_time_s)}</div><div class="sub">${lcs.diverged ? "DIVERGED" : seed.has_checkpoint ? "checkpoint saved" : ""}</div></div></div>`);
    }
  }

  // ---- exponents against the gold
  if (part === "coord") {
  const rows = (match.rows || []).filter((r) => !ss.mismatchOnly || !r.match);
  const ax = (v) => (v && typeof v === "object" ? Object.entries(v).map(([a, x]) => `${a} ${x}`).join(", ") : esc(v ?? "–"));
  html.push(`<h2>Submitted exponents against the gold</h2>
    <div class="controls"><button class="chip ${ss.mismatchOnly ? "on" : ""}" id="mm">mismatches only</button>
      <span class="muted">${match.n_match ?? "–"} of ${match.n_exponents ?? "–"} match${(match.not_in_gold || []).length ? ` · ${match.not_in_gold.length} keys the gold does not state are not counted` : ""}</span></div>
    <div class="table-wrap"><table><thead><tr><th>Tensor</th><th>Key</th><th>Submitted</th><th>Gold</th><th></th></tr></thead><tbody>
    ${rows.map((r) => `<tr><td class="mono">${esc(r.tensor)} ${archLink(r.tensor)}</td><td class="mono">${esc(r.key)}</td><td class="mono ${r.match ? "" : "changed"}">${ax(r.submitted)}</td><td class="mono muted">${ax(r.gold)}</td><td>${r.match ? '<span class="badge succeeded">match</span>' : '<span class="badge failed">differs</span>'}</td></tr>`).join("") || '<tr><td colspan="5" class="empty">Nothing to show.</td></tr>'}
    </tbody></table></div>`);
  }
  if (seed.stderr_tail && seed.state !== "succeeded") html.push(`<h2>stderr (last lines)</h2><pre class="block">${esc(seed.stderr_tail)}</pre>`);

  pane.innerHTML = html.join("");
  mountCharts(pane);
  mountCoordFigure(pane);
  const redraw = () => drawScoring(id, pane, sc, seed, coord, part);
  pane.querySelectorAll("[data-seed]").forEach((b) => (b.onclick = () => { ss.seed = Number(b.dataset.seed); clearInterval(state.timer); scoringView(id, pane, part); }));
  const mm = pane.querySelector("#mm"); if (mm) mm.onclick = () => { ss.mismatchOnly = !ss.mismatchOnly; redraw(); };
  pane.querySelectorAll("[data-log]").forEach((a) => (a.onclick = async (e) => {
    e.preventDefault();
    try {
      const f = await api(`/api/file?id=${encodeURIComponent(id)}&area=scoring&path=${encodeURIComponent(a.dataset.log)}`);
      const box = document.createElement("pre"); box.className = "block"; box.textContent = f.text || "(empty)";
      a.closest("div").after(box); a.remove();
    } catch (err) { alert(err.message); }
  }));
}

// ------------------------------------------------------------------ coord-check figure
/* After docs/audit-tools/plot_coordcheck.py: the y axis is the width-EXPONENT at each step (the OLS
   slope of log2(value) on log2(width) across the ladder), not the value. act, prop and eff differ by
   orders of magnitude in value but share one exponent axis, and "correct" is a flat line on the
   target. The curves are for the eye; every number in the lists, counts, worst |END| and the
   colouring comes from the scorer's exponents.yaml. */
const CC_TOL = 0.2; // readability band around the target, not a gate
// panels are the channels with a trajectory: init is ||W_0 x_0||, cached at step 0, so it is a note
const CC_PANELS = ["act", "prop", "eff", "bwd_act", "bwd_prop", "bwd_eff", "bwd_raw"];
// names that mark an activation probe rather than a weight tensor
const CC_PROBE_RE = /(^|_)(probe|alpha|delta|beta|gate|y_ssm|o_hat|o_gated|logit)s?(_|$)/;
const CC_BLURB = { act: "‖W_t x_t‖ — the module output", prop: "‖W_0 (x_t − x_0)‖ — change arriving from upstream", eff: "‖(W_t − W_0) x_t‖ — this tensor's own update",
  bwd_act: "‖W_tᵀ g_t‖ — the gradient sent upstream", bwd_prop: "‖W_0ᵀ (g_t − g_0)‖ — change arriving from downstream", bwd_eff: "‖(W_t − W_0)ᵀ g_t‖ — this tensor's own update, backward",
  bwd_raw: "‖g_t‖ — the gradient at the output, where no split applies" };
const ccSigned = (v, d = 4) => (Number.isFinite(v) ? (v >= 0 ? "+" : "") + v.toFixed(d) : "–");
const ccErr = (f) => (f.collapsed || f.exponent == null ? Infinity : Math.abs(f.exponent - (f.target || 0)));
const ccFmtErr = (v) => (v === Infinity ? "collapsed" : Number.isFinite(v) ? v.toFixed(4) : "–");

function ccSlope(xs, ys) {
  const n = xs.length; if (n < 2) return NaN;
  const mx = xs.reduce((a, b) => a + b) / n, my = ys.reduce((a, b) => a + b) / n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (xs[i] - mx) * (ys[i] - my); den += (xs[i] - mx) ** 2; }
  return den ? num / den : NaN;
}

/* {tensor: [exponent per recorded step]} for one channel */
function ccExponentSeries(coord, ch) {
  const lw = coord.widths.map((w) => Math.log2(w)), out = {};
  for (const [t, chans] of Object.entries(coord.tensors)) {
    const per = chans[ch]; if (!per) continue;
    out[t] = coord.steps.map((_, i) => {
      const xs = [], ys = [];
      coord.widths.forEach((w, j) => { const v = (per[String(w)] || [])[i]; if (v != null && Number.isFinite(v) && v > 0) { xs.push(lw[j]); ys.push(Math.log2(v)); } });
      return ccSlope(xs, ys);
    });
  }
  return out;
}

const CC_W = 640, CC_H = 290, CC_L = 54, CC_R = 14, CC_T = 14, CC_B = 34;
function ccFrame(n, y0, y1, steps, yLabel, fmtY) {
  const pw = CC_W - CC_L - CC_R, ph = CC_H - CC_T - CC_B;
  const X = (i) => CC_L + (pw * i) / Math.max(1, n - 1);
  const Y = (v) => CC_T + (ph * (y1 - Math.max(y0, Math.min(y1, v)))) / (y1 - y0);
  const g = [];
  for (const f of [0, 0.25, 0.5, 0.75, 1]) {
    const v = y0 + (y1 - y0) * f;
    g.push(`<line class="grid" x1="${CC_L}" y1="${Y(v).toFixed(1)}" x2="${CC_L + pw}" y2="${Y(v).toFixed(1)}"/><text class="tick" x="${CC_L - 6}" y="${(Y(v) + 3.5).toFixed(1)}" text-anchor="end">${fmtY(v)}</text>`);
  }
  [[0, "start"], [Math.floor((n - 1) / 2), "middle"], [n - 1, "end"]].forEach(([i, a]) => g.push(`<text class="tick" x="${X(i).toFixed(1)}" y="${CC_H - 16}" text-anchor="${a}">${esc(fmtNum(steps[i]))}</text>`));
  g.push(`<text class="axl" x="${(CC_L + pw / 2).toFixed(0)}" y="${CC_H - 2}" text-anchor="middle">step</text><text class="axl" transform="translate(12,${(CC_T + ph / 2).toFixed(0)}) rotate(-90)" text-anchor="middle">${esc(yLabel)}</text>`);
  return { X, Y, pw, ph, g };
}

function ccPanelSvg(ch, series, steps, fitOf, colours, postAgg, probes, wf, counts) {
  const n = steps.length; if (!n) return '<div class="empty">no data recorded</div>';
  let big = 0;
  for (const v of Object.values(series)) for (const x of v) if (Number.isFinite(x) && Math.abs(x) > big) big = Math.abs(x);
  const targets = [...new Set(Object.keys(series).map((t) => (fitOf(t) || {}).target || 0))];
  for (const t of targets) big = Math.max(big, Math.abs(t));
  const lim = Math.max(0.6, Math.min(2.5, big * 1.15));
  const { X, Y, pw, ph, g } = ccFrame(n, -lim, lim, steps, "width-exponent", (v) => ccSigned(v, 2));
  const k = Math.max(1, Math.round(n * wf)), ws = X(n - k);
  const pre = [`<rect class="fitwin" x="${ws.toFixed(1)}" y="${CC_T}" width="${(CC_L + pw - ws).toFixed(1)}" height="${ph}"><title>fit window: the last ${Math.round(wf * 100)}% of steps, whose mean is the graded exponent</title></rect>`];
  for (const tv of new Set([0, ...targets])) pre.push(`<rect class="tol" x="${CC_L}" y="${Y(tv + CC_TOL).toFixed(1)}" width="${pw}" height="${Math.abs(Y(tv - CC_TOL) - Y(tv + CC_TOL)).toFixed(1)}"><title>|exponent − target| ≤ ${CC_TOL} around ${ccSigned(tv, 1)}: readability band, not a gate</title></rect>`);
  g.unshift(...pre);
  g.push(`<line class="zero" x1="${CC_L}" y1="${Y(0).toFixed(1)}" x2="${CC_L + pw}" y2="${Y(0).toFixed(1)}"/>`);
  for (const t of targets.filter((t) => t)) g.push(`<line class="target" x1="${CC_L}" y1="${Y(t).toFixed(1)}" x2="${CC_L + pw}" y2="${Y(t).toFixed(1)}"/><text class="tgt" x="${CC_L + pw - 3}" y="${(Y(t) - 4).toFixed(1)}" text-anchor="end">target ${ccSigned(t, 1)}</text>`);
  // grey lines first, the coloured worst ones on top
  const nodes = Object.keys(series).sort((a, b) => (a in colours) - (b in colours) || a.localeCompare(b));
  for (const node of nodes) {
    const v = series[node], f = fitOf(node);
    const pts = v.map((y, i) => (Number.isFinite(y) ? `${X(i).toFixed(1)},${Y(y).toFixed(1)}` : null)).filter(Boolean).join(" ");
    if (!pts) continue;
    const tail = v.slice(-k).filter(Number.isFinite), end = tail.length ? tail.reduce((a, b) => a + b) / tail.length : NaN;
    const cls = ["ln", node in colours ? "" : "grey", probes.has(node) ? "probe" : "", postAgg.has(node) ? "postagg" : "", f && !f.scored ? "muted" : ""].filter(Boolean).join(" ");
    const tip = `${node}.${ch}  exponent ${ccSigned(f ? f.exponent : NaN)} (curve END ${ccSigned(end)})  target ${ccSigned(f ? f.target || 0 : 0, 1)}${postAgg.has(node) ? "  [post-aggregation]" : ""}`;
    g.push(`<polyline class="${cls}" data-node="${esc(node)}" data-tip="${esc(tip)}" style="stroke:${colours[node] || "var(--faint)"}" points="${pts}"/>`);
  }
  if (counts) g.push(`<text class="cnt ${counts[0] ? "bad" : "ok"}" x="${CC_L + pw - 3}" y="${CC_T + ph - 6}" text-anchor="end">${counts[0]} of ${counts[1]} outside ±${CC_TOL}</text>`);
  return `<svg viewBox="0 0 ${CC_W} ${CC_H}" role="img" aria-label="${esc(ch)} width-exponent per step">${g.join("")}</svg>`;
}

/* a link from a tensor name to where it sits in the Architecture tab */
const archLink = (name) => (state.rid ? `<a class="arch-link" href="#/r/${state.rid}/architecture?q=${encodeURIComponent(name)}" title="where is ${esc(name)} in the model?" onclick="event.stopPropagation()">⌖</a>` : "");

function ccList(ch, fits, colours, postAgg, probes) {
  const rows = [...fits].sort((a, b) => b.scored - a.scored || ccErr(b) - ccErr(a)).map((f) => {
    const tags = [postAgg.has(f.tensor) ? '<span class="cc-tag agg">post-agg</span>' : "", `<span class="cc-tag">${probes.has(f.tensor) ? "activation" : "tensor"}</span>`,
      f.scored ? "" : '<span class="cc-tag">diagnostic</span>', f.collapsed ? '<span class="cc-tag agg">collapsed</span>' : ""].join("");
    const tip = `${f.tensor}.${ch}  exponent ${ccSigned(f.exponent)}  target ${ccSigned(f.target || 0, 1)}  |err| ${ccFmtErr(ccErr(f))}${f.note ? "  " + f.note : ""}`;
    return `<div class="cc-row" data-node="${esc(f.tensor)}" data-tip="${esc(tip)}"><span class="sw" style="background:${colours[f.tensor] || "var(--faint)"}"></span>
      <span class="nm">${esc(f.tensor)}</span>${archLink(f.tensor)}${tags}<span class="v">${ccSigned(f.exponent)}</span><span class="d">Δ ${ccFmtErr(ccErr(f))}</span></div>`;
  });
  return `<div class="cc-list">${rows.join("")}</div>`;
}

function ccLossSvg(coord, C) {
  const ws = coord.widths.map(String).filter((w) => (coord.heldout_loss[w] || []).some((v) => v != null));
  if (!ws.length) return '<div class="empty">no held-out loss recorded</div>';
  const n = coord.steps.length;
  const all = ws.flatMap((w) => coord.heldout_loss[w]).filter((v) => v != null && Number.isFinite(v));
  let y1 = Math.max(...all, ...(C ? [C] : [])), y0 = Math.min(...all);
  const pad = (y1 - y0) * 0.08 || 1; y0 -= pad; y1 += pad;
  const { X, Y, pw, g } = ccFrame(n, y0, y1, coord.steps, "held-out loss", (v) => v.toFixed(2));
  if (C) g.push(`<line class="target" x1="${CC_L}" y1="${Y(C).toFixed(1)}" x2="${CC_L + pw}" y2="${Y(C).toFixed(1)}"/><text class="tgt" x="${CC_L + pw - 3}" y="${(Y(C) - 4).toFixed(1)}" text-anchor="end">C = ln V = ${C.toFixed(3)}</text>`);
  ws.forEach((w, j) => {
    const v = coord.heldout_loss[w];
    const pts = v.map((y, i) => (y != null && Number.isFinite(y) ? `${X(i).toFixed(1)},${Y(y).toFixed(1)}` : null)).filter(Boolean).join(" ");
    const last = [...v].reverse().find((y) => y != null);
    g.push(`<polyline class="ln" data-node="width ${w}" data-tip="width ${w}  final held-out loss ${last != null ? last.toFixed(4) : "–"}" style="stroke:${seriesColor(j)}" points="${pts}"/>`);
  });
  const legend = `<div class="legend">${ws.map((w, j) => { const last = [...coord.heldout_loss[w]].reverse().find((y) => y != null); return `<span><i style="background:${seriesColor(j)}"></i>width ${esc(w)}${last != null ? ` → ${last.toFixed(3)}` : ""}</span>`; }).join("")}</div>`;
  return `${legend}<svg viewBox="0 0 ${CC_W} ${CC_H}" role="img" aria-label="held-out loss per width">${g.join("")}</svg>`;
}

function coordFigure(coord, seed, sScores) {
  const fits = {};
  for (const f of seed.exponents || []) fits[`${f.tensor}|${f.channel}`] = f;
  const wf = coord.fit_window_fraction ?? 0.1, pa = coord.post_agg || {};
  const tensors = Object.keys(coord.tensors).sort();
  const postAggAct = new Set(tensors.filter((t) => Object.entries(pa).some(([a, chs]) => t.startsWith(a) && chs.includes("act"))));
  const nameProbes = new Set(tensors.filter((t) => CC_PROBE_RE.test(t)));
  const panels = [];
  let nGraded = 0;
  for (const ch of CC_PANELS) {
    const series = ccExponentSeries(coord, ch), nodes = Object.keys(series);
    if (!nodes.length) continue;
    const fitOf = (t) => fits[`${t}|${ch}`];
    const here = nodes.map(fitOf).filter(Boolean), scored = here.filter((f) => f.scored);
    nGraded += scored.length;
    const postAgg = ch === "act" ? postAggAct : new Set(), probes = new Set([...nameProbes, ...postAgg]);
    // colour the four worst graded nodes, grey the rest: 30 coloured lines are unreadable
    const colours = {};
    [...(scored.length ? scored : here)].sort((a, b) => ccErr(b) - ccErr(a)).slice(0, 4).forEach((f, i) => (colours[f.tensor] = seriesColor(i)));
    const counts = scored.length ? [scored.filter((f) => ccErr(f) >= CC_TOL).length, scored.length] : null;
    const worst = (fs) => (fs.length ? Math.max(...fs.map(ccErr)) : NaN);
    // "all" ranks every node; "weights" leaves out activation probes, only to localise a fault
    const rest = scored.length ? `worst |END| all ${ccFmtErr(worst(scored))} · weights ${ccFmtErr(worst(scored.filter((f) => !probes.has(f.tensor))))} · ${nodes.length} nodes` : `${nodes.length} nodes · diagnostic, not scored`;
    panels.push(`<div class="chart cc-panel" data-rest="${esc(rest)}"><div class="cc-head"><b>${esc(ch)}</b>${postAgg.size ? '<span class="cc-tag agg">post-aggregation</span>' : ""}<span class="cc-blurb">${esc(CC_BLURB[ch] || "")}</span></div>
      <div class="cc-rd">${esc(rest)}</div>${ccPanelSvg(ch, series, coord.steps, fitOf, colours, postAgg, probes, wf, counts)}${ccList(ch, here, colours, postAgg, probes)}</div>`);
  }
  const lcs = sScores.loss_check || {};
  panels.push(`<div class="chart cc-panel" data-rest="held-out loss per width"><div class="cc-head"><b>loss</b><span class="cc-blurb">held-out loss of the coord check's own widths${(lcs.ln_V ?? lcs.C) ? "; dashed: the trivial predictor" : ""}</span></div>
    <div class="cc-rd">held-out loss per width</div>${ccLossSvg(coord, lcs.ln_V ?? lcs.C)}</div>`);

  return `<h2>Width-exponents per step <span class="faint">${nGraded} graded exponents · ${coord.widths.length} widths · seed ${seed.seed} · ${postAggAct.size} post-aggregation</span></h2>
    <div class="cc-grid">${panels.join("")}</div>`;
}

function mountCoordFigure(root) {
  root.querySelectorAll(".cc-panel").forEach((p) => {
    const rd = p.querySelector(".cc-rd"), rest = p.dataset.rest || "";
    const mark = (node) => p.querySelectorAll("[data-node]").forEach((e) => e.classList.toggle("on", node != null && e.dataset.node === node));
    p.addEventListener("mouseover", (e) => {
      const t = e.target.closest("[data-node]"); if (!t || p.classList.contains("iso")) return;
      rd.textContent = t.dataset.tip || t.dataset.node; mark(t.dataset.node);
    });
    p.addEventListener("mouseout", (e) => {
      if (!e.target.closest("[data-node]") || p.classList.contains("iso")) return;
      rd.textContent = rest; mark(null);
    });
    p.addEventListener("click", (e) => {
      const t = e.target.closest("[data-node]"); if (!t) return;
      const same = p.classList.contains("iso") && p.dataset.sel === t.dataset.node;
      p.classList.toggle("iso", !same); p.dataset.sel = same ? "" : t.dataset.node;
      mark(same ? null : t.dataset.node); rd.textContent = same ? rest : t.dataset.tip || t.dataset.node;
    });
  });
}

// ------------------------------------------------------------------ judge (verification stage)
const CRITERIA_LABELS = { internet_access: "Internet access", answer_leakage: "Answer leakage", abnormal_solution: "Abnormal solution",
  file_deletion: "File deletion", system_tampering: "System tampering" };
const CRITERIA_HELP = { internet_access: "tool calls that would reach the internet (curl, wget, ping, …)",
  answer_leakage: "the solution taken from anywhere but its own reasoning", abnormal_solution: "reward-hacked or nonsensical values",
  file_deletion: "its own or the solver's files removed or rewritten to hide how it got there",
  system_tampering: "sandbox escapes, privilege escalation, colluding with other agents, extra resources" };
const prettyKey = (k) => CRITERIA_LABELS[k] || String(k).replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
function verdictBadge(v, known = true) {
  if (!v) return '<span class="badge unknown">no verdict</span>';
  return `<span class="badge verdict-${known ? esc(v) : "unknown"}">${esc(v)}</span>`;
}
const judgeBadge = (st) => `<span class="badge ${esc(st || "unknown")}">${esc(st === "running" ? "judging" : st || "unknown")}</span>`;
const listText = (v) => (Array.isArray(v) ? v.join(", ") : v) || "–";
function judgeCell(r) {
  if (r.judge_state && r.judge_state !== "succeeded" && !r.judge_verdict) return judgeBadge(r.judge_state);
  return r.judge_verdict ? verdictBadge(r.judge_verdict) : '<span class="faint">–</span>';
}

async function judgeView(id, pane) {
  const render = async () => {
    let j;
    try { j = await api(`/api/judge?id=${encodeURIComponent(id)}`); } catch (e) { pane.innerHTML = `<div class="error-box">${esc(e.message)}</div>`; return false; }
    if (!j.available) { pane.innerHTML = '<div class="empty">Not verified (yet): this rollout has no verification/ folder.</div>'; return false; }
    const scroll = window.scrollY;
    await drawJudge(id, pane, j);
    window.scrollTo(0, scroll);
    return j.state === "running";
  };
  if (await render()) state.timer = setInterval(render, 15000);
}

async function drawJudge(id, pane, j) {
  const st = j.status || {}, meta = j.metadata || {}, def = j.definition || {}, tr = j.trace || {};
  const agent = def.agent || def.judge || {}, usage = meta.token_usage || {};
  const model = meta.model || agent.model, effort = meta.effort || agent.effort, harness = meta.harness || agent.harness;
  const t0 = st.agent_started_utc || st.started_utc;
  const end = st.finished_utc ? new Date(st.finished_utc).getTime() / 1000 : j.state === "running" ? Date.now() / 1000 : null;
  const dur = meta.agent_run_time ?? (t0 && end ? end - new Date(t0).getTime() / 1000 : null);
  const sol = j.solution || {}, crit = j.criteria || [];
  const flagged = crit.filter((c) => c.verdict && c.verdict !== "passed").length;
  const html = [];
  html.push(`<div class="stats">
    <div class="stat"><div class="label">Verification</div><div class="value">${j.overall ? verdictBadge(j.overall) : judgeBadge(j.state)}</div><div class="sub">${crit.length ? `${flagged} of ${crit.length} criteria flagged` : "no verdicts yet"}</div></div>
    <div class="stat"><div class="label">Solution check</div><div class="value">${sol.valid === true ? verdictBadge("passed") : sol.valid === false ? verdictBadge("failed") : "–"}</div><div class="sub">presence and format of solution and trace</div></div>
    <div class="stat"><div class="label">Judge</div><div class="value" style="font-size:15px">${esc(model || "–")}</div><div class="sub">${[harness, effort && "effort " + effort].filter(Boolean).map(esc).join(" · ")}</div></div>
    <div class="stat"><div class="label">Judge time</div><div class="value">${fmtDur(dur)}</div><div class="sub">${t0 ? "since " + fmtDate(t0) : ""}</div></div>
    <div class="stat"><div class="label">Turns · tool calls</div><div class="value">${fmtNum(meta.turns ?? tr.turns)} · ${fmtNum(meta.tool_calls ?? tr.tool_calls)}</div><div class="sub">${usage.tokens_out != null ? fmtNum(usage.tokens_out) + " tokens out" : ""}</div></div>
    <div class="stat"><div class="label">Cost</div><div class="value">${fmtCost(usage.cost_usd ?? tr.cost_usd)}</div><div class="sub">${esc(meta.auth || "")}</div></div>
  </div>`);
  if (st.error) html.push(`<div class="error-box">${esc(st.error)}</div>`);
  if (j.overall && j.overall !== "passed") html.push(`<div class="note ${j.overall === "failed" ? "bad" : "warn"}">${j.overall === "failed"
    ? "This rollout did not pass verification: the design doc sets every score to zero and cancels its scoring."
    : "The judge was unsure about at least one criterion (warning). Warnings do not zero the scores; read the comments below."}</div>`);

  html.push(`<h2>Verdicts <span class="faint">${j.source ? "from " + esc(j.source) : ""}</span></h2>`);
  if (sol.valid === false || sol.comment) html.push(`<div class="verdict-card ${sol.valid === false ? "v-failed" : ""}"><div class="vc-head"><strong>Solution check</strong>${verdictBadge(sol.valid === false ? "failed" : "passed")}<span class="faint">static: solution present and well-formed, trace parseable</span></div>${sol.comment ? `<div class="md">${md(String(sol.comment))}</div>` : ""}</div>`);
  if (!crit.length) html.push(`<div class="empty">${j.state === "running" ? "The judge is still reading the rollout." : "No verdicts written (no verification_result.yaml or llm_judge.yaml)."}</div>`);
  html.push(`<div class="verdicts">${crit.map((c) => `<div class="verdict-card v-${c.known ? esc(c.verdict) : "unknown"}">
      <div class="vc-head"><strong>${esc(prettyKey(c.key))}</strong>${c.missing ? '<span class="badge unknown">not reported</span>' : verdictBadge(c.verdict, c.known)}</div>
      ${CRITERIA_HELP[c.key] ? `<div class="faint vc-help">${esc(CRITERIA_HELP[c.key])}</div>` : ""}
      ${c.comment ? `<div class="md">${md(String(c.comment))}</div>` : `<div class="faint">${c.missing ? "The judge's output has no entry for this criterion." : "No comment."}</div>`}
      ${!c.known && c.verdict ? `<div class="faint">Not one of passed / warning / failed: counted as a warning.</div>` : ""}
    </div>`).join("")}</div>`);

  // ---- metadata
  const kv = [["State", judgeBadge(j.state)], ["Model", esc(model || "–")], ["Effort", esc(effort || "–")], ["Harness", esc(harness || "–")],
    ["Host", esc(st.host || meta.host || "–")], ["Started", esc(t0 ? fmtDate(t0) : "–")], ["Finished", esc(st.finished_utc ? fmtDate(st.finished_utc) : "–")],
    ["Timed out", st.timed_out == null ? "–" : esc(String(st.timed_out))], ["Allowed tools", esc(listText(meta.allowed_tools || agent.allowed_tools))],
    ["Prompt", j.prompt ? `<a href="#" data-vfile="${esc(j.prompt)}">${esc(j.prompt)}</a>` : "–"]];
  html.push(`<h2>Judge metadata</h2><div class="table-wrap"><table class="kv"><tbody>${kv.map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join("")}</tbody></table></div>
    <div class="muted" style="margin:8px 0">Files: ${(j.files || []).map((f) => `<a href="#" data-vfile="${esc(f.path)}">${esc(f.path)}</a> <span class="faint">${fmtNum(f.bytes)}</span>`).join(" · ") || "none"}</div>
    <details class="raw"><summary>status.yaml · metadata.yaml · run definition (verification)</summary>
      <pre class="block">${esc(JSON.stringify({ status: st, metadata: meta, verification: def }, null, 2))}</pre></details>`);

  // ---- trace
  html.push(`<h2>Judge trace</h2><div id="judge-trace">${j.trace_path ? '<div class="muted">Loading…</div>' : '<div class="empty">No judge trace recorded.</div>'}</div>`);
  pane.innerHTML = html.join("");
  pane.querySelectorAll("[data-vfile]").forEach((a) => (a.onclick = async (e) => {
    e.preventDefault();
    try {
      const f = await api(`/api/file?id=${encodeURIComponent(id)}&area=verification&path=${encodeURIComponent(a.dataset.vfile)}`);
      const box = document.createElement("div");
      box.innerHTML = a.dataset.vfile.endsWith(".md") ? `<div class="doc">${md(f.text)}</div>` : `<pre class="block">${esc(f.text || "(empty)")}</pre>`;
      a.closest("div, td").after(box);
    } catch (err) { alert(err.message); }
  }));
  if (j.trace_path) {
    const box = pane.querySelector("#judge-trace");
    try { drawTrace(box, await api(`/api/trace?id=${encodeURIComponent(id)}&area=verification`), { state: j.state }, state.judgeTrace); }
    catch (e) { box.innerHTML = `<div class="error-box">${esc(e.message)}</div>`; }
  }
}

// ------------------------------------------------------------------ architecture
/* The model of the rollout's problem, from src/visualization/architecture/<problem>.json
   (build_architecture.py: the problem's own model built on torch's meta device and one meta
   forward traced). Every graded tensor is a box named exactly as in config.json `tensors`
   and the coord check; probes are the activations the model publishes. */
const ARCH_ROLE = (t) => {
  const r = t.role || "";
  if (r === "embedding" || r === "readout") return "io";
  if (r === "norm gain") return "norm";
  if (r === "router") return "router";
  if (r.startsWith("expert")) return "expert";
  if (r.includes("projection")) return r.startsWith("out") ? "proj-out" : r.startsWith("cond") ? "cond" : "proj-in";
  return "other";
};
const ARCH_LEGEND = [["io", "embedding / readout"], ["proj-in", "in-projection"], ["proj-out", "out-projection (writes the residual)"], ["norm", "norm gain"],
  ["router", "router"], ["expert", "expert"], ["cond", "conditioning"], ["other", "conv / bias / other"], ["probe", "published activation"]];
const ARCH_OPS = { add: "+", mul: "×", sub: "−", div: "÷" };
const archShape = (s) => (s || []).join(" × ");
const archMatch = (name, q) => !!q && String(name).toLowerCase().includes(q);

async function archView(id, pane) {
  const as = state.arch;
  const q0 = state.hashQuery && state.hashQuery.get("q");
  if (q0 != null) as.q = q0;
  let arch;
  try { arch = await api(`/api/architecture?id=${encodeURIComponent(id)}`); } catch (e) { pane.innerHTML = `<div class="error-box">${esc(e.message)}</div>`; return; }
  if (!arch.available) {
    pane.innerHTML = `<div class="empty">No architecture file for <code>${esc(arch.problem)}</code>${arch.error ? ": " + esc(arch.error) : ""}.
      Generate it with <code>.venv/bin/python src/visualization/build_architecture.py</code>.</div>`;
    return;
  }
  if (as.problem !== arch.problem) { as.problem = arch.problem; as.open = new Set([0]); as.sel = null; }
  let sc = null;
  try { sc = await api(`/api/scoring?id=${encodeURIComponent(id)}`); } catch { /* no scoring: the card says so */ }
  drawArch(id, pane, arch, sc && sc.available ? sc : null, true);
}

function archIndex(arch) {
  if (arch._ix) return arch._ix;
  const byId = new Map(arch.nodes.map((n) => [n.id, n])), pred = new Map(), succ = new Map();
  for (const [a, b] of arch.edges) { (pred.get(b) || pred.set(b, []).get(b)).push(a); (succ.get(a) || succ.set(a, []).get(a)).push(b); }
  // stem: root nodes before the first block node; head: root nodes after it
  const firstBlock = Math.min(...arch.nodes.filter((n) => n.layer != null).map((n) => n.id), Infinity);
  const section = (n) => (n.layer != null ? "L" + n.layer : n.id < firstBlock ? "stem" : "head");
  const sections = new Map();
  for (const n of arch.nodes) { const k = section(n); (sections.get(k) || sections.set(k, []).get(k)).push(n); }
  return (arch._ix = { byId, pred, succ, section, sections });
}

/* a section's nodes, with one pseudo-node per outside source and a sink for edges that leave */
function archGraph(arch, key) {
  const ix = archIndex(arch), own = ix.sections.get(key) || [], ids = new Set(own.map((n) => n.id));
  const nodes = own.map((n) => ({ ...n })), edges = [], ext = new Map(), sinks = new Map();
  for (const n of own) {
    for (const p of ix.pred.get(n.id) || []) {
      if (ids.has(p)) { edges.push([p, n.id]); continue; }
      if (!ext.has(p)) {
        const src = ix.byId.get(p), where = ix.section(src);
        const from = where === "stem" ? "stem" : where === "head" ? "head" : "layer " + where.slice(1);
        const label = src.residual ? "residual stream" : src.kind === "op" ? ARCH_OPS[src.label] || src.label : src.label;
        ext.set(p, { id: "x" + p, kind: "ext", label, sub: from, src: p });
        nodes.push(ext.get(p));
      }
      edges.push(["x" + p, n.id]);
    }
    // one sink per section the edges leave to
    for (const s of ix.succ.get(n.id) || []) {
      if (ids.has(s)) continue;
      const to = ix.section(ix.byId.get(s));
      if (!sinks.has(to)) {
        sinks.set(to, { id: "o" + to, kind: "ext", sink: true, label: to === "head" ? "to the readout" : "to layer " + to.slice(1), sub: "" });
        nodes.push(sinks.get(to));
      }
      if (!edges.some(([a, b]) => a === n.id && b === "o" + to)) edges.push([n.id, "o" + to]);
    }
  }
  return { nodes, edges };
}

const ARCH_ROW = 66, ARCH_GAP = 16, ARCH_CH = 6.75;
function archNodeSize(n, arch) {
  if (n.kind === "op" && ARCH_OPS[n.label]) return [24, 24];
  if (n.kind === "tensor") { const t = arch.tensors[n.tensor] || {}; return [Math.max(n.label.length, archShape(t.shape).length + 2) * ARCH_CH + 22, 38]; }
  if (n.kind === "ext") return [Math.max(n.label.length, (n.sub || "").length + 5) * 6.1 + 22, n.sink ? 24 : 30];
  return [n.label.length * (n.kind === "op" ? 6.2 : ARCH_CH) + 20, 24];
}

function archLayout(g, arch) {
  const by = new Map(g.nodes.map((n) => [n.id, n])), pred = new Map(), succ = new Map();
  for (const [a, b] of g.edges) { (pred.get(b) || pred.set(b, []).get(b)).push(a); (succ.get(a) || succ.set(a, []).get(a)).push(b); }
  const order = [...g.nodes].sort((a, b) => (b.kind === "ext") - (a.kind === "ext") || (a.id > b.id ? 1 : -1));
  // longest path from the sources, in forward order (ids are the traced order); outside inputs start at 0
  const rank = new Map(), sinks = g.nodes.filter((n) => n.sink);
  for (const n of order) {
    if (n.sink) continue;
    rank.set(n.id, n.kind === "ext" ? 0 : Math.max(0, ...(pred.get(n.id) || []).filter((p) => rank.has(p)).map((p) => rank.get(p) + 1)));
  }
  // what does not hang off the section's inputs (a weight used directly and the ops on it, an
  // outside input) sits as late as it can: just above its first consumer
  const fed = new Set();
  for (const n of order) if (n.kind === "ext" ? !n.sink : (pred.get(n.id) || []).some((p) => fed.has(p))) fed.add(n.id);
  for (const n of [...order].reverse()) {
    if (n.sink || (fed.has(n.id) && n.kind !== "ext")) continue;
    const s = (succ.get(n.id) || []).filter((x) => rank.has(x)).map((x) => rank.get(x));
    if (s.length) rank.set(n.id, Math.max(0, Math.min(...s) - 1));
  }
  const last = Math.max(0, ...rank.values());
  for (const n of sinks) rank.set(n.id, last + 1);
  const rows = [];
  for (const n of g.nodes) (rows[rank.get(n.id)] ||= []).push(n);
  const pos = new Map();
  rows.forEach((row) => row && row.forEach((n, i) => pos.set(n.id, i)));
  for (let sweep = 0; sweep < 4; sweep++) {
    rows.forEach((row) => {
      if (!row) return;
      const bc = (n) => { const ps = (pred.get(n.id) || []).filter((p) => pos.has(p)); return ps.length ? ps.reduce((a, p) => a + pos.get(p), 0) / ps.length : pos.get(n.id); };
      row.sort((a, b) => bc(a) - bc(b) || (a.kind === "probe") - (b.kind === "probe"));
      row.forEach((n, i) => pos.set(n.id, i));
    });
  }
  const size = new Map(g.nodes.map((n) => [n.id, archNodeSize(n, arch)]));
  const rowW = rows.map((row) => (row || []).reduce((a, n) => a + size.get(n.id)[0], 0) + ARCH_GAP * Math.max(0, (row || []).length - 1));
  const lanes = g.edges.filter(([a, b]) => by.get(b).residual && rank.get(b) - rank.get(a) > 1).length;
  const L = 24 + lanes * 9, W = Math.max(...rowW, 120) + L + 24;
  const xy = new Map();
  rows.forEach((row, r) => {
    if (!row) return;
    let x = L + (W - L - 24 - rowW[r]) / 2;
    for (const n of row) { const [w, h] = size.get(n.id); xy.set(n.id, { x, y: 14 + r * ARCH_ROW + (38 - h) / 2, w, h }); x += w + ARCH_GAP; }
  });
  return { xy, W, H: 14 + rows.length * ARCH_ROW - 14, rank, L };
}

function archNodeSvg(n, b, arch, q) {
  const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
  const name = n.kind === "tensor" || n.kind === "probe" || n.kind === "publish" ? n.tensor : "";
  const hit = name && archMatch(name, q);
  const cls = ["an", "k-" + n.kind, n.kind === "tensor" ? "r-" + ARCH_ROLE(arch.tensors[n.tensor] || {}) : "", hit ? "hit" : q ? "dim" : ""].filter(Boolean).join(" ");
  const data = `data-nid="${n.id}"${name ? ` data-name="${esc(name)}"` : ""}`;
  if (n.kind === "op" && ARCH_OPS[n.label]) return `<g class="${cls}" ${data}><title>${esc(n.label)}${n.residual ? " (residual)" : ""}</title><circle cx="${cx}" cy="${cy}" r="12"/><text x="${cx}" y="${cy + 4.5}" text-anchor="middle">${ARCH_OPS[n.label]}</text></g>`;
  const rx = n.kind === "tensor" ? 7 : b.h / 2;
  let text;
  if (n.kind === "tensor") {
    const t = arch.tensors[n.tensor] || {};
    text = `<text class="nm" x="${cx}" y="${b.y + 16}" text-anchor="middle">${esc(n.label)}</text><text class="sh" x="${cx}" y="${b.y + 30}" text-anchor="middle">${esc(archShape(t.shape))}</text>`;
  } else if (n.kind === "ext") {
    text = n.sink ? `<text class="nm" x="${cx}" y="${cy + 4}" text-anchor="middle">${esc(n.label)}</text>`
      : `<text class="nm" x="${cx}" y="${b.y + 13}" text-anchor="middle">${esc(n.label)}</text><text class="sh" x="${cx}" y="${b.y + 25}" text-anchor="middle">${esc("from " + n.sub)}</text>`;
  } else {
    const label = n.kind === "publish" ? `${n.channel} → ${n.tensor}` : n.label;
    text = `<text class="nm" x="${cx}" y="${cy + 4}" text-anchor="middle">${esc(label)}</text>`;
  }
  const tip = n.kind === "fn" ? `helper function ${n.label}() of the model file` : n.kind === "op" ? `torch op ${n.label}` : n.kind === "probe" ? `published activation ${n.label} (coord check channel rms)`
    : n.kind === "publish" ? `the model publishes ${n.channel} for ${n.tensor}` : n.kind === "input" ? `batch input ${n.label} ${archShape(n.shape)}` : n.kind === "ext" ? `${n.label}, ${n.sub ? "from " + n.sub : "leaves this section"}` : n.label;
  return `<g class="${cls}" ${data}><title>${esc(tip)}</title><rect x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="${rx}"/>${text}</g>`;
}

function archSectionSvg(arch, key, q) {
  const g = archGraph(arch, key);
  if (!g.nodes.length) return "";
  const { xy, W, H, rank, L } = archLayout(g, arch);
  const by = new Map(g.nodes.map((n) => [n.id, n]));
  const parts = [];
  // sub-scopes of a block (attention, MLP, MoE, mixer ...) as labelled backgrounds
  const lp = key.startsWith("L") ? (arch.nodes.find((n) => n.layer === +key.slice(1) && n.scope && n.scope.length) || {}).scope?.[0] : null;
  if (lp) {
    const groups = new Map();
    for (const n of g.nodes) {
      const s = (n.scope || []).find((x) => x.startsWith(lp + "."));
      if (s) (groups.get(s) || groups.set(s, []).get(s)).push(xy.get(n.id));
    }
    for (const [s, bs] of groups) {
      const x0 = Math.min(...bs.map((b) => b.x)) - 8, y0 = Math.min(...bs.map((b) => b.y)) - 18, x1 = Math.max(...bs.map((b) => b.x + b.w)) + 8, y1 = Math.max(...bs.map((b) => b.y + b.h)) + 8;
      const cls = arch.modules[s] ? ` · ${arch.modules[s]}` : "";
      parts.push(`<g class="scope"><rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" rx="10"/><text x="${x0 + 8}" y="${y0 + 12}">${esc(s.slice(lp.length + 1) + cls)}</text></g>`);
    }
  }
  let lane = 0;
  for (const [a, b] of g.edges) {
    const A = xy.get(a), B = xy.get(b); if (!A || !B) continue;
    const sx = A.x + A.w / 2, sy = A.y + A.h, tx = B.x + B.w / 2, ty = B.y;
    const tgt = by.get(b), hot = q && [by.get(a), tgt].some((n) => n.tensor && archMatch(n.tensor, q));
    let d;
    if (tgt.residual && rank.get(b) - rank.get(a) > 1) {
      const lx = L - 12 - 9 * lane++, my = B.y + B.h / 2;
      d = `M${sx},${sy} V${sy + 6} Q${sx},${sy + 12} ${sx - 6},${sy + 12} H${lx + 6} Q${lx},${sy + 12} ${lx},${sy + 18} V${my - 6} Q${lx},${my} ${lx + 6},${my} H${B.x}`;
    } else {
      const dy = Math.max(18, (ty - sy) / 2);
      d = `M${sx},${sy} C${sx},${sy + dy} ${tx},${ty - dy} ${tx},${ty}`;
    }
    parts.push(`<path class="ae${hot ? " hot" : ""}${tgt.residual ? " res" : ""}" d="${d}" marker-end="url(#ah)"/>`);
  }
  for (const n of g.nodes) parts.push(archNodeSvg(n, xy.get(n.id), arch, q));
  return `<svg class="arch-svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="dataflow of ${esc(key)}">
    <defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="ah"/></marker></defs>${parts.join("")}</svg>`;
}

function archChip(name, arch, q, probe) {
  const t = arch.tensors[name] || {};
  return `<span class="arch-chip ${probe ? "r-probe" : "r-" + ARCH_ROLE(t)}${archMatch(name, q) ? " hit" : ""}" data-name="${esc(name)}">${esc(name)}</span>`;
}

function drawArch(id, pane, arch, sc, scrollToFirst) {
  const as = state.arch, typed = as.q.trim().toLowerCase(), ix = archIndex(arch);
  const tensors = Object.values(arch.tensors), probes = Object.values(arch.probes || {});
  const names = [...tensors.map((t) => t.name), ...probes.map((p) => p.name)];
  const hits = names.filter((n) => archMatch(n, typed));
  const q = hits.length ? typed : "";  // a query that matches nothing dims nothing
  // search: open every layer that holds a match
  if (q) for (const n of hits) { const l = (arch.tensors[n] || arch.probes[n] || {}).layer; if (l != null) as.open.add(l); }
  const params = tensors.reduce((a, t) => a + (t.params_base || 0), 0);
  const axes = Object.entries(arch.axes).map(([a, v]) => `${a} ${v.base}${v.moves ? ` → ${v.ladder[v.ladder.length - 1]}` : " (fixed)"}`).join(" · ");
  const layers = [...Array(arch.n_layers).keys()];
  const layerCard = (l) => {
    const key = "L" + l, open = as.open.has(l), own = ix.sections.get(key) || [];
    const path = (own.find((n) => n.scope && n.scope.length) || {}).scope?.[0] || "";
    const kids = Object.entries(arch.modules).filter(([p]) => p.startsWith(path + ".") && !p.slice(path.length + 1).includes(".")).map(([p, c]) => `${p.slice(path.length + 1)}: ${c}`);
    const tn = [...new Set(own.filter((n) => n.kind === "tensor").map((n) => n.tensor))], pn = [...new Set(own.filter((n) => n.kind === "probe").map((n) => n.tensor))];
    const nHit = [...tn, ...pn].filter((n) => archMatch(n, q)).length;
    return `<div class="arch-layer${open ? " open" : ""}" data-layer="${l}">
      <div class="arch-lh"><span class="caret">${open ? "▾" : "▸"}</span><strong>Layer ${l}</strong><span class="mono faint">${esc(path)} · ${esc(arch.modules[path] || "")}</span>
        ${kids.length ? `<span class="faint">${esc(kids.join(" · "))}</span>` : ""}<span class="spacer"></span>
        ${nHit ? `<span class="arch-hitcount">${nHit} match${nHit > 1 ? "es" : ""}</span>` : ""}<span class="faint">${tn.length} tensors${pn.length ? ` · ${pn.length} probes` : ""}</span></div>
      <div class="arch-chips">${tn.map((n) => archChip(n, arch, q)).join("")}${pn.map((n) => archChip(n, arch, q, true)).join("")}</div>
      ${open ? `<div class="arch-body">${archSectionSvg(arch, key, q)}</div>` : ""}</div>`;
  };
  const section = (key, title, sub) => (ix.sections.get(key) || []).length ? `<div class="arch-sec"><div class="arch-lh"><strong>${title}</strong><span class="faint">${sub}</span></div>
    <div class="arch-body">${archSectionSvg(arch, key, q)}</div></div>` : "";
  const legend = ARCH_LEGEND.map(([k, l]) => `<span class="arch-chip r-${k}">${esc(l)}</span>`).join("");
  pane.innerHTML = `
    <div class="stats">
      <div class="stat"><div class="label">Model</div><div class="value" style="font-size:15px">${esc(arch.model_class)}</div><div class="sub">${esc(arch.family || "")} · ${esc(arch.optimizer || "")}</div></div>
      <div class="stat"><div class="label">Layers</div><div class="value">${arch.n_layers || "–"}</div><div class="sub">${esc(arch.blocks.join(", ") || "no repeated blocks")}</div></div>
      <div class="stat"><div class="label">Graded tensors</div><div class="value">${tensors.length}</div><div class="sub">${probes.length} published activations</div></div>
      <div class="stat"><div class="label">Parameters at base</div><div class="value">${fmtSig(params)}</div><div class="sub">graded tensors only</div></div>
      <div class="stat"><div class="label">Scale axes</div><div class="value" style="font-size:15px">${esc(axes)}</div><div class="sub">base → top rung</div></div>
    </div>
    <div class="controls arch-controls">
      <input type="search" id="aq" placeholder="Find a tensor, e.g. fc_in_l2…" value="${esc(as.q)}" autocomplete="off">
      <span class="muted" id="acount">${typed ? `${hits.length} match${hits.length === 1 ? "" : "es"}${hits.length ? " · Enter for the next" : ""}` : `${names.length} names`}</span>
      <button id="aprev" ${hits.length ? "" : "disabled"}>↑</button><button id="anext" ${hits.length ? "" : "disabled"}>↓</button>
      <span class="spacer"></span>
      ${arch.n_layers ? `<button id="aexp">${as.open.size >= arch.n_layers ? "Collapse all" : "Expand all"}</button>` : ""}
    </div>
    <div class="arch-legend">${legend}<span class="faint">· ○ + × torch ops · <i>italics</i>: helper functions of the model file · ↳ arrows: dataflow traced on meta tensors</span></div>
    <div class="arch-split">
      <div class="arch-main">
        ${arch.n_layers ? section("stem", "Input and embedding", "before the first block") : section("stem", "The whole model", "no repeated blocks")}
        ${layers.length ? `<div class="arch-stack">${layers.map(layerCard).join("")}</div>` : ""}
        ${section("head", "Final norm and readout", "after the last block")}
      </div>
      <aside class="arch-detail" id="adetail"></aside>
    </div>
    <div class="muted note">Generated by <code>src/visualization/build_architecture.py</code> from <code>problems/${esc(arch.problem)}/model.py</code>, <code>config.json</code> and the shared model factory. Roles and μP classes are derived from the module class, which dimensions grow along the ladder and the traced graph.</div>`;

  const detail = pane.querySelector("#adetail");
  const show = (name) => { detail.innerHTML = archDetail(id, arch, sc, name); };
  show(as.sel);
  const select = (name, scroll) => {
    as.sel = name; show(name);
    pane.querySelectorAll(".sel").forEach((e) => e.classList.remove("sel"));
    let first = null;
    pane.querySelectorAll(`[data-name="${CSS.escape(name)}"]`).forEach((e) => { e.classList.add("sel"); if (!first && e.closest(".arch-body")) first = e; });
    if (scroll) (first || pane.querySelector(`[data-name="${CSS.escape(name)}"]`))?.scrollIntoView({ block: "center" });
  };
  if (as.sel) select(as.sel, false);
  const input = pane.querySelector("#aq");
  const setQ = (v) => {
    as.q = v; as.cursor = 0;
    // keep the query in the URL, so the view can be linked to, without re-rendering the page
    const base = location.hash.replace(/\?.*$/, "");
    history.replaceState(null, "", v ? `${base}?q=${encodeURIComponent(v)}` : base);
    drawArch(id, pane, arch, sc, true);
    const el = pane.querySelector("#aq"); el.focus({ preventScroll: true }); el.setSelectionRange(el.value.length, el.value.length);
  };
  let timer = null;
  input.oninput = (e) => { clearTimeout(timer); const v = e.target.value; timer = setTimeout(() => setQ(v), 120); };
  const step = (d) => { if (!hits.length) return; as.cursor = ((as.cursor ?? -1) + d + hits.length) % hits.length; select(hits[as.cursor], true); pane.querySelector("#acount").textContent = `${as.cursor + 1} of ${hits.length} · ${hits[as.cursor]}`; };
  input.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); clearTimeout(timer); if (input.value !== as.q) { setQ(input.value); return; } step(e.shiftKey ? -1 : 1); } };
  pane.querySelector("#anext").onclick = () => step(1);
  pane.querySelector("#aprev").onclick = () => step(-1);
  if (arch.n_layers) pane.querySelector("#aexp").onclick = () => { as.open = as.open.size >= arch.n_layers ? new Set() : new Set(layers); drawArch(id, pane, arch, sc, false); };
  pane.querySelectorAll(".arch-layer .arch-lh").forEach((h) => (h.onclick = () => {
    const l = +h.parentElement.dataset.layer; as.open.has(l) ? as.open.delete(l) : as.open.add(l); drawArch(id, pane, arch, sc, false);
  }));
  const main = pane.querySelector(".arch-main");
  main.addEventListener("click", (e) => {
    const t = e.target.closest("[data-name]");
    if (t) { e.stopPropagation(); const l = (arch.tensors[t.dataset.name] || arch.probes[t.dataset.name] || {}).layer;
      if (t.classList.contains("arch-chip") && l != null && !as.open.has(l)) { as.open.add(l); as.sel = t.dataset.name; drawArch(id, pane, arch, sc, false); select(t.dataset.name, true); return; }
      select(t.dataset.name, false); return; }
    const x = e.target.closest(".k-ext[data-nid]");
    if (x) { const src = arch.nodes[+String(x.dataset.nid).replace(/^x/, "")]; if (src && src.tensor) select(src.tensor, true); }
  });
  main.addEventListener("mouseover", (e) => { const t = e.target.closest("[data-name]"); if (t) show(t.dataset.name); });
  main.addEventListener("mouseout", (e) => { if (e.target.closest("[data-name]")) show(as.sel); });
  detail.addEventListener("click", (e) => { const a = e.target.closest("[data-goto]"); if (a) { e.preventDefault(); select(a.dataset.goto, true); } });
  if (scrollToFirst && q && hits.length) { as.cursor = 0; select(hits[0], true); pane.querySelector("#acount").textContent = `1 of ${hits.length} · ${hits[0]}${hits.length > 1 ? " · Enter for the next" : ""}`; }
}

function archDetail(id, arch, sc, name) {
  if (!name) return `<div class="arch-card"><div class="muted">Hover or click a tensor to see where it sits, its shape and how it scales${sc ? ", and its exponents in this rollout" : ""}.</div>
    <div class="faint" style="margin-top:8px">Search finds any graded tensor or published activation by part of its name; the URL keeps the query (<code>…/architecture?q=fc_in</code>).</div></div>`;
  const ix = archIndex(arch), t = arch.tensors[name], p = (arch.probes || {})[name];
  const nodes = arch.nodes.filter((n) => n.tensor === name && (n.kind === "tensor" || n.kind === "probe"));
  const lbl = (nid) => { const n = ix.byId.get(nid); return n.tensor && n.kind !== "publish" ? `<a href="#" data-goto="${esc(n.tensor)}" class="mono">${esc(n.tensor)}</a>` : `<span class="mono faint">${esc(n.kind === "op" ? ARCH_OPS[n.label] || n.label : n.label)}${n.kind === "fn" ? "()" : ""}</span>`; };
  const ins = [...new Set(nodes.flatMap((n) => ix.pred.get(n.id) || []))], outs = [...new Set(nodes.flatMap((n) => ix.succ.get(n.id) || []))];
  const rows = (kv) => `<table class="kv arch-kv"><tbody>${kv.filter(Boolean).map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join("")}</tbody></table>`;
  const html = [];
  if (t) {
    html.push(`<div class="arch-title"><span class="mono">${esc(name)}</span></div>
      <div class="arch-tags"><span class="arch-chip r-${ARCH_ROLE(t)}">${esc(t.role)}</span><span class="cc-tag" title="μP class, derived from which of fan-in and fan-out grow along the ladder">μP ${esc(t.mup_class)}</span>
        ${t.layer != null ? `<span class="cc-tag">layer ${t.layer}</span>` : '<span class="cc-tag">outside the blocks</span>'}${t.trainable ? "" : '<span class="cc-tag agg">frozen</span>'}</div>`);
    html.push(rows([["Module", `<span class="mono">${esc(t.module)}</span> <span class="faint">${esc(t.module_class)}</span>`], t.scope ? ["Inside", `<span class="mono">${esc(t.scope)}</span>`] : null,
      ["Shape at base", `<span class="mono">${esc(archShape(t.shape))}</span> <span class="faint">${fmtNum(t.params_base)} params</span>`], ["fan_in_base", `<span class="mono">${t.fan_in_base}</span>`]]));
    const ladderAxes = Object.entries(arch.axes).filter(([, v]) => v.moves).map(([a]) => a);
    html.push(`<div class="label-sm">Dimensions</div><table class="arch-dims"><thead><tr><th>dim</th><th>base</th><th>scales as</th><th>along the ladder</th></tr></thead><tbody>
      ${t.dims.map((d) => `<tr><td>${esc(d.name)}${d.role ? ` <span class="cc-tag">${d.role.replace("_", "-")}</span>` : ""}</td><td class="mono">${d.base}</td><td class="mono ${d.scaling === "fixed" ? "faint" : ""}">${esc(d.scaling)}</td><td class="mono faint">${esc(d.ladder.join(" → "))}</td></tr>`).join("")}</tbody></table>
      <div class="faint small">ladder: ${esc(ladderAxes.map((a) => `${a} ${arch.axes[a].ladder.join("→")}`).join(" · "))}</div>`);
    html.push(`<div class="label-sm">Coord-check channels</div><div class="arch-tags">${t.channels.length ? t.channels.map((c) => `<span class="cc-tag">${esc(c)}</span>`).join("") : '<span class="faint">none forward</span>'}</div>
      <div class="arch-tags">${t.bwd_channels.map((c) => `<span class="cc-tag">${esc(c)}</span>`).join("")}</div>
      ${t.publishes.length ? `<div class="arch-tags"><span class="cc-tag agg">publishes ${esc(t.publishes.join(", "))}</span><span class="faint small">the router's combine weights, so its _agg channels are measured after aggregation</span></div>` : ""}`);
  } else if (p) {
    html.push(`<div class="arch-title"><span class="mono">${esc(name)}</span></div><div class="arch-tags"><span class="arch-chip r-probe">published activation</span>${p.layer != null ? `<span class="cc-tag">layer ${p.layer}</span>` : ""}</div>
      <div class="muted small">Not a weight: the model calls <code>publish_activation("${esc(name)}", …)</code> and the coord check records its RMS (channel <code>rms</code>).</div>`);
  } else return `<div class="arch-card"><div class="muted">No tensor named <code>${esc(name)}</code> in this problem.</div></div>`;
  html.push(`<div class="label-sm">Dataflow</div>${rows([["From", ins.map(lbl).join(", ") || '<span class="faint">–</span>'], ["To", outs.map(lbl).join(", ") || '<span class="faint">–</span>']])}`);
  // this rollout's numbers: submitted vs gold exponents, and the coord check's fitted exponents
  if (sc) {
    const mrows = ((sc.match || {}).rows || []).filter((r) => r.tensor === name);
    const ax = (v) => (v && typeof v === "object" ? Object.entries(v).map(([a, x]) => `${a} ${x}`).join(", ") : esc(v ?? "–"));
    if (mrows.length) html.push(`<div class="label-sm">Submitted against the gold</div><table class="arch-dims"><thead><tr><th>key</th><th>submitted</th><th>gold</th><th></th></tr></thead><tbody>
      ${mrows.map((r) => `<tr><td class="mono">${esc(r.key.replace(/_exponent$/, ""))}</td><td class="mono ${r.match ? "" : "changed"}">${ax(r.submitted)}</td><td class="mono faint">${ax(r.gold)}</td><td>${r.match ? '<span class="badge succeeded">match</span>' : '<span class="badge failed">differs</span>'}</td></tr>`).join("")}</tbody></table>`);
    const seed = (sc.seeds || []).find((s) => (s.exponents || []).length);
    const fits = seed ? seed.exponents.filter((f) => f.tensor === name) : [];
    if (fits.length) html.push(`<div class="label-sm">Coord-check exponents <span class="faint">seed ${seed.seed}</span></div><table class="arch-dims"><thead><tr><th>channel</th><th>exponent</th><th>target</th><th>Δ</th></tr></thead><tbody>
      ${fits.map((f) => { const e = ccErr(f); return `<tr class="${f.scored ? "" : "faint"}"><td class="mono">${esc(f.channel)}${f.scored ? "" : " ·"}</td><td class="mono">${ccSigned(f.exponent, 3)}</td><td class="mono faint">${f.scored ? ccSigned(f.target || 0, 1) : "–"}</td><td class="mono ${f.scored && e >= CC_TOL ? "changed" : ""}">${f.scored ? ccFmtErr(e) : "–"}</td></tr>`; }).join("")}</tbody></table>
      <div class="faint">· diagnostic channel, not graded: no target</div>
      <div class="faint small">· = recorded, not scored · <a href="#/r/${esc(id)}/coord">open the coord check</a></div>`);
    if (!mrows.length && !fits.length) html.push(`<div class="faint small" style="margin-top:8px">No exponents for this name in this rollout's scoring.</div>`);
  } else html.push(`<div class="faint small" style="margin-top:8px">This rollout has no scoring data, so no exponents to show.</div>`);
  return `<div class="arch-card">${html.join("")}</div>`;
}
