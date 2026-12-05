"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

let STATUS = {};
let MODELS = [];

// ---------------- helpers ----------------
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) throw new Error((body && body.message) || `${res.status} ${res.statusText}`);
  return body;
}
const post = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data || {}) });
let toastTimer;
function toast(msg, isError = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (isError ? " error" : "");
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), isError ? 7000 : 3000);
}
function fmtBytes(n) {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.min(u.length - 1, Math.floor(Math.log(n) / Math.log(1024)));
  return (n / 1024 ** i).toFixed(i >= 3 ? 1 : i ? 1 : 0) + " " + u[i];
}
function fmtDur(sec) {
  if (sec == null || !Number.isFinite(sec)) return "—";
  sec = Math.max(0, Math.round(sec));
  const d = Math.floor(sec / 86400), h = Math.floor((sec % 86400) / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return d ? `${d}天${h}時` : h ? `${h}時${String(m).padStart(2, "0")}分` : m ? `${m}分${String(s).padStart(2, "0")}秒` : `${s}秒`;
}
function fmtTime(ts) {
  if (!ts) return "—";
  const d = new Date(ts * 1000), p = (n) => String(n).padStart(2, "0");
  return `${d.getMonth() + 1}/${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
const fmtNum = (n) => (n == null ? "—" : Math.round(n).toLocaleString("zh-TW"));
const fmtSec = (s) => (s == null ? "—" : s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(2)} s`);
const fmtRate = (v) => (v == null ? "—" : v >= 100 ? v.toFixed(0) : v.toFixed(1));
const STATE_TEXT = { running: "執行中", done: "完成", failed: "失敗", stopped: "已停止", idle: "" };
const servedName = (path) => (path || "").split("/").pop();

async function refreshStatus() {
  try { STATUS = await api("/api/status"); } catch { return; }
  const parts = [];
  if (STATUS.serving) parts.push(`<span class="dot"></span>${STATUS.serving_ready ? "服務中" : "載入中"}：${esc(STATUS.served_name || servedName(STATUS.serving))}`);
  if (STATUS.downloading) parts.push(`<span class="dot"></span>下載中：${esc(STATUS.downloading)}`);
  $("#globalStatus").innerHTML = parts.join("　");
}

function showPage(name) {
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.page === name));
  $$(".page").forEach((p) => p.classList.toggle("active", p.id === "page-" + name));
  try { localStorage.setItem("vllm.page", name); } catch { /* private mode */ }
  if (name === "dash") pollMetrics(true);
  if (name === "models") { refreshModels(); pollDownload(); }
  if (name === "serve") refreshModels().then(pollServe);
  if (name === "chat") pollServe();
}
$$(".tab").forEach((t) => t.addEventListener("click", () => showPage(t.dataset.page)));

// =====================================================================
// 1. Dashboard
// =====================================================================
let mTimer, HIST = [], lastT = 0, lastMetrics = null;
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

async function pollMetrics(reset = false) {
  clearTimeout(mTimer);
  if (reset) { HIST = []; lastT = 0; }
  let d;
  try { d = await api(`/api/metrics?since=${lastT}`); } catch { mTimer = setTimeout(pollMetrics, 4000); return; }
  if (d.history.length) { HIST = HIST.concat(d.history).filter((p) => p.t > Date.now() / 1000 - 1800); lastT = HIST.at(-1).t; }
  if (!d.serving) HIST = [];
  lastMetrics = d;
  renderDash(d);
  if ($("#page-dash").classList.contains("active")) mTimer = setTimeout(pollMetrics, (d.interval || 2) * 1000);
}

function avgRecent(key, secs = 60) {
  const since = Date.now() / 1000 - secs;
  const v = HIST.filter((p) => p.t >= since && p[key] != null).map((p) => p[key]);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
}

function renderDash(d) {
  const cur = HIST.at(-1) || {};
  const t = d.totals || {};
  const on = d.ready;
  $("#dsModel").textContent = d.serving ? (d.cfg?.name || servedName(d.serving)) : "沒有模型在執行";
  $("#dsSub").innerHTML = d.serving
    ? [`<code>models/${esc(d.serving)}</code>`, d.ready_at ? `已服務 ${fmtDur(Date.now() / 1000 - d.ready_at)}` : "載入中…",
       d.cfg ? `上下文 ${fmtNum(d.cfg.max_model_len)} · 同時 ${d.cfg.max_num_seqs}` : ""].filter(Boolean).join("　·　")
    : `到「模型」頁按「載入」，或到「服務設定」頁啟動。`;
  const st = $("#dsStatus");
  st.textContent = !d.serving ? "未啟動" : on ? "服務中" : "載入中";
  st.className = "badge " + (!d.serving ? "" : on ? "done" : "running");

  const running = on ? cur.running ?? 0 : null, waiting = on ? cur.waiting ?? 0 : null;
  $("#tRunning").textContent = running == null ? "—" : fmtNum(running);
  $("#tRunningSub").textContent = d.cfg ? `上限 ${d.cfg.max_num_seqs}` : "";
  $("#tWaiting").textContent = waiting == null ? "—" : fmtNum(waiting);
  $("#tGen").innerHTML = on ? `${fmtRate(cur.gen_tps ?? 0)}<small>t/s</small>` : "—";
  $("#tPrompt").innerHTML = on ? `${fmtRate(cur.prompt_tps ?? 0)}<small>t/s</small>` : "—";
  const kv = on && cur.kv != null ? cur.kv * 100 : null;
  $("#tKv").innerHTML = kv == null ? "—" : `${kv.toFixed(1)}<small>%</small>`;
  $("#tKvBar").style.width = (kv || 0) + "%";
  $("#tKvBar").classList.toggle("hot", (kv || 0) > 85);
  const ttft = avgRecent("ttft");
  const ttftAll = t.ttft_count ? t.ttft_sum / t.ttft_count : null;
  $("#tTtft").textContent = on ? fmtSec(ttft ?? ttftAll) : "—";
  $("#tTtftSub").textContent = ttft != null ? "最近 1 分鐘平均" : ttftAll != null ? "全部平均" : "還沒有請求";
  $("#tDone").textContent = on ? fmtNum(t.requests) : "—";
  const rpm = avgRecent("req_rate");
  $("#tDoneSub").textContent = on && rpm != null ? `最近每分鐘 ${(rpm * 60).toFixed(1)} 個` : "";
  const g = d.gpu;
  if (g) {
    const used = g.vram_used + g.gtt_used, total = g.vram_total;
    $("#tMem").innerHTML = `${(used / 1024 ** 3).toFixed(1)}<small>/ ${(total / 1024 ** 3).toFixed(0)} GB</small>`;
    $("#tMemBar").style.width = Math.min(100, (used / total) * 100) + "%";
    $("#tMemSub").textContent = `VRAM ${fmtBytes(g.vram_used)} · GTT ${fmtBytes(g.gtt_used)}`;
  } else { $("#tMem").textContent = "—"; $("#tMemSub").textContent = "讀不到 amdgpu 資訊"; }

  const now = Date.now() / 1000;
  const pts = (key, scale = 1) => HIST.map((p) => ({ x: (p.t - now) / 60, y: p[key] == null ? NaN : p[key] * scale }));
  const span = HIST.length ? Math.min(30, Math.max(5, Math.ceil((now - HIST[0].t) / 60))) : 5;
  const opts = {
    zero: true, xMax: 0, xMin: -span,
    xFmt: (v) => (Math.abs(v) < 1e-9 ? "現在" : `${-v} 分前`),
    xTip: (v) => { const s = Math.round(-v * 60); return s < 5 ? "剛剛" : `${fmtDur(s)}前`; },
    empty: d.serving ? "等待資料…" : "沒有模型在執行",
  };
  const s1 = css("--s1"), s2 = css("--s2");
  MiniChart.draw($("#cReq"), [{ name: "處理中", points: pts("running"), color: s1 }, { name: "排隊", points: pts("waiting"), color: s2 }],
    { ...opts, fmt: (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1)) });
  MiniChart.draw($("#cTps"), [{ name: "生成", points: pts("gen_tps"), color: s1 }, { name: "讀入", points: pts("prompt_tps"), color: s2, opacity: 0.8 }], opts);
  MiniChart.draw($("#cKv"), [{ name: "KV", points: pts("kv", 100), color: s1 }], { ...opts, tipFmt: (v) => v.toFixed(1) + "%" });
  MiniChart.draw($("#cLat"), [{ name: "首 token", points: pts("ttft"), color: s1 }, { name: "整個請求", points: pts("e2e"), color: s2 }],
    { ...opts, tipFmt: fmtSec });

  const rows = [
    ["完成的請求", fmtNum(t.requests)],
    ["讀入 tokens", fmtNum(t.prompt_tokens)],
    ["生成 tokens", fmtNum(t.gen_tokens)],
    ["平均首 token 延遲", fmtSec(ttftAll)],
    ["平均請求時間", fmtSec(t.e2e_count ? t.e2e_sum / t.e2e_count : null)],
    ["Prefix cache 命中", t.prefix_queries ? `${((t.prefix_hits / t.prefix_queries) * 100).toFixed(1)}%` : "—"],
    ["MTP 接受率", t.spec_draft ? `${((t.spec_accepted / t.spec_draft) * 100).toFixed(1)}%` : "—"],
    ["被搶占 (preempt)", fmtNum(t.preemptions)],
  ];
  $("#dsTotals").innerHTML = on ? rows.map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join("") : `<div class="muted small">沒有資料</div>`;
}
window.addEventListener("resize", () => { if (lastMetrics && $("#page-dash").classList.contains("active")) renderDash(lastMetrics); });

// =====================================================================
// 2. Models
// =====================================================================
async function refreshModels() {
  try { MODELS = await api("/api/models"); } catch (e) { return toast(e.message, true); }
  fillModelSelect();
  const total = MODELS.reduce((t, m) => t + (m.size || 0), 0);
  $("#mdTotal").textContent = MODELS.length ? `${MODELS.length} 個，共 ${fmtBytes(total)}` : "";
  $("#mdTable tbody").innerHTML = MODELS.length ? MODELS.map((m) => {
    const state = m.serving ? `<span class="qbadge serving">${STATUS.serving_ready ? "服務中" : "載入中"}</span>`
      : m.downloading ? `<span class="qbadge">下載中</span>` : m.incomplete ? `<span class="qbadge">下載未完成</span>` : "";
    const canLoad = !m.serving && !m.downloading && !m.incomplete && m.has_weights;
    return `<tr>
      <td><code>${esc(m.path)}</code> ${state}</td>
      <td>${m.quant ? `<span class="qbadge">${esc(m.quant)}</span>` : esc(m.dtype || "—")}</td>
      <td class="small">${esc(m.model_type || m.arch || "—")}${m.vision ? " · 圖文" : ""}</td>
      <td>${fmtBytes(m.size)}</td><td>${fmtTime(m.mtime)}</td>
      <td><div class="row-actions">${canLoad ? `<button class="link go" data-load="${esc(m.path)}">載入</button>` : ""}
        ${m.serving || m.downloading ? "" : `<button class="link" data-del="${esc(m.path)}">刪除</button>`}</div></td></tr>`;
  }).join("") : `<tr class="empty-row"><td colspan="6">還沒有模型，用下面的表單下載。</td></tr>`;
}
$("#mdTable").addEventListener("click", async (e) => {
  const del = e.target.closest("[data-del]"), load = e.target.closest("[data-load]");
  if (del) {
    if (!confirm(`確定要刪除 models/${del.dataset.del}？這個動作無法復原。`)) return;
    try { const r = await api(`/api/models?path=${encodeURIComponent(del.dataset.del)}`, { method: "DELETE" }); toast(`已刪除，釋放 ${fmtBytes(r.freed)}`); refreshModels(); }
    catch (err) { toast(err.message, true); }
  }
  if (load) {
    const msg = STATUS.serving ? `把 ${servedName(STATUS.serving)} 換成 ${servedName(load.dataset.load)}？正在處理的請求會中斷。` : `載入 ${servedName(load.dataset.load)}？`;
    if (!confirm(msg)) return;
    if (!svLoaded) await pollServe();
    $("#svModel").value = load.dataset.load;
    onModelChange();
    await startServe();
  }
});

// ---- download ----
let dlTimer;
$("#dlBtn").addEventListener("click", async () => {
  const repo = $("#dlRepo").value.trim();
  if (!repo) return toast("請輸入模型名稱", true);
  try {
    await post("/api/download", { repo, include: $("#dlInclude").value, token: $("#dlToken").value, resume: $("#dlResume").checked });
    $("#dlToken").value = "";
    refreshStatus(); pollDownload();
  } catch (e) { toast(e.message, true); }
});
$("#dlRepo").addEventListener("keydown", (e) => { if (e.key === "Enter") $("#dlBtn").click(); });
$("#dlStop").addEventListener("click", async () => { try { await post("/api/download/stop"); } catch (e) { toast(e.message, true); } });
async function pollDownload() {
  clearTimeout(dlTimer);
  let d;
  try { d = await api("/api/download"); } catch { return; }
  const running = d.status === "running";
  $("#dlPanel").hidden = !d.repo;
  $("#dlBtn").disabled = running;
  $("#dlStop").hidden = !running;
  if (d.repo) {
    const pct = d.total ? Math.min(100, (d.done / d.total) * 100) : d.status === "done" ? 100 : 0;
    $("#dlBar").style.width = pct + "%";
    const speed = running && d.started ? Math.max(0, d.done - d.base) / Math.max(1, Date.now() / 1000 - d.started) : 0;
    const eta = speed && d.total ? (d.total - d.done) / speed : null;
    $("#dlNums").innerHTML = [`<b>${esc(d.repo)}</b>`, `<span class="badge ${d.status === "failed" ? "failed" : d.status === "done" ? "done" : "running"}">${STATE_TEXT[d.status] || d.status}</span>`,
      `${fmtBytes(d.done)} / ${d.total ? fmtBytes(d.total) : "—"}（${pct.toFixed(1)}%）`, running && speed ? `約 ${fmtBytes(speed)}/s` : "", eta ? `剩 ${fmtDur(eta)}` : ""]
      .filter(Boolean).map((x) => `<span>${x}</span>`).join("");
    const pre = $("#dlLog"); pre.textContent = d.log || ""; pre.scrollTop = pre.scrollHeight;
  }
  if (running) { dlTimer = setTimeout(pollDownload, 2000); if ($("#page-models").classList.contains("active")) refreshModels(); }
  else { refreshStatus(); if (d.status === "done") refreshModels(); }
}

// =====================================================================
// 3. Serving
// =====================================================================
let svTimer, svLoaded = false;
function fillModelSelect() {
  const sel = $("#svModel"), cur = sel.value;
  sel.innerHTML = `<option value="">請選擇…</option>` + MODELS.filter((m) => m.has_weights && !m.incomplete)
    .map((m) => `<option value="${esc(m.path)}">${esc(m.path)}（${esc(m.quant || m.dtype || "?")} · ${fmtBytes(m.size)}）</option>`).join("");
  if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
  $("#svStart").disabled = !sel.value;
}
function onModelChange() {
  const m = MODELS.find((x) => x.path === $("#svModel").value);
  $("#svStart").disabled = !m;
  $("#svLenHint").textContent = m && m.max_len ? `模型最多支援 ${fmtNum(m.max_len)}` : "每個請求最多能用的 tokens";
}
$("#svModel").addEventListener("change", onModelChange);

function fillServeForm(cfg) {
  $("#svName").value = cfg.name || ""; $("#svLen").value = cfg.max_model_len; $("#svMem").value = cfg.gpu_memory_utilization;
  $("#svSeqs").value = cfg.max_num_seqs; $("#svBatch").value = cfg.max_num_batched_tokens; $("#svKv").value = cfg.kv_cache_dtype;
  $("#svReasoning").value = cfg.reasoning_parser || ""; $("#svTool").value = cfg.tool_parser || ""; $("#svMtp").value = cfg.mtp;
  $("#svExtra").value = cfg.extra || ""; $("#svEnv").value = cfg.env || "";
  $("#svPrefix").checked = !!cfg.prefix_caching; $("#svEager").checked = !!cfg.enforce_eager;
  $("#svTrust").checked = !!cfg.trust_remote_code; $("#svAutostart").checked = !!cfg.autostart;
  if (cfg.model && [...$("#svModel").options].some((o) => o.value === cfg.model)) $("#svModel").value = cfg.model;
  onModelChange();
}
function serveBody() {
  return { model: $("#svModel").value, name: $("#svName").value, max_model_len: $("#svLen").value, gpu_memory_utilization: $("#svMem").value,
    max_num_seqs: $("#svSeqs").value, max_num_batched_tokens: $("#svBatch").value, kv_cache_dtype: $("#svKv").value,
    reasoning_parser: $("#svReasoning").value, tool_parser: $("#svTool").value, mtp: $("#svMtp").value,
    extra: $("#svExtra").value, env: $("#svEnv").value, prefix_caching: $("#svPrefix").checked,
    enforce_eager: $("#svEager").checked, trust_remote_code: $("#svTrust").checked, autostart: $("#svAutostart").checked };
}
async function startServe() {
  try { await post("/api/serve", serveBody()); toast("正在啟動 vLLM…（第一次載入可能要好幾分鐘）"); refreshStatus(); pollServe(); refreshModels(); }
  catch (e) { toast(e.message, true); }
}
$("#svStart").addEventListener("click", () => {
  if (STATUS.serving && !confirm("用新設定重啟 vLLM？正在處理的請求會中斷。")) return;
  startServe();
});
$("#svStop").addEventListener("click", async () => {
  if (!confirm("停止 vLLM？")) return;
  try { await post("/api/serve/stop"); toast("已停止"); refreshStatus(); pollServe(); refreshModels(); }
  catch (e) { toast(e.message, true); }
});

async function pollServe() {
  clearTimeout(svTimer);
  let d;
  try { d = await api("/api/serve"); } catch { return; }
  if (!svLoaded) {
    $("#dlReasoning").innerHTML = d.parsers.reasoning.map((p) => `<option value="${esc(p)}">`).join("");
    $("#dlTool").innerHTML = d.parsers.tool.map((p) => `<option value="${esc(p)}">`).join("");
    if (!MODELS.length) await refreshModels();
    fillServeForm({ ...d.defaults, ...(d.cfg || d.saved) });
    svLoaded = !!(d.parsers.reasoning.length || d.parsers.tool.length);
  }
  const st = $("#svStatus");
  st.textContent = d.running ? (d.ready ? "服務中" : "載入模型中…") : d.code != null ? `已停止（代碼 ${d.code}）` : "未啟動";
  st.className = "badge " + (d.running ? (d.ready ? "done" : "running") : d.code ? "failed" : "");
  $("#svStop").hidden = !d.running;
  $("#svStart").textContent = d.running ? "用新設定重啟" : "啟動";
  $("#chSend").disabled = !(d.running && d.ready);
  const api_url = d.public ? `http://&lt;這台電腦&gt;:${d.port}/v1` : `http://127.0.0.1:${d.port}/v1（只在容器內）`;
  $("#svInfo").innerHTML = d.running
    ? `對外名稱 <code>${esc(d.cfg?.name || servedName(d.model))}</code>　·　OpenAI 相容 API：<code>${api_url}</code>${STATUS.api_key ? "　·　需要 API key" : ""}`
    : "";
  $("#svElapsed").textContent = d.running ? (d.ready ? `載入花了 ${fmtDur(d.ready_at - d.started)}` : `已經過 ${fmtDur(Date.now() / 1000 - d.started)}`) : "";
  const pre = $("#svLog"), atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
  pre.textContent = d.log || "";
  if (atBottom) pre.scrollTop = pre.scrollHeight;
  const visible = $("#page-serve").classList.contains("active") || $("#page-chat").classList.contains("active");
  if (visible && (d.running || !svLoaded)) svTimer = setTimeout(pollServe, d.ready ? 5000 : 1500);
}

// =====================================================================
// 4. Chat test (multi-turn; only the answer goes back into history, not the reasoning)
// =====================================================================
const CHAT = { messages: [], busy: false, abort: null };
function bubble(role) {
  const b = document.createElement("div");
  b.className = "bubble " + role;
  b.innerHTML = `<div class="who">${role === "user" ? "你" : "模型"}</div>` + (role === "assistant" ? `<div class="think" hidden></div>` : "") + `<div class="text"></div>`;
  const log = $("#chLog");
  if (log.firstElementChild && log.firstElementChild.classList.contains("muted")) log.innerHTML = "";
  log.appendChild(b);
  log.scrollTop = log.scrollHeight;
  return b;
}
async function sendChat() {
  const text = $("#chInput").value.trim();
  if (!text || CHAT.busy) return;
  $("#chInput").value = "";
  CHAT.messages.push({ role: "user", content: text });
  $(".text", bubble("user")).textContent = text;
  const b = bubble("assistant"), out = $(".text", b), think = $(".think", b);
  out.classList.add("cursor");
  CHAT.busy = true; $("#chSend").textContent = "停止";
  const sys = $("#chSystem").value.trim();
  const messages = (sys ? [{ role: "system", content: sys }] : []).concat(CHAT.messages);
  let content = "", reasoning = "", usage = null, tFirst = null, ok = false;
  const t0 = performance.now();
  CHAT.abort = new AbortController();
  try {
    const res = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, signal: CHAT.abort.signal,
      body: JSON.stringify({ messages, temperature: Number($("#chTemp").value) || 0, max_tokens: Number($("#chMax").value) || 4096,
        chat_template_kwargs: { enable_thinking: $("#chThink").checked } }) });
    if (!res.ok) { let m = res.statusText; try { m = (await res.json()).message; } catch { /* */ } throw new Error(m); }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") { ok = true; continue; }
        let j; try { j = JSON.parse(data); } catch { continue; }
        if (j.error) throw new Error(typeof j.error === "string" ? j.error : j.error.message || JSON.stringify(j.error));
        const delta = (j.choices && j.choices[0] && j.choices[0].delta) || {};
        const r = delta.reasoning_content ?? delta.reasoning;
        if ((r || delta.content) && tFirst == null) tFirst = performance.now();
        if (r) { reasoning += r; think.hidden = false; think.textContent = reasoning; think.scrollTop = think.scrollHeight; }
        if (delta.content) { content += delta.content; out.textContent = content; }
        if (j.usage) usage = j.usage;
        $("#chLog").scrollTop = $("#chLog").scrollHeight;
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") b.insertAdjacentHTML("beforeend", `<div class="err">${esc(e.message)}</div>`);
  } finally {
    out.classList.remove("cursor");
    CHAT.busy = false; CHAT.abort = null; $("#chSend").textContent = "送出";
    // keep only finished turns in the history, so an aborted or failed answer does not confuse the next turn
    if (ok && content) CHAT.messages.push({ role: "assistant", content });
    else { CHAT.messages.pop(); b.insertAdjacentHTML("beforeend", `<div class="stats">（這一輪沒有完成，不會放進對話紀錄）</div>`); }
    const secs = (performance.now() - t0) / 1000;
    const st = [];
    if (tFirst != null) st.push(`首 token ${fmtSec((tFirst - t0) / 1000)}`);
    if (usage) {
      st.push(`讀入 ${usage.prompt_tokens} · 生成 ${usage.completion_tokens} tokens`);
      if (tFirst != null && usage.completion_tokens > 1) st.push(`${(usage.completion_tokens / ((performance.now() - tFirst) / 1000)).toFixed(1)} t/s`);
    }
    st.push(`${secs.toFixed(1)} 秒`);
    b.insertAdjacentHTML("beforeend", `<div class="stats">${st.join("　·　")}</div>`);
  }
}
$("#chSend").addEventListener("click", () => { if (CHAT.busy && CHAT.abort) CHAT.abort.abort(); else sendChat(); });
$("#chInput").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendChat(); } });
$("#chClear").addEventListener("click", () => {
  if (CHAT.busy && CHAT.abort) CHAT.abort.abort();
  CHAT.messages = [];
  $("#chLog").innerHTML = `<div class="muted small">已清除。</div>`;
});

// ---------------- start ----------------
(async function init() {
  await refreshStatus();
  await refreshModels();
  let page = "dash";
  try { page = localStorage.getItem("vllm.page") || "dash"; } catch { /* ignore */ }
  if (!$("#page-" + page)) page = "dash";
  showPage(page);
  setInterval(refreshStatus, 5000);
})();
