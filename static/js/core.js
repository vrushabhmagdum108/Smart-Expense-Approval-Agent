/* =====================================================================
   core.js - small helpers shared by every page
   ===================================================================== */
const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const inr = n => (n === null || n === undefined || n === "") ? "–" : "₹" + Number(n).toLocaleString("en-IN", {maximumFractionDigits: 2});
const fmtMs = ms => ms >= 1000 ? (ms / 1000).toFixed(1) + " s" : Math.round(ms) + " ms";
const sleep = ms => new Promise(r => setTimeout(r, ms));
const App = {health: null,
  /* Online = GitHub Pages (no Python server): the agents run in the browser (engine.js). */
  online: location.hostname.endsWith("github.io") || location.protocol === "file:" || new URLSearchParams(location.search).has("online")};

async function api(path, opts = {}) {
  if (App.online) return Engine.handle(opts.method || "GET", path, opts.body ? JSON.parse(opts.body) : null);
  const res = await fetch(path, {headers: {"Content-Type": "application/json"}, ...opts});
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail
        : Array.isArray(body.detail) ? body.detail.map(d => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ") : JSON.stringify(body);
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

/* ------------------------------------------------------------------ icons (line icons, 24x24) */
const ICONS = {
  receipt: "M4 2v20l2-1 2 1 2-1 2 1 2-1 2 1 2-1 2 1V2l-2 1-2-1-2 1-2-1-2 1-2-1-2 1Z M8 8h8 M8 12h8 M8 16h5",
  home: "M3 10.5 12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z",
  flow: "M5 3h4v4H5z M15 17h4v4h-4z M15 3h4v4h-4z M7 7v4a2 2 0 0 0 2 2h6a2 2 0 0 1 2 2v2 M17 7v2",
  map: "M9 4 3 6v14l6-2 6 2 6-2V4l-6 2z M9 4v14 M15 6v14",
  play: "M7 4v16l13-8z",
  list: "M8 6h13 M8 12h13 M8 18h13 M3 6h.01 M3 12h.01 M3 18h.01",
  search: "M11 19a8 8 0 1 0 0-16 8 8 0 0 0 0 16z M21 21l-4.3-4.3",
  sliders: "M4 21v-7 M4 10V3 M12 21v-9 M12 8V3 M20 21v-5 M20 12V3 M1 14h6 M9 8h6 M17 16h6",
  plug: "M12 22v-5 M9 8V2 M15 8V2 M18 8v5a6 6 0 0 1-12 0V8z",
  file: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z M14 2v6h6 M8 13h8 M8 17h6",
  shield: "M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z",
  shieldAlert: "M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z M12 8v4 M12 16h.01",
  scan: "M3 7V5a2 2 0 0 1 2-2h2 M17 3h2a2 2 0 0 1 2 2v2 M21 17v2a2 2 0 0 1-2 2h-2 M7 21H5a2 2 0 0 1-2-2v-2 M7 12h10",
  book: "M2 4h6a4 4 0 0 1 4 4v13a3 3 0 0 0-3-3H2z M22 4h-6a4 4 0 0 0-4 4v13a3 3 0 0 1 3-3h7z",
  scale: "M12 3v18 M7 21h10 M4 7h16 M7 7l-3 6a3 3 0 0 0 6 0z M17 7l-3 6a3 3 0 0 0 6 0z",
  star: "M12 2l3.1 6.3 6.9 1-5 4.9 1.2 6.8L12 17.8 5.8 21l1.2-6.8-5-4.9 6.9-1z",
  layers: "M12 2 2 7l10 5 10-5z M2 17l10 5 10-5 M2 12l10 5 10-5",
  db: "M4 5c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3z M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5 M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3",
  checkCircle: "M22 11.1V12a10 10 0 1 1-5.9-9.1 M22 4 12 14l-3-3",
  xCircle: "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20z M15 9l-6 6 M9 9l6 6",
  userCheck: "M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2 M9 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8z M16 11l2 2 4-4",
  help: "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20z M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3 M12 17h.01",
  user: "M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2 M12 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8z",
  alert: "M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z M12 9v4 M12 17h.01",
  check: "M20 6 9 17l-5-5",
  x: "M18 6 6 18 M6 6l12 12",
  plus: "M12 5v14 M5 12h14",
  edit: "M12 20h9 M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z",
  refresh: "M21 12a9 9 0 1 1-3-6.7L21 8 M21 3v5h-5",
  undo: "M3 7v6h6 M21 17a9 9 0 0 0-15-6.7L3 13",
  download: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4 M7 10l5 5 5-5 M12 15V3",
  clock: "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20z M12 6v6l4 2",
  cpu: "M9 9h6v6H9z M5 5h14v14H5z M9 2v3 M15 2v3 M9 19v3 M15 19v3 M19 9h3 M19 15h3 M2 9h3 M2 15h3",
  zap: "M13 2 3 14h9l-1 8 10-12h-9z",
  repeat: "M17 1l4 4-4 4 M3 11V9a4 4 0 0 1 4-4h14 M7 23l-4-4 4-4 M21 13v2a4 4 0 0 1-4 4H3",
  tool: "M14.7 6.3a4 4 0 0 0 5 5L22 14l-8 8-2.3-2.3a4 4 0 0 0-5-5L2 10l8-8z",
  eye: "M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z",
  branch: "M6 3v12 M18 9a3 3 0 1 0 0-6 3 3 0 0 0 0 6z M6 21a3 3 0 1 0 0-6 3 3 0 0 0 0 6z M18 9a9 9 0 0 1-9 9",
  code: "M16 18l6-6-6-6 M8 6l-6 6 6 6",
  brain: "M9.5 2A2.5 2.5 0 0 0 7 4.5v.5A3 3 0 0 0 4 8v1a3 3 0 0 0 0 6v1a3 3 0 0 0 3 3v.5A2.5 2.5 0 0 0 9.5 22H12V2z M14.5 2A2.5 2.5 0 0 1 17 4.5v.5a3 3 0 0 1 3 3v1a3 3 0 0 1 0 6v1a3 3 0 0 1-3 3v.5a2.5 2.5 0 0 1-2.5 2.5H12",
  dice: "M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z M8 8h.01 M16 8h.01 M12 12h.01 M8 16h.01 M16 16h.01",
  lock: "M5 11h14v10H5z M8 11V7a4 4 0 0 1 8 0v4",
  chevron: "M9 18l6-6-6-6",
  info: "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20z M12 16v-4 M12 8h.01",
  bulb: "M9 18h6 M10 22h4 M12 2a7 7 0 0 0-4 12.7V16h8v-1.3A7 7 0 0 0 12 2z",
};
function ic(name, cls = "") {
  const d = ICONS[name] || ICONS.info;
  return `<span class="ic ${cls}"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="${d}"/></svg></span>`;
}
function hydrateIcons(root = document) {
  $$("i[data-ic]", root).forEach(el => { el.outerHTML = ic(el.dataset.ic); });
}

/* ------------------------------------------------------------------ small UI helpers */
function toast(msg) {
  $$(".toast").forEach(t => t.remove());
  const t = document.createElement("div");
  t.className = "toast"; t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 4200);
}
function openModal(html) {
  $("#modalBody").innerHTML = html;
  hydrateIcons($("#modalBody"));
  $("#modal").classList.remove("hidden");
}
function closeModal() { $("#modal").classList.add("hidden"); }

const STATUS_CLS = {APPROVED: "ok", APPROVE: "ok", REJECTED: "bad", REJECT: "bad", PENDING_REVIEW: "warn", ESCALATE: "warn", NEEDS_INFO: "info"};
const statusPill = s => `<span class="pill ${STATUS_CLS[s] || "gray"}">${esc(s || "–")}</span>`;
const DECISION_UI = {
  APPROVE: {icon: "checkCircle", label: "APPROVE"}, REJECT: {icon: "xCircle", label: "REJECT"},
  ESCALATE: {icon: "userCheck", label: "ESCALATE TO MANAGER"}, NEEDS_INFO: {icon: "help", label: "NEEDS MORE INFO"},
};

function bar(value, max, cls = "indigo") {
  const pct = max > 0 ? Math.max(0, Math.min(100, value / max * 100)) : 0;
  return `<div class="bar ${cls}"><span data-w="${pct.toFixed(1)}"></span></div>`;
}
/* animate every .bar inside root from 0 to its target width */
function animateBars(root = document) {
  requestAnimationFrame(() => requestAnimationFrame(() =>
    $$(".bar > span[data-w]", root).forEach(s => { s.style.width = s.dataset.w + "%"; })));
}

/* ------------------------------------------------------------------ storage (may be unavailable) */
const store = {
  get(key, fallback) { try { const v = localStorage.getItem(key); return v ? JSON.parse(v) : fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch {} },
};

/* ------------------------------------------------------------------ navigation */
const PAGES = {
  overview: ["Learn", "Overview"], how: ["Learn", "How it works"], concepts: ["Learn", "Concept map"],
  run: ["Run", "Live run"], claims: ["Run", "Claims & review"], rag: ["Labs", "RAG lab"], playground: ["Labs", "LLM playground"],
};
const pageHooks = {};
function showPage(name) {
  if (!PAGES[name]) name = "overview";
  $$(".nav-item").forEach(b => b.classList.toggle("active", b.dataset.page === name));
  $$(".page").forEach(p => p.classList.toggle("active", p.id === `page-${name}`));
  $("#crumb").textContent = PAGES[name][0];
  $("#pageTitle").textContent = PAGES[name][1];
  try { history.replaceState(null, "", "#" + name); } catch {}
  (pageHooks[name] || (() => {}))();
  window.scrollTo({top: 0});
}

/* ------------------------------------------------------------------ LLM status + setup */
async function checkHealth() {
  try {
    const h = await api("/api/health");
    App.health = h;
    const ok = h.llm.configured;
    $("#llmDot").className = "dot " + (ok ? "on" : "off");
    $("#llmName").textContent = ok ? `${h.llm.provider} · ${h.llm.model}` : `No key for ${h.llm.provider}`;
    $("#llmSub").textContent = App.online ? (ok ? "online · click for API keys" : "click to add an API key") : ok ? "click to test connection" : "click to set up";
    $("#appVersion").textContent = `v${h.version} · ${h.policy_clauses} policy clauses`;
    $("#kpiClauses").textContent = h.policy_clauses;
    $("#kpiClaims").textContent = h.claims;
    $("#setupBanner")?.classList.toggle("hidden", ok || $$("#settingsPanel select[data-k='provider']").some(s => s.value));
    document.dispatchEvent(new CustomEvent("health", {detail: h}));
  } catch {
    $("#llmDot").className = "dot off";
    const pages = location.hostname.endsWith("github.io");
    $("#llmName").textContent = pages ? "Online preview" : "Server not reachable";
    $("#llmSub").textContent = pages ? "live agents: run locally (run.bat)" : "is run.bat still open?";
  }
}

function openSetup() {
  if (App.online) return openKeys();
  const h = App.health;
  const rows = (h?.providers || []).map(p => `<tr><td><b>${esc(p.provider)}</b></td><td class="mono small">${esc(p.default_model)}</td>
      <td>${p.configured ? '<span class="pill ok">key found</span>' : '<span class="pill gray">no key</span>'}</td>
      <td class="small">${p.params.join(", ")}</td><td>${p.embeddings ? "yes" : "no"}</td></tr>`).join("");
  openModal(`<div class="card-head"><div><div class="eyebrow">Setup</div><h2 style="margin:0">Connect an LLM (2 minutes)</h2></div>
      <div class="right"><button class="btn ghost sm" onclick="closeModal()">${ic("x")}Close</button></div></div>
    <div class="grid g2">
      <div>
        <ol class="steps">
          <li>Get a free key: <a href="https://aistudio.google.com/apikey" target="_blank" rel="noopener">Google AI Studio (Gemini)</a> or <a href="https://console.groq.com/keys" target="_blank" rel="noopener">Groq</a>.</li>
          <li>Open the <code>.env</code> file in the project folder (<code>run.bat</code> creates it).</li>
          <li>Set <code>LLM_PROVIDER=gemini</code> and <code>GEMINI_API_KEY=your-key</code>.</li>
          <li>Restart: <span class="kbd">Ctrl</span> + <span class="kbd">C</span> in the black window, then <code>run.bat</code> again.</li>
        </ol>
      </div>
      <div class="card flat" style="background:var(--soft)">
        <div class="eyebrow">Connection test</div>
        <p class="small muted">Makes one tiny real LLM call with your key.</p>
        <button class="btn" id="testConnBtn">${ic("zap")}Test connection</button>
        <div id="testConnOut" class="mt-s small"></div>
      </div>
    </div>
    <h4 class="mt">Supported providers</h4>
    <div style="overflow:auto"><table><tr><th>Provider</th><th>Default model</th><th>Status</th><th>Parameters</th><th>Embeddings</th></tr>${rows}</table></div>
    <p class="tiny muted mt-s">If a default model is retired, the app picks an available one automatically. You can choose the provider per run in Run settings.</p>`);
  wireTest({});
}

function wireTest(bodyFn) {
  $("#testConnBtn").onclick = async () => {
    const out = $("#testConnOut");
    out.innerHTML = `<span class="pill gray">testing…</span>`;
    try {
      const r = await api("/api/llm/test", {method: "POST", body: JSON.stringify(typeof bodyFn === "function" ? bodyFn() : bodyFn)});
      out.innerHTML = `<span class="pill ok">${ic("check")} Connected</span> ${esc(r.provider)} / <b>${esc(r.model)}</b> answered in ${fmtMs(r.ms)} using ${r.tokens} tokens.`;
      checkHealth();
    } catch (e) { out.innerHTML = `<div class="banner bad">${ic("alert")}<div>${esc(e.message)}</div></div>`; }
  };
}

/* online version: API keys are typed in the page and stored only in this browser */
function openKeys() {
  const K = Engine.keys, row = (p, label, url) => `<label class="lbl">${label} API key <span class="tiny muted">${esc(K.source(p))}</span></label>
    <div class="row" style="flex-wrap:nowrap"><input type="password" id="key-${p}" placeholder="${K.get(p) ? "•••••••• (set) - paste to replace" : "paste your key"}" autocomplete="off">
    <button class="btn ghost sm" type="button" onclick="const i=$('#key-${p}');i.type=i.type==='password'?'text':'password'">${ic("eye")}</button></div>
    <div class="tiny muted mt-s">Free key: <a href="${url}" target="_blank" rel="noopener">${url.replace("https://", "")}</a></div>`;
  openModal(`<div class="card-head"><div><div class="eyebrow">Online version</div><h2 style="margin:0">API keys</h2>
      <div class="sub">The agents run in your browser and call the LLM directly. Your key is saved only in this browser (never uploaded).</div></div>
      <div class="right"><button class="btn ghost sm" onclick="closeModal()">${ic("x")}Close</button></div></div>
    <div class="grid g2">
      <div>${row("gemini", "Gemini", "https://aistudio.google.com/apikey")}${row("groq", "Groq", "https://console.groq.com/keys")}
        <label class="lbl">Use this provider</label>
        <div class="seg" id="provSeg">${["gemini", "groq"].map(p => `<button data-p="${p}" class="${K.provider() === p ? "on" : ""}">${p === "gemini" ? "Gemini" : "Groq"}</button>`).join("")}</div>
        <div class="row mt"><button class="btn" id="saveKeys">${ic("check")}Save &amp; test</button><button class="btn ghost" id="clearKeys">${ic("x")}Clear my saved keys</button></div>
      </div>
      <div class="card flat" style="background:var(--soft)"><div class="eyebrow">Connection test</div>
        <p class="small muted">One tiny real call with the selected provider.</p>
        <button class="btn ghost" id="testConnBtn">${ic("zap")}Test connection</button><div id="testConnOut" class="mt-s small"></div>
        <div class="banner info mt">${ic("info")}<div class="small">Groq may block direct browser calls; if so, use Gemini here or Groq with <code>run.bat</code> on your PC.
          Dense/hybrid RAG search is available in the local version.</div></div></div>
    </div>`);
  $$("#provSeg button").forEach(b => b.onclick = () => { K.setProvider(b.dataset.p); $$("#provSeg button").forEach(x => x.classList.toggle("on", x === b)); checkHealth(); });
  const saveTyped = () => {      // save whatever was pasted (spaces / quotes removed)
    const upd = {};
    ["gemini", "groq"].forEach(p => { const v = $(`#key-${p}`).value.trim().replace(/^["']|["']$/g, "").trim(); if (v) upd[p] = v; });
    if (Object.keys(upd).length) {
      K.save(upd);
      Object.keys(upd).forEach(p => { const i = $(`#key-${p}`); i.value = ""; i.placeholder = "•••••••• (saved) - paste to replace";
        i.closest("div").previousElementSibling.querySelector(".tiny").textContent = "saved in this browser"; });
      toast("Key saved in this browser");
    }
    return Object.keys(upd).length;
  };
  wireTest(() => { saveTyped(); return {provider: K.provider()}; });
  $("#saveKeys").onclick = () => { if (!saveTyped()) toast("Paste a key in the box first"); checkHealth(); $("#testConnBtn").click(); };
  $("#clearKeys").onclick = () => { K.clear(); toast("Saved keys removed from this browser"); closeModal(); checkHealth(); };
}
