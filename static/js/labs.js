/* =====================================================================
   labs.js - RAG lab + policy library, LLM playground (sampling)
   ===================================================================== */

/* ------------------------------------------------------------------ RAG lab */
const ragLab = {method: "tfidf", top_k: 5, threshold: 0.03, alpha: 0.5};
function rangeControl(id, label, min, max, step, value, help) {
  return `<div class="setting" style="border:0;padding:0"><div class="top"><span class="name">${label}</span><span class="val" id="${id}Val">${value}</span></div>
    <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}"><div class="help">${help}</div></div>`;
}
function renderRagControls() {
  $("#ragControls").innerHTML = `<div class="setting" style="border:0;padding:0"><div class="top"><span class="name">Search method</span></div>
      <div class="seg mt-s" id="ragMethod">${[["tfidf", "Keyword"], ["dense", "Dense"], ["hybrid", "Hybrid"]].map(([v, t]) =>
        `<button data-v="${v}" class="${v === ragLab.method ? "on" : ""}">${t}</button>`).join("")}</div>
      <div class="help">Dense/Hybrid need Gemini, OpenAI or Ollama (embeddings).</div></div>
    ${rangeControl("ragK", "Top-K", 1, 10, 1, ragLab.top_k, "How many clauses to return.")}
    ${rangeControl("ragT", "Threshold", 0, 0.5, 0.01, ragLab.threshold, "Minimum similarity to keep.")}
    ${rangeControl("ragA", "Hybrid α", 0, 1, 0.1, ragLab.alpha, "1 = only dense, 0 = only keyword.")}`;
  $$("#ragMethod button").forEach(b => b.onclick = () => { ragLab.method = b.dataset.v; $$("#ragMethod button").forEach(x => x.classList.toggle("on", x === b)); ragSearch(); });
  [["ragK", "top_k"], ["ragT", "threshold"], ["ragA", "alpha"]].forEach(([id, key]) => {
    $("#" + id).addEventListener("input", e => { ragLab[key] = Number(e.target.value); $(`#${id}Val`).textContent = e.target.value; });
    $("#" + id).addEventListener("change", ragSearch);
  });
}

async function ragSearch() {
  const q = $("#ragQuery").value.trim();
  if (!q) return;
  $("#ragResults").innerHTML = `<div class="skeleton"></div><div class="skeleton" style="width:70%"></div>`;
  let r;
  try {
    r = await api("/api/rag/search", {method: "POST", body: JSON.stringify({query: q, rag: {method: ragLab.method, top_k: ragLab.top_k,
      threshold: ragLab.threshold, alpha: ragLab.alpha}, provider: settings.provider})});
  } catch (e) {
    $("#ragResults").innerHTML = `<div class="banner bad">${ic("alert")}<div>${esc(e.message)}</div></div>`;
    return;
  }
  const x = r.explain;
  const vmax = Math.max(0.01, ...x.vector.map(v => v.weight));
  $("#ragExplain").innerHTML = `
    <div class="lab-step"><div class="n">1</div><div style="flex:1"><b>Tokenize</b> <span class="small muted">lower-case, split into words</span>
      <div class="mt-s">${x.tokens.map((t, i) => `<span class="tok ${x.removed_stop_words.includes(t) ? "stop" : ""}" style="animation-delay:${i * 40}ms">${esc(t)}</span>`).join("")}</div>
      <div class="tiny muted mt-s">Struck-through = stop words removed (they carry no meaning).</div></div></div>
    <div class="lab-step mt"><div class="n">2</div><div style="flex:1"><b>N-grams</b> <span class="small muted">pairs of neighbouring words are features too</span>
      <div class="mt-s">${x.bigrams.map(t => `<span class="tok bi">${esc(t)}</span>`).join("") || '<span class="small muted">(only one word)</span>'}</div></div></div>
    <div class="lab-step mt"><div class="n">3</div><div style="flex:1"><b>TF-IDF vector</b> <span class="small muted">weight of each term (rare, specific words weigh more)</span>
      ${x.vector.map(v => `<div class="vec-row"><span class="t">${esc(v.term)}</span>${bar(v.weight, vmax, "indigo")}<span class="mono">${v.weight}</span></div>`).join("") || '<p class="small muted mt-s">No known words.</p>'}
      ${x.unknown_words.length ? `<div class="mt-s small">Not in the policy vocabulary (weight 0): ${x.unknown_words.map(t => `<span class="tok unk">${esc(t)}</span>`).join("")}</div>` : ""}
      <div class="tiny muted mt-s">Vocabulary size: ${x.vocabulary_size.toLocaleString()} terms. A dense embedding instead uses hundreds of numbers learned from meaning.</div></div></div>`;
  const smax = Math.max(0.01, ...r.hits.map(h => h.score));
  $("#ragResults").innerHTML = `<p class="small muted">${r.hits.length} of ${r.total_chunks} clauses returned in ${fmtMs(r.ms)} · method <b>${ragLab.method}</b>
      ${r.embedding_calls ? `· ${r.embedding_calls} embedding call(s)` : ""}</p>` +
    (r.hits.map((h, i) => `<div class="clause"><div class="c-head"><b>#${i + 1}</b><span class="c-id">${esc(h.clause_id)}</span><b>${esc(h.title)}</b>
      <span class="tiny muted">${esc(h.document)}</span></div>
      <div class="row mt-s" style="gap:16px"><div class="score-row"><span class="s-lbl">score</span>${bar(h.score, smax, "policy")}<span class="s-val">${h.score}</span></div>
      <div class="score-row"><span class="s-lbl">keyword</span>${bar(h.keyword_score, 1, "indigo")}<span class="s-val">${h.keyword_score}</span></div>
      ${h.dense_score !== undefined ? `<div class="score-row"><span class="s-lbl">dense</span>${bar(h.dense_score, 1, "dense")}<span class="s-val">${h.dense_score}</span></div>` : ""}</div>
      <div class="c-text">${esc(h.text)}</div></div>`).join("") || `<p class="muted">No clause is above the threshold. Lower it or use other words.</p>`);
  animateBars($("#page-rag"));
}

/* policy library */
let policyDocs = [], activeDoc = 0;
function mdToHtml(md) {
  return md.split("\n").map(l => l.startsWith("## ") ? `<h2>${esc(l.slice(3))}</h2>` : l.startsWith("# ") ? `<h1>${esc(l.slice(2))}</h1>`
    : l.startsWith("- ") ? `<ul><li>${esc(l.slice(2))}</li></ul>` : l.trim() ? `<p>${esc(l)}</p>` : "").join("").replace(/<\/ul><ul>/g, "");
}
async function loadPolicies() {
  try { policyDocs = await api("/api/policies"); } catch (e) { toast(e.message); return; }
  $("#docList").innerHTML = policyDocs.map((d, i) => {
    const title = (d.content.match(/^# (.+)$/m) || [, d.file])[1];
    return `<button class="doc-btn ${i === activeDoc ? "active" : ""}" data-doc="${i}">${ic("file")}<div><div class="t">${esc(title)}</div>
      <div class="f">${esc(d.file)} · ${d.clauses.length} clauses</div></div></button>`;
  }).join("");
  $$("#docList .doc-btn").forEach(b => b.onclick = () => showDoc(+b.dataset.doc));
  showDoc(Math.min(activeDoc, policyDocs.length - 1));
}
function showDoc(i) {
  activeDoc = i; closePolicyEditor();
  $$("#docList .doc-btn").forEach((b, j) => b.classList.toggle("active", i === j));
  const d = policyDocs[i]; if (!d) return;
  $("#docView").innerHTML = `<div class="row"><span class="small muted">Chunks in the vector store:</span>${d.clauses.map(c => `<span class="pill info">${esc(c.clause_id)}</span>`).join("")}
    <button class="btn ghost sm" style="margin-left:auto" id="editDoc">${ic("edit")}Edit</button></div>${mdToHtml(d.content)}`;
  $("#editDoc").onclick = () => openPolicyEditor(i);
}
const POLICY_TEMPLATE = `# Mobile and Internet Policy

## MOB-1: Mobile bill
Employees in sales and support roles can claim their mobile bill up to ₹1,000 per month with the bill attached.

## MOB-2: Home internet
Employees working from home at least 3 days a week can claim internet up to ₹800 per month.
`;
function openPolicyEditor(i) {
  $("#docView").classList.add("hidden"); $("#policyEditor").classList.remove("hidden"); $("#polMsg").innerHTML = "";
  $("#polFile").value = i === undefined ? "06_mobile_internet_policy" : policyDocs[i].file.replace(/\.md$/, "");
  $("#polContent").value = i === undefined ? POLICY_TEMPLATE : policyDocs[i].content;
}
function closePolicyEditor() { $("#policyEditor").classList.add("hidden"); $("#docView").classList.remove("hidden"); }
async function savePolicy() {
  try {
    const r = await api("/api/policies", {method: "POST", body: JSON.stringify({file: $("#polFile").value, content: $("#polContent").value})});
    policyDocs = await api("/api/policies");
    activeDoc = Math.max(0, policyDocs.findIndex(d => d.file === r.file));
    await loadPolicies(); checkHealth();
    toast(`Saved ${r.file}: ${r.clauses.join(", ")} indexed (${r.total_clauses} clauses in total)`);
  } catch (e) { $("#polMsg").innerHTML = `<div class="banner bad">${ic("alert")}<div>${esc(e.message)}</div></div>`; }
}

/* ------------------------------------------------------------------ LLM playground */
const pg = {temperature: 0.7, top_p: 1, top_k: 0, max_tokens: 1024, n: 3};
const NEXT_WORDS = [["approved", 3.2], ["rejected", 1.9], ["escalated", 1.6], ["submitted", 1.2], ["received", 1.0],
  ["paid", 0.6], ["delayed", 0.2], ["lost", -0.8], ["eaten", -2.2]];

function distribution() {
  const T = pg.temperature;
  let probs;
  if (T === 0) probs = NEXT_WORDS.map((w, i) => i === 0 ? 1 : 0);           // greedy: always the top word
  else {
    const ex = NEXT_WORDS.map(([, l]) => Math.exp(l / T)), sum = ex.reduce((a, b) => a + b, 0);
    probs = ex.map(e => e / sum);
  }
  const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const keep = new Set();
  let cum = 0;
  for (const [rank, [p, i]] of order.entries()) {
    if (pg.top_k && rank >= pg.top_k) break;
    if (pg.top_p < 1 && cum >= pg.top_p) break;
    keep.add(i); cum += p;
  }
  const kept = probs.map((p, i) => keep.has(i) ? p : 0), ksum = kept.reduce((a, b) => a + b, 0) || 1;
  return NEXT_WORDS.map(([w], i) => ({word: w, raw: probs[i], final: kept[i] / ksum, kept: keep.has(i)}));
}
function renderProbs(pick) {
  const d = distribution();
  $("#probBars").innerHTML = d.map(r => `<div class="prob-row ${r.kept ? "" : "cut"} ${r.word === pick ? "pick" : ""}"><span class="w">${r.word}</span>
    <div class="bar"><span style="width:${(r.final * 100).toFixed(1)}%"></span></div><span class="mono">${(r.final * 100).toFixed(1)}%</span></div>`).join("") +
    `<p class="tiny muted mt-s">${d.filter(r => r.kept).length} of ${d.length} words can be chosen. ${pg.temperature === 0 ? "Temperature 0 = greedy: always the most likely word." : ""}</p>`;
}
function sampleWord() {
  const d = distribution().filter(r => r.kept);
  let x = Math.random(), pick = d[0].word;
  for (const r of d) { if ((x -= r.final) <= 0) { pick = r.word; break; } }
  renderProbs(pick);
  $("#sampleOut").innerHTML = `→ "Your expense claim has been <b>${pick}</b>"`;
}
function renderPlayControls() {
  $("#playControls").innerHTML = [
    ["pgT", "temperature", "Temperature", 0, 2, 0.1, "Divides the scores before softmax: low = sharper, high = flatter (more random)."],
    ["pgP", "top_p", "Top-P (nucleus)", 0.05, 1, 0.05, "Keep the most likely words until their total reaches P (1 = off)."],
    ["pgK", "top_k", "Top-K", 0, 9, 1, "Keep only the K most likely words (0 = off). The real API allows up to 100."],
    ["pgM", "max_tokens", "Max tokens (real LLM only)", 16, 2048, 16, "Longest reply allowed. Try 16 to see the answer cut off."],
  ].map(([id, key, label, min, max, step, help]) => `<div class="setting"><div class="top"><span class="name">${label}</span><span class="val" id="${id}Val">${pgFmt(key)}</span></div>
      <input type="range" id="${id}" data-key="${key}" min="${min}" max="${max}" step="${step}" value="${pg[key]}"><div class="help">${help}</div></div>`).join("");
  $$("#playControls input[type=range]").forEach(el => el.addEventListener("input", () => {
    pg[el.dataset.key] = Number(el.value); $(`#${el.id}Val`).textContent = pgFmt(el.dataset.key); renderProbs(); $("#sampleOut").textContent = "";
  }));
}
const pgFmt = k => k === "top_k" && !pg.top_k ? "off" : k === "top_p" && pg.top_p >= 1 ? "off" : String(pg[k]);

const PG_EXAMPLES = [
  ["Employee message", "Write a short, friendly message telling an employee that their ₹14,500 client dinner claim needs manager approval."],
  ["Policy slogan", "Invent a catchy one-line slogan for our company's new expense policy."],
  ["Classify", "Classify this expense into one word (travel, meals, lodging, software, other): 'Ola cab from airport to hotel ₹820'."],
];
async function runPlayground() {
  const btn = $("#pgRun"); btn.disabled = true; btn.innerHTML = `${ic("refresh")}Running…`;
  $("#pgError").innerHTML = ""; $("#pgSummary").textContent = "";
  $("#pgOut").innerHTML = Array.from({length: pg.n}, () => `<div class="out-card"><div class="skeleton"></div><div class="skeleton" style="width:60%"></div></div>`).join("");
  try {
    const r = await api("/api/playground", {method: "POST", body: JSON.stringify({prompt: $("#pgPrompt").value, system: $("#pgSystem").value, n: pg.n,
      provider: settings.provider, gen: {temperature: pg.temperature, top_p: pg.top_p, top_k: pg.top_k, max_tokens: pg.max_tokens}})});
    $("#pgOut").innerHTML = r.outputs.map((o, i) => `<div class="out-card" style="animation-delay:${i * 120}ms"><div class="o-head"><span class="pill brand">Run ${i + 1}</span>
      <span class="tiny muted">${fmtMs(o.ms)} · ${o.tokens_in} in / ${o.tokens_out} out</span>${o.truncated ? '<span class="pill warn">cut off by max tokens</span>' : ""}</div>
      <div class="o-text">${esc(o.text)}</div></div>`).join("");
    $("#pgSummary").innerHTML = `<b>${r.distinct} different answer(s)</b> out of ${r.outputs.length} at temperature ${pg.temperature} · ${esc(r.model)}
      ${r.params_sent.length ? `<br>${r.params_sent.map(esc).join("<br>")}` : ""}`;
  } catch (e) {
    $("#pgOut").innerHTML = "";
    $("#pgError").innerHTML = `<div class="error-box">${ic("alert")}<div>${esc(e.message)}</div></div>`;
  } finally { btn.disabled = false; btn.innerHTML = `${ic("play")}Run`; }
}

function initLabs() {
  renderRagControls();
  $("#ragSearchBtn").onclick = ragSearch;
  $("#ragQuery").addEventListener("keydown", e => { if (e.key === "Enter") ragSearch(); });
  $("#ragExamples").innerHTML = ["dinner with clients and wine", "hotel in Pune for 3 nights", "taxi to the airport", "gym membership",
    "new laptop for work", "online course certificate"].map(q => `<button class="chip" data-q="${esc(q)}">${esc(q)}</button>`).join("");
  $$("#ragExamples .chip").forEach(b => b.onclick = () => { $("#ragQuery").value = b.dataset.q; ragSearch(); });
  $("#newPolicyBtn").onclick = () => openPolicyEditor();
  $("#savePolicy").onclick = savePolicy;
  $("#cancelPolicy").onclick = closePolicyEditor;

  renderPlayControls(); renderProbs();
  $("#sampleOnce").onclick = sampleWord;
  $$("[data-preset]").forEach(b => b.onclick = () => {
    const [t, p, k] = b.dataset.preset.split(",").map(Number);
    Object.assign(pg, {temperature: t, top_p: p, top_k: k}); renderPlayControls(); renderProbs(); $("#sampleOut").textContent = "";
  });
  $("#pgExamples").innerHTML = PG_EXAMPLES.map(([l], i) => `<button class="chip" data-pg="${i}">${esc(l)}</button>`).join("");
  $$("#pgExamples .chip").forEach(b => b.onclick = () => { $("#pgPrompt").value = PG_EXAMPLES[+b.dataset.pg][1]; });
  $$("#pgN button").forEach(b => b.onclick = () => { pg.n = +b.textContent; $$("#pgN button").forEach(x => x.classList.toggle("on", x === b)); });
  $("#pgRun").onclick = runPlayground;
}
pageHooks.rag = () => { if (!policyDocs.length) loadPolicies(); };
