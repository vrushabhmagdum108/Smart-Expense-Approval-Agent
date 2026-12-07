/* =====================================================================
   learn.js - Overview, How it works (animated flow), Concept map
   ===================================================================== */
function renderTeam() {
  $("#teamCards").innerHTML = ["guard", "intake", "policy", "fraud", "decision", "judge"].map(k => {
    const n = NODES[k];
    return `<div class="member" style="border-top-color:${n.color}"><div class="m-ic" style="background:${n.color}">${ic(n.icon)}</div>
      <h4>${esc(n.title)}</h4><p><i>"${esc(n.analogy)}"</i></p><p class="mt-s"><b>Uses:</b> ${esc(n.uses)}</p></div>`;
  }).join("");
}

function explainNode(key) {
  const n = NODES[key];
  $$("#howFlow .node").forEach(e => e.classList.toggle("selected", e.id === `how-${key}`));
  $("#howExplain").innerHTML = `<h3 class="row"><span class="n-ic" style="width:32px;height:32px;border-radius:9px;display:grid;place-items:center;color:#fff;background:${n.color || "#94a3b8"}">${ic(n.icon)}</span>
      ${esc(n.title)}${n.syllabus ? `<span class="pill brand">syllabus ${esc(n.syllabus)}</span>` : ""}</h3>
    <p>${esc(n.what)}</p>
    <div class="kv"><b>Input</b><span>${esc(n.input)}</span><b>Output</b><span>${esc(n.output)}</span>
      ${n.uses ? `<b>Uses</b><span>${esc(n.uses)}</span>` : ""}${n.analogy ? `<b>Real-life twin</b><span>${esc(n.analogy)}</span>` : ""}</div>`;
}

const PLAY = [
  {n: {claim: "done"}, e: [["claim", "guard", "active"]], f: "claim", say: "An employee types an expense in plain words."},
  {n: {guard: "running"}, f: "guard", say: "Input guard masks personal data and looks for prompt injection (no LLM)."},
  {n: {guard: "done"}, e: [["claim", "guard", "done"], ["guard", "intake", "active"]], f: "guard", say: "Safe text goes to the Intake agent."},
  {n: {intake: "running"}, f: "intake", say: "Intake agent (LLM) extracts amount, vendor, date and category as JSON."},
  {n: {intake: "done"}, e: [["guard", "intake", "done"], ["intake", "policy", "active"], ["intake", "fraud", "active"]], f: "intake",
    say: "Conditional edge: the amount is present, so the claim goes to Policy AND Fraud in parallel."},
  {n: {policy: "running", fraud: "running"}, e: [["policydb", "policy", "active"], ["historydb", "fraud", "active"]], f: "policy",
    say: "Policy agent retrieves clauses (RAG) while the Fraud agent checks the history (workflow or ReAct)."},
  {n: {policy: "done", fraud: "done"}, e: [["intake", "policy", "done"], ["intake", "fraud", "done"], ["policydb", "policy", "done"],
    ["historydb", "fraud", "done"], ["policy", "decision", "active"], ["fraud", "decision", "active"]], f: "fraud",
    say: "Both results (with clause IDs and a risk score) are merged into the shared state."},
  {n: {decision: "running"}, f: "decision", say: "Decision agent drafts, optionally reflects, then guardrails double-check it."},
  {n: {decision: "done"}, e: [["policy", "decision", "done"], ["fraud", "decision", "done"], ["decision", "judge", "active"]], f: "judge",
    say: "Optional: a Judge LLM grades the decision (LLM-as-a-judge)."},
  {n: {judge: "done", result: "done"}, e: [["decision", "judge", "done"], ["judge", "result", "done"]], f: "result",
    say: "Saved with all checkpoints. Risky claims wait for a human manager."},
];
let playing = false;
async function playFlow() {
  if (playing) return;
  playing = true;
  const btn = $("#playBtn"); btn.disabled = true;
  resetFlow("how");
  for (const step of PLAY) {
    Object.entries(step.n).forEach(([k, s]) => setNode("how", k, s));
    (step.e || []).forEach(([f, t, s]) => setEdge("how", f, t, s));
    $("#howCaption").textContent = step.say;
    explainNode(step.f);
    await sleep(2200);
  }
  playing = false; btn.disabled = false; btn.innerHTML = `${ic("refresh")}Play again`;
}

/* ------------------------------------------------------------------ concept map */
const CONCEPTS = [
  ["Module 2 · Text to numbers", [
    ["3", "Tokenization", "RAG lab: the query is split into tokens", "rag"],
    ["13", "N-grams", "RAG lab: bigrams of the query; TF-IDF uses 1-2 grams", "rag"],
    ["15", "TF-IDF", "RAG lab: the query vector with term weights (Keyword search)", "rag"],
    ["20", "Cosine similarity", "RAG lab + Policy card: every clause has a similarity score", "rag"],
  ]],
  ["Module 5 · Transformers & LLMs", [
    ["51", "Token counting & cost", "Every agent card: tokens in/out; run summary totals", "run"],
    ["54", "Temperature, Top-K, Top-P, context", "LLM playground (sampling visualiser) + Run settings sliders", "playground"],
    ["55", "Max tokens, stop sequences", "Run settings / playground: small Max tokens cuts the answer", "playground"],
    ["59", "Open-source & local LLMs (Ollama)", "Run settings: Provider = Ollama", "run"],
  ]],
  ["Module 6 · Working with LLMs", [
    ["62-64", "Choosing a model, LLM APIs", "Run settings: switch Gemini / Groq / OpenAI / Claude / Ollama", "run"],
    ["65", "Zero-shot, Few-shot, Chain-of-Thought", "Run settings: Prompting technique; see the Prompt tab", "run"],
    ["66", "Prompt chaining", "The whole pipeline: each agent's output feeds the next", "how"],
    ["67", "Context engineering", "Prompt tab: only the needed facts + retrieved clauses are sent", "run"],
    ["68", "Structured output (JSON)", "Every agent answers JSON; Raw JSON tab; self-repair of broken JSON", "run"],
    ["69", "Tool calling", "Fraud agent in ReAct mode calls tools", "run"],
    ["70", "Hallucination & guardrails", "Citation check + Decision guardrails", "run"],
    ["71", "Prompt injection", "Example 'Prompt injection' + Input guard", "run"],
    ["72", "PII masking", "Example 'PII inside' + Input guard card", "run"],
    ["74", "LLM-as-a-Judge", "Run settings: LLM-as-a-judge", "run"],
    ["75", "Caching & cost optimisation", "Run settings: Response caching (run twice)", "run"],
  ]],
  ["Module 8 · RAG", [
    ["80", "Embeddings & vector stores", "RAG lab: Dense method (embeddings)", "rag"],
    ["82", "Document loading & chunking", "Policy library: one chunk per clause", "rag"],
    ["85-87", "Semantic search & RAG pipeline", "Policy agent card: retrieval → augment → generate → verify", "run"],
    ["88", "Hybrid search, re-ranking, query rewriting", "Run settings / RAG lab: Hybrid, LLM re-ranking, Query rewriting", "rag"],
  ]],
  ["Module 11 · Agentic AI + LangGraph track", [
    ["107", "Agents and ReAct", "Fraud agent → ReAct: Thought → Action → Observation", "run"],
    ["108", "Workflows vs agents", "Fraud agent: Workflow vs ReAct switch", "run"],
    ["109", "Tool-calling loop & max steps", "ReAct max steps slider (fallback when exceeded)", "run"],
    ["110, 112", "Agent memory", "Past-claims database = long-term memory of the Fraud agent", "claims"],
    ["111", "Reflection / self-critique", "Run settings: Reflection", "run"],
    ["113-114", "Multi-agent system, supervisor", "The orchestrator coordinating 4 specialist agents", "how"],
    ["LG", "State management & reducers", "State card: one shared state updated by each node", "run"],
    ["LG", "Sequential / parallel / conditional workflows", "Run settings: Parallel + Conditional routing", "run"],
    ["LG", "Persistence & time travel", "State card: click any checkpoint version", "run"],
    ["LG", "Human-in-the-loop", "Claims & review: approve / reject escalated claims", "claims"],
    ["LG", "Error handling & retries", "Automatic retries, model fallback, ReAct fallback", "how"],
    ["122-123", "Agent evaluation & red-teaming", "Judge scores + injection example", "run"],
  ]],
  ["Module 12 · Deployment", [
    ["124", "FastAPI for GenAI", "app/main.py: the web API", "how"],
    ["126", "Streaming responses", "Live run: agents appear one by one (Server-Sent Events)", "run"],
    ["130, 134", "Logging & observability", "LLM calls tab per agent + data/app.log", "run"],
  ]],
];
function renderConcepts(filter = "") {
  const f = filter.toLowerCase();
  $("#conceptMap").innerHTML = CONCEPTS.map(([module, rows]) => {
    const shown = rows.filter(r => !f || r.join(" ").toLowerCase().includes(f));
    if (!shown.length) return "";
    return `<div class="module-title"><h3>${esc(module)}</h3><span class="pill gray">${shown.length}</span></div>
      <table><tr><th style="width:90px">Topic</th><th>Concept</th><th>Where to see it</th><th></th></tr>${shown.map(([num, topic, where, page]) =>
        `<tr><td><span class="topic-num">${esc(num)}</span></td><td><b>${esc(topic)}</b></td><td class="small">${esc(where)}</td>
         <td class="num"><button class="btn ghost sm" data-goto="${page}">Open ${ic("chevron")}</button></td></tr>`).join("")}</table>`;
  }).join("") || `<p class="muted">No topic matches "${esc(filter)}".</p>`;
}

function initLearn() {
  renderTeam();
  buildFlow($("#howFlow"), "how", {onClick: explainNode});
  explainNode("intake");
  $("#playBtn").onclick = playFlow;
  renderConcepts();
  $("#conceptSearch").addEventListener("input", e => renderConcepts(e.target.value));
}
pageHooks.how = () => requestAnimationFrame(() => drawEdges("how"));
