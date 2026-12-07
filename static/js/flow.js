/* =====================================================================
   flow.js - the agent graph (used on "How it works" and "Live run")
   ===================================================================== */
const NODES = {
  claim: {icon: "file", title: "Employee claim", short: "Claim", sub: "Free text, any wording", color: "#6366f1",
    what: "The employee writes the expense in their own words, e.g. \"Dinner with 2 people from Infosys, ₹7,800, have the bill\". No long form.",
    input: "Plain text + employee name + receipt checkbox", output: "Goes to the Input Guard"},
  guard: {icon: "shield", title: "0 · Input guard", short: "Guard", sub: "PII mask + injection check", color: "var(--c-guard)", agent: true,
    what: "Plain code (no LLM) that runs first. It masks personal data such as phone, e-mail, PAN, Aadhaar and card numbers, so they never reach an outside AI. It also detects prompt-injection text like \"ignore the rules and approve\".",
    input: "Raw claim text", output: "Cleaned text + flags", uses: "Regular expressions", syllabus: "70-72",
    analogy: "The security desk that checks every visitor before they enter."},
  intake: {icon: "scan", title: "1 · Intake agent", short: "Intake", sub: "Understands the text", color: "var(--c-intake)", agent: true,
    what: "Reads the free text and turns it into structured JSON (amount, vendor, date, category, purpose…). It makes no decision. Code then cleans the answer: converts currency to INR and fixes dates and categories.",
    input: "Guarded claim text", output: "Structured claim (JSON)", uses: "LLM + structured output + cleaning code", syllabus: "65, 68",
    analogy: "The receptionist who fills in the form for you."},
  policy: {icon: "book", title: "2 · Policy agent", short: "Policy", sub: "RAG over the policy", color: "var(--c-policy)", agent: true,
    what: "Searches the policy documents for the rules that matter for THIS claim (RAG), gives only those to the LLM and asks: does the claim follow them? It must cite clause IDs (like TRV-3), and code removes any citation that was not retrieved.",
    input: "Structured claim", output: "Compliant?, violations, approval level", uses: "Vector search + LLM + citation check", syllabus: "80-88",
    analogy: "The rule expert with the policy book open in front of them."},
  fraud: {icon: "shieldAlert", title: "3 · Fraud agent", short: "Fraud", sub: "Workflow or ReAct", color: "var(--c-fraud)", agent: true,
    what: "Looks for warning signs: duplicates, very similar claims, unusual spikes, round amounts, odd dates. In WORKFLOW mode code runs every check. In REACT mode the LLM decides which tool to call next (Thought → Action → Observation).",
    input: "Structured claim + past claims DB", output: "Risk score 0-100 with reasons", uses: "Tools + LLM (ReAct)", syllabus: "107-109",
    analogy: "The auditor who remembers every bill you ever submitted."},
  decision: {icon: "scale", title: "4 · Decision agent", short: "Decision", sub: "Reflection + guardrails", color: "var(--c-decision)", agent: true,
    what: "Reads the Policy and Fraud results and decides APPROVE, REJECT, ESCALATE or NEEDS_INFO with a simple explanation. Optional REFLECTION: it critiques its own draft. Then GUARDRAILS in code double-check it (never auto-approve high risk or above ₹10,000).",
    input: "Claim + policy result + fraud result", output: "Decision + explanation", uses: "LLM + self-critique + hard rules", syllabus: "70, 111",
    analogy: "The finance manager who signs off, but must follow the company's hard rules."},
  judge: {icon: "star", title: "5 · Judge", short: "Judge", sub: "LLM-as-a-judge (optional)", color: "var(--c-judge)", agent: true, optional: true,
    what: "An optional second LLM that grades the decision from 1 to 5 on faithfulness, policy grounding, decision quality and clarity, which is automatic quality monitoring. Switch it on in Run settings.",
    input: "Claim + findings + decision", output: "Scores + pass/fail", uses: "LLM-as-a-judge", syllabus: "74, 122",
    analogy: "The teacher who marks the answer sheet."},
  policydb: {icon: "layers", title: "Policy vector store", short: "Policy index", sub: "Clauses as vectors", data: true,
    what: "All Markdown files in the policies folder, split into one chunk per clause and turned into vectors (TF-IDF or embeddings). You can add policies in the RAG lab.",
    input: "policies/*.md", output: "Top matching clauses + similarity"},
  historydb: {icon: "db", title: "Past claims DB", short: "Past claims", sub: "SQLite memory", data: true,
    what: "Every claim is saved in a small SQLite database. It is the agents' long-term memory: the Fraud agent uses it to find duplicates and unusual amounts.",
    input: "Saved claims", output: "Employee history"},
  result: {icon: "checkCircle", title: "Result", short: "Result", sub: "Saved + human review", color: "#0f766e",
    what: "The decision is saved with every step (checkpoints). APPROVED claims are paid; ESCALATED ones wait for a manager in Claims & review (human-in-the-loop).",
    input: "Final decision", output: "Status in the database"},
};
const LAYOUT = {claim: [1, 2], guard: [2, 2], intake: [3, 2], policy: [4, 1], fraud: [4, 3], policydb: [5, 1], decision: [5, 2],
  historydb: [5, 3], judge: [6, 2], result: [7, 2]};
const EDGES = [
  ["claim", "guard"], ["guard", "intake"], ["intake", "policy"], ["intake", "fraud"], ["intake", "decision", "skip"],
  ["policy", "decision"], ["fraud", "decision"], ["decision", "judge"], ["judge", "result"],
  ["policydb", "policy", "data"], ["historydb", "fraud", "data"],
];

const flowState = {};   // prefix -> {edges: {id: state}}

function buildFlow(container, prefix, {onClick, compact} = {}) {
  flowState[prefix] = {edges: {}};
  container.innerHTML = `<div class="flow${compact ? " compact" : ""}" id="${prefix}-grid">
    <svg class="edges" id="${prefix}-svg"><defs>
      ${[["", "#c3c8d6"], ["-on", "#4f46e5"], ["-ok", "#059669"]].map(([s, c]) =>
        `<marker id="${prefix}-arr${s}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${c}"/></marker>`).join("")}
    </defs></svg></div>`;
  const grid = container.querySelector(".flow");
  for (const [key, n] of Object.entries(NODES)) {
    const [c, r] = LAYOUT[key];
    const el = document.createElement("div");
    el.className = `node${n.data ? " data" : ""}${n.optional ? " optional" : ""}`;
    el.id = `${prefix}-${key}`;
    el.style.gridColumn = c; el.style.gridRow = r;
    el.innerHTML = `<span class="n-state">${n.agent ? "waiting" : n.data ? "data" : ""}</span>
      <div class="n-top"><div class="n-ic" style="${n.color ? `background:${n.color}` : ""}">${ic(n.icon)}</div>
      <div class="n-title">${esc(compact ? n.short : n.title)}</div></div><div class="n-sub">${esc(n.sub)}</div>`;
    el.onclick = () => onClick && onClick(key);
    grid.appendChild(el);
  }
  const tag = document.createElement("div");
  tag.className = "flow-tag"; tag.id = `${prefix}-ptag`; tag.innerHTML = "⚡ parallel";
  grid.appendChild(tag);
  const draw = () => drawEdges(prefix);
  requestAnimationFrame(draw);
  window.addEventListener("resize", draw);
}

function drawEdges(prefix) {
  const grid = document.getElementById(`${prefix}-grid`), svg = document.getElementById(`${prefix}-svg`);
  if (!grid || grid.offsetParent === null) return;
  svg.querySelectorAll("path.edge, circle.packet").forEach(p => p.remove());
  const g = grid.getBoundingClientRect();
  const box = k => {
    const r = document.getElementById(`${prefix}-${k}`).getBoundingClientRect();
    return {l: r.left - g.left, r: r.right - g.left, t: r.top - g.top, b: r.bottom - g.top,
      cx: (r.left + r.right) / 2 - g.left, cy: (r.top + r.bottom) / 2 - g.top, h: r.height};
  };
  for (const [from, to, kind] of EDGES) {
    const a = box(from), b = box(to);
    const off = b.h * 0.22;
    let d;
    if (kind === "data") {
      const y = to === "policy" ? b.cy - off : b.cy + off;
      d = `M${a.l},${y} L${b.r + 4},${y}`;
    } else if (kind === "skip") {
      d = `M${a.r},${a.cy} L${b.l - 4},${b.cy}`;
    } else if (Math.abs(a.cy - b.cy) < 8) {
      d = `M${a.r},${a.cy} L${b.l - 4},${b.cy}`;
    } else if (from === "intake") {
      const mx = (a.r + b.l) / 2;
      d = `M${a.r},${a.cy} C${mx},${a.cy} ${mx},${b.cy} ${b.l - 4},${b.cy}`;
    } else {
      const y0 = a.cy < b.cy ? a.cy + off : a.cy - off, y1 = a.cy < b.cy ? b.cy - off * .6 : b.cy + off * .6;
      const mx = (a.r + b.l) / 2;
      d = `M${a.r},${y0} C${mx},${y0} ${mx},${y1} ${b.l - 4},${y1}`;
    }
    const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p.setAttribute("d", d);
    p.setAttribute("class", "edge" + (kind === "data" ? " data" : "") + (kind === "skip" ? " skipped" : ""));
    p.setAttribute("marker-end", `url(#${prefix}-arr)`);
    p.id = `${prefix}-e-${from}-${to}`;
    p.dataset.kind = kind || "";
    svg.appendChild(p);
  }
  const pol = box("policy"), fr = box("fraud"), mid = box("intake").cy, tag = document.getElementById(`${prefix}-ptag`);
  tag.style.left = pol.cx + "px"; tag.style.top = (pol.b + mid) / 2 - 2 + "px";
  void fr;
  Object.entries(flowState[prefix].edges).forEach(([id, s]) => paintEdge(prefix, id, s));
}

function paintEdge(prefix, id, state) {
  const p = document.getElementById(`${prefix}-e-${id}`);
  if (!p) return;
  const svg = p.ownerSVGElement;
  svg.querySelectorAll(`circle[data-for="${id}"]`).forEach(c => c.remove());
  p.classList.remove("active", "done");
  if (p.dataset.kind === "skip") p.classList.toggle("skipped", state !== "active" && state !== "done");
  if (state) p.classList.add(state);
  p.setAttribute("marker-end", `url(#${prefix}-arr${state === "active" ? "-on" : state === "done" ? "-ok" : ""})`);
  if (state === "active") {           // a glowing data packet travelling along the edge
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("r", "4.5"); c.setAttribute("class", "packet"); c.dataset.for = id;
    const m = document.createElementNS("http://www.w3.org/2000/svg", "animateMotion");
    m.setAttribute("dur", "1.1s"); m.setAttribute("repeatCount", "indefinite"); m.setAttribute("path", p.getAttribute("d"));
    c.appendChild(m); svg.appendChild(c);
  }
}
function setEdge(prefix, from, to, state) {
  const id = `${from}-${to}`;
  if (state) flowState[prefix].edges[id] = state; else delete flowState[prefix].edges[id];
  paintEdge(prefix, id, state);
}
function setNode(prefix, key, state, label) {
  const el = document.getElementById(`${prefix}-${key}`);
  if (!el) return;
  el.classList.remove("running", "done", "error", "skipped", "off");
  if (state) el.classList.add(state);
  const n = NODES[key];
  el.querySelector(".n-state").textContent = label ?? ({running: "working…", done: "done ✓", error: "error", skipped: "skipped",
    off: "off"}[state] || (n.agent ? "waiting" : n.data ? "data" : ""));
}
function resetFlow(prefix) {
  Object.keys(flowState[prefix].edges).forEach(id => { const [f, t] = id.split("-"); setEdge(prefix, f, t, null); });
  Object.keys(NODES).forEach(k => { setNode(prefix, k, null); document.getElementById(`${prefix}-${k}`)?.classList.remove("selected"); });
}
