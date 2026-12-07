/* =====================================================================
   cards.js - one result card per agent (Live run + claim details)
   Every card has tabs: Result | Prompt sent | LLM calls | Raw JSON
   ===================================================================== */
const AGENT_ORDER = ["guard", "intake", "policy", "fraud", "decision", "judge"];

function pendingCard(agent) {
  const n = NODES[agent];
  return `<div class="card agent-card pending" id="slot-${agent}" style="border-left-color:${n.color}">
    <div class="a-head"><div class="a-ic" style="background:${n.color}">${ic(n.icon)}</div>
      <div><div class="a-title">${esc(n.title)}</div><div class="a-sub">${esc(n.sub)}</div></div>
      <div class="meta"><span class="pill gray" data-role="state">waiting</span></div></div>
    <div class="skeleton" style="width:78%"></div><div class="skeleton" style="width:52%"></div></div>`;
}

function skippedCard(agent, reason) {
  const n = NODES[agent];
  return `<div class="card agent-card pending" id="slot-${agent}" style="border-left-color:${n.color}">
    <div class="a-head"><div class="a-ic" style="background:${n.color}">${ic(n.icon)}</div>
      <div><div class="a-title">${esc(n.title)}</div><div class="a-sub">${esc(reason)}</div></div>
      <div class="meta"><span class="pill gray">${ic("branch")} skipped</span></div></div></div>`;
}

function metaPills(trace) {
  if (!trace) return "";
  const tokens = (trace.tokens_in || 0) + (trace.tokens_out || 0);
  return `<span class="pill outline" title="time">${ic("clock")}${fmtMs(trace.ms || 0)}</span>
    <span class="pill outline" title="LLM calls">${ic("cpu")}${trace.calls || 0} call${trace.calls === 1 ? "" : "s"}</span>
    <span class="pill outline" title="tokens in + out">${tokens.toLocaleString()} tok</span>
    ${trace.cached ? `<span class="pill ok" title="answered from cache">${ic("zap")}${trace.cached} cached</span>` : ""}`;
}

function renderAgentCard(agent, out, trace) {
  const n = NODES[agent];
  const body = ({guard: guardBody, intake: intakeBody, policy: policyBody, fraud: fraudBody, decision: decisionBody, judge: judgeBody}[agent])(out);
  const calls = (trace?.llm_calls || []);
  const callRows = calls.length ? `<table><tr><th>#</th><th>Kind</th><th>Model</th><th class="num">Time</th><th class="num">Tokens in</th>
      <th class="num">Tokens out</th><th>Notes</th></tr>${calls.map((c, i) => `<tr><td>${i + 1}</td><td>${esc(c.kind || "chat")}</td>
      <td class="mono small">${esc(c.model)}</td><td class="num">${fmtMs(c.ms)}</td><td class="num">${c.tokens_in}</td><td class="num">${c.tokens_out}</td>
      <td class="small">${[c.cached ? "cache hit" : "", c.retries ? `${c.retries} retr${c.retries > 1 ? "ies" : "y"}` : "", c.truncated ? "cut off by max tokens" : "",
        c.params ? Object.entries(c.params).map(([k, v]) => `${k}=${Array.isArray(v) ? v.join("|") : v}`).join(" ") : ""].filter(Boolean).map(esc).join(" · ")}</td></tr>`).join("")}</table>`
    : `<p class="small muted">${agent === "guard" ? "No LLM call: the guard is plain code (regular expressions)." : "No LLM call was made by this step."}</p>`;
  const raw = JSON.stringify(out, (k, v) => k === "prompt_preview" ? undefined : v, 2);
  return `<div class="card agent-card" id="slot-${agent}" style="border-left-color:${n.color}">
    <div class="a-head"><div class="a-ic" style="background:${n.color}">${ic(n.icon)}</div>
      <div><div class="a-title">${esc(n.title)}</div><div class="a-sub">${esc(n.sub)} · syllabus ${esc(n.syllabus || "-")}</div></div>
      <div class="meta">${metaPills(trace)}</div></div>
    <div class="tabs"><button class="on" data-pane="result">Result</button><button data-pane="prompt">Prompt sent</button>
      <button data-pane="calls">LLM calls (${calls.length})</button><button data-pane="json">Raw JSON</button></div>
    <div class="pane on" data-pane="result">${body}</div>
    <div class="pane" data-pane="prompt"><p class="small muted">The exact text sent to the LLM. Change <b>Prompting technique</b> in Run settings and compare.</p>
      <pre>${esc(out.prompt_preview || "No prompt: this step is plain code.")}</pre></div>
    <div class="pane" data-pane="calls"><p class="small muted">Observability: every call with model, latency, tokens and the parameters really sent.</p>${callRows}</div>
    <div class="pane" data-pane="json"><pre>${esc(raw)}</pre></div>
  </div>`;
}

/* tabs inside cards (event delegation, works for cards added later) */
document.addEventListener("click", e => {
  const b = e.target.closest(".tabs button[data-pane]");
  if (!b) return;
  const card = b.closest(".card");
  $$(".tabs button", card).forEach(x => x.classList.toggle("on", x === b));
  $$(".pane", card).forEach(p => p.classList.toggle("on", p.dataset.pane === b.dataset.pane));
});

function reasoningBlock(steps) {
  if (!steps || !steps.length) return "";
  return `<div class="mt"><div class="small strong">${ic("bulb")} Chain-of-thought (the model's reasoning steps)</div>
    <ol class="small" style="margin:6px 0 0;padding-left:20px">${steps.map(s => `<li>${esc(s)}</li>`).join("")}</ol></div>`;
}

/* ------------------------------------------------------------------ guard */
function guardBody(o) {
  let shown = esc(o.clean_text).replace(/\[(EMAIL|PHONE|PAN|AADHAAR|CARD)\]/g, '<mark>[$1]</mark>');
  (o.injection_matches || []).forEach(m => {
    const safe = esc(m).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    shown = shown.replace(new RegExp(safe, "i"), x => `<mark class="inj">${x}</mark>`);
  });
  return `<div class="what small muted">Plain code, before any AI sees the text.</div>
    <div class="grid g2">
      <div><div class="small strong">${ic("lock")} PII masking ${o.pii_masking ? '<span class="pill ok">on</span>' : '<span class="pill gray">off</span>'}</div>
        <p class="small mt-s">${o.pii_found.length ? `${o.pii_found.length} item(s) hidden: ${o.pii_found.map(p => `<span class="pill gray">${esc(p.type)} ${esc(p.value)}</span>`).join(" ")}`
          : "No personal data found."}</p></div>
      <div><div class="small strong">${ic("shieldAlert")} Prompt-injection check ${o.injection_guard ? '<span class="pill ok">on</span>' : '<span class="pill gray">off</span>'}</div>
        <p class="small mt-s">${o.injection_detected ? `<span class="pill bad">detected</span> ${o.injection_matches.map(m => `"${esc(m)}"`).join(", ")}. The claim will be forced to human review.`
          : "Nothing suspicious."}</p></div>
    </div>
    <div class="small strong mt-s">Text that is sent to the LLM</div>
    <div class="masked mt-s">${shown}</div>`;
}

/* ------------------------------------------------------------------ intake */
function intakeBody(o) {
  const x = o.extracted;
  const f = [["Employee", x.employee], ["Amount", x.amount != null ? `${x.amount} ${x.currency}` : null], ["Amount (INR)", x.amount_inr != null ? inr(x.amount_inr) : null],
    ["Vendor", x.vendor], ["Date", x.expense_date], ["Category", x.category], ["Purpose", x.business_purpose], ["City", x.city],
    ["Attendees", x.attendees], ["Nights", x.nights], ["Receipt", x.receipt_attached ? "yes" : "no"], ["Description", x.description]];
  return `<div class="what small muted">${esc(x.summary || "Turned the free text into structured data.")}</div>
    <div class="fields">${f.map(([k, v]) => `<div class="field"><div class="k">${k}</div><div class="v ${v == null || v === "" ? "none" : ""}">${v == null || v === "" ? "not given" : esc(v)}</div></div>`).join("")}</div>
    ${x.missing_fields?.length ? `<p class="mt-s small"><span class="pill info">missing</span> ${x.missing_fields.map(esc).join(", ")}</p>` : ""}
    ${o.notes?.length ? `<p class="small muted mt-s">${ic("code")} Cleaned by code: ${o.notes.map(esc).join(" ")}</p>` : ""}
    ${reasoningBlock(o.reasoning_steps)}`;
}

/* ------------------------------------------------------------------ policy (RAG) */
function policyBody(o) {
  const max = Math.max(0.01, ...o.retrieved.map(c => c.score));
  const hasDense = o.retrieved.some(c => c.dense_score !== undefined);
  return `<div class="small strong">${ic("search")} A · RAG pipeline</div>
    <div class="timeline mt-s">${(o.rag_steps || []).map((s, i) => `<div class="tl-item" style="animation-delay:${i * 120}ms"><b>${esc(s.step)}</b><div class="small muted">${esc(s.detail)}</div></div>`).join("")}</div>
    <div class="small muted">Search query: <code>${esc(o.query)}</code></div>
    ${o.retrieved.map(c => `<div class="clause"><div class="c-head"><span class="c-id">${esc(c.clause_id)}</span><b>${esc(c.title)}</b>
        <span class="tiny muted">${esc(c.document)} · ${esc(c.found_by)}</span>
        ${o.cited_clauses.includes(c.clause_id) ? '<span class="pill info">cited</span>' : ""}</div>
      <div class="row mt-s" style="gap:16px">
        <div class="score-row"><span class="s-lbl">score</span>${bar(c.score, max, "policy")}<span class="s-val">${c.score}</span></div>
        ${hasDense && c.dense_score !== undefined ? `<div class="score-row"><span class="s-lbl">dense</span>${bar(c.dense_score, 1, "dense")}<span class="s-val">${c.dense_score}</span></div>` : ""}
        ${c.rerank_score !== undefined ? `<span class="pill brand">re-rank ${c.rerank_score}/10</span>` : ""}
      </div><div class="c-text">${esc(c.text)}</div></div>`).join("") || '<p class="small muted">No clause passed the threshold.</p>'}
    <div class="small strong mt">${ic("brain")} B · LLM compliance check</div>
    <p class="mt-s">${o.compliant ? '<span class="pill ok">COMPLIANT</span>' : '<span class="pill bad">NOT COMPLIANT</span>'}
      <span class="pill gray">approval needed: ${esc(o.approval_level)}</span></p>
    <p>${esc(o.reasoning)}</p>
    ${o.checks.map(c => `<div class="check-item"><span class="mark ${c.result === "pass" ? "ok" : c.result === "fail" ? "bad" : "na"}">${c.result === "pass" ? "✓" : c.result === "fail" ? "✗" : "–"}</span>
      <div><b class="mono">${esc(c.clause_id)}</b> ${esc(c.note)}</div></div>`).join("")}
    ${o.violations.map(v => `<div class="check-item"><span class="mark bad">!</span><div><b class="mono">${esc(v.clause_id)}</b>
      <span class="pill ${v.severity === "high" ? "bad" : v.severity === "medium" ? "warn" : "gray"}">${esc(v.severity)}</span> ${esc(v.issue)}</div></div>`).join("")}
    ${o.missing_info?.length ? `<p class="mt-s small"><span class="pill info">missing info</span> ${o.missing_info.map(esc).join("; ")}</p>` : ""}
    <div class="guardrail" style="background:${o.ungrounded_citations_removed?.length ? "#fffbeb" : "#f0fdf4"};border-color:${o.ungrounded_citations_removed?.length ? "#fde68a" : "#bbf7d0"}">
      ${ic("shield")}<div><b>Citation check (hallucination guard):</b> ${o.ungrounded_citations_removed?.length
        ? `removed ${o.ungrounded_citations_removed.map(esc).join(", ")}, which were cited but never retrieved.` : "every cited clause was really retrieved."}</div></div>
    ${reasoningBlock(o.reasoning_steps)}`;
}

/* ------------------------------------------------------------------ fraud */
function fraudBody(o) {
  const cls = o.risk_level === "HIGH" ? "bad" : o.risk_level === "MEDIUM" ? "warn" : "ok";
  const react = o.mode === "react";
  const steps = (o.react_steps || []).map((s, i) => {
    const delay = `style="animation-delay:${i * 380}ms"`;
    if (s.type === "action") return `<div class="tl-item" ${delay}><div class="react-box">
        <div class="r-row"><span class="r-k t">Thought</span><span>${esc(s.thought)}</span></div>
        <div class="r-row"><span class="r-k a">Action</span><span class="tool">${esc(s.action)}()</span></div>
        <div class="r-row"><span class="r-k o">Observation</span><span class="small">${esc(s.observation).replace(/\[RED FLAG\]/g, '<span class="pill bad">RED FLAG</span>').replace(/\[ok\]/g, '<span class="pill ok">ok</span>')}</span></div></div></div>`;
    if (s.type === "final") return `<div class="tl-item final" ${delay}><div class="react-box"><div class="r-row"><span class="r-k t">Thought</span><span>${esc(s.thought)}</span></div>
        <div class="r-row"><span class="r-k f">Final answer</span><span>risk ${esc(s.answer?.risk_score)} · ${esc(s.answer?.summary || "")}</span></div></div></div>`;
    return `<div class="tl-item ${s.type === "fallback" ? "fallback" : ""}" ${delay}><div class="react-box"><div class="r-row"><span class="r-k t">${s.type === "fallback" ? "Fallback" : "Thought"}</span><span>${esc(s.thought)}</span></div></div></div>`;
  }).join("");
  return `<div class="row"><span class="pill ${react ? "brand" : "gray"}">${react ? `${ic("repeat")} ReAct agent: the LLM chose the tools` : `${ic("flow")} Fixed workflow: code ran every check`}</span>
      <span class="small muted">${o.history_count} past claim(s) of this employee</span></div>
    <div class="row mt" style="align-items:baseline"><span style="font-size:30px;font-weight:800">${o.risk_score}</span><span class="muted">/ 100</span><span class="pill ${cls}">${o.risk_level} RISK</span></div>
    <div class="gauge"><div class="needle" data-left="${o.risk_score}"></div></div>
    <div class="tiny muted" style="display:flex;justify-content:space-between"><span>0 low</span><span>30 medium</span><span>60 high</span><span>100</span></div>
    ${react ? `<div class="small strong mt">${ic("repeat")} ReAct loop: Thought → Action → Observation</div><div class="timeline mt-s">${steps}</div>` : ""}
    <div class="small strong mt">Signals</div>
    ${o.checks.map(c => `<div class="check-item"><span class="mark ${c.triggered ? "bad" : "ok"}">${c.triggered ? "!" : "✓"}</span>
      <div style="flex:1"><b>${esc(c.check)}</b> <span class="pill gray">${esc(c.by)}</span><div class="small">${esc(c.detail)}</div></div>
      <b style="color:${c.triggered ? "var(--bad)" : "var(--muted)"}">+${c.points}</b></div>`).join("")}
    ${reasoningBlock(o.reasoning_steps)}`;
}

/* ------------------------------------------------------------------ decision */
function decisionBody(o) {
  const ui = DECISION_UI[o.decision];
  const r = o.reflection;
  return `<div class="decision-banner d-${o.decision}"><span class="big">${ic(ui.icon)}${ui.label}</span>
      <span class="small" style="margin-left:auto;color:var(--ink)">AI confidence ${(o.confidence * 100).toFixed(0)}%</span></div>
    <p class="mt">${esc(o.explanation)}</p>
    <p><b>Message to employee:</b> <i>${esc(o.message_to_employee)}</i></p>
    ${o.key_factors?.length ? `<div class="chips">${o.key_factors.map(k => `<span class="pill gray">${esc(k)}</span>`).join("")}</div>` : ""}
    ${r ? `<div class="small strong mt">${ic("eye")} Reflection (self-critique)</div>
      <div class="reflect"><div class="box"><div class="tiny muted">Draft</div>${statusPill(r.draft_decision)}</div>
        <div class="muted">${ic("chevron")}</div><div class="box"><div class="tiny muted">After critique</div>${statusPill(r.final_decision)}
        ${r.changed ? '<div class="tiny" style="color:var(--warn)">changed</div>' : '<div class="tiny muted">kept</div>'}</div></div>
      ${r.issues.length ? `<ul class="small mt-s">${r.issues.map(i => `<li>${esc(i)}</li>`).join("")}</ul>` : '<p class="small muted mt-s">The reviewer found no issues.</p>'}` : ""}
    ${o.guardrails_applied?.length ? o.guardrails_applied.map(g => `<div class="guardrail">${ic("shield")}<div><b>Guardrail:</b> the LLM said <b>${esc(g.changed_from)}</b> → changed to <b>${esc(g.changed_to)}</b>. ${esc(g.rule)}</div></div>`).join("")
      : `<div class="guardrail" style="background:#f0fdf4;border-color:#bbf7d0">${ic("shield")}<div>Guardrails checked: no override needed (LLM said ${esc(o.llm_decision)}).</div></div>`}
    ${reasoningBlock(o.reasoning_steps)}`;
}

/* ------------------------------------------------------------------ judge */
function judgeBody(o) {
  const names = {faithfulness: "Faithfulness", policy_grounding: "Policy grounding", decision_quality: "Decision quality", clarity: "Clarity"};
  return `<div class="row"><span class="pill ${o.verdict === "pass" ? "ok" : "bad"}">${o.verdict.toUpperCase()}</span><span class="small muted">average ${o.average} / 5</span></div>
    <div class="mt-s">${Object.entries(o.scores).map(([k, v]) => `<div class="vec-row"><span>${names[k] || esc(k)}</span>${bar(v, 5, "judge")}<span class="mono">${v}/5</span></div>`).join("")}</div>
    <p class="mt-s small">${esc(o.feedback)}</p>`;
}

/* ------------------------------------------------------------------ run summary + state timeline */
function summaryBar(ev) {
  const ui = DECISION_UI[ev.decision];
  return `<div class="summary-bar">
      <div class="decision-banner d-${ev.decision}" style="padding:14px 16px;flex-direction:column;align-items:flex-start;gap:6px">
        <span class="big" style="font-size:17px;white-space:nowrap">${ic(ui.icon)}${ui.label}</span>
        <span class="small" style="color:var(--ink)">${ev.claim_id ? `claim #${ev.claim_id} · ` : ""}${statusPill(ev.status)}</span></div>
      <div class="kpi"><div class="v">${fmtMs(ev.total_ms)}</div><div class="l">total time</div></div>
      <div class="kpi"><div class="v">${ev.llm_calls}</div><div class="l">LLM calls${ev.cached_calls ? ` (${ev.cached_calls} cached)` : ""}</div></div>
      <div class="kpi"><div class="v">${(ev.tokens_in + ev.tokens_out).toLocaleString()}</div><div class="l">tokens (${ev.tokens_in.toLocaleString()} in / ${ev.tokens_out.toLocaleString()} out)</div></div>
      <div class="kpi"><div class="v" style="font-size:14px;overflow-wrap:anywhere">${esc(ev.model)}</div><div class="l">model</div></div>
    </div>
    ${ev.notes?.length ? `<div class="banner info notes">${ic("info")}<div>${ev.notes.map(esc).join("<br>")}</div></div>` : ""}`;
}

function stateCard(checkpoints) {
  return `<div class="card mt" id="stateCard"><div class="card-head"><div><div class="eyebrow">State &amp; checkpoints</div>
      <h3 style="margin:0">Time travel through the shared state</h3>
      <div class="sub">One state object travels through the graph. A checkpoint is saved after every node. Click a version; yellow keys changed at that step.</div></div></div>
    <div class="state-strip">${checkpoints.map((c, i) => `<button data-cp="${i}">v${c.version} · ${esc(c.node)}</button>`).join("")}</div>
    <div class="state-view" id="stateView"></div></div>`;
}
function showCheckpoint(checkpoints, i) {
  const cp = checkpoints[i];
  $$("#stateCard .state-strip button").forEach((b, j) => b.classList.toggle("on", j === i));
  const lines = Object.entries(cp.state).map(([k, v]) => {
    const val = esc(JSON.stringify(v));
    return `<div${cp.changes.includes(k) ? ' class="changed"' : ""}><span class="k">${esc(k)}</span>: ${val}</div>`;
  });
  $("#stateView").innerHTML = lines.join("");
}
function wireStateCard(checkpoints) {
  $$("#stateCard .state-strip button").forEach(b => b.onclick = () => showCheckpoint(checkpoints, +b.dataset.cp));
  showCheckpoint(checkpoints, checkpoints.length - 1);
}

/* gauge needles animate after insertion */
function animateCard(root) {
  animateBars(root);
  requestAnimationFrame(() => requestAnimationFrame(() => $$(".needle[data-left]", root).forEach(n => { n.style.left = n.dataset.left + "%"; })));
}
