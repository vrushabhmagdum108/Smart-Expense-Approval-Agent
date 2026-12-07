/* =====================================================================
   claims.js - Claims & review (human-in-the-loop), search, filter, replay
   ===================================================================== */
let allClaims = [];

async function loadClaims() {
  try { allClaims = await api("/api/claims"); } catch (e) { toast(e.message); return; }
  const count = st => allClaims.filter(r => r.status === st).length;
  $("#historyStats").innerHTML = [["Total", allClaims.length, "var(--ink)"], ["Approved", count("APPROVED"), "var(--ok)"],
    ["Pending review", count("PENDING_REVIEW"), "var(--warn)"], ["Needs info", count("NEEDS_INFO"), "var(--info)"], ["Rejected", count("REJECTED"), "var(--bad)"]]
    .map(([l, v, c]) => `<div class="stat"><div class="v" style="color:${c}">${v}</div><div class="l">${l}</div></div>`).join("");
  renderClaims();
}

function renderClaims() {
  const q = $("#claimSearch").value.trim().toLowerCase(), st = $("#statusFilter").value;
  const rows = allClaims.filter(r => (!st || r.status === st) &&
    (!q || [r.employee, r.raw_text, r.vendor, r.category].join(" ").toLowerCase().includes(q)));
  $("#historyTable").innerHTML = `<tr><th>#</th><th>Employee</th><th>Claim</th><th class="num">Amount</th><th>Category</th><th class="num">Risk</th><th>Status</th><th>Source</th></tr>` +
    (rows.map(r => `<tr class="click" data-id="${r.id}"><td>${r.id}</td><td class="nowrap">${esc(r.employee || "–")}</td>
      <td style="max-width:420px;overflow-wrap:anywhere">${esc(r.raw_text)}${r.reviewer_note ? `<div class="tiny muted">${ic("user")} ${esc(r.reviewer_note)}</div>` : ""}</td>
      <td class="num">${inr(r.amount_inr)}</td><td>${esc(r.category || "–")}</td><td class="num">${r.risk_score ?? "–"}</td><td>${statusPill(r.status)}</td>
      <td class="tiny muted nowrap">${esc(r.source)}</td></tr>`).join("") || `<tr><td colspan="8" class="empty">No claim matches.</td></tr>`);
  $$("#historyTable tr.click").forEach(tr => tr.onclick = () => openClaim(+tr.dataset.id));
}

async function openClaim(id) {
  let c;
  try { c = await api(`/api/claims/${id}`); } catch (e) { toast(e.message); return; }
  const r = c.result || {};
  const canReview = ["PENDING_REVIEW", "NEEDS_INFO"].includes(c.status);
  const cards = r.intake ? AGENT_ORDER.filter(a => r[a]).map(a => renderAgentCard(a, r[a], r.traces?.[a])).join("")
    : `<p class="muted mt">Sample history row: it was not processed by the agents (it is used as past data by the Fraud agent).</p>`;
  openModal(`<div class="card-head"><div><div class="eyebrow">Claim #${c.id}</div><h2 style="margin:0">${esc(c.employee || "Unknown employee")} ${statusPill(c.status)}</h2>
      <div class="sub">"${esc(c.raw_text)}"</div></div>
      <div class="right"><button class="btn ghost sm" onclick="closeModal()">${ic("x")}Close</button></div></div>
    ${c.reviewer_note ? `<div class="banner info">${ic("user")}<div>Manager note: ${esc(c.reviewer_note)}</div></div>` : ""}
    ${canReview ? `<div class="card flat" style="background:#fffbeb;border-color:#fde68a"><b>${ic("user")} Manager review (human-in-the-loop)</b>
       <input type="text" id="reviewNote" class="mt-s" maxlength="300" placeholder="Optional note, e.g. 'Client confirmed the meeting'">
       <div class="row mt-s"><button class="btn green" data-review="approve">${ic("check")}Approve</button><button class="btn red" data-review="reject">${ic("x")}Reject</button></div></div>` : ""}
    ${r.totals ? summaryBar({...r.totals, decision: r.decision.decision, status: c.status, claim_id: c.id}) : ""}
    ${cards}
    ${r.checkpoints?.length ? stateCard(r.checkpoints) : ""}`);
  animateCard($("#modalBody"));
  if (r.checkpoints?.length) wireStateCard(r.checkpoints);
  $$("#modalBody [data-review]").forEach(b => b.onclick = async () => {
    try {
      await api(`/api/claims/${id}/review`, {method: "POST", body: JSON.stringify({action: b.dataset.review, note: $("#reviewNote").value})});
      closeModal(); loadClaims(); toast(b.dataset.review === "approve" ? "Claim approved by manager" : "Claim rejected by manager");
    } catch (e) { toast(e.message); }
  });
}

let resetArmed = false;
function initClaims() {
  $("#claimSearch").addEventListener("input", renderClaims);
  $("#statusFilter").addEventListener("change", renderClaims);
  $("#refreshClaims").onclick = loadClaims;
  $("#resetDemo").onclick = async () => {      // two clicks instead of a blocking browser dialog
    const b = $("#resetDemo");
    if (!resetArmed) {
      resetArmed = true; b.innerHTML = `${ic("alert")}Click again to delete all claims`;
      setTimeout(() => { resetArmed = false; b.innerHTML = `${ic("undo")}Reset demo data`; }, 4000);
      return;
    }
    resetArmed = false; b.innerHTML = `${ic("undo")}Reset demo data`;
    await api("/api/reset", {method: "POST"}); loadClaims(); checkHealth(); toast("Demo data restored");
  };
}
pageHooks.claims = loadClaims;
