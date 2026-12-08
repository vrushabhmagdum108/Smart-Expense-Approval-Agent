"""
Voice-call API - lets a phone voice agent (Retell AI) use THIS SAME APP during a call.

The voice platform does the listening and speaking. When the caller describes an
expense or asks a question, it calls one of these "tools" over HTTPS, and reads the
short `result` text back to the caller:

  submit_claim      -> runs the full pipeline (guard, intake, policy RAG, fraud, decision)
                       and saves the claim, exactly like the "Live run" page
  policy_question   -> answers a policy question from the policy documents (RAG)
  claim_status      -> status of a claim by number, or the caller's latest claim
  pending_claims    -> claims waiting for a manager
  review_claim      -> manager approves / rejects an escalated claim (human-in-the-loop)

Retell sends {"name": ..., "args": {...}, "call": {...}}; plain {...} bodies work too.
If the environment variable VOICE_SECRET is set, requests must send the header
X-Voice-Secret with the same value (so strangers cannot use your endpoints).
"""
import logging
import os

from fastapi import APIRouter, Header, HTTPException, Request

from app import database
from app.llm import LLMClient, LLMError
from app.orchestrator import run_pipeline
from app.rag import store
from app.settings import RunSettings

log = logging.getLogger("voice")
router = APIRouter(prefix="/api/voice", tags=["voice"])

SAY_DECISION = {
    "APPROVE": "Good news, your claim is approved.",
    "REJECT": "I'm sorry, this claim can't be approved.",
    "ESCALATE": "I've sent this claim to your manager for review.",
    "NEEDS_INFO": "I need a little more information before I can process this claim.",
}

POLICY_QA_PROMPT = """You answer an employee's question about the company expense policy during a PHONE CALL.
Use ONLY the policy clauses given. Answer in 1 to 3 short, friendly spoken sentences (no lists, no
markdown), mention the rule ID (like TRV-3) and amounts in rupees. If the clauses do not answer the
question, say you could not find that in the policy and suggest contacting the finance team.
Reply with ONLY: {"answer": "...", "cited": ["CLAUSE-ID"]}"""


async def _args(request: Request, secret: str | None) -> dict:
    expected = os.getenv("VOICE_SECRET", "").strip()
    if expected and secret != expected:
        raise HTTPException(401, "Invalid or missing X-Voice-Secret header")
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = {}
    if isinstance(body, dict) and isinstance(body.get("args"), dict):
        return body["args"]
    return body if isinstance(body, dict) else {}


def _llm() -> LLMClient:
    llm = LLMClient()
    if not llm.is_configured():
        raise HTTPException(503, "The server has no LLM API key configured.")
    return llm


def spoken_summary(final: dict, decision: dict, claim: dict, policy: dict | None, fraud: dict | None) -> str:
    """Turn the agents' result into what the voice assistant should say."""
    parts = [SAY_DECISION.get(final["decision"], "Your claim has been processed.")]
    if decision.get("message_to_employee"):
        parts.append(decision["message_to_employee"])
    if decision.get("explanation"):
        parts.append(decision["explanation"])
    if decision.get("guardrails_applied"):
        parts.append("A safety rule also applied: " + decision["guardrails_applied"][-1]["rule"])
    if fraud and fraud.get("risk_level") in ("MEDIUM", "HIGH"):
        signals = [c["check"] for c in fraud["checks"] if c["triggered"]][:2]
        if signals:
            parts.append(f"The risk check flagged: {', '.join(signals).lower()}.")
    if final.get("claim_id"):
        parts.append(f"Your claim number is {final['claim_id']}.")
    return " ".join(p.strip() for p in parts if p).replace("₹", "rupees ")


@router.post("/submit_claim")
async def submit_claim(request: Request, x_voice_secret: str | None = Header(None)):
    a = await _args(request, x_voice_secret)
    text = str(a.get("description") or a.get("text") or "").strip()
    if len(text) < 3:
        return {"result": "Please describe the expense: what it was for, the amount, the vendor and the date."}
    employee = str(a.get("employee_name") or a.get("employee") or "").strip()
    receipt = str(a.get("receipt_attached", "")).lower() in ("true", "yes", "1")
    llm = _llm()
    outputs, final, error = {}, None, None
    for ev in run_pipeline(llm, store, text, employee, receipt, RunSettings()):
        if ev["type"] == "agent_done":
            outputs[ev["agent"]] = ev["output"]
        elif ev["type"] == "final":
            final = ev
        elif ev["type"] == "error":
            error = ev
    if error or not final:
        log.error("voice claim failed: %s", error)
        return {"result": "Sorry, I couldn't process the claim right now because of a technical problem. "
                          "Please try again in a minute.", "error": (error or {}).get("message")}
    claim = outputs["intake"]["extracted"]
    say = spoken_summary(final, outputs["decision"], claim, outputs.get("policy"), outputs.get("fraud"))
    return {"result": say, "decision": final["decision"], "status": final["status"], "claim_id": final["claim_id"],
            "amount_inr": claim.get("amount_inr"), "missing": claim.get("missing_fields")}


@router.post("/policy_question")
async def policy_question(request: Request, x_voice_secret: str | None = Header(None)):
    a = await _args(request, x_voice_secret)
    question = str(a.get("question") or "").strip()
    if not question:
        return {"result": "What would you like to know about the expense policy?"}
    hits = store.search(question, 4, threshold=0.02)
    if not hits:
        return {"result": "I couldn't find that in our expense policy. Please check with the finance team."}
    context = "\n\n".join(f"[{h['clause_id']}] {h['title']}\n{h['text']}" for h in hits)
    try:
        data = _llm().ask_json(POLICY_QA_PROMPT, f"QUESTION: {question}\n\nPOLICY CLAUSES:\n{context}")
    except LLMError as err:
        log.error("policy question failed: %s", err)
        return {"result": "Sorry, I couldn't look that up right now. Please try again in a minute."}
    allowed = {h["clause_id"] for h in hits}
    cited = [c for c in data.get("cited") or [] if c in allowed]
    return {"result": str(data.get("answer") or "").replace("₹", "rupees ") or
            "I couldn't find that in our expense policy.", "cited": cited}


@router.post("/claim_status")
async def claim_status(request: Request, x_voice_secret: str | None = Header(None)):
    a = await _args(request, x_voice_secret)
    claim = None
    if str(a.get("claim_id") or "").strip().isdigit():
        claim = database.get_claim(int(a["claim_id"]))
    elif a.get("employee_name"):
        rows = [r for r in database.list_claims()
                if (r["employee"] or "").lower() == str(a["employee_name"]).strip().lower()]
        claim = database.get_claim(rows[0]["id"]) if rows else None
    if not claim:
        return {"result": "I couldn't find that claim. Could you tell me the claim number?"}
    status = {"APPROVED": "approved", "REJECTED": "rejected", "PENDING_REVIEW": "waiting for your manager's review",
              "NEEDS_INFO": "waiting for more information from you"}.get(claim["status"], claim["status"])
    amount = f" for {claim['amount_inr']:,.0f} rupees" if claim.get("amount_inr") else ""
    note = f" The manager's note says: {claim['reviewer_note']}." if claim.get("reviewer_note") else ""
    return {"result": f"Claim number {claim['id']}{amount}, {claim['raw_text'][:80]}, is {status}.{note}",
            "status": claim["status"]}


@router.post("/pending_claims")
async def pending_claims(request: Request, x_voice_secret: str | None = Header(None)):
    await _args(request, x_voice_secret)
    rows = [r for r in database.list_claims() if r["status"] == "PENDING_REVIEW"][:5]
    if not rows:
        return {"result": "There are no claims waiting for review right now."}
    items = "; ".join(f"number {r['id']}, {r['employee']}, {r['amount_inr']:,.0f} rupees for {r['raw_text'][:50]}"
                      for r in rows if r.get("amount_inr"))
    return {"result": f"There are {len(rows)} claims waiting for review: {items}.", "ids": [r["id"] for r in rows]}


@router.post("/review_claim")
async def review_claim(request: Request, x_voice_secret: str | None = Header(None)):
    a = await _args(request, x_voice_secret)
    action = str(a.get("action") or "").lower().strip()
    if not str(a.get("claim_id") or "").strip().isdigit() or action not in ("approve", "reject"):
        return {"result": "Please tell me the claim number and whether to approve or reject it."}
    claim = database.get_claim(int(a["claim_id"]))
    if not claim:
        return {"result": f"I couldn't find claim number {a['claim_id']}."}
    if claim["status"] not in ("PENDING_REVIEW", "NEEDS_INFO"):
        return {"result": f"Claim {claim['id']} is already {claim['status'].lower().replace('_', ' ')}."}
    database.review_claim(claim["id"], action, str(a.get("note") or f"{action.title()}d by phone"))
    return {"result": f"Done. Claim {claim['id']} is now {'approved' if action == 'approve' else 'rejected'}."}
