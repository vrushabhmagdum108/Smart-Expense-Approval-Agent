"""
AGENT 4 - Decision Agent

Job: read what the other agents found and make the final call:
  APPROVE    - pay it automatically
  REJECT     - clearly not allowed
  ESCALATE   - a human manager must look at it
  NEEDS_INFO - ask the employee for something that is missing

Two layers:
  1. The LLM weighs everything and writes a clear explanation.
  2. GUARDRAILS (plain code) then check the LLM's answer. If the LLM wants to
     auto-approve something risky or over the approval limit, the guardrail
     changes it to ESCALATE. An AI should never be the only safety check
     when money is involved.
"""
import json

from app.agents.intake_agent import facts_for_prompt
from app.llm import LLMClient

# Safety net, must match clause GEN-6 in policies/01_general_rules.md
AUTO_APPROVE_MAX_INR = 10_000

DECISIONS = ("APPROVE", "REJECT", "ESCALATE", "NEEDS_INFO")
STATUS = {
    "APPROVE": "APPROVED",
    "REJECT": "REJECTED",
    "ESCALATE": "PENDING_REVIEW",
    "NEEDS_INFO": "NEEDS_INFO",
}

SYSTEM_PROMPT = """You are the Decision Agent, the final step of a company expense approval system.
You receive the claim facts, the Policy Compliance Agent's result (with cited policy
clauses) and the Fraud Agent's risk result. Make ONE decision:

- "APPROVE": compliant, low risk, receipt present when needed, and approval_level is "auto".
- "REJECT": clearly not reimbursable under policy (for example a never-reimbursable item,
  a future date, or far past the deadline).
- "ESCALATE": needs a human - over the auto-approval level, medium/high risk, a policy
  exception, or a judgement call.
- "NEEDS_INFO": an important fact is missing and the employee can simply provide it
  (amount, date, receipt, attendees...).

Explain like you are talking to a non-technical employee: short and clear. Mention the
policy clause IDs you relied on.

Reply with ONLY this JSON object:
{
  "decision": "APPROVE" | "REJECT" | "ESCALATE" | "NEEDS_INFO",
  "confidence": number between 0 and 1,
  "explanation": "2-4 simple sentences for the finance team",
  "message_to_employee": "one or two friendly sentences for the employee",
  "key_factors": [string]
}"""


def run(llm: LLMClient, claim: dict, policy: dict, fraud: dict) -> dict:
    policy_summary = {k: policy.get(k) for k in
                      ("compliant", "violations", "missing_info", "approval_level", "reasoning", "cited_clauses")}
    fraud_summary = {
        "risk_score": fraud["risk_score"],
        "risk_level": fraud["risk_level"],
        "signals": [f"{c['check']} (+{c['points']}): {c['detail']}" for c in fraud["checks"] if c["triggered"]],
    }
    user_prompt = (
        f"CLAIM FACTS:\n{facts_for_prompt(claim)}\n\n"
        f"POLICY AGENT RESULT:\n{json.dumps(policy_summary, ensure_ascii=False, indent=2)}\n\n"
        f"FRAUD AGENT RESULT:\n{json.dumps(fraud_summary, ensure_ascii=False, indent=2)}"
    )
    data = llm.ask_json(SYSTEM_PROMPT, user_prompt)

    llm_decision = str(data.get("decision") or "ESCALATE").upper().strip()
    if llm_decision not in DECISIONS:
        llm_decision = "ESCALATE"
    final, guardrails = apply_guardrails(llm_decision, claim, policy, fraud)

    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
    except (TypeError, ValueError):
        confidence = 0.5

    return {
        "decision": final,
        "status": STATUS[final],
        "llm_decision": llm_decision,
        "guardrails_applied": guardrails,
        "confidence": confidence,
        "explanation": data.get("explanation") or "",
        "message_to_employee": data.get("message_to_employee") or "",
        "key_factors": [k for k in data.get("key_factors") or [] if isinstance(k, str)],
        "prompt_preview": user_prompt,
    }


def apply_guardrails(decision: str, claim: dict, policy: dict, fraud: dict):
    """Hard rules in code that the LLM cannot override."""
    applied = []

    def override(new, rule):
        nonlocal decision
        if decision != new:
            applied.append({"rule": rule, "changed_from": decision, "changed_to": new})
            decision = new

    amount = claim.get("amount_inr")
    if not amount or amount <= 0:
        override("NEEDS_INFO", "No valid amount found - we must ask the employee.")
        return decision, applied

    if decision == "APPROVE":
        if fraud["risk_level"] == "HIGH":
            override("ESCALATE", f"Risk score {fraud['risk_score']} is HIGH - a human must check.")
        elif not policy.get("compliant"):
            override("ESCALATE", "Policy agent found a violation - cannot auto-approve.")
        elif amount > AUTO_APPROVE_MAX_INR or policy.get("approval_level") != "auto":
            override("ESCALATE", f"₹{amount:,.0f} needs {policy.get('approval_level', 'manager')} "
                                 f"approval (auto-approve limit ₹{AUTO_APPROVE_MAX_INR:,}, GEN-6).")
        elif fraud["risk_level"] == "MEDIUM":
            override("ESCALATE", f"Risk score {fraud['risk_score']} is MEDIUM - a human should confirm.")

    if decision == "REJECT" and fraud["risk_level"] == "HIGH" and policy.get("compliant"):
        # Suspected fraud on a compliant-looking claim is a human decision, not an automatic rejection.
        override("ESCALATE", "Possible fraud on an otherwise compliant claim - send to a human.")

    return decision, applied
