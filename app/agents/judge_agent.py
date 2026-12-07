"""
OPTIONAL STEP - LLM-as-a-Judge (syllabus 74, 122)

A second LLM call grades the Decision Agent's work, like a teacher marking
an answer: is the explanation faithful to the facts, grounded in the cited
policy, and clear? Used in real systems to monitor quality automatically.
"""
import json

from app.agents.intake_agent import facts_for_prompt
from app.llm import LLMClient

SYSTEM_PROMPT = """You are an impartial JUDGE that grades the work of an AI expense-approval agent.
Score each criterion from 1 (very poor) to 5 (excellent):
- faithfulness: does the explanation match the claim facts and the agents' findings (no invented facts)?
- policy_grounding: is the decision supported by the cited policy clauses?
- decision_quality: is the decision (APPROVE / REJECT / ESCALATE / NEEDS_INFO) sensible?
- clarity: is the explanation easy for a non-technical employee to understand?
verdict = "pass" if every score is 3 or more, otherwise "fail".

Reply with ONLY this JSON object:
{"faithfulness": 1-5, "policy_grounding": 1-5, "decision_quality": 1-5, "clarity": 1-5,
 "verdict": "pass" | "fail", "feedback": "one or two sentences"}"""

CRITERIA = ("faithfulness", "policy_grounding", "decision_quality", "clarity")


def run(llm: LLMClient, claim: dict, policy: dict | None, fraud: dict | None, decision: dict) -> dict:
    user_prompt = (
        f"CLAIM FACTS:\n{facts_for_prompt(claim)}\n\n"
        f"POLICY FINDINGS: {json.dumps({k: (policy or {}).get(k) for k in ('compliant', 'violations', 'cited_clauses')}, ensure_ascii=False)}\n"
        f"FRAUD FINDINGS: risk {(fraud or {}).get('risk_score', 'n/a')} ({(fraud or {}).get('risk_level', 'n/a')})\n\n"
        f"AGENT DECISION: {decision['decision']}\nEXPLANATION: {decision['explanation']}\n"
        f"MESSAGE TO EMPLOYEE: {decision['message_to_employee']}"
    )
    data = llm.ask_json(SYSTEM_PROMPT, user_prompt)
    scores = {}
    for c in CRITERIA:
        try:
            scores[c] = max(1, min(5, int(round(float(data.get(c, 3))))))
        except (TypeError, ValueError):
            scores[c] = 3
    verdict = "pass" if all(v >= 3 for v in scores.values()) else "fail"
    return {
        "scores": scores,
        "average": round(sum(scores.values()) / len(scores), 2),
        "verdict": verdict,
        "feedback": str(data.get("feedback") or ""),
        "prompt_preview": f"SYSTEM:\n{SYSTEM_PROMPT}\n\nUSER:\n{user_prompt}",
    }
