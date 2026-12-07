"""
AGENT 3 - Fraud / Anomaly Detection Agent

Job: look for warning signs that the claim may be wrong or fake.
Output: a risk score from 0 to 100 with the reason for every point.

It can work in TWO modes (switch in Run settings) - this is the classic
"Workflow vs Agent" lesson (syllabus 108):

  workflow  - FIXED steps written in code: run every check, add the points,
              then ask the LLM one question ("does the story make sense?").
              Predictable, cheap, easy to test.

  react     - a ReAct AGENT (syllabus 107, 109): the LLM decides by itself which
              TOOL to call next. Each loop = Thought -> Action -> Observation,
              until it gives a Final Answer. Flexible, but slower, costs more
              tokens and can make mistakes - that is why guardrails still apply.
"""
import json
from datetime import date

from app import database
from app.agents.intake_agent import facts_for_prompt
from app.agents.prompting import apply_style, reasoning_of
from app.llm import LLMClient

# ============================================================ WORKFLOW mode
SYSTEM_PROMPT = """You are the Fraud & Anomaly Detection Agent in a company expense system.
You get the facts of one expense claim, the results of automatic checks, and a few of
the employee's past claims. Judge only whether the claim looks plausible and honest.

Think about: does the description match the category and the amount (for example a
₹9,000 "cab ride" inside one city is unusual)? Is anything vague, contradictory or
suspicious? Do NOT check company policy limits - another agent does that.

Reply with ONLY this JSON object:
{
  "plausibility_concern": true/false,
  "severity": "none" | "low" | "medium" | "high",
  "reason": "one or two simple sentences"
}"""

LLM_POINTS = {"none": 0, "low": 5, "medium": 15, "high": 25}


def run(llm: LLMClient, claim: dict, style: str = "zero_shot") -> dict:
    history = database.employee_history(claim.get("employee", ""))
    checks = run_checks(claim, history)

    triggered = [c for c in checks if c["triggered"]]
    user_prompt = (
        f"CLAIM FACTS:\n{facts_for_prompt(claim)}\n\n"
        f"AUTOMATIC CHECKS THAT FIRED:\n"
        + ("\n".join(f"- {c['check']}: {c['detail']}" for c in triggered) or "None")
        + f"\n\nEMPLOYEE'S RECENT PAST CLAIMS:\n{history_text(history)}"
    )
    system = apply_style(SYSTEM_PROMPT, style)
    data = llm.ask_json(system, user_prompt)
    severity = str(data.get("severity") or "none").lower()
    if severity not in LLM_POINTS:
        severity = "low"
    if not data.get("plausibility_concern"):
        severity = "none"
    checks.append({
        "check": "LLM plausibility review",
        "triggered": severity != "none",
        "points": LLM_POINTS[severity],
        "detail": data.get("reason") or "No concern.",
        "by": "llm",
    })
    return finish(checks, history, "workflow", system, user_prompt, reasoning=reasoning_of(data))


def finish(checks, history, mode, system, user_prompt, steps=None, reasoning=None) -> dict:
    score = min(100, sum(c["points"] for c in checks if c["triggered"]))
    return {
        "mode": mode,
        "risk_score": score,
        "risk_level": level_of(score),
        "checks": checks,
        "history_count": len(history),
        "react_steps": steps or [],
        "reasoning_steps": reasoning or [],
        "prompt_preview": f"SYSTEM:\n{system}\n\nUSER:\n{user_prompt}",
    }


def level_of(score: int) -> str:
    return "HIGH" if score >= 60 else "MEDIUM" if score >= 30 else "LOW"


def history_text(history: list[dict]) -> str:
    recent = sorted(history, key=lambda h: h.get("expense_date") or "", reverse=True)[:8]
    return "\n".join(
        f"- {h['expense_date'] or 'no date'}: {h['category']}, "
        f"{'₹{:,.0f}'.format(h['amount_inr']) if h['amount_inr'] else 'no amount'}, "
        f"{h['vendor'] or 'no vendor'} ({h['raw_text']})"
        for h in recent
    ) or "No past claims."


def run_checks(claim: dict, history: list[dict]) -> list[dict]:
    """Deterministic checks written in code - each returns whether it fired and its points."""
    checks = []

    def add(name, result):
        triggered, points, detail = result
        checks.append({"check": name, "triggered": bool(triggered), "points": points if triggered else 0,
                       "detail": detail, "by": "code"})

    add("Duplicate claim", tool_find_duplicates(claim, history))
    if not checks[-1]["triggered"]:
        add("Similar recent claim", tool_similar_recent(claim, history))
    add("Unusual amount for this employee", tool_category_average(claim, history))
    add("Round amount", tool_round_amount(claim))
    future, weekend = tool_check_date(claim)
    add("Future date", future)
    add("Weekend expense", weekend)
    return checks


# ---------------------------------------------------------------- the tools
# Plain functions. The workflow calls ALL of them; the ReAct agent picks which ones.
def tool_find_duplicates(claim, history):
    amount = claim.get("amount_inr")
    vendor = (claim.get("vendor") or "").lower().strip()
    ref_date = _date(claim.get("expense_date")) or date.today()
    if amount and vendor:
        for h in history:
            hv = (h.get("vendor") or "").lower().strip()
            hd = _date(h.get("expense_date"))
            same_vendor = bool(hv) and (hv in vendor or vendor in hv)
            if same_vendor and abs((h["amount_inr"] or 0) - amount) < 1 and hd and abs((ref_date - hd).days) <= 30:
                return True, 50, f"Same vendor and amount already claimed on {h['expense_date']} (claim #{h['id']})."
    return False, 50, "No earlier claim with the same vendor and amount in 30 days."


def tool_similar_recent(claim, history):
    amount = claim.get("amount_inr")
    ref_date = _date(claim.get("expense_date")) or date.today()
    if amount:
        for h in history:
            hd = _date(h.get("expense_date"))
            if (h.get("category") == claim.get("category") and h["amount_inr"]
                    and abs(h["amount_inr"] - amount) / amount <= 0.05 and hd and abs((ref_date - hd).days) <= 7):
                return True, 25, f"Very similar {h['category']} claim of ₹{h['amount_inr']:,.0f} on {h['expense_date']}."
    return False, 25, "No very similar claim in the last 7 days."


def tool_category_average(claim, history):
    amount, category = claim.get("amount_inr"), claim.get("category")
    past = [h["amount_inr"] for h in history if h.get("category") == category and h.get("amount_inr")]
    avg = sum(past) / len(past) if past else None
    if amount and avg and len(past) >= 2 and amount > 3 * avg:
        return True, 25, f"₹{amount:,.0f} is {amount / avg:.1f}x their usual {category} claim (avg ₹{avg:,.0f})."
    return False, 25, (f"Usual {category} claim is ₹{avg:,.0f} ({len(past)} past claims)." if avg
                       else "Not enough history to compare.")


def tool_round_amount(claim):
    amount = claim.get("amount_inr")
    rounded = bool(amount and amount >= 1000 and amount % 1000 == 0)
    return rounded, 10, (f"₹{amount:,.0f} is an exact round number." if rounded
                         else "Amount is not a suspicious round number.")


def tool_check_date(claim):
    exp_date = _date(claim.get("expense_date"))
    future = bool(exp_date and exp_date > date.today())
    weekend = bool(exp_date and exp_date.weekday() >= 5
                   and claim.get("category") not in ("travel", "lodging", "meals"))
    return ((future, 30, f"Expense date {exp_date} is in the future." if future else "Date is not in the future."),
            (weekend, 10, f"{claim.get('category')} expense on a {exp_date:%A}." if weekend
             else "Not a weekend office expense."))


def _date(value):
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None


# =============================================================== REACT mode
REACT_PROMPT = """You are a fraud investigator AGENT for company expense claims. You work in a loop:
think, choose ONE tool, read its result, repeat - then give your final answer.

TOOLS you can call (they all work on the current claim, use "action_input": {}):
- get_past_claims      : list this employee's recent past claims
- find_duplicates      : look for a past claim with the same vendor and amount (30 days)
- similar_recent_claim : look for a very similar claim in the same category (7 days)
- category_average     : compare the amount with the employee's usual amount for this category
- check_round_amount   : is the amount a suspicious round number?
- check_date           : is the date in the future, or a weekend office expense?

Reply with ONLY ONE JSON object per turn, either an action:
{"thought": "what I want to find out and why", "action": "<tool name>", "action_input": {}}
or, when you have enough evidence, the final answer:
{"thought": "...", "final_answer": {"risk_score": 0-100,
  "signals": [{"signal": "short name", "points": number, "reason": "simple reason"}],
  "summary": "one or two simple sentences"}}

Scoring guide: duplicate +50, similar recent +25, unusual amount +25, future date +30,
round amount +10, weekend office expense +10, implausible story up to +25.
Do NOT check policy limits (another agent does that). Usually 2-4 tool calls are enough."""


def run_react(llm: LLMClient, claim: dict, max_steps: int = 5, style: str = "zero_shot") -> dict:
    history = database.employee_history(claim.get("employee", ""))
    tools = {
        "get_past_claims": lambda: history_text(history),
        "find_duplicates": lambda: tool_find_duplicates(claim, history)[2] + _flag(tool_find_duplicates(claim, history)),
        "similar_recent_claim": lambda: tool_similar_recent(claim, history)[2] + _flag(tool_similar_recent(claim, history)),
        "category_average": lambda: tool_category_average(claim, history)[2] + _flag(tool_category_average(claim, history)),
        "check_round_amount": lambda: tool_round_amount(claim)[2],
        "check_date": lambda: " ".join(r[2] for r in tool_check_date(claim)),
    }
    system = apply_style(REACT_PROMPT, style)
    base = f"CLAIM FACTS:\n{facts_for_prompt(claim)}\n"
    steps: list[dict] = []
    scratchpad = ""
    final = None
    for turn in range(1, max_steps + 1):
        last_turn = turn == max_steps
        prompt = base + (f"\nYOUR PREVIOUS STEPS:\n{scratchpad}" if scratchpad else "\nNo steps yet.") + (
            "\n\nThis is your LAST turn: give the final_answer now." if last_turn else "\n\nWhat is your next step?")
        data = llm.ask_json(system, prompt)
        thought = str(data.get("thought") or "")
        if isinstance(data.get("final_answer"), dict):
            final = data["final_answer"]
            steps.append({"type": "final", "thought": thought, "answer": final})
            break
        action = str(data.get("action") or "").strip()
        if last_turn or not action:
            steps.append({"type": "thought", "thought": thought or "(no action chosen)"})
            break
        tool = tools.get(action)
        observation = tool() if tool else f"Unknown tool '{action}'. Use one of: {', '.join(tools)}."
        steps.append({"type": "action", "thought": thought, "action": action, "observation": observation})
        scratchpad += (f"Step {turn}: Thought: {thought}\nAction: {action}\nObservation: {observation}\n")

    if final is None:   # the agent ran out of steps -> safe fallback: run the fixed workflow checks
        checks = run_checks(claim, history)
        steps.append({"type": "fallback", "thought": "No final answer within the step limit - the fixed workflow "
                                                    "checks were used instead (safety fallback)."})
    else:
        checks = []
        for sig in final.get("signals") or []:
            if not isinstance(sig, dict):
                continue
            try:
                points = max(0, min(60, int(float(sig.get("points", 0)))))
            except (TypeError, ValueError):
                points = 0
            checks.append({"check": str(sig.get("signal") or "Signal"), "triggered": points > 0, "points": points,
                           "detail": str(sig.get("reason") or ""), "by": "react"})
        checks.append({"check": "Agent summary", "triggered": False, "points": 0,
                       "detail": str(final.get("summary") or ""), "by": "react"})
    return finish(checks, history, "react", system, base + "\n(+ the scratchpad of previous steps each turn)",
                  steps=steps)


def _flag(result) -> str:
    return "  [RED FLAG]" if result[0] else "  [ok]"


def summary_json(fraud: dict) -> str:
    return json.dumps({
        "risk_score": fraud["risk_score"],
        "risk_level": fraud["risk_level"],
        "signals": [f"{c['check']} (+{c['points']}): {c['detail']}" for c in fraud["checks"] if c["triggered"]],
    }, ensure_ascii=False, indent=2)
