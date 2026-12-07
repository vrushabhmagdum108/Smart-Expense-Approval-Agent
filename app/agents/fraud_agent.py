"""
AGENT 3 - Fraud / Anomaly Detection Agent

Job: look for warning signs that the claim may be wrong or fake.

It is a HYBRID agent:
  - Tools written in plain code compare the claim with the employee's past
    claims in the database (duplicates, spikes, odd dates, round numbers).
    Code is better than an LLM for exact maths and lookups.
  - The LLM then does what code cannot: judge whether the story makes sense
    (does the description match the amount and category?).

Output: a risk score from 0 to 100 with the reason for every point.
"""
from datetime import date

from app import database
from app.agents.intake_agent import facts_for_prompt
from app.llm import LLMClient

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


def run(llm: LLMClient, claim: dict) -> dict:
    history = database.employee_history(claim.get("employee", ""))
    checks = run_checks(claim, history)

    recent = sorted(history, key=lambda h: h.get("expense_date") or "", reverse=True)[:8]
    history_text = "\n".join(
        f"- {h['expense_date'] or 'no date'}: {h['category']}, "
        f"{'₹{:,.0f}'.format(h['amount_inr']) if h['amount_inr'] else 'no amount'}, "
        f"{h['vendor'] or 'no vendor'} ({h['raw_text']})"
        for h in recent
    ) or "No past claims."
    triggered = [c for c in checks if c["triggered"]]
    user_prompt = (
        f"CLAIM FACTS:\n{facts_for_prompt(claim)}\n\n"
        f"AUTOMATIC CHECKS THAT FIRED:\n"
        + ("\n".join(f"- {c['check']}: {c['detail']}" for c in triggered) or "None")
        + f"\n\nEMPLOYEE'S RECENT PAST CLAIMS:\n{history_text}"
    )
    data = llm.ask_json(SYSTEM_PROMPT, user_prompt)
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

    score = min(100, sum(c["points"] for c in checks if c["triggered"]))
    level = "HIGH" if score >= 60 else "MEDIUM" if score >= 30 else "LOW"
    return {
        "risk_score": score,
        "risk_level": level,
        "checks": checks,
        "history_count": len(history),
        "prompt_preview": user_prompt,
    }


def run_checks(claim: dict, history: list[dict]) -> list[dict]:
    """Deterministic 'tools' - each returns whether it fired and how many points it adds."""
    amount = claim.get("amount_inr")
    vendor = (claim.get("vendor") or "").lower().strip()
    category = claim.get("category")
    exp_date = _date(claim.get("expense_date"))
    ref_date = exp_date or date.today()   # if no date was given, compare with today
    checks = []

    def add(name, triggered, points, detail):
        checks.append({"check": name, "triggered": bool(triggered), "points": points if triggered else 0,
                       "detail": detail, "by": "code"})

    # 1. Exact duplicate: same vendor + same amount within 30 days.
    dup = None
    if amount and vendor:
        for h in history:
            hv = (h.get("vendor") or "").lower().strip()
            hd = _date(h.get("expense_date"))
            same_vendor = bool(hv) and (hv in vendor or vendor in hv)
            close = hd is not None and abs((ref_date - hd).days) <= 30
            if same_vendor and abs((h["amount_inr"] or 0) - amount) < 1 and close:
                dup = h
                break
    add("Duplicate claim", dup, 50,
        f"Same vendor and amount already claimed on {dup['expense_date']} (claim #{dup['id']})." if dup
        else "No earlier claim with the same vendor and amount.")

    # 2. Near duplicate: same category, amount within 5 %, within 7 days.
    near = None
    if amount and not dup:
        for h in history:
            hd = _date(h.get("expense_date"))
            if (h.get("category") == category and h["amount_inr"]
                    and abs(h["amount_inr"] - amount) / amount <= 0.05
                    and hd and abs((ref_date - hd).days) <= 7):
                near = h
                break
    add("Similar recent claim", near, 25,
        f"Very similar {category} claim of ₹{near['amount_inr']:,.0f} on {near['expense_date']}." if near
        else "No very similar claim in the last 7 days.")

    # 3. Spike: more than 3x the employee's usual amount in this category.
    past = [h["amount_inr"] for h in history if h.get("category") == category and h.get("amount_inr")]
    avg = sum(past) / len(past) if past else None
    spike = bool(amount and avg and len(past) >= 2 and amount > 3 * avg)
    add("Unusual amount for this employee", spike, 25,
        f"₹{amount:,.0f} is {amount / avg:.1f}x their usual {category} claim (avg ₹{avg:,.0f})." if spike
        else (f"Usual {category} claim is ₹{avg:,.0f}." if avg else "Not enough history to compare."))

    # 4. Round number (fake bills are often round).
    rounded = bool(amount and amount >= 1000 and amount % 1000 == 0)
    add("Round amount", rounded, 10,
        f"₹{amount:,.0f} is an exact round number." if rounded else "Amount is not a suspicious round number.")

    # 5. Date problems.
    today = date.today()
    future = bool(exp_date and exp_date > today)
    add("Future date", future, 30,
        f"Expense date {exp_date} is in the future." if future else "Date is not in the future.")
    weekend = bool(exp_date and exp_date.weekday() >= 5 and category not in ("travel", "lodging", "meals"))
    add("Weekend expense", weekend, 10,
        f"{category} expense on a {exp_date:%A}." if weekend else "Not a weekend office expense.")

    return checks


def _date(value):
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None
