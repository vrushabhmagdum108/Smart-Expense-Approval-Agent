"""
AGENT 2 - Policy Compliance Agent (uses RAG)

Job: check the claim against the company's written expense policy.

How:
  1. RETRIEVE - search the policy vector store for the clauses that are most
     relevant to THIS claim (one search for the specific category, one for
     the general rules like receipts, deadlines and approval levels).
  2. AUGMENT  - put only those retrieved clauses into the prompt.
  3. GENERATE - the LLM checks the claim against them and must cite the
     clause IDs it used.
  4. VERIFY   - plain code drops any citation that was not in the retrieved
     clauses, so the agent cannot invent policy.
"""
from datetime import date

from app import config
from app.agents.intake_agent import facts_for_prompt
from app.llm import LLMClient
from app.rag import PolicyVectorStore

SYSTEM_PROMPT = """You are the Policy Compliance Agent in a company expense approval system.
You receive (a) the facts of one expense claim and (b) policy clauses retrieved from the
company policy documents. Decide whether the claim follows the policy.

Rules:
- Use ONLY the policy clauses given to you. Do not use outside knowledge about policies.
- Every check and violation must cite a clause_id from the given clauses.
- Compare amounts in INR (field amount_inr). Limits in the clauses are in INR.
- If a fact needed for a rule is missing (for example attendees or nights), say so in
  missing_info instead of assuming it.
- severity: "high" = clearly breaks a rule or is never reimbursable, "medium" = over a
  limit or needs an approval, "low" = minor or documentation issue.
- approval_level: the approval needed according to the approval-level clause if it was
  retrieved: "auto", "manager" or "finance_head".

Reply with ONLY this JSON object:
{
  "compliant": true/false,
  "checks": [{"clause_id": "...", "result": "pass" | "fail" | "not_applicable", "note": "simple explanation"}],
  "violations": [{"clause_id": "...", "issue": "simple explanation", "severity": "low" | "medium" | "high"}],
  "missing_info": [string],
  "approval_level": "auto" | "manager" | "finance_head",
  "reasoning": "2-3 simple sentences explaining the result"
}"""


def build_queries(claim: dict) -> list[dict]:
    """Two searches: one about this specific expense, one about the general rules."""
    specific = " ".join(
        str(v)
        for v in (
            config.CATEGORY_HINTS.get(claim.get("category"), ""),
            claim.get("vendor"),
            claim.get("description"),
            claim.get("business_purpose"),
            claim.get("city"),
        )
        if v
    )
    general = "receipt required submission deadline approval levels amount limit"
    if claim.get("currency") and claim["currency"] != "INR":
        general += " foreign currency conversion"
    return [
        {"name": "specific", "query": specific, "k": config.RAG_TOP_K},
        {"name": "general", "query": general, "k": 3},
    ]


def retrieve(store: PolicyVectorStore, claim: dict) -> tuple[list[dict], list[dict]]:
    queries = build_queries(claim)
    seen, clauses = set(), []
    for q in queries:
        q["results"] = store.search(q["query"], q["k"])
        for hit in q["results"]:
            if hit["clause_id"] not in seen:
                seen.add(hit["clause_id"])
                clauses.append({**hit, "found_by": q["name"]})
    return queries, clauses


def run(llm: LLMClient, store: PolicyVectorStore, claim: dict) -> dict:
    queries, clauses = retrieve(store, claim)

    days_old = None
    if claim.get("expense_date"):
        days_old = (date.today() - date.fromisoformat(claim["expense_date"])).days

    context = "\n\n".join(
        f"[{c['clause_id']}] {c['title']} ({c['document']})\n{c['text']}" for c in clauses
    )
    user_prompt = (
        f"Today's date: {date.today().isoformat()}\n"
        f"Days between expense date and today: {days_old if days_old is not None else 'unknown'}\n\n"
        f"CLAIM FACTS:\n{facts_for_prompt(claim)}\n\n"
        f"RETRIEVED POLICY CLAUSES:\n{context}"
    )
    data = llm.ask_json(SYSTEM_PROMPT, user_prompt)
    result = verify(data, clauses)
    result.update({"queries": queries, "retrieved": clauses, "prompt_preview": user_prompt})
    return result


def verify(data: dict, clauses: list[dict]) -> dict:
    """Grounding check: keep only citations of clauses that were really retrieved."""
    allowed = {c["clause_id"] for c in clauses}
    removed = []

    def grounded(items):
        kept = []
        for item in items or []:
            if not isinstance(item, dict):
                continue
            if item.get("clause_id") in allowed:
                kept.append(item)
            else:
                removed.append(item.get("clause_id"))
        return kept

    violations = grounded(data.get("violations"))
    for v in violations:
        if v.get("severity") not in ("low", "medium", "high"):
            v["severity"] = "medium"
    checks = grounded(data.get("checks"))

    approval = str(data.get("approval_level") or "manager").lower()
    if approval not in ("auto", "manager", "finance_head"):
        approval = "manager"

    return {
        # A claim with violations can never be called compliant.
        "compliant": bool(data.get("compliant")) and not violations,
        "checks": checks,
        "violations": violations,
        "missing_info": [m for m in data.get("missing_info") or [] if isinstance(m, str)],
        "approval_level": approval,
        "reasoning": data.get("reasoning") or "",
        "cited_clauses": sorted({i["clause_id"] for i in checks + violations}),
        "ungrounded_citations_removed": [r for r in removed if r],
    }
