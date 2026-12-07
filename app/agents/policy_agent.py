"""
AGENT 2 - Policy Compliance Agent (uses RAG)

Job: check the claim against the company's written expense policy.

How (each step is shown on the web page):
  1. QUERY      - build a search query from the claim
                  (optional: QUERY REWRITING - the LLM rewrites it into policy words)
  2. RETRIEVE   - search the policy vector store: keyword (TF-IDF), dense
                  (embeddings) or hybrid, keep the top-K above the threshold
                  (optional: RE-RANKING - the LLM re-orders the candidates by relevance)
  3. AUGMENT    - put only those retrieved clauses into the prompt
  4. GENERATE   - the LLM checks the claim against them and must cite clause IDs
  5. VERIFY     - plain code drops any citation that was not retrieved,
                  so the agent cannot invent policy (hallucination guard)
"""
import json
from datetime import date

from app import config
from app.agents.intake_agent import facts_for_prompt
from app.agents.prompting import apply_style, reasoning_of
from app.llm import LLMClient
from app.rag import PolicyVectorStore
from app.settings import RagSettings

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

EXAMPLES = [
    ("CLAIM: travel, Uber, amount_inr 640, receipt yes, 1 day old\nCLAUSES: [TRV-3] cabs up to 1,500/day, "
     "[GEN-1] receipt above 500, [GEN-6] up to 10,000 auto-approve",
     {"compliant": True, "checks": [{"clause_id": "TRV-3", "result": "pass", "note": "640 is under the 1,500 limit"},
                                    {"clause_id": "GEN-1", "result": "pass", "note": "Receipt attached"}],
      "violations": [], "missing_info": [], "approval_level": "auto",
      "reasoning": "A small cab ride within the daily limit with a receipt."}),
]

REWRITE_PROMPT = """You turn an expense claim into a short search query for a company expense-policy
search engine. Use the words a policy document would use (e.g. "taxi", "hotel per night",
"client entertainment per attendee", "receipt", "alcohol"). 4 to 12 words.
Reply with ONLY: {"query": "..."}"""

RERANK_PROMPT = """You are a re-ranker. Given an expense claim and candidate policy clauses, score how
useful each clause is for deciding whether THIS claim is allowed (0 = useless, 10 = essential).
Reply with ONLY: {"scores": [{"clause_id": "...", "score": 0-10}]}"""


def run(llm: LLMClient, store: PolicyVectorStore, claim: dict, rag: RagSettings | None = None,
        style: str = "zero_shot") -> dict:
    rag = rag or RagSettings()
    steps = []

    # 1. QUERY (+ optional rewriting)
    base_query = build_query(claim)
    query = base_query
    if rag.query_rewrite:
        rewritten = str(llm.ask_json(REWRITE_PROMPT, f"CLAIM FACTS:\n{facts_for_prompt(claim)}").get("query", ""))
        if rewritten.strip():
            query = rewritten.strip()
        steps.append({"step": "Query rewriting", "detail": f"\"{base_query}\" → \"{query}\""})

    # 2. RETRIEVE (+ optional re-ranking)
    fetch_k = min(10, rag.top_k * 2) if rag.rerank else rag.top_k
    specific = store.search(query, fetch_k, rag.method, rag.alpha, rag.threshold, llm)
    general_query = "receipt required submission deadline approval levels amount limit"
    if claim.get("currency") and claim["currency"] != "INR":
        general_query += " foreign currency conversion"
    general = store.search(general_query, 3, "tfidf", rag.alpha, 0.0)
    steps.append({"step": "Retrieval", "detail": f"{rag.method} search, top-{fetch_k}, threshold "
                  f"{rag.threshold}: {len(specific)} clause(s) about this claim + {len(general)} general rule(s)"})

    if rag.rerank and len(specific) > 1:
        before = [c["clause_id"] for c in specific]
        specific = rerank(llm, claim, specific)[:rag.top_k]
        steps.append({"step": "LLM re-ranking", "detail": f"{' > '.join(before)}  →  "
                      f"{' > '.join(c['clause_id'] for c in specific)} (kept top-{rag.top_k})"})

    seen, clauses = set(), []
    for found_by, hits in (("claim search", specific), ("general rules", general)):
        for hit in hits:
            if hit["clause_id"] not in seen:
                seen.add(hit["clause_id"])
                clauses.append({**hit, "found_by": found_by})

    # 3-4. AUGMENT + GENERATE
    days_old = None
    if claim.get("expense_date"):
        days_old = (date.today() - date.fromisoformat(claim["expense_date"])).days
    context = "\n\n".join(f"[{c['clause_id']}] {c['title']} ({c['document']})\n{c['text']}" for c in clauses) \
        or "No policy clause was retrieved."
    user_prompt = (
        f"Today's date: {date.today().isoformat()}\n"
        f"Days between expense date and today: {days_old if days_old is not None else 'unknown'}\n\n"
        f"CLAIM FACTS:\n{facts_for_prompt(claim)}\n\n"
        f"RETRIEVED POLICY CLAUSES:\n{context}"
    )
    system = apply_style(SYSTEM_PROMPT, style, EXAMPLES)
    data = llm.ask_json(system, user_prompt)

    # 5. VERIFY
    result = verify(data, clauses)
    steps.append({"step": "Citation check", "detail": (
        f"removed invented clause(s): {', '.join(result['ungrounded_citations_removed'])}"
        if result["ungrounded_citations_removed"] else "every cited clause was really retrieved ✓")})
    result.update({
        "query": query,
        "queries": [{"name": "claim search", "query": query, "method": rag.method},
                    {"name": "general rules", "query": general_query, "method": "tfidf"}],
        "retrieved": clauses,
        "rag_steps": steps,
        "reasoning_steps": reasoning_of(data),
        "prompt_preview": f"SYSTEM:\n{system}\n\nUSER:\n{user_prompt}",
    })
    return result


def build_query(claim: dict) -> str:
    return " ".join(
        str(v) for v in (
            config.CATEGORY_HINTS.get(claim.get("category"), ""),
            claim.get("vendor"),
            claim.get("description"),
            claim.get("business_purpose"),
            claim.get("city"),
        ) if v
    )


def rerank(llm: LLMClient, claim: dict, hits: list[dict]) -> list[dict]:
    listing = "\n".join(f"[{h['clause_id']}] {h['title']}: {h['text'][:300]}" for h in hits)
    data = llm.ask_json(RERANK_PROMPT, f"CLAIM FACTS:\n{facts_for_prompt(claim)}\n\nCANDIDATES:\n{listing}")
    scores = {}
    for item in data.get("scores") or []:
        if isinstance(item, dict) and item.get("clause_id"):
            try:
                scores[item["clause_id"]] = float(item.get("score", 0))
            except (TypeError, ValueError):
                pass
    for h in hits:
        h["rerank_score"] = scores.get(h["clause_id"], 0.0)
    return sorted(hits, key=lambda h: (-h["rerank_score"], -h["score"]))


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


def summary_json(policy: dict) -> str:
    keys = ("compliant", "violations", "missing_info", "approval_level", "reasoning", "cited_clauses")
    return json.dumps({k: policy.get(k) for k in keys}, ensure_ascii=False, indent=2)
