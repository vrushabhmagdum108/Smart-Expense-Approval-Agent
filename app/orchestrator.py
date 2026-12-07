"""
The Orchestrator - the 'manager' that runs the agents in the right order.
(This is what LangGraph calls a graph: nodes = agents, edges = arrows.)

   Claim text
       |
  [0] Input Guard  (code: PII masking + prompt-injection check)
       |
  [1] Intake Agent  ->  structured claim
       |
       +-- amount missing? ----------------------> NEEDS_INFO   (CONDITIONAL EDGE)
       |
       +------------------------+
       v                        v
  [2] Policy Agent (RAG)   [3] Fraud Agent       <- PARALLEL (or sequential, see settings)
       |                        |
       +-----------+------------+
                   v
          [4] Decision Agent (+ optional reflection, + guardrails)
                   |
          [5] Judge (optional LLM-as-a-judge)
                   |
             saved to database

STATE: one shared dictionary travels through the graph. After every node we
save a CHECKPOINT (a copy of the state) - you can "time travel" through them
in the web page, like LangGraph's persistence.

`run_pipeline` is a generator: it YIELDS an event every time something
happens, so the web page can light up each agent live as it works.
"""
import copy
import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from app import database
from app.agents import decision_agent, fraud_agent, guard as guard_step, intake_agent, judge_agent, policy_agent
from app.llm import LLMClient, end_trace, start_trace
from app.rag import PolicyVectorStore
from app.settings import RunSettings

log = logging.getLogger("orchestrator")


def _traced(name, fn, *args, **kwargs):
    """Run one agent and return (output, trace). Runs in the agent's own thread."""
    start_trace()
    started = time.perf_counter()
    try:
        output = fn(*args, **kwargs)
    except Exception:
        end_trace()
        log.exception("%s agent failed", name)
        raise
    ms = int((time.perf_counter() - started) * 1000)
    calls = end_trace()
    trace = {
        "ms": ms,
        "llm_calls": calls,
        "calls": len([c for c in calls if c.get("kind") != "embed"]),
        "cached": len([c for c in calls if c.get("cached")]),
        "tokens_in": sum(c["tokens_in"] for c in calls),
        "tokens_out": sum(c["tokens_out"] for c in calls),
    }
    log.info("%s agent done in %d ms (%d LLM call(s), %d tokens)",
             name, ms, trace["calls"], trace["tokens_in"] + trace["tokens_out"])
    return output, trace


def run_pipeline(llm: LLMClient, store: PolicyVectorStore, text: str, employee: str = "",
                 receipt_attached: bool = False, settings: RunSettings | None = None, save: bool = True):
    settings = settings or RunSettings()
    ag = settings.agents
    started = time.perf_counter()
    traces: dict = {}
    state: dict = {}
    checkpoints: list[dict] = []

    def checkpoint(node: str, changes: dict) -> dict:
        state.update(changes)
        cp = {"version": len(checkpoints) + 1, "node": node, "changes": sorted(changes),
              "state": copy.deepcopy(state)}
        checkpoints.append(cp)
        return {"type": "state", **cp}

    log.info("new claim from %r: %s", employee or "unknown", text[:120])
    yield {"type": "start", "llm": llm.describe(), "settings": settings.model_dump()}
    yield checkpoint("start", {"employee": employee or None, "text": text})

    # ---------------- Step 0: Input guard (no LLM)
    yield {"type": "agent_start", "agent": "guard"}
    t0 = time.perf_counter()
    guard = guard_step.run(text, settings.safety.pii_masking, settings.safety.injection_guard)
    traces["guard"] = {"ms": int((time.perf_counter() - t0) * 1000), "llm_calls": [], "calls": 0, "cached": 0,
                       "tokens_in": 0, "tokens_out": 0}
    yield {"type": "agent_done", "agent": "guard", "ms": traces["guard"]["ms"], "trace": traces["guard"],
           "output": guard}
    yield checkpoint("guard", {"text_sent_to_llm": guard["clean_text"], "pii_masked": len(guard["pii_found"]),
                               "injection_detected": guard["injection_detected"]})

    # ---------------- Agent 1: Intake
    yield {"type": "agent_start", "agent": "intake"}
    try:
        intake, traces["intake"] = _traced("intake", intake_agent.run, llm, text, employee, receipt_attached,
                                           ag.prompt_style, guard["clean_text"])
    except Exception as err:  # noqa: BLE001 - show any failure on the page
        yield {"type": "error", "agent": "intake", "message": str(err)}
        return
    claim = intake["extracted"]
    if settings.safety.pii_masking:
        claim["raw_text"] = guard["clean_text"]     # never store personal data in the database
    yield {"type": "agent_done", "agent": "intake", "ms": traces["intake"]["ms"], "trace": traces["intake"],
           "output": intake}
    yield checkpoint("intake", {k: claim.get(k) for k in ("employee", "amount_inr", "vendor", "expense_date",
                                                          "category", "receipt_attached")})

    results: dict = {}
    # ---------------- CONDITIONAL EDGE: no amount -> straight to NEEDS_INFO
    if ag.conditional_routing and not claim.get("amount_inr"):
        for name in ("policy", "fraud"):
            yield {"type": "agent_skipped", "agent": name,
                   "reason": "Conditional routing: no amount, so this agent is not needed."}
        decision = decision_agent.needs_info_without_llm(claim)
        traces["decision"] = {"ms": 0, "llm_calls": [], "calls": 0, "cached": 0, "tokens_in": 0, "tokens_out": 0}
        yield {"type": "agent_start", "agent": "decision"}
        yield {"type": "agent_done", "agent": "decision", "ms": 0, "trace": traces["decision"], "output": decision,
               "route": "conditional"}
        yield checkpoint("decision", {"decision": decision["decision"], "status": decision["status"],
                                      "route": "intake → NEEDS_INFO (skipped policy + fraud)"})
    else:
        # ---------------- Agents 2 + 3 (parallel or sequential)
        def policy_job():
            return _traced("policy", policy_agent.run, llm, store, claim, settings.rag, ag.prompt_style)

        def fraud_job():
            if ag.fraud_mode == "react":
                return _traced("fraud", fraud_agent.run_react, llm, claim, ag.react_max_steps, ag.prompt_style)
            return _traced("fraud", fraud_agent.run, llm, claim, ag.prompt_style)

        jobs = [("policy", policy_job), ("fraud", fraud_job)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            if ag.parallel:
                for name, _ in jobs:
                    yield {"type": "agent_start", "agent": name}
                futures = {pool.submit(job): name for name, job in jobs}
                pending = set(futures)
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        name = futures[future]
                        try:
                            output, traces[name] = future.result()
                        except Exception as err:  # noqa: BLE001
                            for other in pending:
                                other.cancel()
                            yield {"type": "error", "agent": name, "message": str(err)}
                            return
                        results[name] = output
                        yield {"type": "agent_done", "agent": name, "ms": traces[name]["ms"],
                               "trace": traces[name], "output": output}
            else:
                for name, job in jobs:
                    yield {"type": "agent_start", "agent": name}
                    try:
                        output, traces[name] = pool.submit(job).result()
                    except Exception as err:  # noqa: BLE001
                        yield {"type": "error", "agent": name, "message": str(err)}
                        return
                    results[name] = output
                    yield {"type": "agent_done", "agent": name, "ms": traces[name]["ms"],
                           "trace": traces[name], "output": output}

        # an injection attempt is also a fraud signal
        if guard["injection_detected"]:
            results["fraud"]["checks"].append({
                "check": "Prompt-injection attempt", "triggered": True, "points": 40, "by": "guard",
                "detail": f"Text tried to instruct the AI: {', '.join(guard['injection_matches'])}"})
            results["fraud"]["risk_score"] = min(100, sum(c["points"] for c in results["fraud"]["checks"]
                                                          if c["triggered"]))
            results["fraud"]["risk_level"] = fraud_agent.level_of(results["fraud"]["risk_score"])

        yield checkpoint("policy + fraud", {
            "policy_compliant": results["policy"]["compliant"],
            "approval_level": results["policy"]["approval_level"],
            "cited_clauses": results["policy"]["cited_clauses"],
            "risk_score": results["fraud"]["risk_score"],
            "risk_level": results["fraud"]["risk_level"]})

        # ---------------- Agent 4: Decision
        yield {"type": "agent_start", "agent": "decision"}
        try:
            decision, traces["decision"] = _traced(
                "decision", decision_agent.run, llm, claim, results["policy"], results["fraud"],
                ag.prompt_style, ag.reflection, guard)
        except Exception as err:  # noqa: BLE001
            yield {"type": "error", "agent": "decision", "message": str(err)}
            return
        yield {"type": "agent_done", "agent": "decision", "ms": traces["decision"]["ms"],
               "trace": traces["decision"], "output": decision}
        yield checkpoint("decision", {"llm_decision": decision["llm_decision"], "decision": decision["decision"],
                                      "status": decision["status"],
                                      "guardrails": len(decision["guardrails_applied"])})

    # ---------------- Step 5: Judge (optional)
    judge = None
    if ag.judge:
        yield {"type": "agent_start", "agent": "judge"}
        try:
            judge, traces["judge"] = _traced("judge", judge_agent.run, llm, claim, results.get("policy"),
                                             results.get("fraud"), decision)
        except Exception as err:  # noqa: BLE001
            yield {"type": "error", "agent": "judge", "message": str(err)}
            return
        yield {"type": "agent_done", "agent": "judge", "ms": traces["judge"]["ms"], "trace": traces["judge"],
               "output": judge}
        yield checkpoint("judge", {"judge_verdict": judge["verdict"], "judge_average": judge["average"]})

    # ---------------- Save + final event
    total_ms = int((time.perf_counter() - started) * 1000)
    totals = {
        "total_ms": total_ms,
        "llm_calls": sum(t["calls"] for t in traces.values()),
        "cached_calls": sum(t.get("cached", 0) for t in traces.values()),
        "tokens_in": sum(t["tokens_in"] for t in traces.values()),
        "tokens_out": sum(t["tokens_out"] for t in traces.values()),
        "model": "{provider} / {model}".format(**llm.describe()),
        "notes": list(getattr(llm, "notes", [])),
    }
    full = {"guard": guard, "intake": intake, "policy": results.get("policy"), "fraud": results.get("fraud"),
            "decision": decision, "judge": judge, "traces": traces, "totals": totals,
            "settings": settings.model_dump(), "checkpoints": checkpoints}
    claim_id = None
    if save:
        claim_id = database.save_claim(claim, decision, (results.get("fraud") or {}).get("risk_score", 0), full)
        log.info("claim #%d -> %s (%d ms, %d tokens)", claim_id, decision["status"], total_ms,
                 totals["tokens_in"] + totals["tokens_out"])
    yield {
        "type": "final",
        "claim_id": claim_id,
        "decision": decision["decision"],
        "status": decision["status"],
        **totals,
    }
