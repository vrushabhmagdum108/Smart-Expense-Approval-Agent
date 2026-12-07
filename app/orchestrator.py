"""
The Orchestrator - the 'manager' that runs the 4 agents in the right order.

    Claim text
        |
        v
  [1] Intake Agent  ->  structured claim
        |
        +------------------------+
        v                        v
  [2] Policy Agent (RAG)   [3] Fraud Agent       <- run AT THE SAME TIME (parallel)
        |                        |
        +-----------+------------+
                    v
           [4] Decision Agent  ->  APPROVE / REJECT / ESCALATE / NEEDS_INFO
                    |
                    v
             saved to database

`run_pipeline` is a generator: it YIELDS an event every time something
happens, so the web page can light up each agent live as it works.
"""
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from app import database
from app.agents import decision_agent, fraud_agent, intake_agent, policy_agent
from app.llm import LLMClient
from app.rag import PolicyVectorStore


def _timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, int((time.perf_counter() - start) * 1000)


def run_pipeline(llm: LLMClient, store: PolicyVectorStore, text: str,
                 employee: str = "", receipt_attached: bool = False):
    started = time.perf_counter()
    yield {"type": "start", "llm": llm.describe()}

    # ---------------- Agent 1: Intake
    yield {"type": "agent_start", "agent": "intake"}
    try:
        intake, ms = _timed(intake_agent.run, llm, text, employee, receipt_attached)
    except Exception as err:  # noqa: BLE001 - show any failure on the page
        yield {"type": "error", "agent": "intake", "message": str(err)}
        return
    claim = intake["extracted"]
    yield {"type": "agent_done", "agent": "intake", "ms": ms, "output": intake}

    # ---------------- Agents 2 + 3 in parallel
    yield {"type": "agent_start", "agent": "policy"}
    yield {"type": "agent_start", "agent": "fraud"}
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            pool.submit(_timed, policy_agent.run, llm, store, claim): "policy",
            pool.submit(_timed, fraud_agent.run, llm, claim): "fraud",
        }
        pending = set(futures)
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                name = futures[future]
                try:
                    output, ms = future.result()
                except Exception as err:  # noqa: BLE001
                    yield {"type": "error", "agent": name, "message": str(err)}
                    return
                results[name] = output
                yield {"type": "agent_done", "agent": name, "ms": ms, "output": output}

    # ---------------- Agent 4: Decision
    yield {"type": "agent_start", "agent": "decision"}
    try:
        decision, ms = _timed(decision_agent.run, llm, claim, results["policy"], results["fraud"])
    except Exception as err:  # noqa: BLE001
        yield {"type": "error", "agent": "decision", "message": str(err)}
        return
    yield {"type": "agent_done", "agent": "decision", "ms": ms, "output": decision}

    # ---------------- Save + final event
    full = {"intake": intake, "policy": results["policy"], "fraud": results["fraud"], "decision": decision}
    claim_id = database.save_claim(claim, decision, results["fraud"]["risk_score"], full)
    yield {
        "type": "final",
        "claim_id": claim_id,
        "decision": decision["decision"],
        "status": decision["status"],
        "total_ms": int((time.perf_counter() - started) * 1000),
    }
