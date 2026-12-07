"""
Run ONE claim through the 4 agents in the terminal (no browser needed).
Handy for debugging: put breakpoints in app/agents/*.py and run this.

Usage:
    python -m app.cli "Uber from office to client site yesterday, Rs 640"
    python -m app.cli --employee "Priya Patel" --receipt "IndiGo flight Mumbai to Bengaluru, Rs 6200"
"""
import argparse
import json
import logging
import sys

from app import database
from app.llm import LLMClient, LLMError
from app.orchestrator import run_pipeline
from app.rag import store


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one expense claim through the agents.")
    parser.add_argument("text", help="the expense, written in plain words")
    parser.add_argument("--employee", default="", help="employee name")
    parser.add_argument("--receipt", action="store_true", help="tick the 'receipt attached' box")
    parser.add_argument("--json", action="store_true", help="print the full JSON of every agent")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # so the rupee sign prints on Windows

    logging.getLogger().addHandler(logging.NullHandler())   # keep the terminal output clean
    database.init_db()
    store.build()
    try:
        llm = LLMClient()
    except LLMError as err:
        print(f"ERROR: {err}")
        return 1

    for event in run_pipeline(llm, store, args.text, args.employee, args.receipt):
        kind = event["type"]
        if kind == "start":
            print(f"LLM: {event['llm']['provider']} / {event['llm']['model']}\n")
        elif kind == "agent_start":
            print(f"... {event['agent']} agent working")
        elif kind == "agent_done":
            out = event["output"]
            trace = event.get("trace", {})
            print(f"[done] {event['agent']} agent ({event['ms']} ms, "
                  f"{trace.get('tokens_in', 0) + trace.get('tokens_out', 0)} tokens)")
            if args.json:
                print(json.dumps({k: v for k, v in out.items() if k != "prompt_preview"},
                                 indent=2, ensure_ascii=False, default=str))
            elif event["agent"] == "intake":
                x = out["extracted"]
                print(f"       {x['category']} | {x['amount_inr']} INR | {x['vendor']} | {x['expense_date']}")
            elif event["agent"] == "policy":
                print(f"       retrieved: {[c['clause_id'] for c in out['retrieved']]}")
                print(f"       compliant={out['compliant']} approval={out['approval_level']} "
                      f"violations={[v['clause_id'] for v in out['violations']]}")
            elif event["agent"] == "fraud":
                print(f"       risk {out['risk_score']}/100 ({out['risk_level']})")
            elif event["agent"] == "decision":
                print(f"       LLM said {out['llm_decision']} -> final {out['decision']}")
                for g in out["guardrails_applied"]:
                    print(f"       guardrail: {g['rule']}")
                print(f"       {out['explanation']}")
        elif kind == "error":
            print(f"ERROR in {event['agent']} agent: {event['message']}")
            return 1
        elif kind == "final":
            print(f"\nSaved as claim #{event['claim_id']} -> {event['status']} "
                  f"({event['total_ms']} ms, {event['llm_calls']} LLM calls, "
                  f"{event['tokens_in'] + event['tokens_out']} tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
