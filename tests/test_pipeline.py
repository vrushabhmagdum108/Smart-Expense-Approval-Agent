"""
Tests that check the PLUMBING of the system without calling a real LLM.

A FakeLLM returns fixed JSON so we can test what our own code does:
RAG retrieval, fraud maths, guardrails, citation checks, database, API.
(The real reasoning is done by the real LLM when you run the app.)

Run:  python -m pytest -q
"""
import json
from datetime import date, timedelta

import pytest

from app import config, database
from app.agents import decision_agent, fraud_agent, policy_agent
from app.orchestrator import run_pipeline
from app.rag import store


class FakeLLM:
    """Pretends to be the LLM: answers each agent with a canned JSON reply."""

    def __init__(self, intake=None, policy=None, fraud=None, decision=None):
        self.replies = {
            "Intake": intake or {},
            "Policy": policy or {"compliant": True, "checks": [], "violations": [],
                                 "approval_level": "auto", "reasoning": "ok"},
            "Fraud": fraud or {"plausibility_concern": False, "severity": "none", "reason": "fine"},
            "Decision": decision or {"decision": "APPROVE", "confidence": 0.9, "explanation": "ok",
                                     "message_to_employee": "ok", "key_factors": []},
        }
        self.calls = []

    def describe(self):
        return {"provider": "fake", "model": "fake", "configured": True}

    def is_configured(self):
        return True

    def ask_json(self, system, user):
        for key, reply in self.replies.items():
            if f"You are the {key}" in system:
                self.calls.append((key, user))
                return reply
        raise AssertionError("unknown agent prompt")


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    database.init_db()
    store.build()


def test_rag_finds_right_clauses():
    assert store.search("hotel stay nights Mumbai", 1)[0]["clause_id"] == "LDG-1"
    assert store.search("uber cab taxi", 1)[0]["clause_id"] == "TRV-3"
    assert store.search("client entertainment dinner with clients", 1)[0]["clause_id"] == "MEAL-2"
    assert store.search("gym membership", 1)[0]["clause_id"] == "GEN-4"


def test_full_pipeline_approves_small_compliant_claim():
    llm = FakeLLM(intake={"amount": 640, "currency": "INR", "vendor": "Uber",
                          "expense_date": (date.today() - timedelta(days=1)).isoformat(),
                          "category": "travel", "description": "cab", "receipt_attached": True})
    events = list(run_pipeline(llm, store, "Uber ₹640 yesterday", "Rahul Sharma", True))
    types = [e["type"] for e in events]
    assert types[0] == "start" and types[-1] == "final"
    done = [e["agent"] for e in events if e["type"] == "agent_done"]
    assert done[0] == "intake" and done[-1] == "decision" and set(done) == {"intake", "policy", "fraud", "decision"}
    assert events[-1]["status"] == "APPROVED"
    saved = database.get_claim(events[-1]["claim_id"])
    assert saved["result"]["intake"]["extracted"]["amount_inr"] == 640
    # The policy prompt must contain the retrieved cab clause (RAG -> prompt).
    policy_prompt = [u for k, u in llm.calls if k == "Policy"][0]
    assert "TRV-3" in policy_prompt


def test_duplicate_detected_from_history():
    seeded = [c for c in database.list_claims() if c["vendor"] == "IndiGo"][0]
    claim = {"employee": "Priya Patel", "amount_inr": seeded["amount_inr"], "vendor": "IndiGo",
             "category": "travel", "expense_date": seeded["expense_date"]}
    out = fraud_agent.run(FakeLLM(), claim)
    dup = [c for c in out["checks"] if c["check"] == "Duplicate claim"][0]
    assert dup["triggered"] and out["risk_score"] >= 50


def test_guardrail_blocks_risky_auto_approval():
    claim = {"amount_inr": 5000}
    final, applied = decision_agent.apply_guardrails(
        "APPROVE", claim, {"compliant": True, "approval_level": "auto"}, {"risk_level": "HIGH", "risk_score": 75})
    assert final == "ESCALATE" and applied


def test_guardrail_blocks_over_limit_auto_approval():
    final, _ = decision_agent.apply_guardrails(
        "APPROVE", {"amount_inr": 28500}, {"compliant": True, "approval_level": "auto"},
        {"risk_level": "LOW", "risk_score": 0})
    assert final == "ESCALATE"


def test_missing_amount_needs_info():
    final, _ = decision_agent.apply_guardrails(
        "APPROVE", {"amount_inr": None}, {"compliant": True, "approval_level": "auto"},
        {"risk_level": "LOW", "risk_score": 0})
    assert final == "NEEDS_INFO"


def test_citation_check_removes_invented_clause():
    clauses = [{"clause_id": "TRV-3"}]
    out = policy_agent.verify({"compliant": True, "checks": [{"clause_id": "TRV-3", "result": "pass"},
                                                             {"clause_id": "XYZ-9", "result": "pass"}],
                               "violations": [], "approval_level": "auto"}, clauses)
    assert out["cited_clauses"] == ["TRV-3"] and out["ungrounded_citations_removed"] == ["XYZ-9"]


def test_violation_means_not_compliant():
    out = policy_agent.verify({"compliant": True, "violations": [{"clause_id": "GEN-4", "issue": "fine"}],
                               "approval_level": "auto"}, [{"clause_id": "GEN-4"}])
    assert out["compliant"] is False


def test_currency_conversion_in_intake():
    from app.agents.intake_agent import normalise
    extracted, notes = normalise({"amount": 20, "currency": "USD", "category": "software"}, "x", "Amit", False)
    assert extracted["amount_inr"] == 20 * config.FX_TO_INR["USD"] and notes


def test_api_endpoints(monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main
    fake = FakeLLM(intake={"amount": 900, "currency": "INR", "vendor": "Cafe", "category": "meals",
                           "expense_date": date.today().isoformat()})
    monkeypatch.setattr(main, "get_llm", lambda: fake)
    with TestClient(main.app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/health").json()["policy_clauses"] > 20
        res = client.post("/api/claims/stream", json={"text": "Lunch ₹900", "employee": "Rahul Sharma"})
        events = [json.loads(line[6:]) for line in res.text.split("\n\n") if line.startswith("data: ")]
        assert events[-1]["type"] == "final"
        cid = events[-1]["claim_id"]
        assert client.post(f"/api/claims/{cid}/review", json={"action": "reject"}).json()["status"] == "REJECTED"
        assert client.post("/api/rag/search", json={"query": "hotel"}).json()[0]["clause_id"].startswith("LDG")
        bad = client.post("/api/policies", json={"file": "x", "content": "no clauses in here at all"})
        assert bad.status_code == 400


def test_duplicate_found_even_without_date():
    """Employee forgot the date: still compare with recent claims (uses today)."""
    claim = {"employee": "Priya Patel", "amount_inr": 6200, "vendor": "IndiGo", "category": "travel",
             "expense_date": None}
    out = fraud_agent.run(FakeLLM(), claim)
    assert [c for c in out["checks"] if c["check"] == "Duplicate claim"][0]["triggered"]


def test_history_with_missing_amount_does_not_crash():
    database.save_claim({"employee": "Rahul Sharma", "raw_text": "lunch", "amount_inr": None},
                        {"decision": "NEEDS_INFO", "status": "NEEDS_INFO"}, 0, {})
    out = fraud_agent.run(FakeLLM(), {"employee": "Rahul Sharma", "amount_inr": 500, "category": "meals"})
    assert out["risk_level"] in ("LOW", "MEDIUM", "HIGH")


def test_pick_model_choices():
    from app.llm import pick_model
    gem = ["gemini-2.5-flash", "gemini-3.6-flash", "gemini-3.6-flash-lite", "gemini-3.7-flash-preview",
           "gemini-embedding-001", "gemini-3.1-pro"]
    assert pick_model("gemini", gem) == "gemini-3.6-flash"
    assert pick_model("groq", ["whisper-large-v3", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]) == "openai/gpt-oss-20b"
    assert pick_model("openai", ["gpt-4o", "gpt-4o-mini", "gpt-5-mini", "text-embedding-3-small"]) == "gpt-5-mini"
    assert pick_model("anthropic", ["claude-opus-4-1", "claude-haiku-4-5"]) == "claude-haiku-4-5"
    assert pick_model("ollama", []) is None


def test_retired_model_switches_automatically(monkeypatch):
    from app import llm as llm_mod
    client = llm_mod.LLMClient(provider="groq")
    client.user_chose_model = False
    monkeypatch.setenv("GROQ_API_KEY", "x")
    calls = []

    def fake_call(system, user):
        calls.append(client.model)
        if client.model == config.DEFAULT_MODELS["groq"]:
            raise llm_mod.ModelNotFound("decommissioned")
        return '{"ok": true}'

    monkeypatch.setattr(client, "_call_groq", fake_call)
    monkeypatch.setattr(client, "list_models", lambda: ["whisper-large-v3", "qwen/qwen3-32b"])
    assert client.ask_json("s", "u") == {"ok": True}
    assert calls == [config.DEFAULT_MODELS["groq"], "qwen/qwen3-32b"]


def test_parse_json_variants():
    from app.llm import parse_json
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": 2} hope this helps') == {"a": 2}
    assert parse_json('<think>hmm</think>{"a": 3}') == {"a": 3}
    with pytest.raises(ValueError):
        parse_json("no json here")


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(response=self)


@pytest.mark.parametrize("provider,reply", [
    ("gemini", {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True},
                                                      {"text": '{"x": 1}'}]}}]}),
    ("openai", {"choices": [{"message": {"content": '{"x": 1}'}}]}),
    ("groq", {"choices": [{"message": {"content": '{"x": 1}'}}]}),
    ("anthropic", {"content": [{"type": "text", "text": '{"x": 1}'}]}),
    ("ollama", {"message": {"content": '{"x": 1}'}}),
])
def test_each_provider_request_and_reply(monkeypatch, provider, reply):
    from app import llm as llm_mod
    for key in ("GEMINI_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(key, "test-key")
    sent = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.update(url=url, body=json, headers=headers or {})
        return FakeResponse(200, reply)

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    client = llm_mod.LLMClient(provider=provider)
    assert client.ask_json("system text", "user text") == {"x": 1}
    body = sent["body"]
    assert "system text" in json.dumps(body) and "user text" in json.dumps(body)
    if provider in ("openai", "groq"):
        assert sent["headers"]["Authorization"] == "Bearer test-key"
    if provider == "anthropic":
        assert sent["headers"]["x-api-key"] == "test-key" and body["model"]
    if provider == "gemini":
        assert sent["headers"]["x-goog-api-key"] == "test-key" and client.model in sent["url"]


def test_json_mode_fallback_when_unsupported(monkeypatch):
    from app import llm as llm_mod
    monkeypatch.setenv("GROQ_API_KEY", "k")
    bodies = []

    def fake_post(url, json=None, headers=None, timeout=None):
        bodies.append(json)
        if "response_format" in json:
            return FakeResponse(400, {"error": {"message": "response_format json_object not supported"}})
        return FakeResponse(200, {"choices": [{"message": {"content": 'ok {"y": 2}'}}]})

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    client = llm_mod.LLMClient(provider="groq")
    assert client.ask_json("s", "u") == {"y": 2}
    assert "response_format" in bodies[0] and "response_format" not in bodies[-1]


def test_bad_key_gives_clear_message(monkeypatch):
    from app import llm as llm_mod
    monkeypatch.setenv("OPENAI_API_KEY", "bad")
    monkeypatch.setattr(llm_mod.requests, "post",
                        lambda *a, **k: FakeResponse(401, {"error": {"message": "Incorrect API key"}}))
    with pytest.raises(llm_mod.LLMError, match="rejected the API key"):
        llm_mod.LLMClient(provider="openai").ask_json("s", "u")
