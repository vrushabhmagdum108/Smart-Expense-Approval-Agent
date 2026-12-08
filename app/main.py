"""
Web server (FastAPI). Serves the web page and a small JSON API.

Run:  python -m app.main      then open  http://localhost:8000
"""
import csv
import io
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from datetime import date

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import config, database
from app.llm import (LLMClient, LLMError, approx_tokens, clear_cache, configured_providers, end_trace,
                     start_trace)
from app.orchestrator import run_pipeline
from app.rag import split_into_chunks, store
from app.settings import GenParams, RagSettings, RunSettings
from app.voice import router as voice_router

APP_VERSION = "2.0.0"
log = logging.getLogger("server")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    config.setup_logging()
    database.init_db()          # create tables + sample history on first run
    clauses = store.build()     # build the policy vector store (RAG index)
    try:
        info = LLMClient().describe()
        key = "OK" if info["configured"] else "MISSING - add it to .env"
        log.info("LLM provider=%s model=%s key=%s", info["provider"], info["model"], key)
    except LLMError as err:
        log.error("%s", err)
    log.info("indexed %d policy clauses, %d claims in database", clauses, database.count_claims())
    yield


app = FastAPI(title="Smart Expense Approval Agent", version=APP_VERSION, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")
app.include_router(voice_router)   # phone-call agent tools (see app/voice.py)


def get_llm(settings: RunSettings | None = None) -> LLMClient:
    """One LLM client per request, using the provider/model/parameters chosen in the page."""
    settings = settings or RunSettings()
    try:
        return LLMClient(settings.provider or None, settings.model or None, settings.gen, settings.cache)
    except LLMError as err:
        raise HTTPException(400, str(err)) from err


def require_key(llm: LLMClient) -> None:
    if not llm.is_configured():
        raise HTTPException(400, f"No API key for '{llm.provider}'. Copy .env.example to .env and add it.")


# ------------------------------------------------------------------ pages
@app.get("/")
def index():
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    try:
        llm = LLMClient().describe()
    except LLMError as err:
        llm = {"provider": config.LLM_PROVIDER, "model": "", "configured": False, "error": str(err),
               "params": [], "embeddings": False}
    return {"llm": llm, "providers": configured_providers(), "policy_clauses": len(store.chunks),
            "claims": database.count_claims(), "version": APP_VERSION}


class TestIn(BaseModel):
    provider: str = ""
    model: str = ""


@app.post("/api/llm/test")
def llm_test(body: TestIn | None = None):
    """Makes one tiny real LLM call to prove the key + model work."""
    body = body or TestIn()
    llm = get_llm(RunSettings(provider=body.provider, model=body.model))
    require_key(llm)
    try:
        return llm.ping()
    except LLMError as err:
        raise HTTPException(400, str(err)) from err


@app.post("/api/cache/clear")
def cache_clear():
    return {"cleared": clear_cache()}


# ------------------------------------------------------------------ claims
class ClaimIn(BaseModel):
    text: str = Field(min_length=3, max_length=2000)
    employee: str = Field("", max_length=80)
    receipt_attached: bool = False
    settings: RunSettings = Field(default_factory=RunSettings)


@app.post("/api/claims/stream")
def submit_claim(claim: ClaimIn):
    """Runs the agents and streams each step to the browser (Server-Sent Events)."""
    llm = get_llm(claim.settings)
    require_key(llm)

    def events():
        for event in run_pipeline(llm, store, claim.text, claim.employee, claim.receipt_attached, claim.settings):
            yield f"data: {json.dumps(event, default=str, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/claims")
def claims():
    return database.list_claims()


CSV_COLUMNS = ["id", "created_at", "employee", "raw_text", "amount_inr", "vendor", "expense_date",
               "category", "decision", "status", "risk_score", "reviewer_note", "source"]


@app.get("/api/claims.csv")
def claims_csv():
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(database.list_claims())
    # The BOM makes Excel open the file as UTF-8 (so the rupee sign shows correctly).
    return Response("﻿" + buffer.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="expense_claims_{date.today()}.csv"'})


@app.get("/api/claims/{claim_id}")
def claim_detail(claim_id: int):
    claim = database.get_claim(claim_id)
    if not claim:
        raise HTTPException(404, "Claim not found")
    return claim


class ReviewIn(BaseModel):
    action: str = Field(pattern="^(approve|reject)$")
    note: str = Field("", max_length=300)


@app.post("/api/claims/{claim_id}/review")
def review(claim_id: int, body: ReviewIn):
    if not database.get_claim(claim_id):
        raise HTTPException(404, "Claim not found")
    return database.review_claim(claim_id, body.action, body.note)


@app.post("/api/reset")
def reset():
    database.reset()
    return {"ok": True, "claims": database.count_claims()}


# ------------------------------------------------------------------ policies / RAG
@app.get("/api/policies")
def policies():
    docs = []
    for path in sorted(config.POLICIES_DIR.glob("*.md")):
        chunks = [c.to_dict() for c in store.chunks if c.file == path.name]
        docs.append({"file": path.name, "content": path.read_text(encoding="utf-8"), "clauses": chunks})
    return docs


class PolicyIn(BaseModel):
    file: str = Field(min_length=1, max_length=80)
    content: str = Field(min_length=10, max_length=50_000)


@app.post("/api/policies")
def save_policy(body: PolicyIn):
    name = re.sub(r"[^a-zA-Z0-9_\-]", "_", body.file.strip().removesuffix(".md")) + ".md"
    found = split_into_chunks(name, body.content)
    if not found:
        raise HTTPException(400, "No clauses found. Each clause needs a heading like '## ABC-1: Title' "
                                 "followed by its text.")
    (config.POLICIES_DIR / name).write_text(body.content, encoding="utf-8")
    count = store.build()
    return {"file": name, "clauses": [c.clause_id for c in found], "total_clauses": count}


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    rag: RagSettings = Field(default_factory=RagSettings)
    provider: str = ""


@app.post("/api/rag/search")
def rag_search(body: SearchIn):
    """The RAG Lab: same search the Policy Agent does, plus how the query becomes a vector."""
    llm = None
    if body.rag.method != "tfidf":
        llm = get_llm(RunSettings(provider=body.provider))
        require_key(llm)
    start_trace()
    started = time.perf_counter()
    try:
        hits = store.search(body.query, body.rag.top_k, body.rag.method, body.rag.alpha, body.rag.threshold, llm)
    except LLMError as err:
        end_trace()
        raise HTTPException(400, str(err)) from err
    calls = end_trace()
    return {"hits": hits, "explain": store.explain(body.query), "ms": int((time.perf_counter() - started) * 1000),
            "embedding_calls": len(calls), "total_chunks": len(store.chunks)}


# ------------------------------------------------------------------ playground
class PlaygroundIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    system: str = Field("You are a helpful assistant.", max_length=2000)
    gen: GenParams = Field(default_factory=GenParams)
    n: int = Field(3, ge=1, le=5)
    provider: str = ""
    model: str = ""


@app.post("/api/playground")
def playground(body: PlaygroundIn):
    """Run the SAME prompt n times to see the effect of temperature / top-p / top-k / max tokens."""
    llm = get_llm(RunSettings(provider=body.provider, model=body.model, gen=body.gen))
    require_key(llm)
    outputs = []
    for _ in range(body.n):
        start_trace()
        started = time.perf_counter()
        try:
            text = llm.ask_text(body.system, body.prompt)
        except LLMError as err:
            end_trace()
            raise HTTPException(400, str(err)) from err
        call = (end_trace() or [{}])[-1]
        outputs.append({"text": text, "ms": int((time.perf_counter() - started) * 1000),
                        "tokens_in": call.get("tokens_in", 0), "tokens_out": call.get("tokens_out", 0),
                        "truncated": call.get("truncated", False)})
    distinct = len({o["text"].strip() for o in outputs})
    return {"outputs": outputs, "distinct": distinct, "model": f"{llm.provider} / {llm.model}",
            "params_sent": (llm.notes or []), "approx_prompt_tokens": approx_tokens(body.system + body.prompt)}


def main():
    print(f"\n  Smart Expense Approval Agent v{APP_VERSION}  ->  http://localhost:{config.PORT}\n")
    uvicorn.run("app.main:app", host="127.0.0.1", port=config.PORT)


if __name__ == "__main__":
    main()
