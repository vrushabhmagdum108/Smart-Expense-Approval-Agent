"""
Web server (FastAPI). Serves the HTML page and a small JSON API.

Run:  python -m app.main      then open  http://localhost:8000
"""
import json
import re
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app import config, database
from app.llm import LLMClient, LLMError
from app.orchestrator import run_pipeline
from app.rag import store


@asynccontextmanager
async def lifespan(_app: FastAPI):
    database.init_db()   # create tables + sample history on first run
    store.build()        # build the policy vector store (RAG index)
    yield


app = FastAPI(title="Smart Expense Approval Agent", lifespan=lifespan)


def get_llm() -> LLMClient:
    try:
        return LLMClient()
    except LLMError as err:
        raise HTTPException(400, str(err)) from err


# ------------------------------------------------------------------ pages
@app.get("/")
def index():
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    try:
        llm = LLMClient().describe()
    except LLMError as err:
        llm = {"provider": config.LLM_PROVIDER, "model": "", "configured": False, "error": str(err)}
    return {"llm": llm, "policy_clauses": len(store.chunks), "claims": database.count_claims()}


# ------------------------------------------------------------------ claims
class ClaimIn(BaseModel):
    text: str = Field(min_length=3, max_length=2000)
    employee: str = ""
    receipt_attached: bool = False


@app.post("/api/claims/stream")
def submit_claim(claim: ClaimIn):
    """Runs the 4 agents and streams each step to the browser (Server-Sent Events)."""
    llm = get_llm()
    if not llm.is_configured():
        raise HTTPException(400, f"No API key for '{llm.provider}'. Copy .env.example to .env and add it.")

    def events():
        for event in run_pipeline(llm, store, claim.text, claim.employee, claim.receipt_attached):
            yield f"data: {json.dumps(event, default=str, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/claims")
def claims():
    return database.list_claims()


@app.get("/api/claims/{claim_id}")
def claim_detail(claim_id: int):
    claim = database.get_claim(claim_id)
    if not claim:
        raise HTTPException(404, "Claim not found")
    return claim


class ReviewIn(BaseModel):
    action: str = Field(pattern="^(approve|reject)$")
    note: str = ""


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
    content: str = Field(min_length=10)


@app.post("/api/policies")
def save_policy(body: PolicyIn):
    name = re.sub(r"[^a-zA-Z0-9_\-]", "_", body.file.removesuffix(".md")) + ".md"
    path = config.POLICIES_DIR / name
    path.write_text(body.content, encoding="utf-8")
    try:
        count = store.build()
    except RuntimeError as err:
        raise HTTPException(400, str(err)) from err
    new_clauses = [c.clause_id for c in store.chunks if c.file == name]
    if not new_clauses:
        path.unlink()
        store.build()
        raise HTTPException(400, "No clauses found. Each clause needs a heading like '## ABC-1: Title'.")
    return {"file": name, "clauses": new_clauses, "total_clauses": count}


class SearchIn(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=10)


@app.post("/api/rag/search")
def rag_search(body: SearchIn):
    return store.search(body.query, body.k)


def main():
    print(f"\n  Smart Expense Approval Agent  ->  http://localhost:{config.PORT}\n")
    uvicorn.run("app.main:app", host="127.0.0.1", port=config.PORT)


if __name__ == "__main__":
    main()
