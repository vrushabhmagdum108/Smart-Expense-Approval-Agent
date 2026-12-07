# 🧾 Smart Expense Approval Agent: a GenAI & Agentic AI learning lab

**A team of AI agents + RAG that approves company expense claims, with a web app that explains and
visualises every step, and 20+ sliders/toggles to learn GenAI and Agentic AI concepts hands-on.**

Plain Python + FastAPI (no LangChain / CrewAI), so nothing is hidden.

---

## 1. The problem (in simple words)

Companies receive many claims like *"I spent ₹5,000 on a flight for a client meeting, please pay me back."*
A Finance person must **read** it, **check the rules**, **look for fraud** and **decide**, which is slow, inconsistent and easy to cheat.

**Solution:** a team of AI agents reads any claim written in plain words, checks it against the real company
policy (RAG), investigates fraud, and decides **APPROVE / REJECT / ESCALATE / NEEDS_INFO** with a reason,
while guardrails and a human manager keep control.

---

## 2. The agent graph

```
Claim text
   │
[0] Input Guard ─────── code: PII masking + prompt-injection check
   │
[1] Intake Agent ────── LLM → structured JSON (amount, vendor, date, category…)
   │
   ├── no amount? ───────────────────────────► NEEDS_INFO      (conditional edge)
   │
   ├──────────────────────┐                                    (parallel edges)
[2] Policy Agent (RAG)  [3] Fraud Agent  ←── workflow mode OR ReAct agent (LLM picks tools)
   │                      │
   └──────────┬───────────┘
[4] Decision Agent ──── LLM draft → (optional) reflection → guardrails in code
   │
[5] Judge (optional) ── LLM-as-a-judge scores the decision 1-5
   │
Saved with checkpoints → PENDING_REVIEW claims wait for a human manager
```

| Step | Job | File |
|---|---|---|
| 0 Guard | Mask PII, detect prompt injection (no LLM) | `app/agents/guard.py` |
| 1 Intake | Free text → structured JSON | `app/agents/intake_agent.py` |
| 2 Policy | RAG over the policy, cite clause IDs, verify citations | `app/agents/policy_agent.py` |
| 3 Fraud | Risk score: fixed workflow **or** ReAct tool loop | `app/agents/fraud_agent.py` |
| 4 Decision | Decide + reflection + guardrails | `app/agents/decision_agent.py` |
| 5 Judge | LLM-as-a-judge quality scores | `app/agents/judge_agent.py` |
| Orchestrator | The graph: routing, parallel, state checkpoints, streaming | `app/orchestrator.py` |

---

## 3. Concepts you can try (syllabus numbers)

| Concept | Where / how to try it |
|---|---|
| Tokenization, n-grams, TF-IDF, cosine similarity (3, 13, 15, 20) | **RAG lab**: see the query become tokens → vector → scores |
| Temperature, Top-P, Top-K (54) | **LLM playground** sampling visualiser + **Run settings** sliders |
| Max tokens, stop sequences (55) | Run settings / playground (set Max tokens = 128 to see a cut-off) |
| Choosing a provider / model (62-64) | Run settings → Provider (Gemini, Groq, OpenAI, Claude, Ollama) |
| Zero-shot / Few-shot / Chain-of-thought (65) | Run settings → Prompting technique; compare the **Prompt sent** tab |
| Structured JSON output + self-repair (68) | Every agent; **Raw JSON** tab |
| Tool calling, ReAct, workflow vs agent (69, 107-109) | Run settings → Fraud agent = **ReAct agent**: animated Thought → Action → Observation |
| Hallucination guard + guardrails (70) | Citation check in the Policy card, guardrail boxes in the Decision card |
| Prompt injection (71) | Example **"Prompt injection"**: detected, forced to human review |
| PII masking (72) | Example **"PII inside"**: phone/e-mail/PAN masked before the LLM |
| LLM-as-a-judge (74) | Run settings → LLM-as-a-judge |
| Caching (75) | Run settings → Response caching, then run the same claim twice: 0 ms, 0 tokens |
| Embeddings, dense vs keyword vs hybrid search (80-88) | RAG lab + Run settings → Search method, α, Top-K, threshold |
| Query rewriting, LLM re-ranking (88) | Run settings → RAG toggles |
| Reflection / self-critique (111) | Run settings → Reflection (draft → critique → final) |
| State, checkpoints, time travel (LangGraph) | **State & checkpoints** card after every run |
| Parallel / sequential / conditional workflows (LangGraph) | Run settings → Parallel, Conditional routing; example "Missing amount" |
| Human-in-the-loop (LangGraph) | **Claims & review**: approve / reject escalated claims |
| Streaming, FastAPI, logging, observability (124, 126, 130, 134) | Live streaming of agents, **LLM calls** tab, `data/app.log` |

The **Concept map** page in the app lists all of them with an "Open" button.

---

## 4. Run it (Windows)

1. Install **Python 3.10+** from <https://www.python.org/downloads/> (tick **"Add python.exe to PATH"**).
2. Get a **free** key: [Google AI Studio (Gemini)](https://aistudio.google.com/apikey) or [Groq](https://console.groq.com/keys).
3. Double-click **`run.bat`**. The first time it installs everything and opens `.env` in Notepad. Set:
   ```
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=your-key
   ```
4. The browser opens **http://localhost:8000**. Click the status box (bottom-left), then **Test connection**.

Manual start (any OS):
```bash
python -m venv .venv && .venv\Scripts\activate      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                               # then add your key
python -m app.main
```

| Provider | `.env` | Notes |
|---|---|---|
| Gemini | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=…` | free tier, embeddings ✓ |
| Groq | `LLM_PROVIDER=groq`, `GROQ_API_KEY=…` | free tier, very fast, no embeddings |
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=…` | paid, embeddings ✓ |
| Anthropic | `LLM_PROVIDER=anthropic`, `ANTHROPIC_API_KEY=…` | paid |
| Ollama | `LLM_PROVIDER=ollama` | local & free (`ollama pull llama3.1`, `ollama pull nomic-embed-text`) |

Leave `LLM_MODEL` empty: if a default model is retired, the app picks an available one automatically.
If a model rejects a parameter (e.g. top_k), it is dropped automatically and the page tells you.

---

## 5. The web app

| Page | What it is for |
|---|---|
| **Overview** | Problem, solution, the team, a 30-minute learning path |
| **How it works** | Animated graph (▶ Play), click any box, agentic concepts, RAG in 5 steps, glossary |
| **Concept map** | Every syllabus topic → where to try it |
| **Live run** | Type any expense, tune the **Run settings**, watch the agents live. Each card has *Result / Prompt sent / LLM calls / Raw JSON* tabs; run summary with time + tokens; state time-travel |
| **Claims & review** | Search, filter, export CSV, open any claim (full replay), approve/reject escalated ones |
| **RAG lab** | Search the policy with keyword/dense/hybrid and sliders; see tokens → TF-IDF vector; edit/add policies (re-indexed instantly) |
| **LLM playground** | Next-word sampling visualiser (real softmax/top-K/top-P maths) + run the same prompt N times on the real LLM |

---

## 6. Debugging & studying

- **VS Code**: open the folder, choose the `.venv` interpreter, put a breakpoint in `app/agents/*.py`, press **F5**
  (*Run the app*, *Run one claim in the terminal*, or *Run the tests*).
- **Terminal, one claim:** `python -m app.cli --employee "Priya Patel" --receipt "IndiGo flight Mumbai to Bengaluru, Rs 6200"`
- **Tests** (fake LLM, no key needed): `python -m pytest -q`, 45 tests
- **Log file:** `data/app.log`, one line per agent and LLM call

Suggested reading order: `orchestrator.py` → `agents/guard.py` → `intake_agent.py` → `policy_agent.py` + `rag.py` →
`fraud_agent.py` (see `run_react`) → `decision_agent.py` → `judge_agent.py` → `llm.py` → `main.py` → `static/js/`.

---

## 7. Project structure

```
├── run.bat                  one-click start (Windows)
├── requirements.txt  .env.example
├── app/
│   ├── main.py              FastAPI server + API (streaming, RAG lab, playground)
│   ├── orchestrator.py      the agent graph: routing, parallel, checkpoints
│   ├── settings.py          every knob of the Run settings (validated)
│   ├── llm.py               one client for 5 providers: params, retries, cache, embeddings
│   ├── rag.py               policy vector store: keyword / dense / hybrid + explain
│   ├── database.py          SQLite claims (agents' long-term memory)
│   ├── cli.py               run one claim in the terminal
│   └── agents/              guard, intake, policy, fraud (+ReAct), decision, judge, prompting
├── policies/                the knowledge base (Markdown), searched by RAG
├── static/                  the web app (index.html, css/, js/)
└── tests/                   45 tests with a fake LLM
```

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| Red status "No key" | Add your key to `.env`, restart `run.bat` |
| `rejected the API key (401/403)` | Wrong key, or the wrong `LLM_PROVIDER` |
| `rate limit (429)` | Free tier limit. Wait a minute (the app retries automatically). ReAct/reflection/judge use more calls |
| `cut off because Max tokens…` | Increase Max tokens in Run settings |
| Dense search error with Groq/Anthropic | They have no embeddings API. Use Keyword, or switch provider to Gemini |
| Port 8000 busy | `PORT=8001` in `.env` |
| Clean start | Claims & review → *Reset demo data* |

---

## 9. Interview talking points

- **Multi-agent + orchestrator** with one job per agent; **parallel** and **conditional** edges; **shared state + checkpoints**.
- **Workflow vs agent**: the same fraud task as fixed code steps *and* as a ReAct agent, with a step limit and a safe fallback.
- **Grounded RAG**: clause citations verified against retrieved chunks; hybrid search, query rewriting, re-ranking.
- **Safety in depth**: PII masking → injection detection → guardrails in code → human-in-the-loop → LLM-as-a-judge.
- **Reliability**: JSON self-repair, retries with back-off, automatic model fallback, unsupported-parameter fallback.
- **Observability**: per-agent latency, tokens, cache hits and parameters sent; log file; streaming UI.
