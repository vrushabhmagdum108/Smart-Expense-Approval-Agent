# 🧾 Smart Expense Approval Agent

**4 AI agents + RAG working as a team to approve company expense claims.**

A small but complete **Agentic AI** demo project in plain Python (no LangChain / CrewAI),
with a web page that **explains and visualises** every step live.

---

## 1. The problem (in simple words)

Every company gets many expense claims like
*"I spent ₹5,000 on a flight for a client meeting, please pay me back."*

Today a person in Finance has to:

1. **Read** the claim (amount, vendor, date, category)
2. **Check the rules** in the policy documents
3. **Look for fraud** (claimed before? amount looks strange?)
4. **Decide**: approve, reject or send to a manager, and explain why

This is slow, boring and error-prone.

**Our solution:** an AI team of 4 agents that reads any claim written in plain words, checks it
against the real company policy (RAG), checks it for fraud, and decides
**APPROVE / REJECT / ESCALATE / NEEDS_INFO**, always with a reason. Risky claims still go to a human.

Nothing is hard-coded: type any expense in your own words, or add new policy documents. The agents reason about whatever you give them.

---

## 2. How it works

```
 Employee claim (free text)
          │
          ▼
 ┌──────────────────┐
 │ 1. Intake Agent  │  LLM turns text into structured JSON (amount, vendor, date, category…)
 └────────┬─────────┘
          │            (2 and 3 run IN PARALLEL)
    ┌─────┴──────────────────────┐
    ▼                            ▼
 ┌───────────────────┐   ┌───────────────────┐
 │ 2. Policy Agent   │   │ 3. Fraud Agent    │
 │  RAG: search the  │   │  code checks past │
 │  policy, LLM      │   │  claims (SQLite)  │
 │  checks + cites   │   │  + LLM sanity     │
 │  clause IDs       │   │  check → risk 0-100│
 └─────────┬─────────┘   └─────────┬─────────┘
           └────────────┬──────────┘
                        ▼
              ┌───────────────────┐
              │ 4. Decision Agent │  LLM decides + GUARDRAILS in code double-check
              └─────────┬─────────┘
                        ▼
      APPROVED / REJECTED / PENDING_REVIEW (manager) / NEEDS_INFO
```

| Agent | Job (one only) | Uses | File |
|---|---|---|---|
| 1. Intake | Understand the free text → structured data | LLM + cleaning code | `app/agents/intake_agent.py` |
| 2. Policy | Check the claim against the written policy | **RAG** + LLM + citation check | `app/agents/policy_agent.py` |
| 3. Fraud | Find warning signs, give a risk score | SQL/maths tools + LLM | `app/agents/fraud_agent.py` |
| 4. Decision | Final decision + explanation | LLM + hard guardrails | `app/agents/decision_agent.py` |
| Orchestrator | Runs the agents in order (2 + 3 in parallel) | Python threads | `app/orchestrator.py` |

### RAG in one minute (used by Agent 2)

**RAG = Retrieval-Augmented Generation:** *before the AI answers, find the right pages of the rule book and give only those to it.* It works like an open-book exam.

1. **Split**: every policy file in `policies/` is cut into one chunk per clause (`## TRV-3: ...`)
2. **Embed**: each chunk becomes a vector (TF-IDF on words + letter groups, see `app/rag.py`)
3. **Search**: the claim becomes a vector too, and the closest chunks are found (cosine similarity)
4. **Augment**: only the top clauses are pasted into the prompt
5. **Generate + verify**: the LLM must cite clause IDs, and code removes any citation that was not retrieved

> In production you would swap TF-IDF for neural embeddings (OpenAI / Gemini / sentence-transformers)
> and a vector DB (FAISS / Chroma / pgvector). The flow stays exactly the same.

### Guardrails (why the AI is never alone with money)

After the Decision Agent answers, plain code checks it (`apply_guardrails`):

- No valid amount → **NEEDS_INFO**
- HIGH risk → can never be auto-approved → **ESCALATE**
- Policy violation → cannot be auto-approved → **ESCALATE**
- Above ₹10,000 (clause GEN-6) or the policy says a manager must approve → **ESCALATE**
- MEDIUM risk → **ESCALATE** for a human to confirm

The page shows whenever a guardrail changed the LLM's answer.

---

## 3. Run it (Windows)

### Option A: one click
1. Install **Python 3.10+** from <https://www.python.org/downloads/> and tick **"Add python.exe to PATH"**.
2. Get a **free** API key: [Google AI Studio (Gemini)](https://aistudio.google.com/apikey) or [Groq](https://console.groq.com/keys).
3. Double-click **`run.bat`**.
   - The first time, it creates `.venv`, installs everything and opens `.env` in Notepad.
   - Paste your key (for example `GEMINI_API_KEY=AIza...`), then save and close Notepad.
4. The browser opens **http://localhost:8000**.

### Option B: manual (any OS)
```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # Mac/Linux: cp .env.example .env   → then add your key
python -m app.main              # open http://localhost:8000
```

### Choosing the LLM (`.env`)

| Provider | `.env` lines | Cost |
|---|---|---|
| Google Gemini | `LLM_PROVIDER=gemini` + `GEMINI_API_KEY=...` | free tier |
| Groq | `LLM_PROVIDER=groq` + `GROQ_API_KEY=...` | free tier |
| OpenAI | `LLM_PROVIDER=openai` + `OPENAI_API_KEY=...` | paid |
| Anthropic | `LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY=...` | paid |
| Ollama (local) | `LLM_PROVIDER=ollama` (install Ollama, run `ollama pull llama3.1`) | free, offline |

Leave `LLM_MODEL` empty. If a provider retires its default model, the app reads the provider's
model list and **switches to an available model automatically** (you'll see a `[llm] ... switching to ...` line in the terminal).

---

## 4. Using the web page

| Tab | What you do there |
|---|---|
| **1 · The Problem** | The problem, before/after, and the 4-agent team |
| **2 · How It Works** | Animated flow (press ▶ Play), click any box for a simple explanation, RAG explained, glossary, design choices |
| **3 · Try It Live** | Type ANY expense. Watch the agents light up live. See each agent's output, the retrieved policy clauses with similarity scores, the fraud checks, the guardrails, plus **the exact prompt sent to the LLM** and the raw JSON |
| **4 · History & Review** | All claims. Open a `PENDING_REVIEW` claim and approve or reject it as the manager (human-in-the-loop) |
| **5 · Policy Library (RAG)** | Read the policies, **search them like the agent does**, and **add or edit a policy**, which is re-indexed instantly |

### Good things to try
- `Uber from office to client site yesterday, ₹640, meeting with HDFC` → small and compliant → APPROVE
- `Dinner for 3 with Infosys team at Taj, ₹14,500 incl. wine` → over the per-person limit + alcohol → ESCALATE
- Employee **Priya Patel**: `IndiGo flight Mumbai to Bengaluru ₹6,200` → already in her history → duplicate → high risk
- `Paid a traffic challan of ₹1,000` → never reimbursable (GEN-4) → REJECT
- `ChatGPT Plus $20 this month` → USD converted to INR
- `Lunch with a client` → no amount → NEEDS_INFO
- Add a new policy in tab 5 (e.g. a mobile-bill rule), then submit a mobile bill claim. The agent uses the new rule.

Sample employees with past claims: **Rahul Sharma, Priya Patel, Amit Verma**.
"Reset demo data" in tab 4 restores the original history.

---

## 5. Debugging and studying the code

**VS Code** (settings included in `.vscode/`):
1. Open the folder in VS Code, then select the interpreter `.venv` (Ctrl+Shift+P → *Python: Select Interpreter*).
2. Put a breakpoint, for example in `app/agents/policy_agent.py` inside `run()`.
3. Press **F5** and choose one of:
   - **Run the app (debug)**: then submit a claim in the browser
   - **Run one claim in the terminal (debug)**: no browser needed
   - **Run the tests (debug)**

**Terminal, one claim, no browser:**
```bash
python -m app.cli --employee "Priya Patel" --receipt "IndiGo flight Mumbai to Bengaluru, Rs 6200"
python -m app.cli --json "Team dinner for 8 people, Rs 9,600"     # full JSON of every agent
```

**Tests** (they use a fake LLM, so no key or internet is needed):
```bash
python -m pytest -q
```

### Suggested reading order
1. `app/orchestrator.py`: the whole flow in ~80 lines
2. `app/agents/intake_agent.py` → `policy_agent.py` → `fraud_agent.py` → `decision_agent.py`
3. `app/rag.py`: the vector store
4. `app/llm.py`: how we talk to any LLM (retries, JSON repair, model fallback)
5. `app/main.py`: the web API (Server-Sent Events stream each agent's result live)
6. `static/index.html`: the page

---

## 6. Project structure

```
├── run.bat                  one-click start (Windows)
├── requirements.txt
├── .env.example             copy to .env and add your key
├── app/
│   ├── main.py              FastAPI web server + API
│   ├── cli.py               run one claim in the terminal
│   ├── orchestrator.py      runs the 4 agents (2 + 3 in parallel), streams events
│   ├── llm.py               one client for Gemini / OpenAI / Anthropic / Groq / Ollama
│   ├── rag.py               policy vector store (split → embed → search)
│   ├── database.py          SQLite claims history (+ sample data)
│   ├── config.py            settings, categories, currency rates
│   └── agents/
│       ├── intake_agent.py
│       ├── policy_agent.py
│       ├── fraud_agent.py
│       └── decision_agent.py
├── policies/                company policy documents (Markdown), searched by RAG
├── static/index.html        the web page (explanation + live flow)
├── data/                    expenses.db is created here
└── tests/                   22 tests with a fake LLM
```

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| Red badge "No API key" | Add your key to `.env`, then restart (Ctrl+C, then `run.bat`) |
| `rejected the API key (HTTP 401/403)` | Key copied wrongly, or the wrong provider is set in `LLM_PROVIDER` |
| `HTTP 429` | Free-tier rate limit. Wait a minute (the app already retries 3 times) |
| `Model ... is not available` | Clear `LLM_MODEL` in `.env` (automatic choice) or set the suggested model |
| `python is not recognized` | Reinstall Python and tick "Add python.exe to PATH" |
| Port 8000 already in use | Set `PORT=8001` in `.env` and open http://localhost:8001 |
| Want a clean start | Tab 4 → *Reset demo data*, or delete `data/expenses.db` |

---

## 8. Interview talking points

- **Why multi-agent?** One job per agent: easier to test, debug, swap the model per agent and explain.
- **Why parallel?** Policy and Fraud don't depend on each other, which cuts latency.
- **Why RAG instead of putting the policy in the prompt?** Real policies are huge. RAG is cheaper and faster, the answers are grounded and cite clauses, and the policy can be updated without code changes.
- **Hallucination control:** structured JSON outputs, citations checked against retrieved clauses, JSON self-repair, temperature 0.
- **Safety:** deterministic guardrails after the LLM, plus human-in-the-loop for risky or large claims.
- **Hybrid design:** code for exact maths and lookups, LLM for language and judgement.
- **Observability:** every prompt, output, score and timing is visible in the UI.
- **Next steps for production:** neural embeddings + vector DB, OCR for receipt images, auth/roles,
  audit log, evaluation set to measure decision accuracy, async LLM calls, per-agent model choice.
