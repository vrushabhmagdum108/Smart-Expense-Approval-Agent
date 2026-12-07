"""
Central settings for the project.

Everything that you may want to change (LLM provider, model, limits)
lives here or in the .env file, so the agents never hide magic numbers.
"""
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

POLICIES_DIR = BASE_DIR / "policies"
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "expenses.db"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
PORT = int(os.getenv("PORT", "8000"))

# Defaults used when LLM_MODEL is empty. Providers retire model names over
# time, so if a default is no longer available the app automatically asks the
# provider for its model list and picks a suitable one (see app/llm.py).
DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
    "groq": "openai/gpt-oss-120b",
    "ollama": "llama3.1",
}

# Embedding models for dense retrieval (only these providers offer embeddings).
EMBED_MODELS = {"gemini": "gemini-embedding-001", "openai": "text-embedding-3-small", "ollama": "nomic-embed-text"}

# Allowed expense categories (the Intake Agent must pick one) and a short
# description of each. The description is added to the RAG search query so
# the right policy section is found even if the claim uses other words.
CATEGORY_HINTS = {
    "travel": "travel flights trains cabs taxis fuel",
    "lodging": "lodging hotel stay nights",
    "meals": "meals food own meals while travelling",
    "client_entertainment": "client entertainment meals events with clients attendees",
    "software": "software subscriptions licences tools",
    "office_supplies": "office supplies stationery",
    "equipment": "equipment hardware laptop accessories",
    "training": "training courses certifications conferences",
    "other": "",
}
CATEGORIES = list(CATEGORY_HINTS)

# Simple fixed conversion rates so that all policy checks happen in INR.
FX_TO_INR = {"INR": 1.0, "USD": 84.0, "EUR": 90.0, "GBP": 106.0, "AED": 22.9, "SGD": 62.0}

# How many policy chunks the RAG step sends to the LLM.
RAG_TOP_K = 4


def setup_logging() -> None:
    """Log to the console and to data/app.log (one line per agent step / LLM call)."""
    root = logging.getLogger()
    if any(getattr(h, "_expense_app", False) for h in root.handlers):
        return
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s %(name)-12s %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(DATA_DIR / "app.log", encoding="utf-8")
    console = logging.StreamHandler()
    for handler in (file_handler, console):
        handler.setFormatter(fmt)
        handler._expense_app = True
        root.addHandler(handler)
    root.setLevel(logging.INFO)
