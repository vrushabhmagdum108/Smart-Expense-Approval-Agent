"""
AGENT 1 - Intake & Extraction Agent

Job: read the expense exactly as the employee typed it (free text, any
wording) and turn it into clean structured data (JSON).

It makes NO decision. It only understands the input.
"""
import json
from datetime import date, datetime

from app import config
from app.llm import LLMClient

SYSTEM_PROMPT = f"""You are the Intake & Extraction Agent in a company expense approval system.
Read an employee's expense claim written in free text and extract structured data.

Rules:
- Do NOT judge or approve anything. Only extract facts that are written or clearly implied.
- If a value is not given, use null. Never invent amounts, vendors or dates.
- "category" must be exactly one of: {", ".join(config.CATEGORIES)}.
- Dates must be YYYY-MM-DD. Resolve words like "yesterday" or "last Friday" using today's date.
- "currency" is a 3-letter code (INR if the text uses Rs, rupees or the rupee sign, or gives no currency).
- "receipt_attached": true if the text says a receipt/bill/invoice is attached or available,
  false if it says there is no receipt, null if not mentioned.
- "missing_fields": list the important fields that are missing (amount, vendor, expense_date, business_purpose).

Reply with ONLY this JSON object:
{{
  "employee": string or null,
  "amount": number or null,
  "currency": string,
  "vendor": string or null,
  "expense_date": "YYYY-MM-DD" or null,
  "category": string,
  "description": "short description of what was bought",
  "business_purpose": string or null,
  "city": string or null,
  "attendees": integer or null,
  "nights": integer or null,
  "receipt_attached": true/false/null,
  "missing_fields": [string],
  "summary": "one simple sentence describing the claim"
}}"""


def run(llm: LLMClient, raw_text: str, employee: str = "", receipt_attached: bool = False) -> dict:
    today = date.today().isoformat()
    user_prompt = (
        f"Today's date: {today}\n"
        f"Employee name from the form: {employee or 'not given'}\n"
        f"Receipt checkbox ticked on the form: {'yes' if receipt_attached else 'no'}\n\n"
        f"Expense claim text:\n\"\"\"{raw_text}\"\"\""
    )
    data = llm.ask_json(SYSTEM_PROMPT, user_prompt)
    extracted, notes = normalise(data, raw_text, employee, receipt_attached)
    return {
        "extracted": extracted,
        "notes": notes,
        "prompt_preview": user_prompt,
        "llm_raw": data,
    }


def normalise(data: dict, raw_text: str, employee: str, receipt_checkbox: bool):
    """Clean the LLM output with plain code so later agents get reliable data."""
    notes = []

    amount = _to_number(data.get("amount"))
    currency = str(data.get("currency") or "INR").upper().strip()
    if currency in ("RS", "RS.", "₹", "RUPEES"):
        currency = "INR"
    rate = config.FX_TO_INR.get(currency)
    if rate is None:
        notes.append(f"Unknown currency '{currency}', treated as INR.")
        rate, currency = 1.0, "INR"
    amount_inr = round(amount * rate, 2) if amount is not None else None
    if currency != "INR" and amount is not None:
        notes.append(f"Converted {amount} {currency} to ₹{amount_inr:,.2f} (rate {rate}).")

    category = str(data.get("category") or "other").strip().lower().replace(" ", "_")
    if category not in config.CATEGORIES:
        notes.append(f"Category '{category}' not recognised, set to 'other'.")
        category = "other"

    expense_date = data.get("expense_date")
    try:
        expense_date = datetime.strptime(str(expense_date), "%Y-%m-%d").date().isoformat()
    except (TypeError, ValueError):
        if expense_date:
            notes.append(f"Could not read date '{expense_date}'.")
        expense_date = None

    # The form checkbox wins if ticked; otherwise trust what the text says.
    receipt = True if receipt_checkbox else bool(data.get("receipt_attached"))

    missing = [m for m in (data.get("missing_fields") or []) if isinstance(m, str)]
    for field, value in (("amount", amount), ("expense_date", expense_date)):
        if value is None and field not in missing:
            missing.append(field)

    extracted = {
        "employee": (employee or data.get("employee") or "Unknown").strip(),
        "amount": amount,
        "currency": currency,
        "amount_inr": amount_inr,
        "vendor": data.get("vendor"),
        "expense_date": expense_date,
        "category": category,
        "description": data.get("description") or raw_text[:120],
        "business_purpose": data.get("business_purpose"),
        "city": data.get("city"),
        "attendees": _to_int(data.get("attendees")),
        "nights": _to_int(data.get("nights")),
        "receipt_attached": receipt,
        "missing_fields": missing,
        "summary": data.get("summary") or "",
        "raw_text": raw_text,
    }
    return extracted, notes


def _to_number(value):
    if value is None:
        return None
    try:
        return float(str(value).replace(",", "").replace("₹", "").strip())
    except ValueError:
        return None


def _to_int(value):
    number = _to_number(value)
    return int(number) if number is not None else None


def facts_for_prompt(extracted: dict) -> str:
    """Compact claim facts that the other agents put into their prompts."""
    keep = {k: v for k, v in extracted.items() if k not in ("raw_text", "summary")}
    return json.dumps(keep, ensure_ascii=False, indent=2)
