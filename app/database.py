"""
SQLite storage for expense claims.

The Fraud Agent uses this history as its 'memory': it looks at past claims
to spot duplicates and unusual spikes. A few sample past claims are added
on first run so those checks have something to compare against.
"""
import json
import sqlite3
from datetime import date, datetime, timedelta

from app import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS claims (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    employee      TEXT,
    raw_text      TEXT,
    amount_inr    REAL,
    vendor        TEXT,
    expense_date  TEXT,
    category      TEXT,
    decision      TEXT,
    status        TEXT,
    risk_score    INTEGER,
    reviewer_note TEXT,
    source        TEXT DEFAULT 'agent',
    result_json   TEXT
)
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with connect() as conn:
        conn.execute(SCHEMA)
    if count_claims() == 0:
        seed_history()


def count_claims() -> int:
    with connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM claims").fetchone()[0]


def seed_history() -> None:
    """Sample past claims (dates are relative to today so the demo never ages)."""
    today = date.today()
    d = lambda days: (today - timedelta(days=days)).isoformat()  # noqa: E731
    rows = [
        ("Rahul Sharma", "Uber ride to client office", 450, "Uber", d(20), "travel"),
        ("Rahul Sharma", "Uber ride airport to hotel", 620, "Uber", d(15), "travel"),
        ("Rahul Sharma", "Ola cab to site visit", 380, "Ola", d(8), "travel"),
        ("Rahul Sharma", "Lunch during Pune site visit", 900, "Vaishali Restaurant", d(14), "meals"),
        ("Rahul Sharma", "Dinner while travelling", 1100, "Barbeque Nation", d(6), "meals"),
        ("Priya Patel", "IndiGo flight Mumbai to Bengaluru", 6200, "IndiGo", d(10), "travel"),
        ("Priya Patel", "Hotel 2 nights Bengaluru", 9000, "Lemon Tree Hotel", d(9), "lodging"),
        ("Priya Patel", "Notion team plan monthly", 1600, "Notion", d(25), "software"),
        ("Amit Verma", "Printer paper and pens", 750, "Staples", d(12), "office_supplies"),
        ("Amit Verma", "Client lunch with 2 people from Tata", 2800, "Mainland China", d(18), "client_entertainment"),
        ("Amit Verma", "Train ticket Delhi to Jaipur AC 2-tier", 1450, "IRCTC", d(5), "travel"),
    ]
    with connect() as conn:
        for emp, text, amt, vendor, exp_date, cat in rows:
            conn.execute(
                """INSERT INTO claims (created_at, employee, raw_text, amount_inr, vendor,
                   expense_date, category, decision, status, risk_score, source, result_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'APPROVE', 'APPROVED', 0, 'sample history', '{}')""",
                (exp_date + "T10:00:00", emp, text, amt, vendor, exp_date, cat),
            )


def reset() -> None:
    with connect() as conn:
        conn.execute("DROP TABLE IF EXISTS claims")
    init_db()


def save_claim(extracted: dict, decision: dict, risk_score: int, result: dict) -> int:
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO claims (created_at, employee, raw_text, amount_inr, vendor,
               expense_date, category, decision, status, risk_score, result_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now().isoformat(timespec="seconds"),
                extracted.get("employee"),
                extracted.get("raw_text"),
                extracted.get("amount_inr"),
                extracted.get("vendor"),
                extracted.get("expense_date"),
                extracted.get("category"),
                decision.get("decision"),
                decision.get("status"),
                risk_score,
                json.dumps(result, default=str),
            ),
        )
        return cur.lastrowid


def list_claims() -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """SELECT id, created_at, employee, raw_text, amount_inr, vendor, expense_date,
                      category, decision, status, risk_score, reviewer_note, source
               FROM claims ORDER BY id DESC"""
        ).fetchall()
    return [dict(r) for r in rows]


def get_claim(claim_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
    if not row:
        return None
    data = dict(row)
    data["result"] = json.loads(data.pop("result_json") or "{}")
    return data


def review_claim(claim_id: int, action: str, note: str) -> dict | None:
    """Human-in-the-loop: a manager approves or rejects an escalated claim."""
    status = {"approve": "APPROVED", "reject": "REJECTED"}[action]
    with connect() as conn:
        conn.execute(
            "UPDATE claims SET status = ?, reviewer_note = ? WHERE id = ?",
            (status, note or f"{status.title()} by manager", claim_id),
        )
    return get_claim(claim_id)


# ------------------------------------------------------------ fraud helpers
def employee_history(employee: str, exclude_id: int | None = None) -> list[dict]:
    """All earlier claims of one employee (case-insensitive name match)."""
    if not employee:
        return []
    with connect() as conn:
        rows = conn.execute(
            """SELECT id, raw_text, amount_inr, vendor, expense_date, category, status
               FROM claims WHERE LOWER(TRIM(employee)) = LOWER(TRIM(?))""",
            (employee,),
        ).fetchall()
    return [dict(r) for r in rows if r["id"] != exclude_id]
