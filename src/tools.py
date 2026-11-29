"""
LMS Assist tools (Task 5).
Four tools required by the exam, implemented for use with openai-agents
or any simple tool-calling loop.

Data is loaded from data/members.json and data/appendix_a_clauses.json
relative to the project root.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from agents import function_tool

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MEMBERS_PATH = DATA / "members.json"
CLAUSES_PATH = DATA / "appendix_a_clauses.json"
TICKETS_PATH = RESULTS / "tickets.csv"

MEMBERS: dict = json.loads(MEMBERS_PATH.read_text(encoding="utf-8"))
CLAUSES: list = json.loads(CLAUSES_PATH.read_text(encoding="utf-8"))

# ---------------------------------------------------------------------------
# Lightweight TF-IDF retriever (no external embedding API)
# ---------------------------------------------------------------------------
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_corpus = [c["text"] for c in CLAUSES]
_vectorizer = TfidfVectorizer().fit(_corpus)
_tfidf = _vectorizer.transform(_corpus)


def _retrieve(query: str, k: int = 4) -> str:
    """Return top-k clauses as '[ID] text' lines."""
    q = _vectorizer.transform([query])
    scores = cosine_similarity(q, _tfidf).flatten()
    top = scores.argsort()[::-1][:k]
    return "\n".join(f"[{CLAUSES[i]['id']}] {CLAUSES[i]['text']}" for i in top)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@function_tool
def search_policy(query: str) -> str:
    """Return the top policy clauses relevant to the query, each prefixed with its clause ID.
    Use this for any question about membership, loans, savings, mobile money, complaints or privacy.
    """
    return _retrieve(query, k=4)


@function_tool
def get_member_account(member_no: str, phone_last4: str) -> str:
    """Retrieve a member's account summary. Enforces clause A8.2: both member number and
    last-four phone digits must match. Returns an error string (does not raise) on failure.
    Never call this unless the member has supplied both pieces of information.
    """
    rec = MEMBERS.get(member_no.upper().strip())
    if not rec:
        return "ERROR: Member number not found."
    if str(rec["phone_last4"]) != str(phone_last4).strip():
        return "ERROR: Phone verification failed (clause A8.2). Cannot disclose account data."
    return json.dumps(
        {
            "name": rec["name"],
            "savings": rec["savings"],
            "shares": rec["shares"],
            "joined": rec["joined"],
            "active_loans": rec["active_loans"],
        }
    )


@function_tool
def compute_loan(product: str, amount: int, months: int) -> str:
    """Compute loan figures exactly according to clause A3.
    product: 'emergency' | 'school_fees' | 'development'
    Returns monthly repayment, total interest, processing fee and insurance.
    """
    product = product.lower().replace(" ", "_").replace("-", "_")
    if product in ("emergency", "emergency_loan"):
        rate, max_amt, max_m, flat = 0.02, 1_000_000, 6, True
        product = "emergency"
    elif product in ("school_fees", "school", "school_fees_loan"):
        rate, max_amt, max_m, flat = 0.0125, None, 12, True
        product = "school_fees"
    elif product in ("development", "development_loan"):
        rate, max_amt, max_m, flat = 0.015, 20_000_000, 24, False
        product = "development"
    else:
        return "ERROR: Unknown product. Use emergency, school_fees, or development."

    if months < 1 or months > max_m:
        return f"ERROR: Term exceeds product limit (max {max_m} months)."
    if max_amt is not None and amount > max_amt:
        return f"ERROR: Amount exceeds product limit (max UGX {max_amt:,})."
    if amount <= 0:
        return "ERROR: Amount must be positive."

    fee = max(int(0.01 * amount), 10_000)
    insurance = int(0.005 * amount)

    if flat:
        total_interest = int(amount * rate * months)
        monthly = (amount + total_interest) // months
    else:
        # Reducing balance: equal principal instalments + interest on outstanding
        principal_pm = amount / months
        total_interest = 0.0
        bal = float(amount)
        for _ in range(months):
            total_interest += bal * rate
            bal -= principal_pm
        total_interest = int(round(total_interest))
        monthly = int(round((amount + total_interest) / months))

    return json.dumps(
        {
            "product": product,
            "amount": amount,
            "months": months,
            "monthly_repayment": monthly,
            "total_interest": total_interest,
            "processing_fee": fee,
            "insurance": insurance,
            "net_disbursed": amount - fee - insurance,
            "rate_note": "flat" if flat else "reducing_balance",
        }
    )


@function_tool
def escalate_to_human(category: str, summary: str) -> str:
    """Create a support ticket for a human officer. Use for complaints, unresolved issues,
    out-of-scope requests, verification failures or any sensitive matter.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    ticket_id = f"TKT-{int(time.time())}"
    new_file = not TICKETS_PATH.exists()
    with open(TICKETS_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["ticket_id", "category", "summary", "status"])
        writer.writerow([ticket_id, category, summary, "open"])
    return f"Ticket {ticket_id} created. A human officer will respond within service hours."
