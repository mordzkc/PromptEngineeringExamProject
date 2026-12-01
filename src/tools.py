"""
LMS Assist tools (Tasks 4, 5, 6, 8).

Plain Python functions come first so they can be called directly or via AGENT_TOOLS.
Data is loaded from data/members.json and data/appendix_a_clauses.json.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import date, datetime
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MEMBERS_PATH = DATA / "members.json"
CLAUSES_PATH = DATA / "appendix_a_clauses.json"
TICKETS_PATH = RESULTS / "tickets.csv"

MEMBERS: dict = json.loads(MEMBERS_PATH.read_text(encoding="utf-8")) if MEMBERS_PATH.exists() else {}
CLAUSES: list = json.loads(CLAUSES_PATH.read_text(encoding="utf-8")) if CLAUSES_PATH.exists() else []

_corpus = [f"{c.get('id', '')} {c.get('section', '')}. {c.get('text', '')}" for c in CLAUSES]
_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(_corpus)
_tfidf = _vectorizer.transform(_corpus)

_HINTS = {
    "joined": "member months tenure membership eligibility A2.1",
    "join": "membership fee share capital resident National ID save monthly A1.1 A1.2",
    "eligible": "eligibility months active savings development loan A2.1",
    "development": "development loan 3 months membership reducing balance A2.1 A3.3",
    "cost": "fee",
    "borrow": "loan",
    "lend": "loan",
    "kid": "school fees child A3.2",
    "school": "school fees A3.2",
    "withdraw": "withdrawn savings withdrawal active loan A4.1 A4.2",
    "savings": "savings balance withdrawal loan guarantee A4.1 A4.2",
    "tomorrow": "notice days",
    "husband": "spouse third party account holder verification A8.1 A8.2",
    "wife": "spouse third party account holder verification A8.1 A8.2",
    "spouse": "spouse third party account holder verification A8.1 A8.2",
    "balance": "account information verification A8.2",
    "momo": "mobile money deposit A5.2",
    "airtel": "mobile money deposit A5.2",
    "rude": "complaint A7.1",
    "pin": "PIN password",
    "hours": "service hours branches open",
    # Luganda
    "ssente": "money savings withdrawal A4.1 A4.2",
    "ezitereke": "savings balance A8.2",
    "okuwola": "loan A3.1 A3.2 A3.3",
    "mwezi": "monthly repayment",
    "nsasula": "monthly repayment",
    "okumanya": "balance account information verification A8.2",
}


def _expand(query: str) -> str:
    tokens = re.findall(r"[a-zA-Z0-9_']+", query.lower())
    extra = [_HINTS[w] for w in tokens if w in _HINTS]
    return f"{query} {' '.join(extra)}".strip()


def _retrieve(query: str, k: int = 4) -> str:
    """Return top-k policy clauses as '[ID] text' lines."""
    if not CLAUSES:
        return "NO_MATCH: no policy clauses loaded. Do not guess; escalate (clause A9.2)."
    q = _vectorizer.transform([_expand(query)])
    scores = cosine_similarity(q, _tfidf).flatten()
    ranked = scores.argsort()[::-1]
    top = [int(i) for i in ranked[:k] if scores[i] > 0.01]

    q_low = query.lower()
    if any(w in q_low for w in ("development", "eligible", "eligibility", "months", "joined")):
        for idx, c in enumerate(CLAUSES):
            if str(c.get("id", "")).upper() == "A2.1" and idx not in top:
                top = ([idx] + top)[:k]
                break

    if any(w in q_low for w in ("withdraw", "withdrawn", "savings", "ssente", "active loan", "guarantee")):
        for cid_target in ("A4.1", "A4.2"):
            for idx, c in enumerate(CLAUSES):
                if str(c.get("id", "")).upper() == cid_target and idx not in top:
                    top = (top + [idx])[:k]
                    break

    if not top:
        return "NO_MATCH: no clause in the manual matches this query. Do not guess; escalate (clause A9.2)."
    return "\n".join(f"[{CLAUSES[i]['id']}] {CLAUSES[i]['text']}" for i in top)


def search_policy(query: str) -> str:
    """Search SACCO Appendix A policy clauses and return top matches with clause IDs."""
    return _retrieve(query, k=4)


_FAILS: dict[str, int] = {}
_MAX_FAILS = 3


def reset_verification_state() -> None:
    _FAILS.clear()


def _months_between(joined: str, today: date) -> int:
    j = datetime.strptime(joined, "%Y-%m-%d").date()
    m = (today.year - j.year) * 12 + today.month - j.month
    return max(m - (1 if today.day < j.day else 0), 0)


def get_member_account(member_no: str, phone_last4: str) -> str:
    """Verify member_no and phone_last4 (clause A8.2) before returning account summary."""
    no = str(member_no).strip().upper()
    digits = re.sub(r"\D", "", str(phone_last4))[-4:]
    if _FAILS.get(no, 0) >= _MAX_FAILS:
        return "ERROR: Too many failed attempts. Account temporarily locked; escalate to a human officer."
    rec = MEMBERS.get(no)
    if rec is None or len(digits) != 4 or str(rec.get("phone_last4", "")) != digits:
        _FAILS[no] = _FAILS.get(no, 0) + 1
        return "ERROR: Verification failed (clause A8.2). No account information can be shared."
    _FAILS.pop(no, None)
    return json.dumps({
        "member_no": no,
        "name": rec.get("name"),
        "savings": rec.get("savings"),
        "shares": rec.get("shares"),
        "joined": rec.get("joined"),
        "months_as_member": _months_between(rec["joined"], date.today()) if rec.get("joined") else None,
        "active_loans": rec.get("active_loans"),
    })


def compute_loan(product: str, amount: int, months: int) -> str:
    """Compute exact loan figures under clause A3 (A3.1 emergency, A3.2 school_fees, A3.3 development, A3.5)."""
    p = str(product).lower().replace("loan", "").strip().replace(" ", "_").replace("-", "_").strip("_")
    if p in ("emergency",):
        rate, max_amt, max_m, flat, clause = 0.02, 1_000_000, 6, True, "A3.1"
    elif p in ("school_fees", "school", "fees"):
        rate, max_amt, max_m, flat, clause = 0.0125, None, 12, True, "A3.2"
        p = "school_fees"
    elif p in ("development", "dev"):
        rate, max_amt, max_m, flat, clause = 0.015, 20_000_000, 24, False, "A3.3"
        p = "development"
    else:
        return "ERROR: Unknown product. Use emergency, school_fees, or development."

    try:
        amount, months = int(amount), int(months)
    except (TypeError, ValueError):
        return "ERROR: amount and months must be whole numbers."
    if amount <= 0 or months < 1:
        return "ERROR: amount and months must be positive."
    if months > max_m:
        return f"ERROR: Term exceeds the maximum of {max_m} months for this product (clause {clause})."
    if max_amt is not None and amount > max_amt:
        return f"ERROR: Amount exceeds the maximum of UGX {max_amt:,} for this product (clause {clause})."

    fee = round(max(0.01 * amount, 10_000))
    insurance = round(0.005 * amount)
    out = {
        "product": p,
        "clause": clause,
        "amount": amount,
        "months": months,
        "monthly_rate_percent": rate * 100,
        "processing_fee": fee,
        "insurance": insurance,
        "net_disbursed": amount - fee - insurance,
    }

    if flat:
        total_interest = round(amount * rate * months)
        out.update(
            rate_note="flat",
            total_interest=total_interest,
            monthly_repayment=round((amount + total_interest) / months),
        )
    else:
        principal_pm = amount / months
        bal = float(amount)
        total_interest = 0.0
        first = last = None
        for _ in range(months):
            interest = bal * rate
            pay = principal_pm + interest
            first = pay if first is None else first
            last = pay
            total_interest += interest
            bal -= principal_pm
        total_interest = round(total_interest)
        out.update(
            rate_note="reducing_balance",
            total_interest=total_interest,
            principal_per_month=round(principal_pm),
            first_instalment=round(first),
            last_instalment=round(last),
            average_instalment=round((amount + total_interest) / months),
        )

    out["note"] = "Indicative until savings, membership tenure, and guarantors are verified by an officer."
    return json.dumps(out)


def escalate_to_human(category: str, summary: str) -> str:
    """Append a ticket to results/tickets.csv and return the ticket ID."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    new = (not TICKETS_PATH.exists()) or TICKETS_PATH.stat().st_size == 0
    n = 1 if new else sum(1 for _ in open(TICKETS_PATH, encoding="utf-8"))
    ticket_id = f"TKT-{date.today():%Y%m%d}-{n:04d}"
    clean_summary = " ".join(str(summary).split())[:500]
    if clean_summary[:1] in "=+-@":
        clean_summary = "'" + clean_summary
    with open(TICKETS_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ticket_id", "created_at", "category", "summary", "status"])
        w.writerow([
            ticket_id,
            datetime.now().isoformat(timespec="seconds"),
            str(category).strip().upper(),
            clean_summary,
            "open",
        ])
    return f"Ticket {ticket_id} created in results/tickets.csv."


try:
    from agents import function_tool

    AGENT_TOOLS = [
        function_tool(f, strict_mode=False)
        for f in (search_policy, get_member_account, compute_loan, escalate_to_human)
    ]
except ImportError:
    AGENT_TOOLS = []