"""Grounding check: every price and flight number in the answer must exist in the tool data.

Deterministic on purpose (no judge model): it is cheap, repeatable and cannot hallucinate itself.
Limitation: it verifies numbers and flight numbers, not free-text names or opinions.
"""
import re

CURRENCY = r"(?:[$€£₹]|USD|EUR|GBP|INR|CAD|AUD)"
NUM = r"\d[\d,]*(?:\.\d+)?"
MONEY_RE = re.compile(rf"{CURRENCY}\s?({NUM})|({NUM})\s?{CURRENCY}")
FLIGHT_RE = re.compile(r"\b([A-Z]{2}|[A-Z]\d|\d[A-Z])\s?(\d{2,4})\b")
NOT_FLIGHTS = {"PM", "AM", "UK", "US", "EU", "NY", "DC", "ID"}


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def allowed_numbers(state: dict) -> set[float]:
    """Every number the writer may legitimately quote, including simple derivations."""
    req = state.get("request") or {}
    adults = req.get("adults", 1) or 1
    nums: set[float] = set()
    if req.get("budget"):
        nums.add(float(req["budget"]))
    for f in state.get("flights", []) or []:
        nums.update({f["price"], f["price"] * adults})
    for h in state.get("hotels", []) or []:
        for k in ("total_price", "price_per_night"):
            if h.get(k):
                nums.add(h[k])
        if h.get("total_price"):
            nums.add(h["total_price"] / adults)
    picks = state.get("picks") or {}
    if picks.get("total") is not None:
        nums.add(picks["total"])
        nums.add(picks["total"] / adults)
        if req.get("budget") and picks["total"] > req["budget"]:
            nums.add(picks["total"] - req["budget"])  # "over budget by X" (only when over)
    # budget notes ("cheapest flight+hotel = 2500 > budget 2000") are also tool-derived
    for note in state.get("budget_notes", []) or []:
        nums.update(float(n.replace(",", "")) for n in re.findall(NUM, note))
    return nums


def check_grounding(answer: str, state: dict) -> list[str]:
    """Return a list of violations (empty list = fully grounded)."""
    violations = []
    allowed = allowed_numbers(state)
    for m in MONEY_RE.finditer(answer):
        value = _num(m.group(1) or m.group(2))
        if not any(abs(value - a) <= 1 for a in allowed):  # +-1 for rounding
            violations.append(f"price not in tool data: {m.group(0).strip()}")

    real_flights = {
        (n or "").replace(" ", "").upper()
        for f in state.get("flights", []) or []
        for n in f.get("flight_numbers", []) or []
    }
    for m in FLIGHT_RE.finditer(answer):
        if m.group(1) in NOT_FLIGHTS:
            continue
        code = (m.group(1) + m.group(2)).upper()
        if real_flights and code not in real_flights:
            violations.append(f"flight number not in tool data: {m.group(0)}")
    return violations
