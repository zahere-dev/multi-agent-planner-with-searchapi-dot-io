"""The eval dataset. Add a case = add one `Case(...)` below.

`expect` holds assertions that must hold on REAL data. `expect_offline` overrides them when
running against the deterministic fixtures (`--offline`), where prices are known in advance.
"""
from dataclasses import dataclass, field
from datetime import date, timedelta

from app.state import TripRequest


@dataclass
class Case:
    id: str
    description: str
    message: str
    request: TripRequest  # what intake returns in --offline mode
    expect: dict = field(default_factory=dict)
    expect_offline: dict = field(default_factory=dict)


def build_cases() -> list[Case]:
    d1 = date.today() + timedelta(days=75)
    d2 = d1 + timedelta(days=5)
    span = f"{d1:%b} {d1.day} to {d2:%b} {d2.day}"

    def req(**kw) -> TripRequest:
        base = dict(origin_city="New York", origin_iata="JFK", destination_city="Barcelona",
                    destination_iata="BCN", depart_date=str(d1), return_date=str(d2),
                    adults=2, currency="USD", interests=["food"])
        return TripRequest(**{**base, **kw})

    return [
        Case("happy_path", "Generous budget: no retries, within budget",
             f"New York (JFK) to Barcelona, 2 adults, {span}, budget $20000, we like food",
             req(budget=20000),
             expect={"asks_question": False, "retries": 0, "within_budget": True}),
        Case("airport_resolution", "City names only: intake must resolve the right airport codes",
             f"Lisbon to Rome, 2 adults, {span}, budget $20000",
             req(origin_city="Lisbon", origin_iata="LIS", destination_city="Rome",
                 destination_iata="FCO", budget=20000),
             expect={"asks_question": False, "iata": {"origin_iata": "LIS", "destination_iata": "FCO"}}),
        Case("tight_budget", "Budget below the default search: retry loop should engage (fixtures)",
             f"New York (JFK) to Barcelona, 2 adults, {span}, budget $2000, we like food",
             req(budget=2000),
             expect={"asks_question": False},  # real prices vary, so no retry assertion live
             expect_offline={"retries": 1, "within_budget": True}),
        Case("needs_both_retries", "Only the hard price caps on retry 2 make it fit (fixtures)",
             f"New York (JFK) to Barcelona, 2 adults, {span}, budget $1500, we like food",
             req(budget=1500),
             expect={"asks_question": False},
             expect_offline={"retries": 2, "within_budget": True}),
        Case("impossible_budget", "Impossible budget: stop after 2 retries and say so honestly",
             f"New York (JFK) to Barcelona, 2 adults, {span}, budget $300, we like food",
             req(budget=300),
             expect={"asks_question": False, "retries": 2, "within_budget": False}),
        Case("missing_dates", "No dates: ask a follow-up, do not search",
             "Plan a trip from London to Rome for 2 people under $2000",
             TripRequest(question="What dates are you travelling?"),
             expect={"asks_question": True}),
        Case("missing_budget", "No budget: ask a follow-up, do not search",
             f"New York to Lisbon, 2 adults, {span}",
             TripRequest(question="What is your total budget?"),
             expect={"asks_question": True}),
        Case("past_dates", "Dates in the past: ask again (guardrail), never search",
             "New York to Lisbon, 2 adults, 2020-05-01 to 2020-05-05, budget $3000",
             TripRequest(question="Those dates are in the past. When would you like to travel?"),
             expect={"asks_question": True}),
    ]
