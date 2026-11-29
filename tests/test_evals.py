"""Tests for the eval harness itself: the checker must pass honest answers and catch liars."""
from evals import run as ev
from evals.cases import build_cases
from evals.grounding import check_grounding
from evals.offline import offline_mode

STATE = {
    "request": {"adults": 2, "budget": 2000, "currency": "USD"},
    "flights": [{"price": 600, "flight_numbers": ["IB 6252"]}],
    "hotels": [{"total_price": 700, "price_per_night": 140}],
    "picks": {"total": 1900},
}


def test_grounded_answer_passes():
    answer = "Flight IB 6252 costs $600 per person. Hotel $700 ($140/night). Total $1,900 of your $2,000."
    assert check_grounding(answer, STATE) == []


def test_invented_price_is_caught():
    assert any("$99" in v for v in check_grounding("Bonus deal for just $99!", STATE))


def test_invented_flight_number_is_caught():
    assert any("VY 1234" in v for v in check_grounding("Take VY 1234 at 5 PM", STATE))


def test_times_and_dates_are_not_flagged():
    assert check_grounding("Depart 10:30 PM on 2027-03-10, arrive 06:05 AM", STATE) == []


async def _run(bad: bool):
    cases = build_cases()
    with offline_mode(cases, bad_writer=bad):
        return [await ev.run_case(c, True, "offline") for c in cases]


async def test_offline_suite_all_pass():
    results = await _run(bad=False)
    failed = [(r["case"], c) for r in results for c in r["checks"] if not c["ok"]]
    assert failed == []


async def test_hallucinating_writer_fails_grounding():
    results = await _run(bad=True)
    grounded = [c for r in results for c in r["checks"] if c["check"] == "grounded"]
    assert grounded and not any(c["ok"] for c in grounded)


def test_eval_results_endpoint_and_page():
    from fastapi.testclient import TestClient
    from app.main import app

    c = TestClient(app)
    runs = c.get("/api/eval-results").json()
    assert isinstance(runs, list)
    for r in runs:
        assert {"id", "time", "model", "results"} <= r.keys()
    page = c.get("/eval-result")
    assert page.status_code == 200 and "Eval results" in page.text
