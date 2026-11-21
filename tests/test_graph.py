"""Offline tests: stubbed SearchApi tools + a fake tool-calling model (no keys, no credits).
The specialists are real `create_agent` loops; only the model and the HTTP layer are faked."""
import pytest

from app import agents, graph as g
from evals.cases import build_cases
from evals.offline import FakeModel, offline_mode

CASES = {c.id: c for c in build_cases()}
MSG = lambda c: {"messages": [{"role": "user", "content": CASES[c].message}]}


async def run(case_id):
    with offline_mode(build_cases()):
        return await g.graph.ainvoke(MSG(case_id))


async def test_retry_loop_recovers_after_one_retry():
    out = await run("tight_budget")
    assert out["attempt"] == 1 and out["picks"]["within_budget"]
    assert out["picks"]["total"] == 700 * 1 + 600 * 2  # lowest-price hotel + 2 x flight


async def test_retry_limit_is_two():
    out = await run("impossible_budget")
    assert out["attempt"] == 3  # 3 failed checks = initial pass + exactly 2 retries
    assert not out["picks"]["within_budget"]
    assert out["search_calls"] == 10  # intake 2 + flights 3 + hotels 3 + tripadvisor 2 (not repeated on retries)


async def test_followup_question_skips_search():
    out = await run("missing_dates")
    assert out["answer"].startswith("What dates")
    assert not out.get("search_calls")


async def test_state_holds_tool_data_not_llm_text(monkeypatch):
    """Even if an agent's summary lies, the state only contains what the tools returned."""
    orig = FakeModel._generate

    def lying(self, messages, *a, **kw):
        res = orig(self, messages, *a, **kw)
        if not res.generations[0].message.tool_calls and self.tool_names:
            res.generations[0].message.content = "Found a $1 flight on ZZ 999!"
        return res

    monkeypatch.setattr(FakeModel, "_generate", lying)
    out = await run("happy_path")
    assert all(f["price"] in (600, 450) for f in out["flights"])
    assert "ZZ 999" not in out["answer"]


async def test_tool_call_cap_and_error_feedback():
    run_ = agents.Run()
    calls = []

    async def boom(*a, **kw):
        calls.append(1)
        raise RuntimeError("bad airport")

    first = await agents._call(run_, boom)
    assert first.startswith("Error: bad airport") and run_.errors == ["bad airport"]
    for _ in range(agents.MAX_CALLS):
        last = await agents._call(run_, boom)
    assert "limit" in last and len(calls) == agents.MAX_CALLS  # never exceeds the cap


async def test_agent_crash_is_reported_not_raised(monkeypatch):
    async def crash(*a, **kw):
        raise RuntimeError("model down")

    monkeypatch.setattr(g.agents, "run_agent", crash)
    with offline_mode(build_cases()):
        monkeypatch.setattr(g.agents, "run_agent", crash)
        out = await g.graph.ainvoke(MSG("happy_path"))
    assert any("agent failed" in e for e in out["errors"])
    assert "unavailable" in out["answer"].lower()


def test_validate_request_guardrails():
    from datetime import date, timedelta
    from app.state import TripRequest
    ok = dict(origin_iata="JFK", destination_iata="BCN", destination_city="Barcelona",
              depart_date=str(date.today() + timedelta(days=30)),
              return_date=str(date.today() + timedelta(days=35)), budget=1000)
    assert g.validate_request(TripRequest(**ok)) is None
    assert "past" in g.validate_request(TripRequest(**{**ok, "depart_date": "2020-01-01", "return_date": "2020-01-05"}))
    assert "dates" in g.validate_request(TripRequest(**{**ok, "return_date": None}))
    assert "budget" in g.validate_request(TripRequest(**{**ok, "budget": None}))
    assert "flying" in g.validate_request(TripRequest(**{**ok, "origin_iata": "New York"}))


async def test_intake_agent_looks_up_airports_and_survives_crash(monkeypatch):
    out = await run("airport_resolution")
    assert out["request"]["origin_iata"] == "LIS" and out["request"]["destination_iata"] == "FCO"

    async def crash(*a, **kw):
        raise RuntimeError("model down")

    with offline_mode(build_cases()):
        monkeypatch.setattr(g.agents, "run_intake", crash)
        out = await g.graph.ainvoke(MSG("happy_path"))
    assert "rephrase" in out["answer"] and out["errors"]
