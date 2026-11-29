"""Sections: Graph build. intake -> [flights | hotels | tripadvisor agents] -> budget_check
(loop, max 2 retries) -> grounding_validator -> itinerary_writer."""
import json
from datetime import date, datetime

from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app import agents, config, tools
from app.state import PlannerState, TripRequest

_llm = None


def llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model=config.MODEL, max_completion_tokens=2000, reasoning_effort="none")
    return _llm


def _nights(req: dict) -> int:
    d1 = datetime.strptime(req["depart_date"], "%Y-%m-%d").date()
    d2 = datetime.strptime(req["return_date"], "%Y-%m-%d").date()
    return max((d2 - d1).days, 1)


# ---------------------------------------------------------------- intake
def validate_request(req: TripRequest) -> str | None:
    """The agent proposes, code disposes: return a follow-up question if the request is unusable."""
    codes = (req.origin_iata, req.destination_iata)
    if not all(c and len(c) == 3 and c.isalpha() for c in codes) or not req.destination_city:
        return "Where are you flying from and to?"
    try:
        d1 = date.fromisoformat(req.depart_date or "")
        d2 = date.fromisoformat(req.return_date or "")
    except ValueError:
        return "What are your travel dates (departure and return)?"
    if d1 <= date.today() or d2 <= d1:
        return "Those dates don't work (they're in the past or the return is before departure). When would you like to travel?"
    if not req.budget:
        return "What is your total budget for flights and hotel?"
    return None


async def intake(state: PlannerState, config: RunnableConfig):
    try:
        req, run = await agents.run_intake(llm(), state["messages"], config)
    except Exception as e:
        return {"answer": "Sorry, I couldn't understand that request. Could you rephrase it?",
                "request": {}, "errors": [f"intake: {e}"]}
    question = req.question or validate_request(req)
    if question:
        return {"answer": question, "request": {}, "search_calls": run.calls}
    return {"request": req.model_dump(), "attempt": 0, "errors": [], "budget_notes": [],
            "search_calls": run.calls}


def after_intake(state: PlannerState):
    # Ask a follow-up instead of searching when something is missing.
    return ["flights", "hotels", "tripadvisor"] if state["request"] else END


# ---------------------------------------------------------------- specialist agents
# Each one is a create_agent loop (see app/agents.py): the LLM picks the searches, we keep the data.
def _dedupe(items: list[dict], key: str, limit: int = 8) -> list[dict]:
    seen, out = set(), []
    for it in sorted(items, key=lambda x: x[key]):
        sig = json.dumps(it, sort_keys=True, default=str)
        if sig not in seen:
            seen.add(sig)
            out.append(it)
    return out[:limit]


def _brief(state: PlannerState) -> dict:
    r = state["request"]
    try:
        nights = _nights(r)
    except Exception:
        nights = None
    prev_f, prev_h = state.get("flights") or [], state.get("hotels") or []
    return {
        "request": {k: r.get(k) for k in ("origin_iata", "destination_city", "destination_iata",
                    "depart_date", "return_date", "adults", "budget", "currency", "interests")},
        "nights": nights,
        "attempt": state.get("attempt", 0),
        "budget_feedback": state.get("budget_notes", []),
        "previous_cheapest": {
            "flight_per_person": min((f["price"] for f in prev_f), default=None),
            "hotel_total": min((h["total_price"] for h in prev_h), default=None),
        },
    }


async def _specialist(name: str, key: str, sort_key: str, state: PlannerState, config):
    run, note = None, ""
    try:
        run, note = await agents.run_agent(name, llm(), _brief(state), state["request"], config)
    except Exception as e:
        err = f"{name}: agent failed: {e}"
        return {key: state.get(key) or [], "errors": [err], "search_calls": 0}
    out = {"search_calls": run.calls, "agent_notes": [f"{name}: {note}"] if note else []}
    results = _dedupe(run.results, sort_key)
    if results:
        out[key] = results
    else:  # keep the previous pass's data if this pass found nothing
        out[key] = state.get(key) or []
        out["errors"] = [f"{name}: {'; '.join(run.errors) or 'no results'}"]
    return out


async def flights_agent(state: PlannerState, config: RunnableConfig):
    return await _specialist("flights", "flights", "price", state, config)


async def hotels_agent(state: PlannerState, config: RunnableConfig):
    return await _specialist("hotels", "hotels", "total_price", state, config)


async def tripadvisor_agent(state: PlannerState, config: RunnableConfig):
    if state.get("places"):  # already fetched on the first pass; don't burn credits on retries
        return {}
    run, note = None, ""
    try:
        run, note = await agents.run_agent("tripadvisor", llm(), _brief(state), state["request"], config)
    except Exception as e:
        return {"places": {}, "errors": [f"tripadvisor: agent failed: {e}"], "search_calls": 0}
    places = {"things_to_do": [], "restaurants": []}
    for p in run.results:
        kind = "restaurants" if p.get("type", "").lower().startswith("restaurant") else "things_to_do"
        places[kind].append(p)
    if not run.results:
        return {"places": {}, "search_calls": run.calls,
                "errors": [f"tripadvisor: {'; '.join(run.errors) or 'no results'}"]}
    return {"places": places, "search_calls": run.calls,
            "agent_notes": [f"tripadvisor: {note}"] if note else []}


# ---------------------------------------------------------------- budget check
def cheapest_combo(state: PlannerState):
    flights, hotels = state.get("flights", []), state.get("hotels", [])
    if not flights or not hotels:
        return None
    adults = state["request"]["adults"]
    f = min(flights, key=lambda x: x["price"])
    h = min(hotels, key=lambda x: x["total_price"])
    return f, h, f["price"] * adults + h["total_price"]


def budget_check(state: PlannerState):
    budget = state["request"].get("budget")
    combo = cheapest_combo(state)
    attempt = state.get("attempt", 0)
    if not budget or not combo:
        return {"over_budget": False}
    total = combo[2]
    if total <= budget:
        return {"over_budget": False}
    f, h, _ = combo
    adults = state["request"]["adults"]
    note = (f"Attempt {attempt + 1}: cheapest flight {f['price']:.0f} x {adults} + hotel {h['total_price']:.0f} "
            f"= {total:.0f} > budget {budget:.0f} {state['request']['currency']}")
    return {"over_budget": True, "attempt": attempt + 1,
            "budget_notes": state.get("budget_notes", []) + [note]}


def route_after_budget(state: PlannerState):
    if state.get("over_budget") and state["attempt"] <= config.MAX_RETRIES:
        return ["flights", "hotels", "tripadvisor"]  # loop back with a tighter search
    return "grounding_validator"


# ---------------------------------------------------------------- grounding validator
def grounding_validator(state: PlannerState):
    """Only data that came back from SearchApi may reach the writer."""
    r = state["request"]
    combo = cheapest_combo(state)
    picks: dict = {"missing": [], "within_budget": True}
    if combo:
        f, h, total = combo
        picks.update(flight=f, hotel=h, total=total, nights=_nights(r))
        picks["within_budget"] = (not r.get("budget")) or total <= r["budget"]
    else:
        picks["missing"] += [k for k in ("flights", "hotels") if not state.get(k)]
    if not state.get("places"):
        picks["missing"].append("tripadvisor")
    picks["alternatives"] = {
        "flights": state.get("flights", [])[1:3],
        "hotels": sorted(state.get("hotels", []), key=lambda x: -(x.get("rating") or 0))[:3],
    }
    return {"picks": picks}


# ---------------------------------------------------------------- itinerary writer
WRITER_SYSTEM = """You write trip plans. Use ONLY the JSON data provided: never invent prices,
hotels, flights or attractions. Quote prices exactly as given with the currency. If something
is listed under `missing`, say that data was unavailable instead of guessing. If
`within_budget` is false, say so plainly and show how far over budget it is. Format in
Markdown: summary + total cost, flight, hotel, day-by-day plan built from the Tripadvisor
places (things_to_do, restaurants), then a short note on the budget retries if any."""


async def itinerary_writer(state: PlannerState):
    import json
    payload = {
        "request": state["request"], "picks": state["picks"], "places": state.get("places", {}),
        "budget_notes": state.get("budget_notes", []), "errors": state.get("errors", []),
    }
    msg = await llm().ainvoke([
        {"role": "system", "content": WRITER_SYSTEM},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ])
    return {"answer": msg.content if isinstance(msg.content, str) else "".join(
        b.get("text", "") for b in msg.content)}


# ---------------------------------------------------------------- wiring
def build_graph():
    g = StateGraph(PlannerState)
    g.add_node("intake", intake)
    g.add_node("flights", flights_agent)
    g.add_node("hotels", hotels_agent)
    g.add_node("tripadvisor", tripadvisor_agent)
    g.add_node("budget_check", budget_check)
    g.add_node("grounding_validator", grounding_validator)
    g.add_node("itinerary_writer", itinerary_writer)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", after_intake, ["flights", "hotels", "tripadvisor", END])
    g.add_edge(["flights", "hotels", "tripadvisor"], "budget_check")  # join: wait for all three
    g.add_conditional_edges("budget_check", route_after_budget,
                            ["flights", "hotels", "tripadvisor", "grounding_validator"])
    g.add_edge("grounding_validator", "itinerary_writer")
    g.add_edge("itinerary_writer", END)
    return g.compile()


graph = build_graph()
