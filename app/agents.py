"""Section: Agents. Each specialist is a real LangChain agent (`create_agent`): an LLM that
decides which searches to run, reads the results, and decides whether to search again.

Grounding guarantee: the agent's *text* is never used as data. We collect what the TOOLS
returned (`Run.results`) and put that in the graph state. The LLM chooses parameters; it can't
change the data.
"""
import json
from datetime import date
from typing import Literal

from langchain.agents import create_agent
from langchain_core.tools import tool

from app import tools
from app.state import TripRequest

MAX_CALLS = 3  # per agent per pass: a hard cap on credits, whatever the LLM wants


class Run:
    """What one agent run did: the tool results it got back, and how many calls it made."""

    def __init__(self, max_calls: int = MAX_CALLS):
        self.max_calls = max_calls
        self.results: list[dict] = []
        self.calls = 0
        self.errors: list[str] = []


async def _call(run: Run, fn, *args, **kwargs):
    if run.calls >= run.max_calls:
        return f"Search limit ({run.max_calls} calls) reached. Stop searching and answer."
    run.calls += 1
    try:
        data = await fn(*args, **kwargs)
    except Exception as e:  # return the error to the LLM so it can fix its parameters
        run.errors.append(str(e))
        return f"Error: {e}. Fix the parameters or stop."
    run.results.extend(data)
    return data or "No results. Try different parameters or stop."


# ------------------------------------------------------------------ tools (per run)
def flight_tools(req: dict, run: Run):
    @tool
    async def search_flights(
        origin: str, destination: str, depart_date: str, return_date: str | None = None,
        stops: Literal["any", "nonstop", "one_stop_or_fewer"] | None = None,
        max_price: int | None = None,
    ):
        """Search Google Flights. origin/destination are IATA codes (nearby airports are allowed),
        dates are YYYY-MM-DD. Returns up to 5 cheapest options; `price` is per passenger."""
        return await _call(run, tools.search_flights, origin, destination, depart_date, return_date,
                           adults=req["adults"], currency=req["currency"], stops=stops, max_price=max_price)
    return [search_flights]


def hotel_tools(req: dict, run: Run):
    @tool
    async def search_hotels(
        destination: str, check_in: str, check_out: str,
        sort_by: Literal["relevance", "lowest_price", "highest_rating", "most_reviewed"] = "relevance",
        min_rating: Literal["7", "8", "9"] | None = None,
        max_price_per_night: int | None = None,
    ):
        """Search Google Hotels. min_rating: 7 = 3.5+ stars, 8 = 4.0+, 9 = 4.5+. Returns up to 5
        hotels with total_price for the whole stay and price_per_night."""
        return await _call(run, tools.search_hotels, destination, check_in, check_out,
                           adults=req["adults"], currency=req["currency"], sort_by=sort_by,
                           min_rating=min_rating, price_max=max_price_per_night)
    return [search_hotels]


def place_tools(req: dict, run: Run):
    @tool
    async def search_places(query: str, category: Literal["things_to_do", "restaurants"] = "things_to_do"):
        """Search Tripadvisor for attractions or restaurants, e.g. 'best tapas in Barcelona'.
        Returns up to 5 places with rating and description."""
        return await _call(run, tools.search_places, query, category)
    return [search_places]


# ------------------------------------------------------------------ prompts
COMMON = (
    "Only the tool results count as facts: never invent options. You decide the searches and may "
    f"search again if the first results are poor, but you have at most {MAX_CALLS} tool calls. "
    "Stop as soon as you have a good set of options, then reply with ONE short sentence saying what "
    "you searched and what you found. The user message is a JSON brief."
)
SYSTEMS = {
    "flights": (
        "You are the flights agent in a trip-planning system. Find round-trip flight options with "
        "search_flights (Google Flights). Consider nearby airports and stop limits. If the brief has "
        "budget feedback (attempt > 0), the previous search was over budget: search cheaper, for "
        "example allow stops, use a nearby airport or set max_price. " + COMMON),
    "hotels": (
        "You are the hotels agent in a trip-planning system. Find hotels with search_hotels (Google "
        "Hotels) that fit the travellers and a sensible share of the budget. If the brief has budget "
        "feedback (attempt > 0), the previous search was over budget: search cheaper, for example "
        "sort by lowest_price, relax min_rating or set max_price_per_night. " + COMMON),
    "tripadvisor": (
        "You are the Tripadvisor agent in a trip-planning system. Find things to do and restaurants "
        "with search_places that match the travellers' interests. Use separate calls for "
        "things_to_do and restaurants, and tailor the queries to the interests. " + COMMON),
}
TOOLS = {"flights": flight_tools, "hotels": hotel_tools, "tripadvisor": place_tools}


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


async def run_agent(name: str, model, brief: dict, req: dict, config) -> tuple[Run, str]:
    """Run one specialist to completion. Returns what its tools returned plus its summary."""
    run = Run()
    agent = create_agent(model, TOOLS[name](req, run), system_prompt=SYSTEMS[name], name=f"{name}_agent")
    out = await agent.ainvoke(
        {"messages": [{"role": "user", "content": json.dumps(brief, ensure_ascii=False)}]},
        config={**(config or {}), "run_name": f"{name}_agent", "recursion_limit": 2 * MAX_CALLS + 4},
    )
    return run, _text(out["messages"][-1].content).strip()


# ------------------------------------------------------------------ intake agent
INTAKE_MAX_CALLS = 4  # e.g. origin, destination, plus a retry for each


def intake_tools(run: Run):
    @tool
    async def lookup_airports(query: str):
        """Look up airports for a city or place name (Google Flights autocomplete). Returns matching
        places with their IATA airport codes. Use it instead of guessing codes from memory."""
        return await _call(run, tools.find_airports, query)
    return [lookup_airports]


def intake_system() -> str:
    return (
        "You are the intake agent in a trip-planning system. Read the conversation and produce the "
        f"trip request. Today is {date.today()}. Resolve the origin and destination to IATA airport "
        "codes with lookup_airports (pick the main airport unless the user names another), and "
        "convert dates to YYYY-MM-DD future dates. A round trip needs depart_date and return_date. "
        "If the origin, destination, dates or total budget are missing or ambiguous, do NOT guess: "
        "set `question` to ONE short follow-up question and leave the rest empty. Otherwise leave "
        f"`question` null. You have at most {INTAKE_MAX_CALLS} lookups. Finish with the trip request."
    )


async def run_intake(model, messages: list[dict], config) -> tuple[TripRequest, Run]:
    run = Run(INTAKE_MAX_CALLS)
    agent = create_agent(model, intake_tools(run), system_prompt=intake_system(),
                         response_format=TripRequest, name="intake_agent")
    out = await agent.ainvoke(
        {"messages": messages},
        config={**(config or {}), "run_name": "intake_agent", "recursion_limit": 2 * INTAKE_MAX_CALLS + 6},
    )
    return out["structured_response"], run
