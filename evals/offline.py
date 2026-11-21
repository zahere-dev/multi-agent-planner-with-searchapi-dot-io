"""Deterministic fixtures + a fake tool-calling model so the eval harness runs with no API keys and zero credits.

Prices are chosen so the budget cases behave predictably:
  default search      : flight 600 pp, hotel 1300 -> 2 adults = 2500
  retry 1 (lowest)    : hotel 700                 -> 1900
  retry 2 (price caps): flight 450 pp, hotel 450  -> 1350
"""
import json
from contextlib import contextmanager

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app import graph as g


def _fake_tools(cases):
    codes = {"New York": "JFK", "Barcelona": "BCN", "London": "LHR", "Rome": "FCO", "Lisbon": "LIS"}

    async def airports(query, limit=4):
        return [{"place": query, "description": "City",
                 "airports": [{"code": codes.get(query, "XXX"), "name": f"{query} Airport", "distance": "10 mi"}]}]

    async def flights(*a, max_price=None, **kw):
        price = 450 if max_price else 600
        return [{"price": price, "airlines": ["Iberia"], "flight_numbers": ["IB 6252"], "stops": 0,
                 "from": "JFK", "to": "BCN", "departs": "d 17:00", "arrives": "d 06:00",
                 "total_duration_min": 450}]

    async def hotels(*a, sort_by="relevance", price_max=None, **kw):
        total = 450 if price_max else 700 if sort_by == "lowest_price" else 1300
        return [{"name": "Hotel Catalonia Plaza", "total_price": total, "price_per_night": total / 5,
                 "rating": 4.3, "reviews": 1200, "hotel_class": 4, "deal": None, "amenities": [], "link": None}]

    async def places(query, category="things_to_do", limit=5):
        if category == "restaurants":
            return [{"title": "Tickets Bar", "type": "Restaurant"}]
        return [{"title": "Sagrada Familia", "type": "Attraction"}]

    return airports, flights, hotels, places


def _agent_plan(tool: str, brief: dict) -> list[dict]:
    """What a sensible agent would do. The fake model replays this as tool calls."""
    r, attempt = brief["request"], brief["attempt"]
    budget = r.get("budget") or 0
    if tool == "search_flights":
        args = {"origin": r["origin_iata"], "destination": r["destination_iata"],
                "depart_date": r["depart_date"], "return_date": r["return_date"]}
        if attempt >= 2 and budget:
            args["max_price"] = int(budget * 0.4 / r["adults"])
        return [args]
    if tool == "search_hotels":
        args = {"destination": r["destination_city"], "check_in": r["depart_date"],
                "check_out": r["return_date"], "sort_by": "lowest_price" if attempt >= 1 else "relevance"}
        if attempt >= 2 and budget and brief.get("nights"):
            args["max_price_per_night"] = int(budget * 0.6 / brief["nights"])
        return [args]
    return [{"query": f"things to do in {r['destination_city']}", "category": "things_to_do"},
            {"query": f"best restaurants in {r['destination_city']}", "category": "restaurants"}]


class FakeModel(BaseChatModel):
    """One offline stand-in for the real LLM. As an agent it replays `_agent_plan` as tool calls;
    as the writer it writes from the JSON payload. `bad=True` makes the writer invent data."""

    bad: bool = False
    tool_names: list[str] = []
    requests: dict[str, dict] = {}  # user message -> the TripRequest an ideal intake agent returns

    @property
    def _llm_type(self) -> str:
        return "fake-offline"

    def bind_tools(self, tools, **kwargs):
        names = [getattr(t, "name", None) or t["name"] for t in tools]
        return self.model_copy(update={"tool_names": names})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        system = next((m.content for m in messages if m.type == "system"), "")
        if str(system).startswith("You write trip plans"):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._write(messages)))])
        if "TripRequest" in self.tool_names:  # intake agent: look up airports, then answer
            return ChatResult(generations=[ChatGeneration(message=self._intake(messages))])
        brief = json.loads(next(m.content for m in messages if m.type == "human"))
        plan = _agent_plan(self.tool_names[0], brief)
        done = sum(m.type == "tool" for m in messages)
        if done < len(plan):
            msg = AIMessage(content="", tool_calls=[{"name": self.tool_names[0], "args": plan[done],
                                                     "id": f"call_{done}", "type": "tool_call"}])
        else:
            msg = AIMessage(content=f"Ran {done} search(es) with the planned parameters.")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _intake(self, messages) -> AIMessage:
        req = self.requests[[m.content for m in messages if m.type == "human"][-1]]
        lookups = [] if req.get("question") else [req["origin_city"], req["destination_city"]]
        done = sum(m.type == "tool" for m in messages)
        if done < len(lookups):
            call = {"name": "lookup_airports", "args": {"query": lookups[done]}}
        else:
            call = {"name": "TripRequest", "args": {k: v for k, v in req.items() if v is not None}}
        return AIMessage(content="", tool_calls=[{**call, "id": f"call_{done}", "type": "tool_call"}])

    def _write(self, messages) -> str:
        data = json.loads(messages[-1].content)
        p, cur = data["picks"], data["request"]["currency"]
        lines = ["# Trip plan"]
        if p.get("flight"):
            f, h = p["flight"], p["hotel"]
            lines += [f"- Flight: {f['airlines'][0]} {f['flight_numbers'][0]}, {f['price']:.0f} {cur} per person",
                      f"- Hotel: {h['name']}, {h['total_price']:.0f} {cur} for the stay",
                      f"- Total: {p['total']:.0f} {cur}"]
            if not p["within_budget"]:
                lines.append(f"This is over your budget of {data['request']['budget']:.0f} {cur}.")
        for key in p.get("missing", []):
            lines.append(f"Data from {key} was unavailable.")
        for place in data["places"].get("things_to_do", []):
            lines.append(f"- Visit {place['title']}")
        if self.bad:  # what a hallucinating writer looks like
            lines.append("- Bonus: Vueling VY 1234 for just $99 round trip!")
        return "\n".join(lines)


@contextmanager
def offline_mode(cases, bad_writer: bool = False):
    airports, flights, hotels, places = _fake_tools(cases)
    saved = (g.tools.find_airports, g.tools.search_flights, g.tools.search_hotels,
             g.tools.search_places, g._llm)
    g.tools.find_airports, g.tools.search_flights, g.tools.search_hotels = airports, flights, hotels
    g.tools.search_places = places
    g._llm = FakeModel(bad=bad_writer, requests={c.message: c.request.model_dump() for c in cases})
    try:
        yield
    finally:
        (g.tools.find_airports, g.tools.search_flights, g.tools.search_hotels,
         g.tools.search_places, g._llm) = saved
