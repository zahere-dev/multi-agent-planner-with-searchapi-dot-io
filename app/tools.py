"""Section: Tool wrappers. Each engine -> one tool that returns a TRIMMED result.

The raw Google Flights response is tens of KB per call (tokens, logos, carbon data,
legroom...). The agent only needs the fields below, so we cut everything else.
"""
from app.searchapi import search


# ---------- Google Flights ----------
def _trim_flight(option: dict) -> dict:
    legs = option.get("flights", [])
    if not legs:
        return {}
    return {
        "price": option.get("price"),  # per passenger, in requested currency
        "airlines": sorted({leg.get("airline", "?") for leg in legs}),
        "flight_numbers": [leg.get("flight_number") for leg in legs],
        "from": legs[0]["departure_airport"].get("id"),
        "departs": f'{legs[0]["departure_airport"].get("date")} {legs[0]["departure_airport"].get("time")}',
        "to": legs[-1]["arrival_airport"].get("id"),
        "arrives": f'{legs[-1]["arrival_airport"].get("date")} {legs[-1]["arrival_airport"].get("time")}',
        "stops": len(legs) - 1,
        "total_duration_min": option.get("total_duration"),
    }


async def search_flights(
    origin: str, destination: str, depart: str, return_date: str | None,
    adults: int = 1, currency: str = "USD", stops: str | None = None,
    max_price: int | None = None, limit: int = 5,
) -> list[dict]:
    data = await search(
        "google_flights",
        flight_type="round_trip" if return_date else "one_way",
        departure_id=origin, arrival_id=destination,
        outbound_date=depart, return_date=return_date,
        adults=adults, currency=currency, stops=stops, max_price=max_price,
    )
    options = data.get("best_flights", []) + data.get("other_flights", [])
    trimmed = [t for t in map(_trim_flight, options) if t.get("price")]
    return sorted(trimmed, key=lambda f: f["price"])[:limit]


# ---------- Google Hotels ----------
def _trim_hotel(p: dict) -> dict:
    return {
        "name": p.get("name"),
        "price_per_night": (p.get("price_per_night") or {}).get("extracted_price"),
        "total_price": (p.get("total_price") or {}).get("extracted_price"),
        "rating": p.get("rating"),
        "reviews": p.get("reviews"),
        "hotel_class": p.get("extracted_hotel_class"),
        "deal": p.get("deal"),
        "amenities": (p.get("amenities") or [])[:5],
        "link": p.get("link"),
    }


async def search_hotels(
    destination: str, check_in: str, check_out: str, adults: int = 2,
    currency: str = "USD", sort_by: str = "relevance", min_rating: str | None = None,
    price_max: int | None = None, limit: int = 5,
) -> list[dict]:
    data = await search(
        "google_hotels",
        q=f"hotels in {destination}",
        check_in_date=check_in, check_out_date=check_out,
        adults=adults, currency=currency, sort_by=sort_by,
        rating=min_rating, price_max=price_max,
    )
    trimmed = [_trim_hotel(p) for p in data.get("properties", [])]
    trimmed = [h for h in trimmed if h["total_price"]]
    return trimmed[:limit]


# ---------- Tripadvisor ----------
def _trim_place(p: dict) -> dict:
    return {
        "title": p.get("title"),
        "type": p.get("type"),
        "location": p.get("location"),
        "rating": p.get("rating"),
        "reviews": p.get("reviews"),
        "description": (p.get("description") or "")[:160],
        "link": p.get("link"),
    }


async def search_places(query: str, category: str = "things_to_do", limit: int = 5) -> list[dict]:
    """One Tripadvisor search. category: things_to_do | restaurants | hotels | destinations."""
    data = await search("tripadvisor", q=query, category=category)
    return [_trim_place(p) for p in data.get("place_results", [])[:limit]]


# ---------- Google Flights location search (used by the intake agent) ----------
async def find_airports(query: str, limit: int = 4) -> list[dict]:
    """City/airport autocomplete -> IATA codes, so the agent doesn't guess codes from memory."""
    data = await search("google_flights_location_search", q=query)
    return [
        {
            "place": loc.get("full_name"),
            "description": loc.get("description"),
            "airports": [
                {"code": a.get("airport_code"), "name": a.get("title"), "distance": a.get("distance")}
                for a in (loc.get("airports") or [])[:4]
            ],
        }
        for loc in data.get("locations", [])[:limit]
    ]
