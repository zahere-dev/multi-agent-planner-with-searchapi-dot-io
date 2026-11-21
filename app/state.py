import operator
from typing import Annotated, Optional, TypedDict

from pydantic import BaseModel, Field


class TripRequest(BaseModel):
    """What the intake agent extracts from the chat."""
    question: Optional[str] = Field(None, description="Ask this if essential info is missing, else null")
    origin_city: Optional[str] = None
    origin_iata: Optional[str] = Field(None, description="3-letter airport code, e.g. JFK")
    destination_city: Optional[str] = None
    destination_iata: Optional[str] = None
    depart_date: Optional[str] = Field(None, description="YYYY-MM-DD")
    return_date: Optional[str] = Field(None, description="YYYY-MM-DD")
    adults: int = 1
    budget: Optional[float] = Field(None, description="Total trip budget for flights + hotel")
    currency: str = "USD"
    interests: list[str] = []


class PlannerState(TypedDict, total=False):
    messages: list[dict]       # chat history [{role, content}]
    request: dict              # TripRequest as dict
    flights: list[dict]
    hotels: list[dict]
    places: dict
    errors: Annotated[list[str], operator.add]  # parallel agents append safely
    agent_notes: Annotated[list[str], operator.add]  # one-line summary from each specialist agent
    search_calls: Annotated[int, operator.add]      # SearchApi calls the agents chose to make (= credits)
    attempt: int               # budget-check retries used so far
    over_budget: bool
    budget_notes: list[str]
    picks: dict                # validated selection
    answer: str
