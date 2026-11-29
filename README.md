# Multi-agent trip planner with SearchApi

A lightweight LangGraph + LangChain + FastAPI demo. Real flights (Google Flights), hotels
(Google Hotels) and things to do (Tripadvisor) via [SearchApi](https://www.searchapi.io),
instead of an LLM guessing prices. Companion to the video; the narration is in [script.md](script.md).

![Architecture](docs/architecture.png)

(Editable source: [docs/architecture.excalidraw](docs/architecture.excalidraw), open it at excalidraw.com.)

```
intake agent -> [flights | hotels | tripadvisor agents] (parallel) -> budget_check --(over budget, max 2 retries)--> back to agents
                                                              \-> grounding_validator -> itinerary_writer
```

## Run

```bash
uv venv && uv pip install -r requirements.txt
cp .env.example .env        # add SEARCHAPI_KEY, OPENAI_API_KEY and (optional) LANGSMITH_API_KEY
.venv/bin/uvicorn app.main:app --reload
```

Open http://localhost:8000 and try: *"NYC to Barcelona, 2 adults, Mar 10-15, budget $3000, we like food"*.
Lower the budget to watch the retry loop.

## LangSmith tracing

1. Create a key at https://smith.langchain.com -> Settings -> API keys.
2. Put it in `.env`:
   ```
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=lsv2_...
   LANGSMITH_PROJECT=trip-planner
   # EU workspace only: LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
   ```
3. Start the server. The log should print `[tracing] LangSmith ON -> project 'trip-planner'`
   (it prints `OFF` if the flag or key is missing).
4. Send a chat message, then open the project in LangSmith. Each message is one `trip-planner` trace
   containing every graph node (intake, flights, hotels, tripadvisor, budget_check, retries,
   grounding_validator, itinerary_writer), the LLM calls with token counts, and a `searchapi` span
   for every SearchApi request (engine, params and raw response; the API key is sent as a header and never traced).

Nothing else is wired up: LangChain/LangGraph pick the variables up automatically, and
`app/searchapi.py` adds the `@traceable` span. Cached SearchApi hits still appear as spans (with no network time).

## Layout

| File | Video section |
|---|---|
| `app/searchapi.py` | SearchApi setup (one client for all engines, disk cache) |
| `app/tools.py` | Tool wrappers (trimmed responses) |
| `app/state.py`, `app/graph.py` | Graph build |
| `app/main.py`, `static/index.html` | Live run (SSE streaming + chat UI) |
| `tests/` | Offline tests with stubbed tools and for the eval harness: `.venv/bin/pytest` |
| `evals/` | Evals chapter: dataset, grounding check, runner (see below) |

## Evals

```bash
.venv/bin/python -m evals.run                         # live: real SearchApi + OpenAI (cache saves credits)
.venv/bin/python -m evals.run --model gpt-5.6-luna    # compare models on the same cases
.venv/bin/python -m evals.run --case impossible_budget
.venv/bin/python -m evals.run --offline               # fixtures + fake writer, no keys, no credits
.venv/bin/python -m evals.run --offline --bad-writer  # proves the grounding check catches invented data
```

- **See results in the browser:** start the server (`uvicorn app.main:app --reload`) and open http://localhost:8000/eval-result. It lists every saved run with pass/fail per case, grounding %, SearchApi calls, each answer and the failing check's reason. Pick a second run under "Compare with" to put two models side by side. Refresh after a new `evals.run`.
- `evals/cases.py`: 8 cases (happy path, airport resolution, retry loop, impossible budget, missing info, past dates). Assertions are on final state, not wording.
- `evals/grounding.py`: every price and flight number in the answer must appear in the SearchApi data the tools returned. Deterministic, no judge model. It does not check free-text names; an LLM judge would be the next step.
- Results are saved to `evals/results/` (git-ignored). Exit code is non-zero if any check fails, so it works in CI.
- Each eval run is traced in LangSmith with tag `eval` and metadata (`case`, `model`).
- Cases with an `expect_offline` override assert exact retry counts against fixtures only, because real prices vary.

## Notes
- Responses are cached in `.cache/searchapi` (set `CACHE_ENABLED=false` for live data).
- Flight prices are per passenger; hotel prices are the total for the stay.
- Intake is also an agent (`run_intake`): it resolves airport codes with SearchApi's `google_flights_location_search`
  and returns a structured `TripRequest` or a follow-up question; `validate_request` then checks dates, codes and
  budget in plain code before anything is searched.
- The three specialists are real agents (`langchain.agents.create_agent`, see `app/agents.py`): the LLM chooses which
  searches to run and can search again, capped at 3 SearchApi calls per agent per pass. The graph state only ever holds
  what the *tools returned*, never the agent's text, so the grounding eval stays meaningful.
- Offline runs and tests use a fake tool-calling model (`evals/offline.py`), not real LLM decisions. Live evals
  (`python -m evals.run`) are the real test of agent behaviour.
