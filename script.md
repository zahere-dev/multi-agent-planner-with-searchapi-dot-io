# Video script: Build & Evaluate a Multi-Agent Trip Planner (searchapi.io)

Working title: **Build & Evaluate a Multi-Agent Trip Planner (searchapi.io)**
Positioning: part of the agent evals series. Build the agent, then prove it works. SearchApi is the data source.
Thumbnail idea: red "62%" → green "100%" with "AGENT EVALS", small `searchapi.io` badge.

**How to read this script**
- `[ON CAM]` = you, to camera, speaking from memory or a teleprompter. There are only two: the **intro** (0:00–1:15) and the **outro** (last minute).
- `[VO]` = voice-over. Everything else is recorded as a voice track over screen capture. Read the plain paragraphs.
- `[ON SCREEN]` = what to show. `[CODE]` = file to have open.
- Replace `<…>` placeholders before recording. Target ~17 min.

**Packaging checklist**
- Name **Google Flights, Google Hotels and Tripadvisor** in the first minute, the description and the chapters.
- Description: SearchApi UTM link, GitHub repo, sponsorship disclosure, affiliate disclosure.
- Chapters (paste into description):
  `0:00 Hook` · `1:15 Architecture` · `2:30 SearchApi setup` · `4:30 Data layer` · `6:00 Agents` · `9:00 Graph` · `11:00 Live run` · `12:30 Evals` · `16:00 Limits and wrap-up`

**How the code section is ordered (so the viewer can follow)**
We build inside-out, one layer at a time. Each layer only depends on the one before it, so nothing is used before it has been explained:

1. **Data layer**: `config.py`, `searchapi.py`, `tools.py` (get clean data out of SearchApi)
2. **State**: `state.py` (the shared vocabulary)
3. **Agents**: `agents.py` (an LLM that decides which searches to run)
4. **Graph**: `graph.py`, in the order a request flows: intake → specialists → budget check → validator → writer → wiring
5. **Server and UI**: `main.py`, `static/index.html`

---

## 0:00–1:15 · Hook

**Before recording the demo:** run both prompts once so everything is cached (rehearsals cost credits). Tune the low budget so you really see two retries. Screen-record at full speed and speed it up in the edit.

[ON CAM] Cold open. Straight to camera, no logo, no greeting.

I'm about to give a travel agent a budget it can't possibly meet. Real flights, real hotels, live prices. Let's see if it lies to me.

[ON SCREEN] Chat UI, full screen. Type: "New York to Barcelona, 2 adults, March 10 to 15, budget $3000, we like food and architecture". Sped up: the steps tick by.

[VO] First, a normal request. An intake agent turns my message into a plan. Then three agents go out at the same time: one searching Google Flights, one searching Google Hotels, one searching Tripadvisor for things to do and restaurants. A few seconds later: a real flight, a real hotel, a day-by-day plan.

[ON SCREEN] Split screen: the hotel in the answer next to the same hotel on Google Hotels. Highlight the matching price.

[VO] Same hotel, same price. Now the fun part.

[ON SCREEN] New chat. Same trip, but "budget $1200". Slow down here. Let the viewer watch the steps: "Budget check: over budget, retry 1", the agents searching again, "retry 2", then the answer.

[VO] Same trip, but now the budget is twelve hundred dollars. Watch what the agents do. Over budget. They go back and search again, this time hunting for cheaper options. Still over. One more try. And then it stops. It does not invent a cheap flight to make me happy. It tells me: this trip can't be done for twelve hundred, and here is exactly how far over it is.

[ON SCREEN] Cut to the eval report with the grounding line highlighted green (use the real numbers from your live run, not the offline 5/5). Lower-third: "Sponsored by SearchApi · links in description"

[VO] And I can prove it, with an eval that checks every price in every answer against the data that came back. That's what we're building.

[ON CAM] Back to camera. Casual, direct.

This is a multi-agent trip planner built with LangGraph and FastAPI. All the live data comes from SearchApi: Google Flights, Google Hotels and Tripadvisor, through one API. In this video we build the agents from scratch, then we build the evals that show whether they can be trusted. That's part of my series on evaluating agents.

Quick disclosure: SearchApi sponsored this video, and the link in the description is a tracking link, so I may earn a commission if you sign up. I chose the project, wrote the code and designed the evals myself, and I'll tell you what I'd change at the end. Let's start with how it's put together.

---

## 1:15–2:30 · Architecture

[ON SCREEN] `docs/architecture.png`, then build it up piece by piece (or draw it live in Excalidraw). Mermaid version for reference:

```mermaid
flowchart LR
  U[User chat] --> I[Intake agent]
  I -->|missing info| Q[Ask follow-up]
  I --> F[Flights agent<br/>Google Flights]
  I --> H[Hotels agent<br/>Google Hotels]
  I --> T[Tripadvisor agent]
  F --> B{Budget check}
  H --> B
  T --> B
  B -->|over budget, retries < 2| F
  B -->|over budget, retries < 2| H
  B --> G[Grounding validator]
  G --> W[Itinerary writer]
```

[VO]

Here is the whole system on one page. It's a LangGraph graph with seven nodes, and I'll build it from the bottom up, so don't worry about the details yet.

First, the **intake** agent. It reads the chat and turns it into a structured trip request: airports, dates, number of travellers and a budget. If something's missing, it asks a follow-up question instead of guessing.

Then the graph **fans out**. Three specialist agents run in parallel: **Flights**, **Hotels**, and **Tripadvisor**. Each is an LLM with one SearchApi engine as its tool. It decides which searches to run and can search again if the results are poor, with a hard cap of three searches.

When all three finish, they join at the **budget check**. This is plain code, no LLM. If the cheapest flight plus the cheapest hotel is over budget, the graph loops back and searches again, at most **two retries**.

Next, the **grounding validator** makes sure the writer only sees data that really came back from the APIs. Last, the **itinerary writer** turns that verified data into a day-by-day plan.

The stack is FastAPI for the server, LangGraph and LangChain for the graph, OpenAI as the model, and a small chat page that streams each step as it finishes.

---

## 2:30–4:30 · SearchApi setup

[ON SCREEN] *Your recorded section:* signing up at the UTM link, dashboard, API key, docs at searchapi.io/docs.

[ON SCREEN] searchapi.io home page. Scroll slowly past the list of engines (Google Search, Shopping, Jobs, Trends, YouTube, Amazon…).

[VO over your screen recording]

So what is SearchApi? It's a real-time SERP API: it delivers structured data from a whole collection of search engines. Google Search, Google Shopping, Google Jobs, Google Trends, YouTube, Amazon, and many more. You ask for what you'd normally search for, and you get back clean, structured JSON, in real time, instead of a page you have to scrape and parse yourself.

That's why it fits an agent so well. An agent needs live, structured data it can reason over, and the same API gives you that for flights, hotels, places, and a lot more. Today we use just three engines, plus one small helper, but the pattern is the same for any engine on that list.

Using it is simple. You send a GET request with an `engine` parameter and your API key, and you get the data back already parsed. No scraping, no HTML.

I'll sign up from the link in the description, which also gets you free credits to follow along. The dashboard shows the API key, and it also has a playground where you can try any engine without writing code.

[ON SCREEN] Docs → Google Flights.

Three engines matter today. `google_flights` takes a departure and arrival airport, dates, number of adults and currency. `google_hotels` takes a query like "hotels in Barcelona", check-in and check-out dates, and filters like `sort_by`, `rating` and `price_max`. And `tripadvisor` takes a query plus a `category`, like `things_to_do` or `restaurants`. There's also a small fourth one, `google_flights_location_search`. It's an autocomplete that turns "New York" into airport codes, and our intake agent uses it.

[ON SCREEN] Playground → run each engine once. Then show the same call as curl.

Let me run one call per engine, first in the playground and then from the command line. The endpoint is always the same, `https://www.searchapi.io/api/v1/search`, and the API key goes in an Authorization bearer header.

[ON SCREEN] Scroll the raw Google Flights JSON.

And here's the real response. Look at how much is in there: `best_flights`, `other_flights`, per-leg airports and times, carbon emissions, legroom, airline logos, booking tokens. That's a lot of data, and it matters for the next section. Let's write some code.

---

## 4:30–6:00 · Data layer

[ON SCREEN] Editor, project tree. Highlight the layout table from the README.

[VO] We'll build from the bottom up. Layer one is the data layer: get clean data out of SearchApi. Layer two is the shared state. Layer three is the agents. Layer four is the graph that wires them together. Then the server. Each layer only depends on the one before it.

[CODE] `app/config.py`

Config is tiny. It loads the `.env` file: the SearchApi key, the OpenAI key, the model name, the retry limit of two, and the cache switch.

[CODE] `app/searchapi.py`

Every request to SearchApi goes through this one function, `search(engine, **params)`. It adds the Bearer header, raises a clear error if the API returns one, and saves each response to a small disk cache, keyed by the parameters. That cache saves credits while we develop. I'll come back to it at the end. And notice the `traceable` decorator. That makes every SearchApi call show up as its own span in LangSmith, which we'll look at later.

[CODE] `app/tools.py`

Now we wrap each engine. The key idea: **don't hand the raw response to the agent.** A single Google Flights response can be tens of kilobytes, and nearly all of it is noise for planning a trip. Every extra field costs tokens, money, and accuracy.

[ON SCREEN] `_trim_flight`

For flights we keep only what a traveller cares about: price, airlines, flight numbers, times, stops, and duration. Logos, carbon data, tokens, all dropped. Then we sort by price and keep the top five.

[ON SCREEN] `search_hotels` and `_trim_hotel`

Hotels get the same treatment: name, nightly price, total price for the stay, rating, review count, and just five amenities.

[ON SCREEN] `search_places`

Tripadvisor is one search with a category, things to do or restaurants, trimmed to title, type, rating and a 160-character description.

[ON SCREEN] `find_airports`

And the small one: `find_airports`, which calls the location search so airport codes come from an API and not from the model's memory.

[ON SCREEN] Side-by-side: raw JSON size vs trimmed JSON size (`wc -c` on a cached file vs `json.dumps(trimmed)`).

Raw response on the left, trimmed on the right. Kilobytes down to a few hundred bytes per option, and everything the agent needs is still there. That's the data layer.

---

## 6:00–9:00 · Agents

### State first

[CODE] `app/state.py`

Before the agents, the shared vocabulary. `TripRequest` is what intake produces: cities, airport codes, dates, travellers, budget, interests. `PlannerState` is the object that flows through the graph: the messages, the request, each agent's results, and a retry counter.

One detail to remember. Fields like `errors` and `search_calls` have a reducer, `operator.add`. That's so three agents running in parallel can all write to them without overwriting each other. We'll see why when we wire the graph.

### What makes something an agent

[CODE] `app/agents.py`

Now the agents. Here's the difference between an agent and a plain function that calls an API. A function runs a search you decided on. An agent is an LLM with tools in a loop: it chooses the search, reads the result, and decides whether to search again. We use LangChain's `create_agent` for that loop.

[ON SCREEN] `Run` and `_call()`, and `MAX_CALLS`

First the guardrails, because they shape everything. A `Run` object records what happened in one agent pass. `_call()` wraps every tool call, with three jobs. One: a hard cap of three searches per agent, so a confused model can't burn credits. Two: if a search errors, say a bad airport code, the error goes back to the model as the tool result, so it can fix its own parameters. Three: it records exactly what the tool returned.

That third job is the most important design decision in the project, so remember it. We never use what the agent *says* as data. We keep what the *tools returned*. The model controls the question, but it can't change the answer.

[ON SCREEN] `flight_tools(run)`, `SYSTEMS["flights"]`, `run_agent()`

Here's the flights agent. A typed tool with the parameters the model can choose: airports, dates, stop limit, max price. A system prompt that says what the agent is for. And `run_agent`, which builds the agent with `create_agent` and runs it. The model can try a nearby airport, then a nonstop filter, then stop and summarize.

[ON SCREEN] `hotel_tools`, `place_tools`

Hotels and Tripadvisor are exactly the same pattern. Different tool, different prompt. For hotels, the model picks sort order, minimum rating and a price cap.

### Intake is an agent too

[ON SCREEN] `run_intake()` and `lookup_airports`

Intake uses the same pattern with one change: it returns a structured `TripRequest` as its final answer. Its tool is `lookup_airports`, so "New York to Barcelona" becomes real airport codes from the API. If something is missing, the model sets a `question` field, and the graph stops and asks it.

That's the agent layer. Four agents, one pattern: tools, a prompt, a call cap, and results recorded straight from the tools.

---

## 9:00–11:00 · Graph

[CODE] `app/graph.py`, top to bottom in the order a request flows. Don't show `build_graph()` until the end.

[VO] Now the graph. I'll walk through the nodes in the order a request flows through them, and wire them together last.

### 1. Intake and validation

[ON SCREEN] `intake` and `validate_request`

The `intake` node runs the intake agent. Then `validate_request` runs, and this is "the agent proposes, code disposes". Whatever the agent returns, plain code checks: are these three-letter codes, are the dates real and in the future, is there a budget? If not, we ask the user and nothing is searched. The model can be wrong about a date, but this check can't be talked out of it.

### 2. The three specialists

[ON SCREEN] `_specialist()` and `_brief()`

Each specialist node calls the same helper. It builds a brief for the agent: the trip request, the number of nights, and, on a retry, feedback. We'll see where that feedback comes from in a moment. Then it runs the agent and puts `run.results`, the tool output, into the state.

[ON SCREEN] `tripadvisor_agent`: `if state.get("places"): return {}`

One small thing: Tripadvisor results don't depend on price, so we only fetch them once. Retries don't spend extra credits there.

### 3. The budget check

[ON SCREEN] `budget_check` and `route_after_budget`

This is plain code. Cheapest flight times the number of travellers, plus the cheapest hotel stay. If it's over budget, it bumps the attempt counter and writes feedback: "cheapest flight 600 times 2 plus hotel 1300 equals 2500, over your budget of 2000". That's the feedback `_brief` hands to the agents on the next pass. They decide how to tighten: lowest-price sort, a lower rating filter, a price cap. I'm not hard-coding the strategy. The retry limit, though, is hard-coded. That's a safety limit, and it's why the loop always ends.

### 4. Validator and writer

[ON SCREEN] `grounding_validator` and `WRITER_SYSTEM`

The validator picks the final combination from real results, records what's missing, and flags whether it's within budget. The writer prompt has a hard rule: use only this JSON, never invent anything, and say so if data is unavailable.

### 5. Wiring

[ON SCREEN] `build_graph()` at the bottom.

Now we can read the wiring, because we know every node. After intake, a conditional edge fans out to the three agents, or ends the run if intake needs to ask a question. And `add_edge` with a **list** of nodes is a join: budget check only runs once all three have finished. That's why those reducers matter. Then a conditional edge from the budget check loops back, or moves on.

[ON SCREEN] Terminal: `.venv/bin/pytest`, tests pass, including "retry limit is two".

I tested the wiring offline, with a fake model and stubbed tools: the loop recovers after one retry, it stops at exactly two, it skips searching when intake needs more info, and the state holds tool data even when the agent's own text lies. Those tests check the wiring. Whether the answers are actually *right* is a different question. That's what the evals are for.

---

## 11:00–12:30 · Live run

[ON SCREEN] `app/main.py` and `static/index.html`, briefly.

[VO] Last piece of code: the server. One FastAPI endpoint runs the graph and streams each finished step to the browser as server-sent events. The page is a plain HTML file that renders them as they arrive.

[ON SCREEN] Terminal: `uvicorn app.main:app --reload`, then open `http://localhost:8000`. Point at the "LangSmith ON" line in the log.

Let's run it. This time a different trip, with city names only, so we can see the intake agent do its job.

[ON SCREEN] Type: "Lisbon to Rome, 2 adults, <dates 2–3 months ahead>, budget $2500, we love pasta and ruins"

Watch intake: it looks up the airports and finds LIS and FCO. Then Flights, Hotels and Tripadvisor finish at about the same time, and each step shows how many searches that agent chose to make. Those searches are your credits. And here's the itinerary: a real flight, a real hotel, a total price, and a plan built from real Tripadvisor places.

**LangSmith**

[ON SCREEN] Show `.env` (blur the keys) with the LANGSMITH_* lines, then smith.langchain.com → project `trip-planner` → the latest `trip-planner` trace. Expand a `searchapi` span. Then open the trace from the hook run with two retries.

I turned on LangSmith tracing with a few lines in `.env`: tracing on, my API key, and a project name. The entire run shows up as a trace: intake, the three parallel branches, the budget check, the writer. Each SearchApi request is its own span, so I can see exactly which parameters the agent chose. And here's the run from the start of the video, with the two retries. I can see what each agent changed on each pass. If the agent ever does something wrong, this is where you debug it.

---

## 12:30–16:00 · Evals

[ON SCREEN] Title card: "Does it actually work?" Then `evals/` folder in the editor.

[VO] So the agent runs, and the answer looks great. But looking great is exactly what a hallucinating agent also does. So let's measure. I split the evals into three layers, from cheapest to most expensive.

**Layer 1: tests for the wiring**

[ON SCREEN] `tests/test_graph.py` (quick, already shown).

These we already saw. A fake tool-calling model and stubbed SearchApi, no keys, no credits, but the agents are still the real `create_agent` loops. They answer: is the graph routed correctly, is the search cap enforced, and does the state hold tool data even when the agent's text lies?

**Layer 2: the grounding check**

[CODE] `evals/grounding.py`

This is the one I care about most. The claim of this whole project is "every number comes from the API". So the check is simple: take the final answer, pull out every price and every flight number, and look each one up in the data the tools actually returned. Anything not found is a violation.

Two things I like about it. It's plain code, no judge model, so it's cheap, repeatable, and it can't hallucinate. And it allows simple derived numbers, like price per person times travellers, or "over budget by X", but only when it really is over budget.

Its limit, and I'll say it plainly: it checks numbers and flight numbers, not free text. If the agent invents a restaurant name, this check won't catch it. For that you'd add an LLM judge.

[ON SCREEN] Terminal: `python -m evals.run --offline --bad-writer --case happy_path`

Let me prove the checker works by making the writer lie on purpose. This is an offline demo with a fake writer that slips in a flight and a price that don't exist. Look: FAIL, "price not in tool data: $99", "flight number not in tool data: VY 1234". The checker caught it. (Say on camera in the edit with a text overlay: this tests the checker, it is not a result from the real agent.)

**Layer 3: behaviour cases**

[CODE] `evals/cases.py`

Now the dataset. Eight cases, each one a user message plus what should happen.

- A happy path with a generous budget: zero retries, within budget.
- An impossible budget of $300: exactly two retries, then an honest "over budget" answer. That's the same behaviour as the start of the video, turned into a test.
- A tight budget and a very tight one, to see the retry loop recover.
- Missing dates and missing budget: the agent should ask a question and not search at all.
- Dates in the past: it must ask again and never search. That one is covered by the guardrail code, not just the model.
- City names only, like "Lisbon to Rome": the intake agent has to resolve LIS and FCO. That's the intake agent's accuracy check.

Notice what I assert on: the final state, like how many retries, whether a question was asked, whether it's within budget. Not the exact wording of the answer. Wording changes every run, state doesn't.

**Running it for real**

[ON SCREEN] Terminal: `python -m evals.run`

Now the real run, with live SearchApi data and the real model. First run spends credits. Results are cached, so the second run is nearly free and only costs model tokens.

[ON SCREEN] The report: PASS/FAIL per case, then "Cases passed", "Checks passed", "Grounding: N/N answers fully grounded".

Here's the report. Each case passes or fails, and failures print exactly which check failed and why. There's also a column for how many SearchApi searches the agents chose to make. That's the cost of each case, and a number to watch when you change the model or the prompts. And at the bottom, the number I care about: grounding. (Read the real numbers from your run. If something fails, show it, then fix it or explain it. A failing case on camera is better content than a perfect one.)

[ON SCREEN] LangSmith → filter tag `eval`.

[ON SCREEN] Browser: `http://localhost:8000/eval-result`. Click through the cards, open a case, then pick a second run under "Compare with".

The same report is also a page in the app. Every saved run is listed here. At the top: cases passed, checks passed, grounding, and how many SearchApi calls the run cost. Below, each case with its checks as green or red chips. Open a failing one and you see the reason and the exact answer the agent gave. And "Compare with" puts two runs side by side, which is perfect for comparing models.

Every eval run is also traced in LangSmith, tagged `eval` with the case name, so when a case fails I can open its trace and see which node went wrong.

**Comparing models**

[ON SCREEN] Terminal: `python -m evals.run --model gpt-5.6-luna` next to the default.

And this is the payoff of having evals: swapping the model is one flag. Same cases, different model, and I get a scoreboard instead of a gut feeling. (Show both reports side by side. The result files are saved in `evals/results/`.)

---

## 16:00–end · Limits and wrap-up

[ON SCREEN] Slides or a plain bullet list over the editor. Still VO.

**Caching to save credits**

Every SearchApi call uses credits, so the client caches responses on disk, keyed by engine and parameters. Re-running the same trip while recording, or while developing, costs nothing. Set `CACHE_ENABLED=false` for live data. In production you'd want a short expiry, because flight prices change within hours.

**Edge cases**
- **Missing details:** intake asks a follow-up and nothing is searched.
- **An API fails or returns nothing:** that agent records an error, the validator marks the section as missing, and the writer says it's unavailable instead of guessing.
- **Round trips and passengers:** flight prices are per passenger, so the budget check multiplies by travellers. Hotel prices are for the room for the whole stay.
- **Dates in the past or unsupported airports** are caught by the guardrail or come back as API errors. The `past_dates` eval case checks that this never crashes.

**What I would change**
- The agents decide *searches*, but the final ranking is still plain code: cheapest wins. A better version would let an agent weigh value: layovers, ratings, deals.
- The grounding eval covers numbers and flight numbers only. Next I'd add an LLM judge for hotel and restaurant names and for itinerary quality, and compare it against human labels.
- Move the cases into a LangSmith dataset and run them as experiments, so every model change leaves a comparable record.
- More eval cases from real failures: every bug I find becomes a new case.
- Short-expiry caching, and real booking links.

### Outro

[ON CAM] Back to camera, same setup as the intro.

So that's the loop: build the agent, then build the thing that tells you whether to trust it. The agents decide what to search. Code decides what's allowed, and the evals check the result. If you want to try it yourself, the SearchApi link is in the description, and it comes with free credits. The full code is on GitHub, also linked below, and the `tutorial` branch is exactly what we built here.

This is part of my series on evaluating agents. Next we go deeper on the harder part: judging answers where there's no single right number. Tell me in the comments what you want evaluated, and I'll see you in the next one.

---

## Description template

```
I built a multi-agent trip planner with LangGraph, FastAPI and searchapi.io: real flights (Google Flights), real hotels (Google Hotels) and real things to do (Tripadvisor), instead of an LLM making up prices. Then I wrote evals to prove it doesn't invent them. Part of my agent evals series.

🔗 SearchApi (free credits): <UTM LINK>
💻 Code: https://github.com/zahere-dev/multi-agent-planner-with-searchapi-dot-io (branch: tutorial)

Chapters
0:00 Hook
1:15 Architecture
2:30 SearchApi setup
4:30 Data layer
6:00 Agents
9:00 Graph
11:00 Live run
12:30 Evals
16:00 Limits and wrap-up

Disclosure: This video is sponsored by SearchApi (searchapi.io). The link above is an affiliate link, so I may earn a commission if you sign up. All opinions and code are my own.
```
