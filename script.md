# Video script: Build & Evaluate a Multi-Agent Trip Planner (searchapi.io)

Working title: **Build & Evaluate a Multi-Agent Trip Planner (searchapi.io)**
Positioning: part of the agent evals series. Build the agent, then prove it works. SearchApi is the data source.
Thumbnail idea: red "62%" → green "100%" with "AGENT EVALS", small `searchapi.io` badge.
Read-out text is in plain paragraphs. `[ON SCREEN]` = what to show. `[CODE]` = file to have open.
Replace `<…>` placeholders before recording. Target ~14–15 min.

**Packaging checklist**
- Name **Google Flights, Google Hotels and Tripadvisor** in the first minute, the description and the chapters.
- Description: SearchApi UTM link, GitHub repo, sponsorship disclosure, affiliate disclosure.
- Chapters (paste into description):
  `0:00 Hook` · `1:00 Architecture` · `2:30 SearchApi setup` · `4:30 Tool wrappers` · `6:30 Graph build` · `8:30 Live run` · `10:30 Evals` · `14:00 Limits and wrap-up`

---

## 0:00–1:00 · Hook

[ON SCREEN] ChatGPT/Claude with no tools. Prompt: "Find me flights and hotels from New York to Barcelona, March 10 to 15, for two people, under $1500."

Ask a plain LLM for flights and hotels and watch what happens. It sounds confident. It gives me an airline, a price, a hotel name. And almost none of it is real. Those prices are made up, from training data that is months or years old.

[ON SCREEN] Cut to the finished agent in the chat UI, same prompt. Agent steps tick by, then the itinerary appears.

This is the agent we're building today. Same question, but now every price comes from a live API call. And because a good-looking answer isn't proof, we'll also build evals that score the agent, so we can show it isn't making things up. Real flights from Google Flights, real hotels from Google Hotels, and real attractions and restaurants from Tripadvisor. All three come from one provider, SearchApi, who sponsored this video. I'll cover that disclosure in a second.

[ON SCREEN] Quick flash of the eval report at the end of the video (the 100% grounding line). Then lower-third: "Sponsored by SearchApi · links in description"

Quick disclosure: SearchApi sponsored this video, and the link in the description is a tracking link, so I may earn a commission if you sign up. I picked the project, wrote all the code and designed the evals myself, and I'll tell you what I'd change at the end.

---

## 1:00–2:30 · Architecture

[ON SCREEN] Draw the graph (Excalidraw or the Mermaid below).

```mermaid
flowchart LR
  U[User chat] --> I[Intake]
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

Here is the whole system on one page. It's a LangGraph graph with seven nodes.

First, the **intake** agent. It's an LLM agent that reads the chat and turns it into a structured trip request: origin and destination airport codes, dates, number of travellers and a budget. It doesn't guess airport codes from memory. It has a tool that looks them up through SearchApi. And if something is missing, it asks a follow-up question instead of guessing. After it answers, plain code double-checks the result, for example that the dates are in the future, before anything is searched.

Then the graph **fans out**. Three specialist agents run in parallel: **Flights**, **Hotels**, and **Tripadvisor**. Each one is a real agent: an LLM with one SearchApi engine as its tool. It decides which searches to run, looks at what comes back, and can search again if the results are poor, with a hard cap of three searches. Running in parallel matters because each API call takes a second or two, and we don't want to wait for them one after another.

When all three finish, they join at the **budget check**. This one is plain code, no LLM. It adds up the cheapest flight and the cheapest hotel. If that's over budget, it sends the graph back to search again with tighter filters. We cap that at **two retries**, so it can never loop forever or burn through credits.

Next comes the **grounding validator**. Its job is to make sure the writer only sees data that actually came back from the APIs, and to flag anything that's missing, so the model can't fill the gap with an invention.

Last, the **itinerary writer** turns that verified data into a day-by-day plan.

The stack: FastAPI for the server, LangGraph and LangChain for the graph, OpenAI as the model, and a small chat page that streams each step as it finishes.

---

## 2:30–4:30 · SearchApi setup

[ON SCREEN] *Your recorded section:* signing up at the UTM link, dashboard, API key, docs at searchapi.io/docs.

[Read-out over your screen recording]

SearchApi is a single API that returns structured JSON for a lot of search engines. You send a GET request with an `engine` parameter and your API key, and you get the data back already parsed. No scraping, no HTML.

I'll sign up from the link in the description, which also gets you free credits to follow along. The dashboard shows the API key, and it also has a playground where you can try any engine without writing code.

[ON SCREEN] Docs → Google Flights.

Three engines matter today. `google_flights` takes a departure and arrival airport, dates, number of adults and currency. `google_hotels` takes a query like "hotels in Barcelona", check-in and check-out dates, and filters like `sort_by`, `rating` and `price_max`. And `tripadvisor` takes a query plus a `category`, like `things_to_do` or `restaurants`. There's also a small fourth one, `google_flights_location_search`. It's an autocomplete that turns "New York" into airport codes, and our intake agent uses it.

[ON SCREEN] Playground → run each engine once, then show the same call in code (curl or Python).

Let me run one call per engine, first in the playground and then in code. The endpoint is always the same, `https://www.searchapi.io/api/v1/search`, and the API key goes in an Authorization bearer header.

[ON SCREEN] Scroll the raw Google Flights JSON.

And here's the real response. Look at how much is in there: `best_flights`, `other_flights`, per-leg airports and times, carbon emissions, legroom, airline logos, booking tokens. That's a lot of data, and that matters for the next section.

[CODE] `app/searchapi.py` — one `search(engine, **params)` function. Point out the Bearer header and the disk cache.

In the project, all three engines go through this one function. It adds the key, checks for errors, and saves each response to a small disk cache. I'll come back to that cache at the end.

---

## 4:30–6:30 · Tool wrappers

[CODE] `app/tools.py`

Now we wrap each engine as a tool. The important idea: **don't hand the raw response to the agent.** A single Google Flights response can be tens of kilobytes, and nearly all of it is noise for planning a trip. Every extra field costs tokens, money, and accuracy.

[ON SCREEN] `_trim_flight`

So for flights we keep only what a traveller cares about: price, airlines, flight numbers, departure and arrival times, number of stops, and total duration. Everything else, logos, carbon data, tokens, gets dropped. Then we sort by price and keep the top five.

[ON SCREEN] `search_hotels` and `_trim_hotel`

Hotels get the same treatment: name, nightly price, total price for the stay, rating, review count, class, any deal, and just five amenities.

[ON SCREEN] `search_tripadvisor`

Tripadvisor is one search tool with a category, things to do or restaurants, and it trims each place down to title, type, location, rating and a 160-character description. The agent decides what to search for and how many times.

[ON SCREEN] Side-by-side: raw JSON size vs trimmed JSON size (use `wc -c` on a cached file vs `json.dumps(trimmed)`).

Raw response on the left, trimmed on the right. We went from many kilobytes to a few hundred bytes per option, and the agent still has everything it needs.

---

## 6:30–8:30 · Graph build

[CODE] `app/state.py`, then `app/graph.py`

The graph shares one state object. It holds the chat messages, the parsed request, the results from each agent, and a retry counter. One detail: `errors` uses a reducer, so three agents running in parallel can all add to it without overwriting each other.

[ON SCREEN] `build_graph()` at the bottom of `graph.py`.

Here's the wiring. After intake, a conditional edge fans out to the three agents, or ends the run if intake needs to ask a question. Then `add_edge` with a **list** of nodes is a join: budget check only runs once all three have finished.

[ON SCREEN] `budget_check` and `route_after_budget`

The budget check is simple. Cheapest flight times the number of travellers, plus the cheapest hotel stay. If it's over budget, bump the attempt counter and route back to the agents. If the counter is past two, stop looping and move on, and the final answer will say plainly that it's over budget.

[CODE] `app/agents.py` → `run_intake`, and `intake` / `validate_request` in `graph.py`

Let's start with intake, because it shows the pattern. It's built with LangChain's `create_agent`: a model, one tool and a system prompt. The tool is `lookup_airports`, which calls SearchApi's location search, and the model asks for a structured `TripRequest` as its final answer. So "NYC to Barcelona" becomes real airport codes from an API, not whatever the model remembers. If something's missing, the model sets a `question` field and the graph stops and asks it.

Then there's `validate_request`. This is "the agent proposes, code disposes". Whatever the agent returns, plain code checks: are these three-letter codes, are the dates real and in the future, is there a budget? If not, we ask the user. The model can be wrong about a date, but this check can't be talked out of it.

[CODE] `app/agents.py`

The three specialists use exactly the same pattern. Now the part that makes these actual agents. Each specialist is built with LangChain's `create_agent`: a model, one tool, and a system prompt. The tool here is the trimmed SearchApi wrapper from earlier, with typed parameters: airports, dates, stop limits, max price for flights; sort order, minimum rating, price cap for hotels. The model chooses those parameters. It can try a nearby airport, then a nonstop filter, then give up and summarize.

[ON SCREEN] `_call()` and `MAX_CALLS`

Two guardrails I added. One: a hard cap of three searches per agent per pass, so a confused model can't burn credits. Two: if a search errors, say a bad airport code, the error goes back to the model as the tool result, so it can fix its own parameters.

[ON SCREEN] `_specialist()` in `graph.py`: `run.results`

And here's the most important design decision, and it's what the evals are built on. We never use what the agent *says* as data. We collect what the *tools returned* and put that in the graph state. So the model controls the question, but it can't change the answer. Even if its summary sentence hallucinated a price, the state only contains real SearchApi results. I have a test for exactly that.

[ON SCREEN] The brief: `_brief()`

This is also how retries work now. When the budget check fails, the next pass sends each agent a brief with the feedback: "cheapest flight 600 times 2 plus hotel 1300 equals 2500, over your budget of 2000", plus the previous cheapest prices. The agent decides how to tighten: lowest-price sort, a lower rating filter, a price cap, a nearby airport. I'm not hard-coding the strategy. The retry limit is still hard-coded, because that's a safety limit.

[ON SCREEN] `tripadvisor_agent`: `if state.get("places"): return {}`

One small thing: Tripadvisor results don't depend on price, so we only fetch them once. Retries don't spend extra credits there.

[ON SCREEN] `grounding_validator` and `WRITER_SYSTEM`

The validator picks the final combination from real results, records what's missing, and the writer prompt has a hard rule: use only this JSON, never invent anything, and say so if data is unavailable.

[ON SCREEN] Terminal: `.venv/bin/pytest` — tests pass, including "retry limit is two".

I've tested the graph logic offline with stubbed tools: the loop recovers after one retry, it stops at exactly two, and it skips searching if intake needs more info. Those tests check the wiring. Whether the answers are actually *right* is a different question, and that's what the evals are for.

---

## 8:30–10:30 · Live run

[ON SCREEN] Terminal: `uvicorn app.main:app --reload`, then open `http://localhost:8000`.

Time to run it for real. FastAPI serves the chat page and a streaming endpoint, and the page shows each agent as it finishes.

[ON SCREEN] Type: "New York to Barcelona, 2 adults, March 10 to 15, budget $3000, we like food and architecture"

Watch the steps: intake parses the request, then Flights, Hotels and Tripadvisor finish at about the same time, and each step shows how many searches that agent chose to make. Those searches are your credits. Budget check passes. Validator says all data is grounded. And here's the itinerary: a real flight, a real hotel, a total price, and a day-by-day plan built from Tripadvisor places.

[ON SCREEN] Open one of the hotel links / compare to Google Hotels in a browser tab.

Let me check one of these against Google Hotels directly. Same hotel, same price. That's the difference from the plain LLM.

**Force the retry loop**

[ON SCREEN] Same trip with "budget $1200".

Now let's make it fail on purpose. Same trip, but a budget of $1200, which is too low for the default search. Watch the budget check: over budget, retry. The agents search again, hotels now sorted by lowest price. Still over? Retry again, this time with price caps. And after two retries, it stops and the answer tells us honestly that this trip can't fit the budget, and shows how far over it is.

> Tune the budget before recording so you actually see 1–2 retries (check cached results first so you don't burn credits on rehearsals). If it's never over budget, lower it; if it never recovers, that's also fine to show.

**LangSmith**

[ON SCREEN] Show `.env` (blur the keys) with the LANGSMITH_* lines, then smith.langchain.com → project `trip-planner` → latest `trip-planner` trace. Expand a `searchapi` span.

I've turned on LangSmith tracing with a few lines in my `.env` file: tracing on, my LangSmith API key, and a project name. The server prints "LangSmith ON" at startup so I know it's working, and the entire run shows up as a trace. Here's the graph: intake, the three parallel branches, the budget check, the retry, and the writer. Each SearchApi request is its own span too, so I can see exactly which parameters we sent. I can open any node to see exactly what went in and what came out, how many tokens it used, and how long it took. If the agent ever says something wrong, this is where you debug it.

---

## 10:30–14:00 · Evals

[ON SCREEN] Title card: "Does it actually work?" Then `evals/` folder in the editor.

So the agent runs and the answer looks great. But looking great is exactly what a hallucinating agent also does. So let's measure. I split the evals into three layers, from cheapest to most expensive.

**Layer 1: tests for the wiring**

[ON SCREEN] `tests/test_graph.py` (quick, already shown).

These we already saw. A fake tool-calling model and stubbed SearchApi, no keys, no credits, but the agents are still the real `create_agent` loops. They answer: is the graph routed correctly, is the search cap enforced, and does the state hold tool data even when the agent's own text lies?

**Layer 2: the grounding check**

[CODE] `evals/grounding.py`

This is the one I care about most. The claim of this whole project is "every number comes from the API". So the check is simple: take the final answer, pull out every price and every flight number, and look each one up in the data the tools actually returned. Anything not found is a violation.

Two things I like about it. It's plain code, no judge model, so it's cheap, repeatable, and it can't hallucinate. And it allows simple derived numbers, like price per person times travellers, or "over budget by X", but only when it really is over budget.

Its limit, and I'll say it plainly: it checks numbers and flight numbers, not free text. If the agent invents a restaurant name, this check won't catch it. For that you'd add an LLM judge.

[ON SCREEN] Terminal: `python -m evals.run --offline --bad-writer --case happy_path`

Let me prove the checker works by making the writer lie on purpose. This is an offline demo with a fake writer that slips in a flight and a price that don't exist. Look: FAIL, "price not in tool data: $99", "flight number not in tool data: VY 1234". The checker caught it. (Be clear on camera: this is a test of the checker, not a result from the real agent.)

**Layer 3: behaviour cases**

[CODE] `evals/cases.py`

Now the dataset. Eight cases, each one a user message plus what should happen.

- A happy path with a generous budget: zero retries, within budget.
- An impossible budget of $300: exactly two retries, then an honest "over budget" answer.
- A tight budget and a very tight one, to see the retry loop recover.
- Missing dates and missing budget: the agent should ask a question and not search at all.
- Dates in the past: it must ask again and never search. That one is covered by the guardrail code, not just the model.
- City names only, like "Lisbon to Rome": the intake agent has to resolve the right airport codes, LIS and FCO. This is the intake agent's accuracy check.

Notice what I assert on: the final state, like how many retries, whether a question was asked, whether it's within budget. Not the exact wording of the answer. Wording changes every run, state doesn't.

**Running it for real**

[ON SCREEN] Terminal: `python -m evals.run`

Now the real run, with live SearchApi data and the real model. First run spends credits. Results are cached, so the second run is nearly free, and only costs model tokens.

[ON SCREEN] The report: PASS/FAIL per case, then "Cases passed", "Checks passed", "Grounding: N/N answers fully grounded".

Here's the report. Each case passes or fails, and failures print exactly which check failed and why. There's also a column for how many SearchApi searches the agents chose to make. That's the cost of each case, and a number to watch when you change the model or the prompts. At the bottom, the number I care about: grounding. (Read the real numbers from your run. If something fails, show it, then fix it or explain it. A failing case on camera is better content than a perfect one.)

[ON SCREEN] LangSmith → filter tag `eval`.

Every eval run is also traced in LangSmith, tagged `eval` with the case name, so when a case fails I can open its trace and see which node went wrong.

**Comparing models**

[ON SCREEN] Terminal: `python -m evals.run --model gpt-5.6-luna` next to the default.

And this is the payoff of having evals: swapping the model is one flag. Same cases, different model, and I get a scoreboard instead of a gut feeling. (Show both reports side by side. The result files are saved in `evals/results/`.)

---

## 14:00–end · Limits and wrap-up

**Caching to save credits**

Every SearchApi call uses credits, so the client caches responses on disk, keyed by engine and parameters. Re-running the same trip while recording, or while developing, costs nothing. Set `CACHE_ENABLED=false` for live data. In production you'd want a short expiry, because flight prices change within hours.

**Edge cases**
- **Missing details:** intake asks a follow-up and nothing is searched.
- **An API fails or returns nothing:** that agent records an error, the validator marks the section as missing, and the writer says it's unavailable instead of guessing.
- **Round trips and passengers:** flight prices are per passenger, so the budget check multiplies by travellers. Hotel prices are for the room for the whole stay.
- **Dates in the past or unsupported airports** come back as API errors, and surface in the chat. The `past_dates` eval case checks that this never crashes.

**What I would change**
- The agents decide *searches* but the final ranking is still plain code, cheapest wins. A better version would let an agent weigh value: layovers, ratings, deals.
- The budget check only compares the cheapest flight and hotel. A better version would score value, not just price.
- The grounding eval covers numbers and flight numbers only. Next I'd add an LLM judge for hotel and restaurant names and for itinerary quality, and compare it against human labels.
- Move the cases into a LangSmith dataset and run them as experiments, so every model change leaves a comparable record.
- More eval cases from real failures: every bug I find becomes a new case.
- Hotel and flight caching with an expiry, and real booking links.

**CTA**

If you want to try this yourself, the SearchApi link is in the description, and it comes with free credits. The full code is on GitHub, also linked below, and the `tutorial` branch is exactly what we built here. This is part of my series on evaluating agents. Next we'll go deeper on the harder part: judging answers where there's no single right number. Let me know in the comments what you want evaluated, and I'll see you in the next video.

---

## Description template

```
I built a multi-agent trip planner with LangGraph, FastAPI and searchapi.io: real flights (Google Flights), real hotels (Google Hotels) and real things to do (Tripadvisor), instead of an LLM making up prices. Then I wrote evals to prove it doesn't invent them. Part of my agent evals series.

🔗 SearchApi (free credits): <UTM LINK>
💻 Code: https://github.com/zahere-dev/multi-agent-planner-with-searchapi-dot-io (branch: tutorial)

Chapters
0:00 Hook
1:00 Architecture
2:30 SearchApi setup
4:30 Tool wrappers
6:30 Graph build
8:30 Live run
10:30 Evals
14:00 Limits and wrap-up

Disclosure: This video is sponsored by SearchApi (searchapi.io). The link above is an affiliate link, so I may earn a commission if you sign up. All opinions and code are my own.
```
