"""Section: Live run. FastAPI + SSE so the chat UI can show each agent as it finishes."""
import json
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import config
from app.graph import graph

log = logging.getLogger("uvicorn.error")  # shows up in the uvicorn console

app = FastAPI(title="Multi-agent trip planner")


@app.on_event("startup")
def _log_tracing():
    if config.TRACING:
        log.info("[tracing] LangSmith ON -> project '%s'", config.LANGSMITH_PROJECT)
    else:
        log.info("[tracing] LangSmith OFF (set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env)")
STATIC = Path(__file__).parent.parent / "static"


class ChatIn(BaseModel):
    messages: list[dict]  # [{role: "user"|"assistant", content: "..."}]


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def summarize(node: str, out: dict) -> str:
    if node == "intake" and not out.get("request"):
        return "needs more info"
    if node == "intake":
        r = out["request"]
        return f'{r["origin_iata"]} → {r["destination_iata"]}, {r["depart_date"]} to {r["return_date"]}, budget {r.get("budget")} {r["currency"]} ({out.get("search_calls", 0)} lookups)'
    if node == "flights":
        f = out.get("flights") or []
        return f'{len(f)} flights, cheapest {f[0]["price"]} ({out.get("search_calls", 0)} searches)' if f else "no flights found"
    if node == "hotels":
        h = out.get("hotels") or []
        return f'{len(h)} hotels, cheapest stay {min(x["total_price"] for x in h)} ({out.get("search_calls", 0)} searches)' if h else "no hotels found"
    if node == "tripadvisor":
        p = out.get("places")
        if not out:
            return "kept from first pass"
        return f'{len(p["things_to_do"])} things to do, {len(p["restaurants"])} restaurants ({out.get("search_calls", 0)} searches)' if p else "no results"
    if node == "budget_check":
        return "over budget, retrying with a tighter search" if out.get("over_budget") else "within budget"
    if node == "grounding_validator":
        m = out["picks"]["missing"]
        return "all data grounded" if not m else f"missing: {', '.join(m)}"
    return ""


@app.post("/api/chat")
async def chat(body: ChatIn):
    async def stream():
        state: dict = {"messages": body.messages}
        log.info("[chat] new request: %s", body.messages[-1].get("content") if body.messages else "")
        try:
            async for update in graph.astream(
                state, stream_mode="updates",
                config={"run_name": "trip-planner", "tags": ["demo"]},  # names the trace in LangSmith
            ):
                for node, out in update.items():
                    out = out or {}
                    log.info("[step] %s: %s", node, summarize(node, out))
                    yield sse("step", {"node": node, "detail": summarize(node, out)})
                    if out.get("answer"):
                        yield sse("answer", {"text": out["answer"]})
        except Exception as e:  # surface API/auth errors in the UI instead of a dead stream
            log.exception("[chat] graph failed")
            yield sse("error", {"message": str(e)})
        yield sse("done", {})

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


RESULTS = Path(__file__).parent.parent / "evals" / "results"


@app.get("/api/eval-results")
def eval_results():
    """Every saved eval run (newest first). Files are written by `python -m evals.run`."""
    runs = []
    for p in sorted(RESULTS.glob("*.json"), reverse=True) if RESULTS.exists() else []:
        try:
            results = json.loads(p.read_text())
        except (OSError, ValueError):
            continue  # skip a half-written or corrupt file
        stamp, _, model = p.stem.partition("_")
        runs.append({"id": p.stem, "time": stamp, "model": model, "results": results})
    return runs


@app.get("/eval-result")
def eval_result_page():
    return FileResponse(STATIC / "eval-result.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True, log_level="info")
