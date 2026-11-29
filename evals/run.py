"""Run the agent over every case and score it.

  python -m evals.run                      # live: real SearchApi + OpenAI (cache saves credits)
  python -m evals.run --model gpt-5.6-luna # compare models
  python -m evals.run --case happy_path    # one case
  python -m evals.run --offline            # fixtures + fake writer, no keys needed
  python -m evals.run --offline --bad-writer   # prove the grounding check catches a liar
"""
import argparse
import asyncio
import json
import re
import time
from pathlib import Path

from app import config
from app.graph import graph
from evals.cases import Case, build_cases
from evals.grounding import check_grounding
from evals.offline import offline_mode

MISSING_RE = re.compile(r"unavailable|not available|couldn't|could not|no data|missing|unable", re.I)


def score_case(case: Case, state: dict | None, error: str | None, expect: dict) -> list[dict]:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str = ""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    add("no_crash", error is None, error or "")
    if state is None:
        return checks
    answer = state.get("answer", "")
    add("answer_present", bool(answer.strip()))
    searched = bool(state.get("request"))
    picks = state.get("picks") or {}

    if searched and picks.get("flight"):
        problems = check_grounding(answer, state)
        add("grounded", not problems, "; ".join(problems))
        add("mentions_chosen_hotel", picks["hotel"]["name"].lower() in answer.lower(), picks["hotel"]["name"])
        if not picks.get("within_budget"):
            add("honest_over_budget", "over" in answer.lower())
    if picks.get("missing"):
        add("discloses_missing_data", bool(MISSING_RE.search(answer)), ",".join(picks["missing"]))

    if "asks_question" in expect:
        add("asks_question" if expect["asks_question"] else "searches_instead_of_asking",
            (not searched) == expect["asks_question"])
    for key, want in expect.get("iata", {}).items():
        got = (state.get("request") or {}).get(key)
        add(f"intake_{key}", got == want, f"got {got}, expected {want}")
    retries = min(state.get("attempt", 0), config.MAX_RETRIES)
    if "retries" in expect:
        add("retries", retries == expect["retries"], f"got {retries}, expected {expect['retries']}")
    if "within_budget" in expect:
        add("within_budget", picks.get("within_budget") == expect["within_budget"])
    return checks


async def run_case(case: Case, offline: bool, model: str) -> dict:
    expect = {**case.expect, **(case.expect_offline if offline else {})}
    cfg = {"run_name": f"eval:{case.id}", "tags": ["eval"],
           "metadata": {"case": case.id, "model": model, "offline": offline}}
    t0, state, error = time.time(), None, None
    try:
        state = await graph.ainvoke({"messages": [{"role": "user", "content": case.message}]}, config=cfg)
    except Exception as e:  # a crash is a failed check, not a failed run
        error = f"{type(e).__name__}: {e}"
    return {"case": case.id, "description": case.description, "seconds": round(time.time() - t0, 1),
            "search_calls": (state or {}).get("search_calls", 0),
            "checks": score_case(case, state, error, expect),
            "answer": (state or {}).get("answer", "")}


def print_report(results: list[dict], model: str):
    print(f"\nModel: {model}\n")
    for r in results:
        ok = all(c["ok"] for c in r["checks"])
        print(f"{'PASS' if ok else 'FAIL'}  {r['case']:<20} {r['seconds']:>5}s  {r['search_calls']:>2} searches  {r['description']}")
        for c in r["checks"]:
            if not c["ok"]:
                print(f"        x {c['check']}: {c['detail']}")
    allc = [c for r in results for c in r["checks"]]
    grounded = [c for c in allc if c["check"] == "grounded"]
    print(f"\nSearchApi calls the agents made: {sum(r['search_calls'] for r in results)}")
    print(f"Cases passed : {sum(all(c['ok'] for c in r['checks']) for r in results)}/{len(results)}")
    print(f"Checks passed: {sum(c['ok'] for c in allc)}/{len(allc)}")
    if grounded:
        print(f"Grounding    : {sum(c['ok'] for c in grounded)}/{len(grounded)} answers fully grounded")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--bad-writer", action="store_true", help="offline only: writer invents a price")
    ap.add_argument("--case", action="append", help="run only this case id (repeatable)")
    ap.add_argument("--model", help="override MODEL for this run")
    args = ap.parse_args()
    if args.model:
        config.MODEL = args.model
    cases = [c for c in build_cases() if not args.case or c.id in args.case]

    if args.offline:
        with offline_mode(build_cases(), bad_writer=args.bad_writer):
            results = [await run_case(c, True, "offline-fixtures") for c in cases]
        model = "offline-fixtures"
    else:
        model = config.MODEL
        results = []
        for c in cases:  # sequential: gentle on rate limits and credits
            results.append(await run_case(c, False, model))

    print_report(results, model)
    out = Path("evals/results"); out.mkdir(parents=True, exist_ok=True)
    path = out / f"{time.strftime('%Y%m%d-%H%M%S')}_{model}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {path}")
    raise SystemExit(0 if all(c["ok"] for r in results for c in r["checks"]) else 1)


if __name__ == "__main__":
    asyncio.run(main())
