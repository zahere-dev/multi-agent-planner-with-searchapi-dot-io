"""Section: SearchApi setup. One thin client for every engine + a disk cache."""
import hashlib
import json
from pathlib import Path

import httpx
from langsmith import traceable

from app import config


class SearchApiError(RuntimeError):
    pass


def _cache_path(params: dict) -> Path:
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:24]
    return Path(config.CACHE_DIR) / f"{params['engine']}_{key}.json"


@traceable(run_type="tool", name="searchapi")  # shows up as a span in LangSmith
async def search(engine: str, **params) -> dict:
    """GET /api/v1/search?engine=... and return the raw JSON.

    Cached on disk (keyed by engine + params, never the key) so re-running the
    same trip while recording costs zero credits.
    """
    params = {"engine": engine, **{k: v for k, v in params.items() if v is not None}}
    path = _cache_path(params)
    if config.CACHE_ENABLED and path.exists():
        return json.loads(path.read_text())

    if not config.SEARCHAPI_KEY:
        raise SearchApiError("SEARCHAPI_KEY is not set (see .env.example)")

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.get(
            config.SEARCHAPI_URL,
            params=params,
            headers={"Authorization": f"Bearer {config.SEARCHAPI_KEY}"},
        )
    if resp.status_code != 200:
        raise SearchApiError(f"{engine}: HTTP {resp.status_code} {resp.text[:200]}")
    data = resp.json()
    if data.get("error"):
        raise SearchApiError(f"{engine}: {data['error']}")

    if config.CACHE_ENABLED:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    return data
