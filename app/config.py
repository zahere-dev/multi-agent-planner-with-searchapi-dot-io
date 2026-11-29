import os
from dotenv import load_dotenv

load_dotenv()

SEARCHAPI_KEY = os.getenv("SEARCHAPI_KEY", "")
SEARCHAPI_URL = "https://www.searchapi.io/api/v1/search"
MODEL = os.getenv("MODEL", "gpt-6-luna")
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "true").lower() == "true"
CACHE_DIR = os.getenv("CACHE_DIR", ".cache/searchapi")
MAX_RETRIES = 2  # budget-check loop limit

# LangSmith reads these from the environment (loaded from .env above); nothing else to wire up.
TRACING = os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "default")
