"""Settings read from the environment (and a local .env file when present)."""
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:  # python-dotenv is optional at runtime
    pass


def _int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        v = int(os.getenv(name, str(default)))
    except ValueError:
        v = default
    return max(lo, min(hi, v))


class Settings:
    def __init__(self) -> None:
        self.api_key = os.getenv("CRAWLER_API_KEY", "").strip()
        self.turso_url = os.getenv("TURSO_DATABASE_URL", "").strip()
        self.turso_token = os.getenv("TURSO_AUTH_TOKEN", "").strip()
        self.searxng = os.getenv("SEARXNG_BASE_URL", "").strip().rstrip("/")
        self.brave_key = os.getenv("BRAVE_SEARCH_API_KEY", "").strip()
        self.github_token = os.getenv("GITHUB_TOKEN", "").strip()
        self.jina_key = os.getenv("JINA_API_KEY", "").strip()
        self.cache_ttl_days = _int("CACHE_TTL_DAYS", 14, 1, 365)
        self.max_concurrent_fetch = _int("MAX_CONCURRENT_FETCH", 6, 1, 6)       # hard ceiling 6: the free plan has 512 MB
        self.max_page_bytes = _int("MAX_PAGE_BYTES", 2 * 1024 * 1024, 64 * 1024, 2 * 1024 * 1024)

    @property
    def cache_enabled(self) -> bool:
        return bool(self.turso_url and self.turso_token)
