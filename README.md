# Nubilious Crawler (v2 service + NubiliousBot)

Safe, Render-free-tier hybrid search + RAG service for LEPSA. FastAPI, no headless browser, no local disk: cache lives in Turso (SQLite FTS5).

## Deploy (Render, free)
1. New GitHub repo with these files. Render: New Web Service, connect the repo (it reads `render.yaml`).
2. Set env vars: `CRAWLER_API_KEY` (long random), `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN`. Optional: `SEARXNG_BASE_URL`, `BRAVE_SEARCH_API_KEY`, `GITHUB_TOKEN`.
3. In LEPSA's Render env add `NUBILIOUS_CRAWLER_URL=https://<this-service>.onrender.com` and `NUBILIOUS_CRAWLER_KEY=<same as CRAWLER_API_KEY>`.
   LEPSA then asks the crawler first for web questions and falls back to its old sources if the crawler is slow or down.
4. Optional cron (cron-job.org, daily): `POST /maintenance/cleanup` with header `X-API-Key`.

## Endpoints
- `GET /health` open: status, memory, Turso reachability.
- `POST /search` (key) `{"query","mode":"deep|fast","max_results":1-8,"use_cache":true}`
- `GET /export-training-data?min_quality=0.6&limit=5000` (key) JSONL of timeless chunks for later SFT.
- `POST /maintenance/cleanup` (key) deletes expired rows.

## Tests
`pip install -r requirements.txt && python3 tests/test_all.py` (offline: SQLite FTS5 + mocked web).

## Two parts in this repo
- **v2 service** (`main.py`, `discovery.py`, `reader.py`, `chunker.py`, `cache_turso.py`): live search API on Render. Uses `requirements.txt`.
- **NubiliousBot** (`crawler.py`, `sources.json`, `.github/workflows/crawl.yml`, `php-integration/`): scheduled crawler that builds the search index on GitHub Actions. Uses `requirements-bot.txt`.

They are independent: Render never installs the bot's libraries and the Action never installs the service's.

## Env file
Copy `env.example` to `.env` for local runs (on Render set the same names in the dashboard).
