"""Nubilious Crawler v2: safe, Render-friendly hybrid search + RAG service.

Routes: GET /health, POST /search, GET /export-training-data, POST /maintenance/cleanup.
One worker, no browser, no local disk: everything that must survive a restart lives in Turso."""
import asyncio
import hmac
import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import chunker
import discovery
import reader
from cache_turso import CacheError, KnowledgeCache, TursoClient
from config import Settings

MAX_CHUNKS_OVERALL = 8


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=300)
    mode: str = Field(default="deep", pattern="^(deep|fast)$")
    max_results: int = Field(default=6, ge=1, le=8)
    use_cache: bool = True


def memory_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return round(int(ln.split()[1]) / 1024, 1)
    except OSError:
        pass
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        return -1.0


def build_state(settings: Optional[Settings] = None, client: Optional[httpx.AsyncClient] = None, cache: Optional[KnowledgeCache] = None) -> Dict[str, Any]:
    s = settings or Settings()
    c = client or httpx.AsyncClient(limits=httpx.Limits(max_connections=20, max_keepalive_connections=6))
    if cache is None and s.cache_enabled:
        cache = KnowledgeCache(TursoClient(s.turso_url, s.turso_token, c), s.cache_ttl_days)
    return {"settings": s, "client": c, "cache": cache,
            "fetch_sem": asyncio.Semaphore(s.max_concurrent_fetch), "extract_sem": asyncio.Semaphore(2), "search_sem": asyncio.Semaphore(2)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not getattr(app.state, "ctx", None):
        app.state.ctx = build_state()
    yield
    await app.state.ctx["client"].aclose()


app = FastAPI(title="Nubilious Crawler v2", version="2.0.0", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def ctx() -> Dict[str, Any]:
    c = getattr(app.state, "ctx", None)
    if c is None:                                               # first request before lifespan (tests): create lazily
        c = app.state.ctx = build_state()
    return c


async def require_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    key = ctx()["settings"].api_key
    if not key:
        raise HTTPException(503, "CRAWLER_API_KEY is not set on the server")      # fail closed
    if not x_api_key or not hmac.compare_digest(x_api_key.encode(), key.encode()):
        raise HTTPException(401, "invalid API key")


@app.get("/health")
async def health() -> Dict[str, Any]:
    c = ctx()
    turso = None
    if c["cache"]:
        try:
            turso = await asyncio.wait_for(c["cache"].ping(), 3.0)
        except Exception:
            turso = False
    return {"status": "ok", "memory_mb": memory_mb(), "turso": turso, "cache_enabled": c["cache"] is not None, "engines": discovery.health_report()}


def _score_to_quality(top: float, source_type: str, n_chunks: int) -> float:
    base = top / (top + 4.0) if top > 0 else 0.0                # BM25 score squashed into 0..1
    weight = {"github": 0.8, "stackoverflow": 0.95, "arxiv": 0.9, "hn": 0.6}.get(source_type, 0.75)
    return round(min(1.0, 0.65 * base + 0.25 * weight + 0.1 * min(1.0, n_chunks / 3)), 3)


async def _read_candidates(c: Dict[str, Any], query: str, cands: List[discovery.Candidate]) -> List[Dict[str, Any]]:
    s: Settings = c["settings"]

    async def one(cand: discovery.Candidate):
        async with c["fetch_sem"]:
            page = await reader.read_page(c["client"], cand.url, s.max_page_bytes, s.jina_key, c["extract_sem"])
        return cand, page

    pages, prints = [], []
    for cand, page in await asyncio.gather(*(one(x) for x in cands)):       # candidates arrive best-first, so the better copy is kept
        if not page:
            continue
        fp = chunker.shingles(page["text"])
        if any(chunker.near_duplicate(fp, old) for old in prints):          # a mirror / copied article would only waste one of the 8 chunk slots
            continue
        prints.append(fp)
        pages.append((cand, page))
    texts = [p["text"][:20000] for _, p in pages]
    out = []
    for i, (cand, page) in enumerate(pages):
        chunks = chunker.chunk_markdown(page["text"][:60000])
        others = [t for j, t in enumerate(texts) if j != i][:4]
        ranked = chunker.top_chunks(query, chunks, chunker.MAX_CHUNKS_PER_URL, extra_docs=others)
        if not ranked:
            continue
        out.append({"url": page["url"], "title": page["title"] or cand.title or page["url"], "source_type": cand.source_type,
                    "ranked": ranked, "quality": _score_to_quality(ranked[0][0], cand.source_type, len(ranked))})
    return out


def _select(pages: List[Dict[str, Any]], max_results: int) -> List[Dict[str, Any]]:
    """Best chunk of each page first (variety), then the strongest remaining chunks, 8 chunks in total."""
    pool = sorted(pages, key=lambda p: -p["ranked"][0][0])[:max_results]
    picked = {p["url"]: [p["ranked"][0][1]] for p in pool}
    rest = sorted(((sc, p["url"], ch) for p in pool for sc, ch in p["ranked"][1:]), key=lambda x: -x[0])
    total = len(pool)
    for sc, url, ch in rest:
        if total >= MAX_CHUNKS_OVERALL:
            break
        picked[url].append(ch); total += 1
    return [{"url": p["url"], "title": p["title"], "source_type": p["source_type"], "chunks": picked[p["url"]]} for p in pool]


async def _store(c: Dict[str, Any], query: str, pages: List[Dict[str, Any]]) -> None:
    cache: Optional[KnowledgeCache] = c["cache"]
    if not cache or not pages:
        return
    timeless = not discovery.is_time_sensitive(query)
    recs = [{"url": p["url"], "title": p["title"], "source_type": p["source_type"], "topic": query, "chunks": [ch for _, ch in p["ranked"]],
             "quality": p["quality"], "timeless": timeless} for p in pages if p["quality"] >= 0.25]
    try:
        await cache.upsert(recs)
    except CacheError:
        pass


@app.post("/search", dependencies=[Depends(require_key)])
async def search(req: SearchRequest, bg: BackgroundTasks) -> Dict[str, Any]:
    t0 = time.perf_counter()
    c = ctx()
    q = " ".join(req.query.split())
    cache: Optional[KnowledgeCache] = c["cache"]
    if cache and req.use_cache:
        try:
            hits = await asyncio.wait_for(cache.lookup(q, req.max_results), 4.0)
        except (CacheError, asyncio.TimeoutError):
            hits = []
        if hits:
            return {"query": q, "cache_hit": True, "latency_ms": int((time.perf_counter() - t0) * 1000), "sources": hits}
    async with c["search_sem"]:                                  # at most 2 searches at once: keeps memory flat
        try:
            cands = await asyncio.wait_for(discovery.discover(c["client"], c["settings"], q, limit=req.max_results + 2), 8.0)
        except asyncio.TimeoutError:
            cands = []
        if req.mode == "fast":
            srcs = [{"url": x.url, "title": x.title or x.url, "source_type": x.source_type, "chunks": [x.snippet]} for x in cands if x.snippet][: req.max_results]
            return {"query": q, "cache_hit": False, "latency_ms": int((time.perf_counter() - t0) * 1000), "sources": srcs}
        try:
            pages = await asyncio.wait_for(_read_candidates(c, q, cands[: min(8, req.max_results + 2)]), 14.0)
        except asyncio.TimeoutError:
            pages = []
    bg.add_task(_store, c, q, pages)
    return {"query": q, "cache_hit": False, "latency_ms": int((time.perf_counter() - t0) * 1000), "sources": _select(pages, req.max_results)}


@app.get("/export-training-data", dependencies=[Depends(require_key)])
async def export_training_data(min_quality: float = Query(0.6, ge=0.0, le=1.0), limit: int = Query(5000, ge=1, le=50000)):
    cache: Optional[KnowledgeCache] = ctx()["cache"]
    if not cache:
        raise HTTPException(503, "cache (Turso) is not configured")

    async def gen():
        try:
            async for rows in cache.export_batches(min_quality, limit):
                for r in rows:
                    try:
                        chunks = json.loads(r["clean_chunks"])
                    except (TypeError, ValueError):
                        continue
                    for i, ch in enumerate(chunks):
                        yield json.dumps({"id": "%s#%d" % (r["id"], i), "source_type": r["source_type"], "url": r["url"], "title": r["title"],
                                          "topic": r["query_topic"], "quality": r["quality_score"], "text": ch}, ensure_ascii=False) + "\n"
        except CacheError as e:
            yield json.dumps({"error": str(e)}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Content-Disposition": 'attachment; filename="nubilious_training_data.jsonl"'})


@app.post("/maintenance/cleanup", dependencies=[Depends(require_key)])
async def cleanup() -> Dict[str, Any]:
    cache: Optional[KnowledgeCache] = ctx()["cache"]
    if not cache:
        raise HTTPException(503, "cache (Turso) is not configured")
    try:
        return {"deleted": await cache.cleanup()}
    except CacheError as e:
        raise HTTPException(502, str(e))
