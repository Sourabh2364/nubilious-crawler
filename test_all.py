"""Offline tests: no internet, no Turso. A real SQLite (FTS5) stands in for Turso; httpx.MockTransport stands in for the web.
Run:  python3 tests/test_all.py"""
import asyncio
import json
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import httpx
from fastapi.testclient import TestClient

import cache_turso, chunker, discovery, reader
from config import Settings
import main

OK = BAD = 0


def t(name, cond):
    global OK, BAD
    print(("PASS " if cond else "FAIL ") + name)
    OK += bool(cond); BAD += (not cond)


class SqliteBackend:
    """Same two coroutines as TursoClient."""
    def __init__(self):
        self.c = sqlite3.connect(":memory:", check_same_thread=False)
        self.c.row_factory = sqlite3.Row

    async def execute(self, sql, args=()):
        cur = self.c.execute(sql, tuple(args))
        rows = [dict(r) for r in cur.fetchall()]
        self.c.commit()
        return rows

    async def batch(self, stmts):
        return [await self.execute(s, a) for s, a in stmts]


def article(topic, n=6):
    uniq = ["alpha bravo charlie delta echo foxtrot", "golf hotel india juliet kilo lima", "mike november oscar papa quebec romeo", "sierra tango uniform victor whiskey xray"]
    k = sum(ord(ch) for ch in topic) % len(uniq)
    paras = "".join("<p>%s explained in detail, paragraph %d. Variant %s %d. We discuss timeouts, retries, curl_multi handles and error handling in PHP scripts. "
                    "Always set CURLOPT_TIMEOUT and CURLOPT_CONNECTTIMEOUT so one slow server cannot block the whole batch of requests.</p>" % (topic, i, uniq[(k + i) % 4], i * 7 + k) for i in range(n))
    code = "<pre><code>$mh = curl_multi_init();\nforeach ($urls as $u) { $ch = curl_init($u); curl_setopt($ch, CURLOPT_TIMEOUT, 5); curl_multi_add_handle($mh, $ch); }</code></pre>"
    return "<html><head><title>%s guide</title></head><body><article><h1>%s guide</h1>%s%s</article></body></html>" % (topic, topic, paras, code)


# ----------------------------------------------------------------------------- 1. chunker / ranking
long_md = "# Guide\n\n" + ("curl_multi runs many requests in parallel and timeouts matter. " * 50) + "\n\n```php\n" + "\n".join("$a%d = curl_init();" % i for i in range(60)) + "\n```\n\n" + ("Unrelated cooking recipe with tomatoes and basil. " * 80)
ch = chunker.chunk_markdown(long_md)
t("chunks are 1200-1500 chars (last may be smaller)", all(len(c) <= 1700 for c in ch) and len(ch) >= 3)
t("code fences stay balanced in every chunk", all(c.count("```") % 2 == 0 for c in ch))
top = chunker.top_chunks("php curl_multi timeout", ch, 2)
t("BM25 puts the on-topic chunk first, not the recipe", "curl" in top[0][1] and "tomatoes" not in top[0][1])
t("max 5 chunks per url", len(chunker.top_chunks("curl", ch * 3, 5)) <= 5)
t("empty text -> no chunks", chunker.chunk_markdown("   ") == [])
t("coverage helper", chunker.coverage("php curl timeout", "PHP curl timeout guide") == 1.0 and chunker.coverage("php curl timeout", "cooking") == 0.0)

# ----------------------------------------------------------------------------- 2. url handling
t("tracking params stripped", discovery.normalize_url("https://Example.com/a/?utm_source=x&id=5&fbclid=z#frag") == "https://example.com/a?id=5")
t("non-http rejected", discovery.normalize_url("javascript:alert(1)") == "" and discovery.normalize_url("ftp://x.com/a") == "")
t("source detection: code error", set(discovery.detect_sources("python error traceback how to fix")) >= {"web", "github", "stackoverflow"})
t("source detection: research", "arxiv" in discovery.detect_sources("qlora fine-tuning paper"))
t("news words = time sensitive", discovery.is_time_sensitive("bitcoin price today") and not discovery.is_time_sensitive("how does tcp work"))

# ----------------------------------------------------------------------------- 2b. fusion, authority, engine health, duplicates
def C(url, title="", snip="", pub=""): return discovery.Candidate(url, title, "web", snip, published=pub)
fl = [("ddg", [C("https://one.example/a"), C("https://both.example/x"), C("https://three.example/c")]),
      ("searxng", [C("https://both.example/x/?utm_source=q"), C("https://four.example/d")])]
fz = discovery.fuse(fl, "how does tcp work", 5)
t("RRF: a URL two engines agree on rises to the top", fz[0].url == "https://both.example/x")
t("RRF: tracking-param duplicate merged into one entry", len([c for c in fz if "both.example" in c.url]) == 1)
fa = discovery.fuse([("ddg", [C("https://www.quora.com/q1"), C("https://docs.python.org/3/library/asyncio.html")])], "asyncio semaphore", 5)
t("authority: python docs outrank quora even when listed second", fa[0].url.startswith("https://docs.python.org"))
many = [C("https://blog.example/p%d" % i) for i in range(5)] + [C("https://other.example/z")]
t("max 2 results per domain", [c.url for c in discovery.fuse([("ddg", many)], "x y", 6)].count("https://other.example/z") == 1 and sum("blog.example" in c.url for c in discovery.fuse([("ddg", many)], "x y", 6)) == 2)
nf = discovery.fuse([("bing_news", [C("https://n.example/old", pub="Mon, 01 Jan 2021"), C("https://n.example2/new", pub="Mon, 01 Jan %d" % __import__("datetime").date.today().year)])], "bitcoin price today", 5)
t("news: this year's article beats a 2021 one", nf[0].url == "https://n.example2/new")
discovery.HEALTH.clear()
for _ in range(3): discovery.record("ddg", False, 0)
t("engine failing 3x is benched", not discovery.engine_ok("ddg"))
t("benched engine recovers after 5 minutes", discovery.engine_ok("ddg", now=time.time() + 301))
discovery.record("hn", False, 0); discovery.record("hn", True, 120); discovery.record("hn", False, 0); discovery.record("hn", False, 0)
t("a success resets the failure streak", discovery.engine_ok("hn"))
discovery.HEALTH.clear()
a = chunker.shingles("PHP curl_multi lets you run many HTTP requests in parallel without blocking. " * 6)
b = chunker.shingles("PHP curl_multi lets you run many HTTP requests in parallel without blocking. " * 6 + " Subscribe to our newsletter now.")
c2 = chunker.shingles("Sourdough bread needs flour water salt and a long patient fermentation overnight in the fridge today.")
t("near-duplicate pages detected, different pages kept", chunker.near_duplicate(a, b) and not chunker.near_duplicate(a, c2))

# ----------------------------------------------------------------------------- 3. SSRF guard (literal IPs need no DNS)
async def ssrf():
    bad = ["http://127.0.0.1/", "http://localhost/x", "http://10.1.2.3/", "http://169.254.169.254/latest/meta-data", "http://172.16.0.5/", "http://192.168.1.1/",
           "http://[::1]/", "http://0.0.0.0/", "http://user:pw@93.184.216.34/", "file:///etc/passwd", "ftp://93.184.216.34/", "http://93.184.216.34:22/",
           "http://100.64.0.9/", "http://[::ffff:127.0.0.1]/", "http://intranet.internal/", "http://printer.local/"]
    res = [await reader.is_safe_url(u) for u in bad]
    t("SSRF: all %d private / bad URLs blocked" % len(bad), not any(res))
    t("SSRF: public IP over https allowed", await reader.is_safe_url("https://93.184.216.34/page"))
asyncio.run(ssrf())

# ----------------------------------------------------------------------------- 4. cache on real SQLite FTS5
async def cache_tests():
    cache = cache_turso.KnowledgeCache(SqliteBackend(), ttl_days=14)
    now = 1_000_000
    q = "php curl_multi timeout"
    t("fts_query quotes every word", cache_turso.fts_query('foo" OR bar NEAR( x') != "" and "NEAR" not in cache_turso.fts_query('NEAR(x y)').replace('"near"', ""))
    recs = [{"url": "https://s%d.test/a" % i, "title": "curl_multi timeout guide %d" % i, "source_type": "web", "topic": q,
             "chunks": ["PHP curl_multi timeout settings: set CURLOPT_TIMEOUT. %d" % i, "second chunk"], "quality": 0.8} for i in range(3)]
    t("upsert stores 3", await cache.upsert(recs, now=now) == 3)
    hits = await cache.lookup(q, 6, now=now + 10)
    t("3 good records = cache hit", len(hits) == 3 and hits[0]["chunks"])
    t("a reworded question about the same topic still hits", len(await cache.lookup("curl_multi php timeout settings", 6, now=now + 10)) == 3)
    cache2 = cache_turso.KnowledgeCache(SqliteBackend(), 14)
    await cache2.upsert(recs[:2], now=now)
    t("fewer than 3 hits = miss", await cache2.lookup(q, 6, now=now + 10) == [])
    t("expired rows are not served", await cache.lookup(q, 6, now=now + 14 * 86400 + 5) == [])
    t("unrelated question = miss", await cache.lookup("sourdough bread recipe", 6, now=now + 10) == [])
    t("one shared common word is not enough (coverage filter)", await cache.lookup("php gardening tips for winter", 6, now=now + 10) == [])
    t("hostile query text does not break FTS", await cache.lookup('") OR 1=1 -- NEAR(', 6, now=now + 10) == [])
    # refresh: upsert same url with NEW text -> index must follow (update trigger)
    await cache.upsert([{"url": "https://s0.test/a", "title": "brand new zebra title", "source_type": "web", "topic": "zebra", "chunks": ["zebra stripes unique words xylophone"], "quality": 0.9}], now=now + 20)
    rows = await cache.db.execute("SELECT rowid FROM knowledge_fts WHERE knowledge_fts MATCH 'xylophone'")
    old = await cache.db.execute("SELECT rowid FROM knowledge_fts WHERE knowledge_fts MATCH '\"settings\" AND \"guide\" AND \"0\"'")
    t("upsert refresh re-indexes new text", len(rows) == 1)
    n = (await cache.db.execute("SELECT COUNT(*) AS n FROM knowledge_cache"))[0]["n"]
    t("same url = one row (no duplicates)", n == 3)
    deleted = await cache.cleanup(now=now + 15 * 86400)
    t("cleanup deletes expired rows", deleted == 3 and (await cache.db.execute("SELECT COUNT(*) AS n FROM knowledge_cache"))[0]["n"] == 0)
    fts_left = await cache.db.execute("SELECT rowid FROM knowledge_fts WHERE knowledge_fts MATCH 'xylophone'")
    t("delete trigger cleans the index too", fts_left == [])
    await cache.upsert([dict(recs[0], quality=0.9, timeless=True), dict(recs[1], url="https://n.test/x", quality=0.9, timeless=False), dict(recs[2], url="https://low.test/x", quality=0.2)], now=now)
    pages = [r async for rows in cache.export_batches(0.6, 100, now=now + 1) for r in rows]
    t("export = timeless + quality only", [r["url"] for r in pages] == ["https://s0.test/a"])
asyncio.run(cache_tests())

# ----------------------------------------------------------------------------- 5. reader on a mocked web
REAL_SAFE = reader.is_safe_url
async def fake_safe(url):
    host = (url.split("//", 1)[-1].split("/", 1)[0].split(":")[0]).lower()
    return True if host.endswith(".test") else await REAL_SAFE(url)
reader.is_safe_url = fake_safe

def web(request: httpx.Request) -> httpx.Response:
    u = str(request.url); host = request.url.host; path = request.url.path
    if host == "searx.test":
        return httpx.Response(200, json={"results": [{"url": "https://a%d.test/p?utm_source=z" % i, "title": "Result %d" % i, "content": "snippet %d" % i} for i in range(1, 5)] + [{"url": "https://a1.test/p", "title": "dup"}]})
    if host.startswith("a") and host.endswith(".test"):
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=article("PHP curl_multi " + host).encode())
    if host == "big.test":
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>" + b"x" * 300000)
    if host == "pdf.test":
        return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF")
    if host == "redir.test":
        return httpx.Response(302, headers={"location": "http://127.0.0.1:8080/secret"})
    if host == "loop.test":
        return httpx.Response(302, headers={"location": "https://loop.test/again"})
    if host == "spa.test":
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html><body><div id='root'></div></body></html>")
    if host == "r.jina.ai":
        return httpx.Response(200, text="Title: Rendered SPA\nURL Source: https://spa.test/\nMarkdown Content:\n" + ("Rendered by javascript. " * 30))
    return httpx.Response(404)

async def reader_tests():
    async with httpx.AsyncClient(transport=httpx.MockTransport(web)) as c:
        p = await reader.read_page(c, "https://a1.test/p", 2_000_000)
        t("reads an article with trafilatura", p and "curl_multi" in p["text"] and len(p["text"]) > 200)
        t("code block survives extraction", p and "curl_multi_init" in p["text"])
        _, h = await reader.fetch_html(c, "https://big.test/x", 100_000)
        t("page over the byte cap is dropped", h is None)
        _, h = await reader.fetch_html(c, "https://pdf.test/x", 2_000_000)
        t("non-text content type is skipped", h is None)
        _, h = await reader.fetch_html(c, "https://redir.test/x", 2_000_000)
        t("redirect to a private address is blocked", h is None)
        _, h = await reader.fetch_html(c, "https://loop.test/x", 2_000_000)
        t("redirect loops stop after 3 hops", h is None)
        p = await reader.read_page(c, "https://spa.test/", 2_000_000)
        t("JS page falls back to Jina and header lines are removed", p and p["title"] == "Rendered SPA" and p["text"].startswith("Rendered by javascript") )
asyncio.run(reader_tests())

# ----------------------------------------------------------------------------- 6. HTTP API end to end
def make_client(api_key="k" * 16, cache=True):
    discovery.HEALTH.clear()
    s = Settings(); s.api_key = api_key; s.searxng = "https://searx.test"; s.turso_url = ""; s.turso_token = ""
    http = httpx.AsyncClient(transport=httpx.MockTransport(web))
    kc = cache_turso.KnowledgeCache(SqliteBackend(), 14) if cache else None
    main.app.state.ctx = main.build_state(s, http, kc)
    return TestClient(main.app), kc

tc, kc = make_client()
H = {"X-API-Key": "k" * 16}
body = {"query": "PHP curl_multi async scraping timeout best practices", "mode": "deep", "max_results": 4, "use_cache": True}
t("/health is open and reports memory", tc.get("/health").json()["status"] == "ok" and tc.get("/health").json()["memory_mb"] > 0)
t("/search without key = 401", tc.post("/search", json=body).status_code == 401)
t("/search wrong key = 401", tc.post("/search", json=body, headers={"X-API-Key": "nope"}).status_code == 401)
t("bad request body = 422", tc.post("/search", json={"query": "a"}, headers=H).status_code == 422 and tc.post("/search", json=dict(body, max_results=99), headers=H).status_code == 422)
r1 = tc.post("/search", json=body, headers=H).json()
t("deep search returns sources with chunks", len(r1["sources"]) >= 3 and all(s["chunks"] for s in r1["sources"]) and r1["cache_hit"] is False)
t("urls de-duplicated and tracking removed", len({s["url"] for s in r1["sources"]}) == len(r1["sources"]) and not any("utm_" in s["url"] for s in r1["sources"]))
t("at most 8 chunks overall", sum(len(s["chunks"]) for s in r1["sources"]) <= 8)
time.sleep(0.2)
r2 = tc.post("/search", json=body, headers=H).json()
t("second identical search is a cache hit", r2["cache_hit"] is True and len(r2["sources"]) >= 3)
r3 = tc.post("/search", json=dict(body, use_cache=False), headers=H).json()
t("use_cache=false skips the cache", r3["cache_hit"] is False)
rf = tc.post("/search", json=dict(body, mode="fast", use_cache=False), headers=H).json()
t("fast mode returns snippets without reading pages", rf["sources"] and rf["sources"][0]["chunks"][0].startswith("snippet"))
ex = tc.get("/export-training-data?min_quality=0.1&limit=50", headers=H)
lines = [json.loads(x) for x in ex.text.strip().split("\n") if x]
t("export streams JSONL with text + url", ex.status_code == 200 and lines and all({"text", "url", "quality"} <= set(l) for l in lines))
t("export needs the key", tc.get("/export-training-data").status_code == 401)
t("cleanup needs the key and works", tc.post("/maintenance/cleanup").status_code == 401 and tc.post("/maintenance/cleanup", headers=H).json() == {"deleted": 0})
tc2, _ = make_client(api_key="")
t("no CRAWLER_API_KEY configured = fail closed (503)", tc2.post("/search", json=body, headers=H).status_code == 503)
tc3, _ = make_client(cache=False)
r = tc3.post("/search", json=body, headers=H)
t("works without a cache too", r.status_code == 200 and r.json()["sources"])
t("export without cache = 503", tc3.get("/export-training-data", headers=H).status_code == 503)

# ----------------------------------------------------------------------------- 7. every engine parser, against responses shaped like the real APIs (mocked)
def engines_web(request: httpx.Request) -> httpx.Response:
    h = request.url.host
    if h == "html.duckduckgo.com":
        return httpx.Response(200, text='<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2Flibrary%2Fasyncio.html&amp;rut=x">asyncio docs</a><a class="result__snippet" href="x">Run <b>async</b> code</a></div>'
                                      '<div class="result"><a class="result__a" href="https://blog.test/asyncio">Blog post</a><a class="result__snippet" href="x">A blog</a></div>')
    if h == "en.wikipedia.org":
        return httpx.Response(200, json={"query": {"search": [{"title": "Asynchronous I/O", "snippet": "<span class=\"searchmatch\">Async</span> input"}]}})
    if h == "api.openalex.org":
        return httpx.Response(200, json={"results": [{"title": "A paper", "publication_year": 2024, "primary_location": {"landing_page_url": "https://papers.test/p1"}}, {"title": "No link"}]})
    if h == "registry.npmjs.org":
        return httpx.Response(200, json={"objects": [{"package": {"name": "p-limit", "description": "Run multiple promise-returning functions with limited concurrency", "date": "2024-05-01T00:00:00Z", "links": {"npm": "https://www.npmjs.com/package/p-limit"}}}]})
    if h == "api.marginalia.nu":
        return httpx.Response(200, json={"results": [{"url": "https://smallweb.test/asyncio-notes", "title": "Notes on asyncio", "description": "hand written"}]})
    if h == "www.bing.com":
        return httpx.Response(200, text='<?xml version="1.0"?><rss><channel><item><title>Big news today</title><link>https://www.bing.com/news/apiclick.aspx?ref=x&amp;url=https%3a%2f%2fnews.test%2fstory1&amp;c=1</link><description>&lt;b&gt;Summary&lt;/b&gt; text</description><pubDate>Mon, 01 Jan 2026 10:00:00 GMT</pubDate></item></channel></rss>')
    if h == "api.github.com":
        return httpx.Response(200, json={"items": [{"html_url": "https://github.com/x/asyncio-limits", "full_name": "x/asyncio-limits", "description": "demo"}]})
    if h == "api.stackexchange.com":
        return httpx.Response(200, json={"items": [{"link": "https://stackoverflow.com/questions/1/limit-concurrency", "title": "Limit concurrency &amp; semaphore"}]})
    if h == "hn.algolia.com":
        return httpx.Response(200, json={"hits": [{"url": "https://hn.test/a", "title": "Show HN", "points": 120}, {"url": "https://hn.test/low", "title": "meh", "points": 2}]})
    return httpx.Response(404)

async def engine_tests():
    discovery.HEALTH.clear()
    st = Settings(); st.searxng = ""; st.brave_key = ""
    async with httpx.AsyncClient(transport=httpx.MockTransport(engines_web)) as c:
        got = await discovery.discover(c, st, "python asyncio semaphore limit concurrent requests error how to fix", 8)
        urls = [x.url for x in got]
        t("DuckDuckGo result parsed (redirect link unwrapped)", "https://docs.python.org/3/library/asyncio.html" in urls)
        t("Marginalia, GitHub, StackOverflow parsed", all(u in urls for u in ["https://smallweb.test/asyncio-notes", "https://github.com/x/asyncio-limits", "https://stackoverflow.com/questions/1/limit-concurrency"]))
        t("HN: low-points story filtered out", "https://hn.test/a" in urls and "https://hn.test/low" not in urls)
        t("StackOverflow title unescaped", any(x.title == "Limit concurrency & semaphore" for x in got))
        t("authority puts python docs / stackoverflow first", urls[0].startswith(("https://docs.python.org", "https://stackoverflow.com")))
        news = await discovery.discover(c, st, "ai chip news today", 8)
        nu = [x.url for x in news]
        t("Bing News feed: real article url extracted, bing link dropped", "https://news.test/story1" in nu and not any("bing.com" in u for u in nu))
        know = await discovery.discover(c, st, "what is asynchronous io", 8)
        t("Wikipedia engine used for knowledge questions", any(x.url == "https://en.wikipedia.org/wiki/Asynchronous_I/O" or "wikipedia.org/wiki/Asynchronous" in x.url for x in know))
        res = await discovery.discover(c, st, "qlora fine-tuning paper", 8)
        t("OpenAlex used for research; result without a link skipped", any(x.url == "https://papers.test/p1" for x in res))
        pk = await discovery.discover(c, st, "npm limit concurrency package javascript", 8)
        t("npm registry used for package questions", any("npmjs.com/package/p-limit" in x.url for x in pk))
        t("engine health recorded for /health", discovery.health_report().get("ddg", {}).get("ok", 0) >= 1)
asyncio.run(engine_tests())

print("%d passed, %d failed" % (OK, BAD))
sys.exit(1 if BAD else 0)
