"""Parallel multi-source discovery. Every source is optional and has its own 4 s budget; one failing source never fails the search."""
import asyncio
import datetime
import html
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Awaitable, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit, urlunsplit

import httpx

from chunker import tokens
from config import Settings

SOURCE_TIMEOUT = 4.0
UA = "NubiliousCrawler/2.0 (+https://lepsa.pages.dev)"
TRACKING = re.compile(r"^(utm_.*|ref|ref_src|fbclid|gclid|mc_cid|mc_eid|igshid|yclid|_hsenc|_hsmi|spm|share)$", re.I)
SKIP_HOSTS = ("pinterest.", "facebook.com", "instagram.com", "tiktok.com", "twitter.com", "x.com", "linkedin.com", "youtube.com", "youtu.be", "t.me")

CODE_RE = re.compile(r"\b(python|php|java|javascript|typescript|node|react|vue|angular|django|flask|laravel|rust|golang|go lang|c\+\+|kotlin|swift|sql|sqlite|postgres|mysql|docker|kubernetes|git|api|sdk|library|framework|compile|function|class|async|regex|curl|npm|pip|bash|linux|code|script|algorithm|bug|exception|stack ?trace|error)\b", re.I)
ERROR_RE = re.compile(r"(error|exception|traceback|failed|not working|crash|cannot|can't|undefined|null pointer|segfault|timeout|why does|how to fix|fix)", re.I)
RESEARCH_RE = re.compile(r"\b(paper|arxiv|theorem|lemma|proof|neural|transformer|llm|diffusion|reinforcement|survey|benchmark|dataset|quantum|gradient|embedding|attention|fine-?tun\w*|lora|qlora)\b", re.I)
COMMUNITY_RE = re.compile(r"\b(vs|versus|opinion|review|experience|best|recommend|alternative|discussion|reddit|hacker ?news)\b", re.I)
NEWS_RE = re.compile(r"\b(today|tonight|yesterday|latest|breaking|news|live|score|price|prices|stock|weather|current|right now|this week|this month|20(2[5-9]|3\d))\b", re.I)


@dataclass
class Candidate:
    url: str
    title: str
    source_type: str
    snippet: str = ""
    engine: str = ""
    published: str = ""
    score: float = 0.0


def is_time_sensitive(query: str) -> bool:
    return bool(NEWS_RE.search(query or ""))


def normalize_url(url: str) -> str:
    """Strip tracking parameters and fragments; lower-case the host; drop a trailing slash."""
    try:
        p = urlsplit(url.strip())
    except ValueError:
        return ""
    if p.scheme not in ("http", "https") or not p.netloc:
        return ""
    q = urlencode([(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if not TRACKING.match(k)])
    path = p.path.rstrip("/") or ""
    return urlunsplit((p.scheme, p.netloc.lower(), path, q, ""))


def expand_query(query: str) -> List[str]:
    """The original question plus one short keyword form (stop-words removed) for engines that like terse queries."""
    q = " ".join(query.split())[:300]
    kw = " ".join(dict.fromkeys(tokens(q)))[:200]
    out = [q]
    if kw and kw.lower() != q.lower() and len(kw.split()) >= 2:
        out.append(kw)
    return out


KNOW_RE = re.compile(r"\b(what is|what are|who is|who was|define|definition|meaning of|history of|explain|overview|capital of|biography)\b", re.I)
PKG_RE = re.compile(r"\b(npm|node|nodejs|javascript|typescript|react|vue|svelte|express|webpack|package)\b", re.I)


def detect_sources(query: str) -> List[str]:
    """Which engines are worth asking for THIS question (every extra engine costs time and rate limit)."""
    src = ["web"]
    code, research = bool(CODE_RE.search(query)), bool(RESEARCH_RE.search(query))
    if code:
        src.append("github")
        if ERROR_RE.search(query) or re.search(r"\bhow (to|do|can)\b", query, re.I):
            src.append("stackoverflow")
        if PKG_RE.search(query):
            src.append("npm")
    if research:
        src += ["arxiv", "openalex"]
    if code or research or COMMUNITY_RE.search(query):
        src.append("hn")
    if KNOW_RE.search(query) or (not code and not is_time_sensitive(query) and len(tokens(query)) <= 3):
        src.append("wikipedia")
    if is_time_sensitive(query):
        src.append("bing_news")
    return src


# ---------------------------------------------------------------- individual sources
async def _searxng(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    if not s.searxng:
        return []
    r = await c.get(s.searxng + "/search", params={"q": q, "format": "json", "safesearch": 1}, headers={"User-Agent": UA}, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    return [Candidate(x["url"], x.get("title", ""), "web", x.get("content", "")) for x in r.json().get("results", [])[:10] if x.get("url")]


async def _brave(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    if not s.brave_key:
        return []
    r = await c.get("https://api.search.brave.com/res/v1/web/search", params={"q": q, "count": 10}, headers={"X-Subscription-Token": s.brave_key, "Accept": "application/json"}, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    return [Candidate(x["url"], x.get("title", ""), "web", re.sub(r"<[^>]+>", "", x.get("description", ""))) for x in r.json().get("web", {}).get("results", []) if x.get("url")]


async def _ddg(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    """Key-free last resort (HTML endpoint). Used only when neither SearXNG nor Brave produced anything."""
    r = await c.get("https://html.duckduckgo.com/html/", params={"q": q}, headers={"User-Agent": "Mozilla/5.0 (compatible; NubiliousCrawler/2.0)"}, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    out = []
    for m in re.finditer(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>(?:.*?class="result__snippet"[^>]*>(.*?)</a>)?', r.text, re.S):
        href = html.unescape(m.group(1))
        mm = re.search(r"[?&]uddg=([^&]+)", href)
        if mm:
            href = unquote(mm.group(1))
        if href.startswith("//"):
            href = "https:" + href
        out.append(Candidate(href, html.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip(), "web", html.unescape(re.sub(r"<[^>]+>", "", m.group(3) or "")).strip()))
        if len(out) >= 10:
            break
    return out


async def _github(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    h = {"Accept": "application/vnd.github+json", "User-Agent": UA}
    if s.github_token:
        h["Authorization"] = "Bearer " + s.github_token
    r = await c.get("https://api.github.com/search/repositories", params={"q": q, "sort": "stars", "per_page": 5}, headers=h, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    return [Candidate(x["html_url"], x.get("full_name", ""), "github", x.get("description") or "") for x in r.json().get("items", []) if x.get("html_url")]


async def _stackoverflow(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    r = await c.get("https://api.stackexchange.com/2.3/search/advanced", params={"q": q, "site": "stackoverflow", "sort": "relevance", "order": "desc", "accepted": "True", "pagesize": 5}, headers={"User-Agent": UA}, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    return [Candidate(x["link"], html.unescape(x.get("title", "")), "stackoverflow", "") for x in r.json().get("items", []) if x.get("link")]


async def _arxiv(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    terms = " AND ".join("all:" + t for t in list(dict.fromkeys(tokens(q)))[:6] if re.fullmatch(r"[a-z0-9]+", t))
    if not terms:
        return []
    r = await c.get("https://export.arxiv.org/api/query", params={"search_query": terms, "max_results": 4, "sortBy": "relevance"}, headers={"User-Agent": UA}, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(r.text).findall("a:entry", ns):
        link = (e.findtext("a:id", "", ns) or "").strip()
        if link:
            out.append(Candidate(link.replace("http://", "https://", 1), " ".join((e.findtext("a:title", "", ns) or "").split()), "arxiv", " ".join((e.findtext("a:summary", "", ns) or "").split())[:400]))
    return out


async def _hn(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    r = await c.get("https://hn.algolia.com/api/v1/search", params={"query": q, "tags": "story", "hitsPerPage": 5}, headers={"User-Agent": UA}, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    return [Candidate(x["url"], x.get("title", ""), "hn", "") for x in r.json().get("hits", []) if x.get("url") and (x.get("points") or 0) >= 20]


async def _wikipedia(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    r = await c.get("https://en.wikipedia.org/w/api.php", params={"action": "query", "list": "search", "srsearch": q, "srlimit": 4, "format": "json", "utf8": 1}, headers={"User-Agent": UA}, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    out = []
    for x in r.json().get("query", {}).get("search", []):
        title = x.get("title", "")
        if title:
            out.append(Candidate("https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_")), title, "wikipedia", re.sub(r"<[^>]+>", "", html.unescape(x.get("snippet", "")))))
    return out


async def _openalex(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    r = await c.get("https://api.openalex.org/works", params={"search": q, "per-page": 5}, headers={"User-Agent": UA}, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    out = []
    for x in r.json().get("results", []):
        loc = x.get("primary_location") or {}
        url = loc.get("landing_page_url") or x.get("doi") or ""
        if url:
            out.append(Candidate(url, x.get("title") or x.get("display_name") or "", "paper", "", published=str(x.get("publication_year") or "")))
    return out


async def _npm(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    r = await c.get("https://registry.npmjs.org/-/v1/search", params={"text": q, "size": 4}, headers={"User-Agent": UA}, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    out = []
    for o in r.json().get("objects", []):
        pk = o.get("package", {})
        url = (pk.get("links") or {}).get("npm") or ""
        if url:
            out.append(Candidate(url, pk.get("name", ""), "package", pk.get("description") or "", published=(pk.get("date") or "")[:10]))
    return out


async def _marginalia(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    """Independent small-web index: finds good human-written pages the big engines bury."""
    r = await c.get("https://api.marginalia.nu/public/search/" + quote(q, safe=""), params={"count": 6}, headers={"User-Agent": UA}, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    return [Candidate(x["url"], x.get("title", ""), "web", x.get("description", "")) for x in r.json().get("results", []) if x.get("url")]


async def _bing_news(c: httpx.AsyncClient, s: Settings, q: str) -> List[Candidate]:
    """News RSS (no key). The feed links go through bing.com/news/apiclick; the real article URL is in its `url=` parameter."""
    r = await c.get("https://www.bing.com/news/search", params={"q": q, "format": "rss"}, headers={"User-Agent": "Mozilla/5.0 (compatible; NubiliousCrawler/2.0)"}, timeout=SOURCE_TIMEOUT)
    if r.status_code != 200:
        return []
    out = []
    for it in ET.fromstring(r.text).iter("item"):
        link = (it.findtext("link") or "").strip()
        m = re.search(r"[?&]url=([^&]+)", link)
        if m:
            link = unquote(m.group(1))
        if link.startswith("http") and "bing.com" not in urlsplit(link).netloc:
            out.append(Candidate(link, html.unescape(it.findtext("title") or ""), "news", html.unescape(re.sub(r"<[^>]+>", "", it.findtext("description") or "")), published=(it.findtext("pubDate") or "")[:25]))
        if len(out) >= 8:
            break
    return out


# engine name -> (function, weight in the rank fusion). Higher weight = trusted more.
ENGINES: Dict[str, Tuple[Callable[..., Awaitable[List[Candidate]]], float]] = {
    "searxng": (_searxng, 1.0), "brave": (_brave, 1.1), "ddg": (_ddg, 0.9), "marginalia": (_marginalia, 0.7),
    "github": (_github, 0.9), "stackoverflow": (_stackoverflow, 1.2), "arxiv": (_arxiv, 1.0), "openalex": (_openalex, 0.9),
    "hn": (_hn, 0.7), "wikipedia": (_wikipedia, 1.3), "npm": (_npm, 0.8), "bing_news": (_bing_news, 1.2),
}

# ---------------------------------------------------------------- engine health (in memory): a failing engine is skipped for 5 minutes
HEALTH: Dict[str, Dict[str, float]] = {}


def engine_ok(name: str, now: Optional[float] = None) -> bool:
    return (HEALTH.get(name, {}).get("until", 0.0)) <= (now if now is not None else time.time())


def record(name: str, ok: bool, ms: float, now: Optional[float] = None) -> None:
    h = HEALTH.setdefault(name, {"fails": 0.0, "until": 0.0, "ok": 0.0, "bad": 0.0, "ms": 0.0})
    if ok:
        h["fails"] = 0.0; h["ok"] += 1; h["ms"] = 0.7 * h["ms"] + 0.3 * ms if h["ms"] else ms
    else:
        h["fails"] += 1; h["bad"] += 1
        if h["fails"] >= 3:
            h["until"] = (now if now is not None else time.time()) + 300


def health_report() -> Dict[str, Dict[str, float]]:
    now = time.time()
    return {k: {"ok": v["ok"], "failed": v["bad"], "avg_ms": round(v["ms"]), "benched_s": max(0, round(v["until"] - now))} for k, v in HEALTH.items()}


async def _run(name: str, client: httpx.AsyncClient, s: Settings, q: str) -> Tuple[str, List[Candidate]]:
    if not engine_ok(name):
        return name, []
    t0 = time.perf_counter()
    try:
        res = await asyncio.wait_for(ENGINES[name][0](client, s, q), SOURCE_TIMEOUT + 0.5)
        for x in res:
            x.engine = name
        record(name, True, (time.perf_counter() - t0) * 1000)
        return name, res
    except Exception:
        record(name, False, 0)
        return name, []


# ---------------------------------------------------------------- ranking: reciprocal rank fusion + authority + freshness
AUTH = [(re.compile(p), f) for p, f in [
    (r"(^|\.)(wikipedia|wikimedia)\.org$", 1.25), (r"(^|\.)(stackoverflow|stackexchange)\.com$", 1.2), (r"(^|\.)github\.com$", 1.1),
    (r"^(docs|developer|developers|doc)\.", 1.25), (r"(^|\.)(mozilla|python|php|nodejs|rust-lang|go|kernel|postgresql|sqlite)\.org$", 1.25),
    (r"(^|\.)(readthedocs\.io|readthedocs\.org)$", 1.2), (r"\.(gov|edu)(\.[a-z]{2})?$", 1.2), (r"(^|\.)(arxiv|nature|science|acm|ieee)\.org$", 1.2),
    (r"(^|\.)(reuters|apnews|bbc|thehindu|indianexpress)\.(com|co\.uk)$", 1.15),
    (r"(^|\.)(w3schools|tutorialspoint|javatpoint)\.com$", 0.85), (r"(^|\.)(quora|pinterest|slideshare|scribd|chegg|coursehero)\.com$", 0.6),
]]


def authority(url: str) -> float:
    host = urlsplit(url).netloc.lower().split(":")[0]
    for rx, f in AUTH:
        if rx.search(host):
            return f
    return 1.0


def _fresh(c: Candidate, news: bool) -> float:
    if not news or not c.published:
        return 1.0
    m = re.search(r"(20\d\d)", c.published)
    if not m:
        return 1.0
    age = max(0, datetime.date.today().year - int(m.group(1)))
    return 1.2 if age == 0 else (1.0 if age == 1 else 0.8)


def fuse(lists: Sequence[Tuple[str, List[Candidate]]], query: str, limit: int, per_domain: int = 2, k: int = 60) -> List[Candidate]:
    """Reciprocal-rank fusion: a URL several engines agree on rises; engine weight, site authority and (for news) freshness adjust it."""
    news = is_time_sensitive(query)
    merged: Dict[str, Candidate] = {}
    for name, lst in lists:
        w = ENGINES.get(name, (None, 1.0))[1]
        for rank, cand in enumerate(lst):
            url = normalize_url(cand.url)
            host = urlsplit(url).netloc if url else ""
            if not url or any(h in host for h in SKIP_HOSTS):
                continue
            cand.url = url
            add = w / (k + rank + 1)
            if url in merged:
                m = merged[url]
                m.score += add
                if len(cand.snippet) > len(m.snippet):
                    m.snippet = cand.snippet
                if not m.title and cand.title:
                    m.title = cand.title
            else:
                cand.score = add
                merged[url] = cand
    for c in merged.values():
        c.score *= authority(c.url) * _fresh(c, news)
    ranked = sorted(merged.values(), key=lambda c: -c.score)
    out, per = [], {}
    for c in ranked:                                              # at most `per_domain` results from one site: variety beats five pages of the same blog
        d = urlsplit(c.url).netloc.lower().removeprefix("www.")
        if per.get(d, 0) >= per_domain:
            continue
        per[d] = per.get(d, 0) + 1
        out.append(c)
        if len(out) >= limit:
            break
    return out


async def discover(client: httpx.AsyncClient, s: Settings, query: str, limit: int = 8) -> List[Candidate]:
    """Run every relevant engine in parallel (each with its own 4 s budget and health memory), then fuse and rank."""
    queries = expand_query(query)
    kinds = detect_sources(query)
    jobs = []
    if s.searxng:
        jobs += [("searxng", q) for q in queries]
    if s.brave_key:
        jobs.append(("brave", queries[0]))
    jobs.append(("ddg", queries[0]))                              # key-free general web engine, always on (SearXNG / Brave are optional boosters)
    if len(tokens(query)) >= 2:
        jobs.append(("marginalia", queries[-1]))
    for k in kinds:
        if k in ENGINES and k != "web":
            jobs.append((k, queries[-1] if k in ("github", "arxiv", "openalex", "npm") else queries[0]))
    results = await asyncio.gather(*(_run(n, client, s, q) for n, q in jobs))
    lists = [(n, r) for n, r in results if r]
    return fuse(lists, query, limit)
