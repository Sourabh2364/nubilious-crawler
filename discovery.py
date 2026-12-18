"""Parallel multi-source discovery. Every source is optional and has its own 4 s budget; one failing source never fails the search."""
import asyncio
import html
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Awaitable, Callable, Dict, List
from urllib.parse import parse_qsl, quote_plus, unquote, urlencode, urlsplit, urlunsplit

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


def detect_sources(query: str) -> List[str]:
    src = ["web"]
    code, research = bool(CODE_RE.search(query)), bool(RESEARCH_RE.search(query))
    if code:
        src.append("github")
        if ERROR_RE.search(query) or re.search(r"\bhow (to|do|can)\b", query, re.I):
            src.append("stackoverflow")
    if research:
        src.append("arxiv")
    if code or research or COMMUNITY_RE.search(query):
        src.append("hn")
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


SOURCES: Dict[str, Callable[..., Awaitable[List[Candidate]]]] = {
    "github": _github, "stackoverflow": _stackoverflow, "arxiv": _arxiv, "hn": _hn,
}


async def _guard(coro) -> List[Candidate]:
    try:
        return await asyncio.wait_for(coro, SOURCE_TIMEOUT + 0.5)
    except Exception:
        return []


async def discover(client: httpx.AsyncClient, s: Settings, query: str, limit: int = 8) -> List[Candidate]:
    """Fire every relevant source in parallel, merge round-robin, de-duplicate, drop low-signal hosts, return the best `limit`."""
    queries = expand_query(query)
    kinds = detect_sources(query)
    tasks: List[Awaitable[List[Candidate]]] = []
    web_tasks = []
    if s.searxng:
        web_tasks.extend(_guard(_searxng(client, s, q)) for q in queries)
    if s.brave_key:
        web_tasks.append(_guard(_brave(client, s, queries[0])))
    specific = [_guard(SOURCES[k](client, s, queries[-1] if k in ("github", "arxiv") else queries[0])) for k in kinds if k in SOURCES]
    results = await asyncio.gather(*web_tasks, *specific)
    web_results = results[: len(web_tasks)]
    other_results = results[len(web_tasks):]
    if not any(web_results):                                    # no configured web engine answered: key-free fallback
        web_results = [await _guard(_ddg(client, s, queries[0]))]
    lists = [lst for lst in list(web_results) + list(other_results) if lst]
    seen, out = set(), []
    i = 0
    while len(out) < limit and any(i < len(l) for l in lists):
        for lst in lists:
            if i >= len(lst):
                continue
            cand = lst[i]
            url = normalize_url(cand.url)
            host = urlsplit(url).netloc if url else ""
            if not url or url in seen or any(h in host for h in SKIP_HOSTS):
                continue
            seen.add(url)
            cand.url = url
            out.append(cand)
            if len(out) >= limit:
                break
        i += 1
    return out
