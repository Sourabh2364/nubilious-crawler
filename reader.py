"""Safe async page reader: SSRF guard, size-capped streaming fetch, trafilatura extraction, Jina fallback."""
import asyncio
import ipaddress
import re
import socket
from typing import Optional, Tuple
from urllib.parse import urljoin, urlsplit

import httpx

UA = "Mozilla/5.0 (compatible; NubiliousCrawler/2.0; +https://lepsa.pages.dev)"
TIMEOUT = httpx.Timeout(5.0, connect=2.5)
MAX_REDIRECTS = 3
OK_TYPES = ("text/html", "application/xhtml", "text/plain", "text/markdown")


def _ip_blocked(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return True
    if getattr(a, "ipv4_mapped", None):
        a = a.ipv4_mapped
    return (a.is_private or a.is_loopback or a.is_link_local or a.is_reserved or a.is_multicast or a.is_unspecified
            or (a.version == 4 and ipaddress.ip_address("100.64.0.1") <= a <= ipaddress.ip_address("100.127.255.254")))   # carrier-grade NAT


async def is_safe_url(url: str) -> bool:
    """http(s) only, no credentials in the URL, and EVERY address the host resolves to must be public."""
    try:
        p = urlsplit(url)
    except ValueError:
        return False
    if p.scheme not in ("http", "https") or not p.hostname or p.username or p.password:
        return False
    host = p.hostname.strip(".").lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan", ".home.arpa")):
        return False
    try:
        port = p.port or (443 if p.scheme == "https" else 80)
    except ValueError:
        return False
    if port not in (80, 443, 8080, 8443):
        return False
    try:
        ipaddress.ip_address(host)
        return not _ip_blocked(host)
    except ValueError:
        pass
    try:
        infos = await asyncio.wait_for(asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM), 3.0)
    except Exception:
        return False
    ips = {i[4][0] for i in infos}
    return bool(ips) and not any(_ip_blocked(ip) for ip in ips)


async def fetch_html(client: httpx.AsyncClient, url: str, max_bytes: int) -> Tuple[str, Optional[str]]:
    """Return (final_url, html). html is None when blocked, too big, not text, or any error. Every redirect hop is re-checked."""
    cur = url
    for _ in range(MAX_REDIRECTS + 1):
        if not await is_safe_url(cur):
            return cur, None
        try:
            async with client.stream("GET", cur, headers={"User-Agent": UA, "Accept": "text/html,application/xhtml+xml,text/plain;q=0.8"},
                                     follow_redirects=False, timeout=TIMEOUT) as r:
                if r.status_code in (301, 302, 303, 307, 308):
                    loc = r.headers.get("location")
                    if not loc:
                        return cur, None
                    cur = urljoin(cur, loc)
                    continue
                if r.status_code != 200:
                    return cur, None
                ctype = r.headers.get("content-type", "").lower()
                if ctype and not any(t in ctype for t in OK_TYPES):
                    return cur, None
                try:
                    if int(r.headers.get("content-length", "0")) > max_bytes:
                        return cur, None
                except ValueError:
                    pass
                buf = bytearray()
                async for part in r.aiter_bytes():
                    buf.extend(part)
                    if len(buf) > max_bytes:                   # too big: abort the stream at once
                        return cur, None
                enc = r.encoding or "utf-8"
                try:
                    return cur, buf.decode(enc, errors="replace")
                except LookupError:
                    return cur, buf.decode("utf-8", errors="replace")
        except (httpx.HTTPError, asyncio.TimeoutError):
            return cur, None
    return cur, None


def extract_markdown(html: str, url: str = "") -> Tuple[str, str]:
    """(markdown, title) with trafilatura: tables on, comments off. Empty strings when nothing useful is found."""
    try:
        import trafilatura
        text = trafilatura.extract(html, url=url or None, output_format="markdown", include_tables=True, include_comments=False, include_links=False) or ""
        title = ""
        try:
            md = trafilatura.extract_metadata(html)
            title = (md.title or "") if md else ""
        except Exception:
            pass
        return text, title
    except Exception:
        return "", ""


async def jina_read(client: httpx.AsyncClient, url: str, key: str = "") -> Tuple[str, str]:
    """Fallback for JS-rendered pages: Jina Reader returns the rendered page as Markdown."""
    headers = {"User-Agent": UA, "Accept": "text/plain"}
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        r = await client.get("https://r.jina.ai/" + url, headers=headers, timeout=httpx.Timeout(5.0, connect=2.5), follow_redirects=False)
        if r.status_code != 200:
            return "", ""
        raw = r.text[:400_000]
        m = re.match(r"\s*Title:\s*(.+)", raw)
        t = raw
        t = re.sub(r"\A(?:(?:Title|URL Source|Published Time|Warning|Markdown Content):[^\n]*\n)+\s*", "", t)      # Jina's header lines
        return t, (m.group(1).strip() if m else "")
    except httpx.HTTPError:
        return "", ""


async def read_page(client: httpx.AsyncClient, url: str, max_bytes: int, jina_key: str = "", extract_sem: Optional[asyncio.Semaphore] = None) -> Optional[dict]:
    """Fetch + extract one URL. Returns {"url","title","text"} or None. Never raises."""
    try:
        final, html = await asyncio.wait_for(fetch_html(client, url, max_bytes), 9.0)
        text, title = "", ""
        if html:
            async def work():
                return await asyncio.to_thread(extract_markdown, html, final)
            if extract_sem is not None:
                async with extract_sem:
                    text, title = await work()
            else:
                text, title = await work()
        if len(text) < 200 and await is_safe_url(url):
            jt, jtitle = await jina_read(client, url, jina_key)
            if len(jt) > len(text):
                text = jt
                title = title or jtitle
        if len(text) < 200:
            return None
        return {"url": final, "title": title.strip(), "text": text}
    except Exception:
        return None
