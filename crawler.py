#!/usr/bin/env python3
"""NubiliousBot: a polite, self-learning crawler that builds a SQLite FTS5 search index (text + image URLs, never image files)
and syncs it to a private Hugging Face dataset. Runs on a GitHub Actions cron, not on the LEPSA server.

Env:  HF_TOKEN (write)   HF_SEARCH_REPO (e.g. Saura123/nubilious-search-index)   MAX_RUNTIME_SEC (default 240)
      NBOT_DB (default nubilious_index.db)  NBOT_SOURCES (default sources.json)  NBOT_DEMAND (default demand_queries.json, optional)
      NBOT_MAX_DOCS (default 50000)  NBOT_DOMAIN_DELAY (default 3, seconds)  NBOT_SKIP_UPLOAD=1 / NBOT_SKIP_DOWNLOAD=1 (tests)
      HF_ENDPOINT (tests only)
"""
import hashlib, json, os, re, sqlite3, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict, deque
from urllib import robotparser
from urllib.parse import quote, unquote, urljoin, urlparse

import feedparser
import requests
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (compatible; NubiliousBot/1.0; +https://lepsa.pages.dev/bot)"
DB_NAME = "nubilious_index.db"
HERE = os.path.dirname(os.path.abspath(__file__))

def env(name, default=""):
    v = os.environ.get(name)
    return v if v not in (None, "") else default

DB_PATH = env("NBOT_DB", os.path.join(HERE, DB_NAME))
SOURCES = env("NBOT_SOURCES", os.path.join(HERE, "sources.json"))
DEMAND = env("NBOT_DEMAND", os.path.join(HERE, "demand_queries.json"))
MAX_RUNTIME = int(env("MAX_RUNTIME_SEC", "240"))
MAX_DOCS = int(env("NBOT_MAX_DOCS", "50000"))
DOMAIN_DELAY = float(env("NBOT_DOMAIN_DELAY", "3"))
WORKERS = int(env("NBOT_WORKERS", "8"))
HF_REPO = env("HF_SEARCH_REPO")
HF_TOKEN = env("HF_TOKEN")
HF_BASE = env("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
T0 = time.time()

def left():
    return MAX_RUNTIME - (time.time() - T0)

def log(*a):
    print("[nbot %5.1fs]" % (time.time() - T0), *a, flush=True)

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
CREATE TABLE IF NOT EXISTS crawl_queue (
    url_hash TEXT PRIMARY KEY, url TEXT UNIQUE NOT NULL, domain TEXT NOT NULL,
    tier TEXT NOT NULL DEFAULT 'tier1', priority_score REAL NOT NULL DEFAULT 1.0,
    etag TEXT, last_modified TEXT, last_crawled INTEGER NOT NULL DEFAULT 0,
    fail_count INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'pending'
);
CREATE INDEX IF NOT EXISTS idx_queue_schedule ON crawl_queue(status, tier, priority_score DESC, last_crawled ASC);
CREATE VIRTUAL TABLE IF NOT EXISTS web_index USING fts5(
    url UNINDEXED, domain UNINDEXED, published_at UNINDEXED, image_url UNINDEXED,
    title, image_alt, content, tokenize = 'porter unicode61 remove_diacritics 1'
);
-- kinds: 'feed' rows hold the feed itself (tier = how often it is visited), 'page' rows are articles. Extra bookkeeping tables:
CREATE TABLE IF NOT EXISTS feed_stats (url TEXT PRIMARY KEY, new_last INTEGER NOT NULL DEFAULT 0, empty_runs INTEGER NOT NULL DEFAULT 0, category TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS page_hint (url TEXT PRIMARY KEY, title TEXT, summary TEXT, image TEXT, image_alt TEXT, published TEXT);
CREATE TABLE IF NOT EXISTS bot_meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS link_depth (url TEXT PRIMARY KEY, depth INTEGER NOT NULL DEFAULT 0);
"""

def h(url):
    return hashlib.sha1(url.encode("utf-8")).hexdigest()

# ---------------------------------------------------------------- Hugging Face sync
def hf_download():
    if env("NBOT_SKIP_DOWNLOAD") or not HF_REPO or not HF_TOKEN:
        log("no download (test mode or no repo/token): starting from the local file or fresh")
        return
    url = "%s/datasets/%s/resolve/main/%s" % (HF_BASE, HF_REPO, DB_NAME)
    try:
        r = requests.get(url, headers={"Authorization": "Bearer " + HF_TOKEN, "User-Agent": UA}, timeout=60, stream=True)
        if r.status_code == 404:
            log("dataset has no index yet: starting fresh")
            return
        r.raise_for_status()
        tmp = DB_PATH + ".dl"
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        os.replace(tmp, DB_PATH)
        for ext in ("-wal", "-shm"):
            if os.path.exists(DB_PATH + ext):
                os.remove(DB_PATH + ext)
        log("index downloaded: %.1f MB" % (os.path.getsize(DB_PATH) / 1e6))
    except Exception as e:
        log("download failed (%s): continuing with a fresh/local index" % e)

def hf_upload():
    if env("NBOT_SKIP_UPLOAD"):
        log("upload skipped (test mode)")
        return True
    if not HF_REPO or not HF_TOKEN:
        log("HF_SEARCH_REPO / HF_TOKEN missing: index NOT uploaded")
        return False
    try:
        from huggingface_hub import HfApi
        api = HfApi(endpoint=HF_BASE, token=HF_TOKEN)
        api.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=DB_PATH, path_in_repo=DB_NAME, repo_id=HF_REPO, repo_type="dataset",
                        commit_message="NubiliousBot index %s" % time.strftime("%Y-%m-%d %H:%M", time.gmtime()))
        log("index uploaded to", HF_REPO)
        return True
    except Exception as e:
        log("UPLOAD FAILED:", e)
        return False

# ---------------------------------------------------------------- polite HTTP
class Polite:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": UA, "Accept": "text/html,application/xhtml+xml,application/xml,application/rss+xml,application/atom+xml;q=0.9,*/*;q=0.5"})
        self.last = defaultdict(float)
        self.robots = {}
        self.locks = {}
        self.mk = threading.Lock()

    def lock(self, domain):
        with self.mk:
            if domain not in self.locks:
                self.locks[domain] = threading.Lock()
            return self.locks[domain]

    def wait(self, domain):
        gap = DOMAIN_DELAY - (time.time() - self.last[domain])
        if gap > 0:
            if gap > left() - 2:
                return False
            time.sleep(gap)
        return True

    def allowed(self, url):
        p = urlparse(url)
        key = p.scheme + "://" + p.netloc
        rp = self.robots.get(key)
        if rp is None:
            rp = robotparser.RobotFileParser()
            try:
                r = self.s.get(key + "/robots.txt", timeout=8)
                if r.status_code == 200:
                    rp.parse(r.text.splitlines())
                elif 400 <= r.status_code < 500:
                    rp.parse([])            # no robots.txt = allowed
                else:
                    rp.parse(["User-agent: *", "Disallow: /"])   # server trouble: be careful
            except Exception:
                rp.parse([])
            self.robots[key] = rp
        try:
            return rp.can_fetch("NubiliousBot", url)
        except Exception:
            return True

    def get(self, url, etag=None, lastmod=None):
        dom = urlparse(url).netloc
        with self.lock(dom):                   # one request at a time per site, at least DOMAIN_DELAY apart; different sites run in parallel
            if not self.wait(dom):
                return None
            headers = {}
            if etag: headers["If-None-Match"] = etag
            if lastmod: headers["If-Modified-Since"] = lastmod
            try:
                r = self.s.get(url, headers=headers, timeout=15, allow_redirects=True)
            except Exception as e:
                self.last[dom] = time.time()
                return ("error", str(e))
            self.last[dom] = time.time()
            return ("ok", r)

# ---------------------------------------------------------------- extraction
BAD_IMG = re.compile(r"(icon|logo|avatar|pixel|1x1|sprite|badge|tracking|spacer|blank)", re.I)

# Pictures are kept only from sites whose pictures are free to show (open licence / public domain / free libraries), and never drawings or logos.
# A news site's own photos are not stored any more. NBOT_IMAGES_ANY=1 brings the old "any site" behaviour back.
OPEN_IMG = re.compile(r"(^|\.)(wikimedia\.org|wikipedia\.org|wikivoyage\.org|wikibooks\.org|nasa\.gov|esa\.int|noaa\.gov|usgs\.gov|nih\.gov|cdc\.gov|loc\.gov|si\.edu|nps\.gov|unsplash\.com|pexels\.com|pixabay\.com|staticflickr\.com|europeana\.eu)$", re.I)
BAD_PHOTO = re.compile(r"(cartoon|illustration|vector|clipart|clip-art|emoji|sticker|drawing|sketch|anime|infographic|diagram|chart|flag_of|flag-of|coat_of_arms|coat-of-arms|\bmap\b|_map|map_|locator|seal_of|wordmark|signature|stub|poster|screenshot|meme|comic|pictogram|symbol)", re.I)
def img_open(u, base=""):
    if env("NBOT_IMAGES_ANY") == "1":
        return True
    return bool(OPEN_IMG.search(urlparse(u).netloc or "")) or bool(base and OPEN_IMG.search(urlparse(base).netloc or ""))

def clean_img(base, raw):
    if not raw:
        return ""
    u = urljoin(base, raw.strip())
    if not u.startswith("https://") or len(u) > 600:
        return ""
    path = urlparse(u).path.lower()
    if path.endswith(".svg") or BAD_IMG.search(path) or BAD_PHOTO.search(path):
        return ""
    if not img_open(u, base):
        return ""
    return u

def extract_hero_image(soup, page_url, title=""):
    """(image_url, image_alt). Never downloads the image. Order: og:image, twitter:image, first big <img> in article/main."""
    def meta(**attrs):
        t = soup.find("meta", attrs=attrs)
        return (t.get("content") or "").strip() if t else ""
    og = clean_img(page_url, meta(property="og:image") or meta(property="og:image:url"))
    if og:
        return og, (meta(property="og:image:alt") or title)[:200]
    tw = clean_img(page_url, meta(name="twitter:image") or meta(name="twitter:image:src"))
    if tw:
        return tw, (meta(name="twitter:image:alt") or title)[:200]
    scope = soup.find("article") or soup.find("main")
    if scope:
        for im in scope.find_all("img"):
            src = im.get("src") or im.get("data-src") or ""
            u = clean_img(page_url, src)
            if not u:
                continue
            try:
                if im.get("width") and int(re.sub(r"\D", "", str(im.get("width"))) or 0) < 300:
                    continue
            except ValueError:
                pass
            return u, (im.get("alt") or title).strip()[:200]
    return "", ""

def extract_page(html, page_url):
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.get_text(" ", strip=True) if soup.title else "")
    og_t = soup.find("meta", attrs={"property": "og:title"})
    if og_t and og_t.get("content"):
        title = og_t["content"].strip()
    img, alt = extract_hero_image(soup, page_url, title)
    links = []
    for a in soup.find_all("a", href=True)[:400]:
        hr = urljoin(page_url, a["href"].strip()).split("#")[0]
        if hr.startswith("http") and len(hr) < 300:
            links.append(hr)
    pub = ""
    for k in ({"property": "article:published_time"}, {"name": "date"}, {"itemprop": "datePublished"}):
        t = soup.find("meta", attrs=k)
        if t and t.get("content"):
            pub = t["content"].strip()[:40]; break
    if not pub:
        tm = soup.find("time")
        if tm and (tm.get("datetime") or tm.get_text(strip=True)):
            pub = (tm.get("datetime") or tm.get_text(strip=True))[:40]
    for t in soup(["script", "style", "nav", "footer", "aside", "form", "noscript", "iframe", "header"]):
        t.decompose()
    for t in soup.find_all(attrs={"class": re.compile(r"(^|\s)(ad|ads|advert|advertisement|promo|sponsor|cookie|newsletter|comments?)(\s|$)", re.I)}):
        t.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    parts = []
    h1 = root.find("h1")
    if h1:
        parts.append(h1.get_text(" ", strip=True))
    for p in root.find_all(["p", "li"]):
        tx = p.get_text(" ", strip=True)
        if len(tx) > 30:
            parts.append(tx)
    text = re.sub(r"\s+", " ", " ".join(parts)).strip()[:4000]
    return {"title": title[:300], "content": text, "image_url": img, "image_alt": alt, "published": pub, "links": links}

def entry_image(e, page_url):
    for k in ("media_content", "media_thumbnail"):
        for m in (e.get(k) or []):
            u = clean_img(page_url, m.get("url", ""))
            if u: return u
    for l in (e.get("links") or []):
        if l.get("rel") == "enclosure" and str(l.get("type", "")).startswith("image"):
            u = clean_img(page_url, l.get("href", ""))
            if u: return u
    html = ""
    if e.get("content"): html = e["content"][0].get("value", "")
    html = html or e.get("summary", "")
    m = re.search(r'<img[^>]+src=["\']([^"\']+)', html or "")
    return clean_img(page_url, m.group(1)) if m else ""

def strip_html(s):
    return re.sub(r"\s+", " ", BeautifulSoup(s or "", "html.parser").get_text(" ", strip=True)).strip()

# ---------------------------------------------------------------- index writes
def upsert_doc(db, url, doc):
    db.execute("DELETE FROM web_index WHERE url = ?", (url,))
    db.execute("INSERT INTO web_index (url, domain, published_at, image_url, title, image_alt, content) VALUES (?,?,?,?,?,?,?)",
               (url, urlparse(url).netloc, doc.get("published", ""), doc.get("image_url", ""), doc.get("title", ""), doc.get("image_alt", ""), doc.get("content", "")))

def queue_add(db, url, tier, prio=1.0):
    db.execute("INSERT OR IGNORE INTO crawl_queue (url_hash, url, domain, tier, priority_score, status) VALUES (?,?,?,?,?, 'pending')",
               (h(url), url, urlparse(url).netloc, tier, prio))

# ---------------------------------------------------------------- feeds
def load_sources(db):
    cfg = json.load(open(SOURCES, encoding="utf-8"))
    mins = cfg.get("tiers", {"tier1": 15, "tier2": 360, "tier3": 1440})
    for f in cfg.get("feeds", []):
        u = f["url"]
        db.execute("INSERT OR IGNORE INTO crawl_queue (url_hash, url, domain, tier, priority_score, status) VALUES (?,?,?,?,?, 'feed')",
                   (h(u), u, urlparse(u).netloc, f.get("tier", "tier2"), 5.0))
        db.execute("INSERT OR IGNORE INTO feed_stats (url, category) VALUES (?,?)", (u, f.get("category", "")))
    return mins

SITES = {}      # domain -> {"max_depth", "max_pages", "allow"}: sites NubiliousBot may follow links on (set in sources.json "sites")

def load_sites(db, cfg):
    for site in cfg.get("sites", []):
        u = site["url"]; d = urlparse(u).netloc
        prev = SITES.get(d)
        if prev:      # several entries on one domain (e.g. many Wikipedia portals): add their page budgets, accept any of their patterns
            prev["max_pages"] += int(site.get("max_pages", 200))
            if site.get("allow") and prev["allow"] is not None and prev["allow"].pattern != site["allow"]:
                prev["allow"] = re.compile("(?:" + prev["allow"].pattern + ")|(?:" + site["allow"] + ")")
        else:
            SITES[d] = {"max_depth": int(site.get("max_depth", 1)), "max_pages": int(site.get("max_pages", 200)), "allow": re.compile(site["allow"]) if site.get("allow") else None}
        queue_add(db, u, site.get("tier", "tier3"), 3.0)
        db.execute("INSERT OR IGNORE INTO link_depth (url, depth) VALUES (?, 0)", (u,))
    for sm in cfg.get("sitemaps", []):
        u = sm["url"]
        db.execute("INSERT OR IGNORE INTO crawl_queue (url_hash, url, domain, tier, priority_score, status) VALUES (?,?,?,?,?, 'sitemap')",
                   (h(u), u, urlparse(u).netloc, sm.get("tier", "tier3"), float(sm.get("max_urls", 150))))

def follow_links(db, url, links):
    d = urlparse(url).netloc; cfg = SITES.get(d)
    if not cfg:
        return 0
    row = db.execute("SELECT depth FROM link_depth WHERE url=?", (url,)).fetchone()
    depth = row["depth"] if row else 0
    if depth >= cfg["max_depth"]:
        return 0
    have = db.execute("SELECT count(*) FROM crawl_queue WHERE domain=? AND status IN ('pending','indexed')", (d,)).fetchone()[0]
    added = 0
    for lk in links:
        if have + added >= cfg["max_pages"]:
            break
        if urlparse(lk).netloc != d or (cfg["allow"] and not cfg["allow"].search(lk)):
            continue
        if re.search(r"\.(jpg|jpeg|png|gif|webp|svg|pdf|zip|mp4|mp3|css|js|xml)(\?|$)", lk, re.I):
            continue
        if db.execute("SELECT 1 FROM crawl_queue WHERE url_hash=?", (h(lk),)).fetchone():
            continue
        queue_add(db, lk, "tier3", 1.0)
        db.execute("INSERT OR IGNORE INTO link_depth (url, depth) VALUES (?, ?)", (lk, depth + 1))
        added += 1
    return added

def process_sitemap(db, bot, row, mins):
    url = row["url"]; now = int(time.time()); cap = int(row["priority_score"]) or 150
    res = bot.get(url)
    if res is None:
        return
    db.execute("UPDATE crawl_queue SET last_crawled=? WHERE url=?", (now, url))
    if res[0] == "error" or res[1].status_code != 200:
        log("sitemap failed:", url, res[1] if res[0] == "error" else res[1].status_code); return
    xml = res[1].text
    pages = []
    if "<sitemapindex" in xml:                          # a list of sitemaps: take the first few
        for sub in re.findall(r"<loc>\s*(.*?)\s*</loc>", xml)[:3]:
            r2 = bot.get(sub)
            if r2 and r2[0] == "ok" and r2[1].status_code == 200:
                pages += re.findall(r"<url>(.*?)</url>", r2[1].text, re.S)
    else:
        pages = re.findall(r"<url>(.*?)</url>", xml, re.S)
    items = []
    for blk in pages:
        m = re.search(r"<loc>\s*(.*?)\s*</loc>", blk, re.S)
        lm = re.search(r"<lastmod>\s*(.*?)\s*</lastmod>", blk, re.S)
        if m and m.group(1).startswith("http"):
            items.append((lm.group(1) if lm else "", m.group(1).replace("&amp;", "&")))
    items.sort(reverse=True)                            # newest first
    n = 0
    for lm, lk in items[:cap]:
        if not db.execute("SELECT 1 FROM crawl_queue WHERE url_hash=?", (h(lk),)).fetchone():
            queue_add(db, lk, row["tier"], 1.5); n += 1
    log("sitemap ok: %s (+%d pages queued)" % (url, n))

def process_feed(db, bot, row, mins):
    url, tier = row["url"], row["tier"]
    res = bot.get(url, row["etag"], row["last_modified"])
    now = int(time.time())
    if res is None:
        return
    if res[0] == "error" or res[1].status_code >= 400:
        fc = row["fail_count"] + 1
        db.execute("UPDATE crawl_queue SET fail_count=?, last_crawled=?, status=? WHERE url=?", (fc, now, "feed" if fc < 6 else "dead", url))
        log("feed failed:", url, res[1] if res[0] == "error" else res[1].status_code)
        return
    r = res[1]
    if r.status_code == 304:
        db.execute("UPDATE crawl_queue SET last_crawled=? WHERE url=?", (now, url)); return
    parsed = feedparser.parse(r.content)
    new = 0
    for e in parsed.entries[:60]:
        link = (e.get("link") or "").strip()
        if not link.startswith("http"):
            continue
        if db.execute("SELECT 1 FROM crawl_queue WHERE url_hash=?", (h(link),)).fetchone():
            continue
        title = strip_html(e.get("title", ""))[:300]
        summ = strip_html((e.get("content") or [{}])[0].get("value", "") if e.get("content") else e.get("summary", ""))[:1500]
        pub = (e.get("published") or e.get("updated") or "")[:40]
        img = entry_image(e, link)
        queue_add(db, link, tier, 2.0 if tier == "tier1" else 1.0)
        db.execute("INSERT OR REPLACE INTO page_hint (url,title,summary,image,image_alt,published) VALUES (?,?,?,?,?,?)", (link, title, summ, img, title, pub))
        if title:   # searchable at once from the feed text; the page crawl below adds the full text
            upsert_doc(db, link, {"title": title, "content": summ, "image_url": img, "image_alt": title if img else "", "published": pub})
        new += 1
    st = db.execute("SELECT empty_runs FROM feed_stats WHERE url=?", (url,)).fetchone()
    empty = (st["empty_runs"] + 1) if (new == 0 and st) else 0
    new_tier = tier                                   # self-learning: busy feeds move up, quiet ones move down
    if new >= 8 and tier != "tier1": new_tier = "tier1"
    elif empty >= 4 and tier == "tier1": new_tier = "tier2"; empty = 0
    elif empty >= 6 and tier == "tier2": new_tier = "tier3"; empty = 0
    db.execute("UPDATE feed_stats SET new_last=?, empty_runs=? WHERE url=?", (new, empty, url))
    db.execute("UPDATE crawl_queue SET etag=?, last_modified=?, last_crawled=?, fail_count=0, tier=? WHERE url=?",
               (r.headers.get("ETag"), r.headers.get("Last-Modified"), now, new_tier, url))
    log("feed ok: %s (+%d new)%s" % (url, new, " -> " + new_tier if new_tier != tier else ""))

# ---------------------------------------------------------------- demand (what LEPSA users search for)
def lepsa_demand():
    """Topics LEPSA users asked that the index could not answer (LEPSA_DEMAND_URL + LEPSA_CRON_KEY from the repo secrets). Optional."""
    base, key = env("LEPSA_DEMAND_URL"), env("LEPSA_CRON_KEY")
    if not base or not key:
        return []
    try:
        r = requests.get(base, params={"key": key}, headers={"User-Agent": UA}, timeout=25)
        j = r.json() if r.status_code == 200 else {}
        qs = [str(q).strip() for q in (j.get("queries") or []) if str(q).strip()]
        log("LEPSA asked for %d topics" % len(qs))
        return qs[:40]
    except Exception as e:
        log("demand fetch failed (%s): continuing without" % e)
        return []

WIKI_API = env("NBOT_WIKI_API", "https://en.wikipedia.org/w/api.php")

def queue_wikipedia(db, topics):
    """Each wanted topic: the top Wikipedia article(s) go to the front of the queue (their lead picture is read from og:image)."""
    n = 0
    for t in topics:
        if left() < 60:
            break
        try:
            r = requests.get(WIKI_API, params={"action": "opensearch", "search": t, "limit": 2, "namespace": 0, "format": "json"}, headers={"User-Agent": UA}, timeout=10)
            urls = r.json()[3] if r.status_code == 200 else []
        except Exception:
            urls = []
        for u in urls[:2]:
            if u.startswith("http") and not db.execute("SELECT 1 FROM crawl_queue WHERE url_hash=?", (h(u),)).fetchone():
                queue_add(db, u, "tier3", 30.0); n += 1
        time.sleep(1)
    log("%d Wikipedia pages queued for wanted topics" % n)

def apply_demand(db):
    if not os.path.exists(DEMAND):
        return
    try:
        qs = json.load(open(DEMAND, encoding="utf-8"))
        qs = qs.get("queries", qs) if isinstance(qs, dict) else qs
    except Exception:
        return
    n = 0
    for q in (qs or [])[:50]:
        words = [w for w in re.findall(r"\w{4,}", str(q).lower())][:4]
        if not words:
            continue
        for w in words:
            c = db.execute("UPDATE crawl_queue SET priority_score = priority_score + 5 WHERE status='pending' AND lower(url) LIKE ?", ("%" + w + "%",)).rowcount
            n += max(c, 0)
            for (u,) in db.execute("SELECT url FROM web_index WHERE web_index MATCH ? LIMIT 20", ('"' + w + '"',)).fetchall():
                db.execute("UPDATE crawl_queue SET priority_score = priority_score + 2 WHERE url=? AND status IN ('pending','indexed')", (u,))
    log("demand queries applied (%d queue rows boosted)" % n)


# ---------------------------------------------------------------- what the world is reading (Wikipedia top pages, no key)
TOPVIEWS = env("NBOT_TOPVIEWS_URL", "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/{lang}.wikipedia/all-access/{y}/{m}/{d}")
SKIP_TITLES = re.compile(r"^(Main_Page|Special:|Wikipedia:|Portal:|File:|Help:|Category:|Talk:|Template:|-$)", re.I)

def queue_top_wikipedia(db, limit=int(env("NBOT_TOPWIKI", "250"))):
    """The most read Wikipedia articles of yesterday (English + Hindi) go to the queue, so what many people ask about is already in the index.
    Runs at most once every 12 hours (bot_meta). Pictures come from each page's og:image like any other page."""
    row = db.execute("SELECT v FROM bot_meta WHERE k='top_wiki_run'").fetchone()
    if row and time.time() - float(row["v"]) < 12 * 3600:
        return 0
    d = time.gmtime(time.time() - 86400 * 2)
    n = 0
    for lang in ("en", "hi"):
        try:
            r = requests.get(TOPVIEWS.format(lang=lang, y=time.strftime("%Y", d), m=time.strftime("%m", d), d=time.strftime("%d", d)), headers={"User-Agent": UA}, timeout=15)
            arts = (r.json().get("items") or [{}])[0].get("articles", []) if r.status_code == 200 else []
        except Exception as e:
            log("top wikipedia (%s) failed: %s" % (lang, e)); arts = []
        k = 0
        for a in arts:
            t = str(a.get("article", ""))
            if not t or SKIP_TITLES.search(t):
                continue
            u = "https://%s.wikipedia.org/wiki/%s" % (lang, t)
            if not db.execute("SELECT 1 FROM crawl_queue WHERE url_hash=?", (h(u),)).fetchone():
                queue_add(db, u, "tier3", 8.0); n += 1
            k += 1
            if k >= limit:
                break
    db.execute("INSERT OR REPLACE INTO bot_meta (k,v) VALUES ('top_wiki_run', ?)", (str(time.time()),))
    log("%d top Wikipedia pages queued" % n)
    return n

# ---------------------------------------------------------------- Wikipedia through its API (no HTML crawling, 20 articles per request)
WIKI_API = env("NBOT_WIKI_API", "https://{lang}.wikipedia.org/w/api.php")

def wiki_get(lang, params):
    try:
        r = requests.get(WIKI_API.format(lang=lang), params=dict(params, format="json"), headers={"User-Agent": UA}, timeout=25)
        return r.json() if r.status_code == 200 else None
    except Exception as e:
        log("wikipedia api failed:", e); return None

def queue_wiki_lists(db, cfg):
    """sources.json "wiki_lists": pages like Wikipedia:Vital_articles/Level/4/History. Every article they link goes to the queue (once a week per list)."""
    n = 0
    for page in cfg.get("wiki_lists", []):
        if left() < 120:
            break
        key = "wikilist:" + page
        row = db.execute("SELECT v FROM bot_meta WHERE k=?", (key,)).fetchone()
        if row and time.time() - float(row["v"]) < 7 * 86400:
            continue
        d = wiki_get("en", {"action": "parse", "page": page, "prop": "links", "redirects": 1})
        links = (d or {}).get("parse", {}).get("links", [])
        k = 0
        for l in links:
            if l.get("ns") != 0 or "exists" not in l:
                continue
            t = str(l.get("*", "")).replace(" ", "_")
            if not t or SKIP_TITLES.search(t):
                continue
            u = "https://en.wikipedia.org/wiki/" + quote(t, safe="_(),:'!*-.~")
            if not db.execute("SELECT 1 FROM crawl_queue WHERE url_hash=?", (h(u),)).fetchone():
                queue_add(db, u, "tier3", 5.0); k += 1
        db.execute("INSERT OR REPLACE INTO bot_meta (k,v) VALUES (?,?)", (key, str(time.time())))
        db.commit(); n += k
        log("wiki list %s: %d articles queued" % (page, k)); time.sleep(0.5)
    return n

def wiki_bulk(db, share=0.55):
    """Index queued Wikipedia articles in batches of 20 through the API: intro text + the lead picture (open licence). Uses at most `share` of the run time."""
    stop_at = MAX_RUNTIME * (1 - share)
    done = 0
    while left() > stop_at:
        rows = db.execute("SELECT url FROM crawl_queue WHERE status='pending' AND domain IN ('en.wikipedia.org','hi.wikipedia.org') ORDER BY priority_score DESC LIMIT 200").fetchall()
        rows = [r for r in rows if not SKIP_TITLES.search(unquote(r["url"].rsplit("/wiki/", 1)[-1]))]
        if not rows:
            break
        by = {"en": [], "hi": []}
        for r in rows:
            by["hi" if "hi.wikipedia" in r["url"] else "en"].append(r["url"])
        for lang, urls in by.items():
            for i in range(0, len(urls), 20):
                if left() <= stop_at:
                    return done
                batch = urls[i:i + 20]
                titles = [unquote(u.rsplit("/wiki/", 1)[-1]).replace("_", " ") for u in batch]
                d = wiki_get(lang, {"action": "query", "prop": "extracts|pageimages|info", "exintro": 1, "explaintext": 1, "exlimit": 20, "exchars": 1800,
                                    "piprop": "thumbnail", "pithumbsize": 800, "pilimit": 20, "inprop": "url", "redirects": 1, "titles": "|".join(titles)})
                now = int(time.time())
                q = (d or {}).get("query")
                if not q:
                    for u in batch:
                        db.execute("UPDATE crawl_queue SET fail_count=fail_count+1, last_crawled=?, status=CASE WHEN fail_count>=2 THEN 'blocked' ELSE status END WHERE url=?", (now, u))
                    db.commit(); continue
                alias = {}
                for m in (q.get("normalized") or []): alias[m["from"]] = m["to"]
                for m in (q.get("redirects") or []): alias[m["from"]] = m["to"]
                pages = {p.get("title"): p for p in (q.get("pages") or {}).values()}
                for u, t in zip(batch, titles):
                    t2 = t
                    for _ in range(3):
                        t2 = alias.get(t2, t2)
                    p = pages.get(t2)
                    ex = re.sub(r"\s+", " ", (p or {}).get("extract", "") or "").strip()
                    if p and ex and not re.search(r"may refer to|can refer to|disambiguation", ex[:200], re.I):
                        th = (p.get("thumbnail") or {}).get("source", "")
                        th = th if (th.startswith("https://") and not BAD_PHOTO.search(th.lower()) and not th.lower().endswith(".svg")) else ""
                        upsert_doc(db, u, {"title": p.get("title", t2) + " - Wikipedia", "content": ex, "image_url": th, "image_alt": p.get("title", t2), "published": ""})
                        done += 1
                    db.execute("UPDATE crawl_queue SET status='indexed', last_crawled=?, fail_count=0 WHERE url=?", (now, u))
                db.commit(); time.sleep(0.25)
    return done

# ---------------------------------------------------------------- pages
def fetch_task(bot, r):
    if left() <= 6:
        return (r, "skip", None)
    if not bot.allowed(r["url"]):
        return (r, "robots", None)
    return (r, "res", bot.get(r["url"], r["etag"], r["last_modified"]))

def crawl_pages(db, bot):
    """Pages of different sites are fetched in parallel (WORKERS threads); every single site still gets one request per DOMAIN_DELAY seconds."""
    done = 0
    while left() > 6:
        rows = db.execute("SELECT * FROM crawl_queue WHERE status='pending' ORDER BY priority_score DESC, last_crawled ASC LIMIT 300").fetchall()
        if not rows:
            break
        by = defaultdict(deque)
        for r in rows:
            by[r["domain"]].append(r)
        order = []
        while any(by.values()):                           # round robin between sites
            for d in list(by):
                if by[d]:
                    order.append(by[d].popleft())
        progressed = False
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(fetch_task, bot, r) for r in order]
            for f in as_completed(futs):
                r, kind, res = f.result()
                url = r["url"]; now = int(time.time())
                if kind == "skip":
                    continue
                if kind == "robots":
                    db.execute("UPDATE crawl_queue SET status='blocked', last_crawled=? WHERE url=?", (now, url))
                    db.execute("DELETE FROM web_index WHERE url = ?", (url,))      # robots.txt says no: it is not kept in the index either
                    db.execute("DELETE FROM page_hint WHERE url = ?", (url,)); continue
                if res is None:
                    continue
                progressed = True
                hint = db.execute("SELECT * FROM page_hint WHERE url=?", (url,)).fetchone()
                if res[0] == "error" or res[1].status_code >= 400:
                    fc = r["fail_count"] + 1
                    # after 3 failures the page is given up ("blocked"); its feed text, if any, stays searchable
                    db.execute("UPDATE crawl_queue SET fail_count=?, last_crawled=?, status=? WHERE url=?", (fc, now, "pending" if fc < 3 else "blocked", url))
                    continue
                resp = res[1]
                if resp.status_code == 304:
                    db.execute("UPDATE crawl_queue SET status='indexed', last_crawled=? WHERE url=?", (now, url)); continue
                if "html" not in resp.headers.get("Content-Type", "").lower():
                    db.execute("UPDATE crawl_queue SET status='indexed', last_crawled=? WHERE url=?", (now, url)); continue
                doc = extract_page(resp.text, resp.url)
                if hint:                           # fill gaps from the feed
                    doc["title"] = doc["title"] or hint["title"]
                    if len(doc["content"]) < 200 and hint["summary"]:
                        doc["content"] = (doc["content"] + " " + hint["summary"]).strip()[:4000]
                    if not doc["image_url"] and hint["image"]:
                        doc["image_url"], doc["image_alt"] = hint["image"], hint["image_alt"] or doc["title"]
                    doc["published"] = doc["published"] or hint["published"]
                if doc["title"] and (doc["content"] or doc["image_url"]):
                    upsert_doc(db, url, doc)
                follow_links(db, url, doc.get("links", []))
                db.execute("UPDATE crawl_queue SET etag=?, last_modified=?, last_crawled=?, fail_count=0, status='indexed' WHERE url=?",
                           (resp.headers.get("ETag"), resp.headers.get("Last-Modified"), now, url))
                done += 1
                if done % 20 == 0:
                    db.commit()
        if not progressed:
            break
    return done

def prune(db):
    n = db.execute("SELECT count(*) FROM web_index").fetchone()[0]
    if n > MAX_DOCS:
        cut = n - MAX_DOCS
        db.execute("DELETE FROM web_index WHERE rowid IN (SELECT rowid FROM web_index ORDER BY rowid ASC LIMIT ?)", (cut,))
        db.execute("DELETE FROM crawl_queue WHERE status IN ('indexed','blocked','dead') AND url NOT IN (SELECT url FROM web_index) AND tier IS NOT NULL AND url_hash NOT IN (SELECT url_hash FROM crawl_queue WHERE status='feed')")
        db.execute("DELETE FROM page_hint WHERE url NOT IN (SELECT url FROM web_index)")
        log("pruned %d old documents" % cut)

def main():
    hf_download()
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    mins = load_sources(db)
    load_sites(db, json.load(open(SOURCES, encoding="utf-8")))
    wanted = lepsa_demand()
    if wanted:
        queue_wikipedia(db, wanted)
        db.commit()
    try:
        queue_top_wikipedia(db)
        db.commit()
    except Exception as e:
        log('top wikipedia skipped:', e)
    apply_demand(db)
    cfg_all = json.load(open(SOURCES, encoding="utf-8"))
    try:
        queue_wiki_lists(db, cfg_all)
    except Exception as e:
        log("wiki lists skipped:", e)
    if not db.execute("SELECT 1 FROM bot_meta WHERE k='img_clean_v2'").fetchone() and env("NBOT_IMAGES_ANY") != "1":
        bad = [r["rowid"] for r in db.execute("SELECT rowid, image_url, url FROM web_index WHERE image_url != ''").fetchall() if not img_open(r["image_url"], r["url"]) or BAD_PHOTO.search(urlparse(r["image_url"]).path.lower())]
        for rid in bad:
            db.execute("UPDATE web_index SET image_url='', image_alt='' WHERE rowid=?", (rid,))
        db.execute("INSERT OR REPLACE INTO bot_meta (k,v) VALUES ('img_clean_v2','1')")
        db.commit(); log("%d pictures from non-open sites removed from the index" % len(bad))
    bot = Polite()
    # 1) feeds that are due, round robin by domain
    now = int(time.time())
    feeds = db.execute("SELECT * FROM crawl_queue WHERE status='feed'").fetchall()
    due = [f for f in feeds if now - f["last_crawled"] >= mins.get(f["tier"], 360) * 60 - 60]
    log("%d feeds, %d due" % (len(feeds), len(due)))
    for f in due:
        if left() < 40:
            break
        process_feed(db, bot, f, mins)
        db.commit()
    for sm in db.execute("SELECT * FROM crawl_queue WHERE status='sitemap'").fetchall():     # sitemaps: once per tier interval
        if left() < 40:
            break
        if now - sm["last_crawled"] >= mins.get(sm["tier"], 1440) * 60 - 60:
            process_sitemap(db, bot, sm, mins)
            db.commit()
    # 2a) Wikipedia articles through the API (fast: 20 per request), 2b) other article pages, highest priority first
    try:
        wb = wiki_bulk(db); log("%d Wikipedia articles indexed through the API" % wb); db.commit()
    except Exception as e:
        log("wikipedia bulk skipped:", e)
    pages = crawl_pages(db, bot)
    prune(db)
    db.commit()
    total = db.execute("SELECT count(*) FROM web_index").fetchone()[0]
    withimg = db.execute("SELECT count(*) FROM web_index WHERE image_url != ''").fetchone()[0]
    db.execute("INSERT OR REPLACE INTO bot_meta (k,v) VALUES ('last_run', ?)", (time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),))
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.execute("VACUUM")
    db.close()
    log("pages crawled this run: %d | documents: %d (%d with image) | file %.1f MB" % (pages, total, withimg, os.path.getsize(DB_PATH) / 1e6))
    ok = hf_upload()
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
