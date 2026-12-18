"""Turso SQLite cache over the HTTP pipeline API (no local disk, no native libsql driver).

`TursoClient` talks to Turso. The cache class only needs an object with two coroutines, `execute(sql, args)` and `batch(stmts)`,
so tests can plug in an in-memory SQLite backend with the same interface."""
import json
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import httpx

from chunker import coverage, tokens, top_chunks

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS knowledge_cache (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        url TEXT NOT NULL UNIQUE,
        title TEXT,
        source_type TEXT,
        query_topic TEXT,
        clean_chunks TEXT NOT NULL,
        quality_score REAL DEFAULT 0.0,
        is_timeless INTEGER DEFAULT 1,
        created_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_cache_expires ON knowledge_cache(expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_cache_topic ON knowledge_cache(query_topic)",
    """CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
        title, query_topic, clean_chunks, content='knowledge_cache', content_rowid='id')""",
    """CREATE TRIGGER IF NOT EXISTS knowledge_ai AFTER INSERT ON knowledge_cache BEGIN
        INSERT INTO knowledge_fts(rowid, title, query_topic, clean_chunks) VALUES (new.id, new.title, new.query_topic, new.clean_chunks);
    END""",
    """CREATE TRIGGER IF NOT EXISTS knowledge_ad AFTER DELETE ON knowledge_cache BEGIN
        INSERT INTO knowledge_fts(knowledge_fts, rowid, title, query_topic, clean_chunks) VALUES ('delete', old.id, old.title, old.query_topic, old.clean_chunks);
    END""",
    # an upsert that refreshes a row is an UPDATE: without this trigger the search index would keep the OLD text
    """CREATE TRIGGER IF NOT EXISTS knowledge_au AFTER UPDATE ON knowledge_cache BEGIN
        INSERT INTO knowledge_fts(knowledge_fts, rowid, title, query_topic, clean_chunks) VALUES ('delete', old.id, old.title, old.query_topic, old.clean_chunks);
        INSERT INTO knowledge_fts(rowid, title, query_topic, clean_chunks) VALUES (new.id, new.title, new.query_topic, new.clean_chunks);
    END""",
]


class CacheError(Exception):
    pass


def _arg(v: Any) -> Dict[str, Any]:
    if v is None:
        return {"type": "null"}
    if isinstance(v, bool):
        return {"type": "integer", "value": str(int(v))}
    if isinstance(v, int):
        return {"type": "integer", "value": str(v)}
    if isinstance(v, float):
        return {"type": "float", "value": v}
    return {"type": "text", "value": str(v)}


def _cell(c: Dict[str, Any]) -> Any:
    t = c.get("type")
    if t == "null":
        return None
    if t == "integer":
        return int(c["value"])
    if t == "float":
        return float(c["value"])
    return c.get("value")


class TursoClient:
    def __init__(self, url: str, token: str, client: httpx.AsyncClient) -> None:
        base = url.strip().replace("libsql://", "https://", 1).replace("wss://", "https://", 1).rstrip("/")
        self.endpoint = base + "/v2/pipeline"
        self.token = token
        self.client = client

    async def _pipeline(self, stmts: Sequence[Tuple[str, Sequence[Any]]]) -> List[List[Dict[str, Any]]]:
        reqs = [{"type": "execute", "stmt": {"sql": s, "args": [_arg(a) for a in args]}} for s, args in stmts]
        reqs.append({"type": "close"})
        try:
            r = await self.client.post(self.endpoint, json={"requests": reqs}, headers={"Authorization": "Bearer " + self.token}, timeout=httpx.Timeout(8.0, connect=3.0))
        except httpx.HTTPError as e:
            raise CacheError("turso unreachable: " + type(e).__name__) from e
        if r.status_code != 200:
            raise CacheError("turso HTTP %d: %s" % (r.status_code, r.text[:160]))
        out: List[List[Dict[str, Any]]] = []
        for res in r.json().get("results", [])[: len(stmts)]:
            if res.get("type") != "ok":
                raise CacheError("turso error: " + str((res.get("error") or {}).get("message", "unknown"))[:200])
            result = res["response"]["result"]
            cols = [c.get("name") for c in result.get("cols", [])]
            out.append([dict(zip(cols, (_cell(c) for c in row))) for row in result.get("rows", [])])
        return out

    async def execute(self, sql: str, args: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        return (await self._pipeline([(sql, args)]))[0]

    async def batch(self, stmts: Sequence[Tuple[str, Sequence[Any]]]) -> List[List[Dict[str, Any]]]:
        return await self._pipeline(stmts)


def fts_query(query: str, limit: int = 10) -> str:
    """Safe FTS5 MATCH string: every word is quoted (so operators and punctuation in user text can never break the query)."""
    toks = list(dict.fromkeys(t for t in tokens(query) if re.fullmatch(r"[\w\u00C0-\u024F\u0900-\u097F\u4E00-\u9FFF]+", t)))[:limit]
    return " OR ".join('"%s"' % t for t in toks)


class KnowledgeCache:
    def __init__(self, db: Any, ttl_days: int = 14) -> None:
        self.db = db
        self.ttl = int(ttl_days) * 86400
        self._ready = False

    async def ensure_schema(self) -> None:
        if self._ready:
            return
        await self.db.batch([(s, ()) for s in SCHEMA])
        self._ready = True

    async def ping(self) -> bool:
        try:
            await self.db.execute("SELECT 1")
            return True
        except Exception:
            return False

    async def lookup(self, query: str, max_results: int = 6, min_hits: int = 3, min_quality: float = 0.3, now: Optional[int] = None) -> List[Dict[str, Any]]:
        """Cache hit = at least `min_hits` fresh, good records that really cover the question. Otherwise returns []."""
        q = fts_query(query)
        if not q:
            return []
        await self.ensure_schema()
        now = int(now or time.time())
        rows = await self.db.execute(
            "SELECT k.url, k.title, k.source_type, k.query_topic, k.clean_chunks, k.quality_score FROM knowledge_fts f JOIN knowledge_cache k ON k.id = f.rowid "
            "WHERE knowledge_fts MATCH ? AND k.expires_at > ? AND k.quality_score >= ? ORDER BY bm25(knowledge_fts) LIMIT 20",
            (q, now, min_quality))
        hits: List[Dict[str, Any]] = []
        for r in rows:
            try:
                chunks = json.loads(r["clean_chunks"])
            except (TypeError, ValueError):
                continue
            if not isinstance(chunks, list) or not chunks:
                continue
            text = (r["title"] or "") + " " + (r["query_topic"] or "") + " " + " ".join(chunks)      # the topic this page was found for counts too
            if coverage(query, text) < 0.6:                    # FTS matched one common word only: not a real answer
                continue
            best = [c for _, c in top_chunks(query, chunks, 3)]
            hits.append({"url": r["url"], "title": r["title"] or r["url"], "source_type": r["source_type"] or "web", "chunks": best})
        return hits[:max_results] if len(hits) >= min_hits else []

    async def upsert(self, records: Iterable[Dict[str, Any]], now: Optional[int] = None) -> int:
        now = int(now or time.time())
        stmts = []
        for r in records:
            chunks = [c for c in r.get("chunks", []) if c][:5]
            if not chunks:
                continue
            stmts.append((
                "INSERT INTO knowledge_cache (url, title, source_type, query_topic, clean_chunks, quality_score, is_timeless, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(url) DO UPDATE SET title = excluded.title, source_type = excluded.source_type, "
                "query_topic = excluded.query_topic, clean_chunks = excluded.clean_chunks, quality_score = excluded.quality_score, "
                "is_timeless = excluded.is_timeless, created_at = excluded.created_at, expires_at = excluded.expires_at",
                (r["url"], (r.get("title") or "")[:300], r.get("source_type", "web"), (r.get("topic") or "")[:300],
                 json.dumps(chunks, ensure_ascii=False), float(r.get("quality", 0.0)), 1 if r.get("timeless", True) else 0, now, now + self.ttl)))
        if not stmts:
            return 0
        await self.ensure_schema()
        await self.db.batch(stmts)
        return len(stmts)

    async def cleanup(self, now: Optional[int] = None) -> int:
        await self.ensure_schema()
        now = int(now or time.time())
        before = (await self.db.execute("SELECT COUNT(*) AS n FROM knowledge_cache WHERE expires_at < ?", (now,)))[0]["n"]
        if before:
            await self.db.execute("DELETE FROM knowledge_cache WHERE expires_at < ?", (now,))
        return int(before)

    async def export_batches(self, min_quality: float, limit: int, page: int = 100, now: Optional[int] = None):
        """Yield rows in small pages (keyset on id) so a big export never holds the whole table in memory."""
        await self.ensure_schema()
        now = int(now or time.time())
        last, sent = 0, 0
        while sent < limit:
            rows = await self.db.execute(
                "SELECT id, url, title, source_type, query_topic, clean_chunks, quality_score FROM knowledge_cache "
                "WHERE id > ? AND is_timeless = 1 AND quality_score >= ? AND expires_at > ? ORDER BY id LIMIT ?",
                (last, min_quality, now, min(page, limit - sent)))
            if not rows:
                return
            last = rows[-1]["id"]
            sent += len(rows)
            yield rows
