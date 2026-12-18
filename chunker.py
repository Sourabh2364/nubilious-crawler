"""Text cleaning, chunking and lightweight BM25 reranking (no embeddings, no GPU, no big libraries)."""
import math
import re
from collections import Counter
from typing import List, Sequence, Tuple

CHUNK_MIN = 1200          # characters
CHUNK_MAX = 1500
OVERLAP = 160             # characters carried into the next chunk so a sentence on the border is not lost
MAX_CHUNKS_PER_URL = 5

_STOP = frozenset("""a an the and or but if then else of to in on at by for with from as is are was were be been being it its this that these those
i you he she we they them his her our your their my me do does did done not no yes so than too very can could should would will just into about over
under again further once here there when where why how all any both each few more most other some such only own same what which who whom""".split())

_WORD = re.compile(r"[A-Za-z0-9_\u00C0-\u024F\u0900-\u097F\u4E00-\u9FFF]+(?:[.\-'][A-Za-z0-9_]+)*")
_FENCE = re.compile(r"^```")


def tokens(text: str) -> List[str]:
    """Lower-case word tokens without stop-words (keeps code-like tokens such as curl_multi or std::vector parts)."""
    out = []
    for w in _WORD.findall((text or "").lower()):
        if len(w) < 2 and not w.isdigit():
            continue
        if w in _STOP:
            continue
        out.append(w)
        if "_" in w or "." in w or "-" in w:                 # curl_multi -> also "curl", "multi"
            out.extend(p for p in re.split(r"[_.\-]", w) if len(p) >= 2 and p not in _STOP)
    return out


def clean_text(md: str) -> str:
    """Normalise whitespace but keep Markdown structure and fenced code blocks untouched."""
    md = (md or "").replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines, in_code, blank = [], False, 0
    for ln in md.split("\n"):
        if _FENCE.match(ln.strip()):
            in_code = not in_code
        if in_code:
            lines.append(ln.rstrip())
            blank = 0
            continue
        ln = re.sub(r"[ \t]+", " ", ln).rstrip()
        if ln == "":
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        lines.append(ln)
    return "\n".join(lines).strip()


def _blocks(md: str) -> List[str]:
    """Split into paragraphs; a fenced code block is ONE block (never cut in the middle by the paragraph split)."""
    blocks, cur, in_code = [], [], False
    for ln in md.split("\n"):
        if _FENCE.match(ln.strip()):
            if not in_code and cur:
                blocks.append("\n".join(cur).strip()); cur = []
            cur.append(ln)
            if in_code:
                blocks.append("\n".join(cur).strip()); cur = []
            in_code = not in_code
            continue
        if in_code:
            cur.append(ln)
        elif ln.strip() == "":
            if cur:
                blocks.append("\n".join(cur).strip()); cur = []
        else:
            cur.append(ln)
    if cur:
        if in_code:
            cur.append("```")                                  # unclosed fence: close it so Markdown stays valid
        blocks.append("\n".join(cur).strip())
    return [b for b in blocks if b]


def _split_big(block: str, limit: int) -> List[str]:
    """A block longer than the limit (huge code block or one giant paragraph) is cut on line / sentence borders."""
    fenced = block.startswith("```")
    head = block.split("\n", 1)[0] if fenced else ""
    body = block
    if fenced:
        body = block.split("\n", 1)[1] if "\n" in block else ""
        if body.rstrip().endswith("```"):
            body = body.rstrip()[:-3]
    parts = body.split("\n") if fenced else re.split(r"(?<=[.!?])\s+", body)
    out, cur = [], ""
    room = limit - (8 + len(head) if fenced else 0)
    for p in parts:
        while len(p) > room:                                   # one single line longer than the limit
            if cur:
                out.append(cur); cur = ""
            out.append(p[:room]); p = p[room:]
        if len(cur) + len(p) + 1 > room and cur:
            out.append(cur); cur = p
        else:
            cur = (cur + ("\n" if fenced else " ") + p) if cur else p
    if cur:
        out.append(cur)
    return [(head + "\n" + o.strip("\n") + "\n```") if fenced else o.strip() for o in out if o.strip()]


def chunk_markdown(md: str, size: int = CHUNK_MAX, min_size: int = CHUNK_MIN, overlap: int = OVERLAP) -> List[str]:
    """Overlapping chunks of about 1,200 to 1,500 characters. Code blocks and tables stay whole when they fit."""
    md = clean_text(md)
    if not md:
        return []
    units: List[str] = []
    for b in _blocks(md):
        units.extend(_split_big(b, size) if len(b) > size else [b])
    chunks, cur = [], ""
    for u in units:
        if cur and len(cur) + len(u) + 2 > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap and not cur.rstrip().endswith("```") else ""
            if tail:                                           # start the overlap on a word border
                sp = tail.find(" ")
                tail = tail[sp + 1:] if 0 <= sp < len(tail) - 20 else ""
            cur = (tail + "\n\n" + u) if tail else u
        else:
            cur = (cur + "\n\n" + u) if cur else u
    if cur:
        if chunks and len(cur) < min_size // 3:                # a tiny last piece joins the previous chunk when there is room
            if len(chunks[-1]) + len(cur) + 2 <= size + 200:
                chunks[-1] = chunks[-1] + "\n\n" + cur
            else:
                chunks.append(cur)
        else:
            chunks.append(cur)
    return chunks


def bm25_rank(query: str, chunks: Sequence[str], extra_docs: Sequence[str] = (), k1: float = 1.4, b: float = 0.75) -> List[Tuple[float, int]]:
    """Return [(score, index)] best first. IDF is computed over `chunks` + `extra_docs` (other pages) so common words count little."""
    q = list(dict.fromkeys(tokens(query)))
    if not q or not chunks:
        return [(0.0, i) for i in range(len(chunks))]
    docs = [tokens(c) for c in chunks]
    corpus = docs + [tokens(d) for d in extra_docs]
    n = len(corpus)
    df = Counter()
    for d in corpus:
        for t in set(d):
            df[t] += 1
    avg = (sum(len(d) for d in corpus) / n) or 1.0
    scored = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        score, hit = 0.0, 0
        dl = len(d) or 1
        for t in q:
            f = tf.get(t, 0)
            if not f:
                continue
            hit += 1
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avg))
        score *= 0.6 + 0.4 * (hit / len(q))                    # reward chunks that cover MORE of the query words
        if chunks[i].count("```") >= 2:
            score *= 1.08                                       # a code example is worth a little more for technical questions
        scored.append((score, i))
    scored.sort(key=lambda x: -x[0])
    return scored


def top_chunks(query: str, chunks: Sequence[str], limit: int = MAX_CHUNKS_PER_URL, extra_docs: Sequence[str] = ()) -> List[Tuple[float, str]]:
    ranked = bm25_rank(query, chunks, extra_docs)
    return [(s, chunks[i]) for s, i in ranked[:limit] if s > 0] or [(0.0, c) for c in chunks[: min(2, limit)]]


def coverage(query: str, text: str) -> float:
    """Share of the query words that appear in the text (0..1)."""
    q = set(tokens(query))
    if not q:
        return 0.0
    have = set(tokens(text))
    return len(q & have) / len(q)


def shingles(text: str, n: int = 5, cap: int = 400) -> set:
    """Set of hashed 5-word windows from the start of a page: a cheap fingerprint to spot mirrors and copied articles."""
    w = [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()[:6000])]
    return {hash(" ".join(w[i:i + n])) for i in range(0, max(0, len(w) - n + 1))} if len(w) >= n else set()


def near_duplicate(a: set, b: set, threshold: float = 0.6) -> bool:
    if not a or not b:
        return False
    return len(a & b) / min(len(a), len(b)) >= threshold
