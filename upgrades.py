"""Score upgrades for the main arm (2026-12-13).

1. Numeric/discrete distributions: shrink over-wide forecasts toward the median.
2. Market data: free Yahoo Finance closes for stock tickers and currency pairs
   named in the question, appended to the research as an anchor.
3. Model mix: rotate the forecasting model per prediction (e.g. 1 strong + 2 cheap).

Everything here is pure or network-optional so it can be tested offline.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# ---- 1. Numeric narrowing -------------------------------------------------------

# Largest allowed (p90 - p10) as a share of the question's range. The bot lost most
# of its points (2026-10-22..12-02, 21 numeric/discrete questions, -57.8 spot peer)
# by spreading p10..p90 over ~90% of the range.
DEFAULT_MAX_SPAN_RATIO = 0.5

# Binary forecasts moved toward "no" in log-odds. Off by default: on the 35 resolved
# MiniBench binaries (2026-10..12) a -0.4 shift gained +145 peer in total, but all of it
# came from the later half (yes rate 3/18); on the earlier half (yes rate 7/17) it lost
# -19. See rescore.py and README "Peer score re-scoring".
BINARY_SHIFT_VARIANT = -0.4


def logit_shift(p: float, shift: float, lo: float = 0.01, hi: float = 0.99) -> float:
    """Move probability p by `shift` in log-odds, then clamp to [lo, hi]."""
    p = min(1 - 1e-6, max(1e-6, p))
    out = 1 / (1 + math.exp(-(math.log(p / (1 - p)) + shift)))
    return min(hi, max(lo, out))


def _value_at(points: list[tuple[float, float]], pct: float) -> float:
    """Linear interpolation of a value at percentile pct from sorted (pct, value)."""
    if pct <= points[0][0]:
        return points[0][1]
    for (p0, v0), (p1, v1) in zip(points, points[1:]):
        if p0 <= pct <= p1:
            if p1 == p0:
                return v0
            return v0 + (v1 - v0) * (pct - p0) / (p1 - p0)
    return points[-1][1]


def narrow_percentiles(
    points: list[tuple[float, float]],
    lower_bound: float | None,
    upper_bound: float | None,
    *,
    zero_point: float | None = None,
    open_lower_bound: bool = False,
    open_upper_bound: bool = False,
    max_span_ratio: float = DEFAULT_MAX_SPAN_RATIO,
) -> tuple[list[tuple[float, float]], float | None]:
    """Shrink (pct, value) points toward the median when p10..p90 covers more than
    max_span_ratio of [lower_bound, upper_bound]. Returns (points, factor) where
    factor is None when nothing changed. Order is preserved because every value is
    scaled by the same positive factor around the median.

    Log-scaled questions (zero_point set) are left alone: a linear width test would
    misjudge them. So are questions with an open bound: their values may sit outside
    [lower, upper] and shrinking can move a percentile across a bound the SDK checks
    (Codex review of PR #7). Every point must already lie inside the bounds.
    """
    if (
        not points
        or lower_bound is None
        or upper_bound is None
        or zero_point is not None
        or open_lower_bound
        or open_upper_bound
        or not math.isfinite(lower_bound)
        or not math.isfinite(upper_bound)
        or upper_bound <= lower_bound
        or max_span_ratio <= 0
    ):
        return points, None
    pts = sorted(points)
    if any(not lower_bound <= v <= upper_bound for _, v in pts):
        return points, None
    span = _value_at(pts, 0.9) - _value_at(pts, 0.1)
    ratio = span / (upper_bound - lower_bound)
    if ratio <= max_span_ratio:
        return points, None
    factor = max_span_ratio / ratio
    median = _value_at(pts, 0.5)
    return [(p, median + (v - median) * factor) for p, v in pts], factor


# ---- 2. Market data -------------------------------------------------------------

# Words that make a parenthesised acronym likely to be a stock ticker. "price" alone
# is not enough: "Climate Action Tracker (CAT) ... price" is not a stock (PR #7 review).
_STOCK_WORDS = re.compile(
    r"\b(stock|stocks|shares?|share price|close at|closing price|ticker|"
    r"NYSE|NASDAQ|market cap(?:italization)?)\b",
    re.IGNORECASE,
)
# "(NVDA)", "(BRK.B)", "ticker: TSLA", "NASDAQ: AAPL"
_TICKER = re.compile(
    r"\(([A-Z]{1,5}(?:\.[A-Z]{1,2})?)\)"
    r"|\b(?:ticker|NASDAQ|NYSE|symbol)\s*[:：]\s*([A-Z]{1,5}(?:\.[A-Z]{1,2})?)\b"
)
_CURRENCIES = (
    "USD|EUR|JPY|GBP|CNY|KRW|CHF|AUD|CAD|INR|BRL|RUB|TRY|MXN|HKD|SGD|SEK|NOK|ZAR|ARS"
)
_PAIR = re.compile(rf"\b({_CURRENCIES})\s*/\s*({_CURRENCIES})\b")
# Parenthesised acronyms that are not tickers.
_NOT_TICKERS = {
    "UN", "US", "USA", "UK", "EU", "GDP", "CPI", "WHO", "IMF", "ECB", "FED", "NATO",
    "AI", "CEO", "IPO", "ETF", "OPEC", "SEC", "FDA", "BLS", "NBS", "CDC", "PPI",
    "PMI", "ID", "UTC", "EST", "ET", "PT",
}
MAX_SYMBOLS = 3


def find_market_symbols(text: str) -> list[str]:
    """Yahoo Finance symbols for tickers and currency pairs named in the text."""
    symbols: list[str] = []
    for a, b in _PAIR.findall(text):
        if a != b:
            symbols.append(f"{a}{b}=X")
    if _STOCK_WORDS.search(text):
        for m in _TICKER.finditer(text):
            sym = m.group(1) or m.group(2)
            if sym and sym not in _NOT_TICKERS and sym not in _CURRENCIES.split("|"):
                symbols.append(sym.replace(".", "-"))
    seen: list[str] = []
    for s in symbols:
        if s not in seen:
            seen.append(s)
    return seen[:MAX_SYMBOLS]


def fetch_yahoo_closes(symbol: str, days: int = 10, timeout: float = 10.0) -> dict:
    """Recent daily closes from Yahoo's public chart endpoint (no key)."""
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?range={days}d&interval=1d"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    return parse_yahoo_chart(data)


def _is_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse_yahoo_chart(data: dict) -> dict:
    result = data["chart"]["result"][0]
    meta = result.get("meta", {})
    closes = result["indicators"]["quote"][0]["close"]
    rows = [
        (datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d"), float(c))
        for t, c in zip(result.get("timestamp") or [], closes)
        if _is_number(c)
    ]
    if not rows:
        raise ValueError("no closes")
    return {
        "symbol": meta.get("symbol"),
        "name": meta.get("longName") or meta.get("shortName") or "",
        "currency": meta.get("currency") or "",
        "last_price": (
            float(meta["regularMarketPrice"]) if _is_number(meta.get("regularMarketPrice")) else None
        ),
        "rows": rows,
    }


def format_market_block(quotes: list[dict], fetched_at: datetime) -> str:
    if not quotes:
        return ""
    lines = [
        "## Market data (Yahoo Finance daily closes, fetched "
        f"{fetched_at.strftime('%Y-%m-%d %H:%M UTC')})",
        "Use the latest value as the anchor for 'the outcome if nothing changed'.",
    ]
    for q in quotes:
        closes = ", ".join(f"{d} {c:,.6g}" for d, c in q["rows"][-7:])
        name = f" ({q['name']})" if q["name"] else ""
        last = q["last_price"]
        last_txt = f"; latest price {last:,.6g}" if last is not None else ""
        lines.append(f"- {q['symbol']}{name}, {q['currency']}: {closes}{last_txt}")
    return "\n".join(lines)


async def market_data_block(text: str, fetch=fetch_yahoo_closes) -> str:
    """Market block for the question text, or "" when nothing matched or all failed.
    Never raises: missing market data must not block a forecast."""
    try:
        symbols = find_market_symbols(text)
        quotes = []
        for s in symbols:
            try:
                quotes.append(await asyncio.to_thread(fetch, s))
            except Exception as e:
                logger.warning(f"MARKET_DATA_FAILED {s}: {e!r}")
        return format_market_block(quotes, datetime.now(timezone.utc))
    except Exception as e:  # formatting or parsing surprises must not stop a forecast
        logger.warning(f"MARKET_DATA_FAILED block: {e!r}")
        return ""


# ---- 3. Model mix ---------------------------------------------------------------


class ModelRotation:
    """Hands out models per key (a Metaculus post): the n-th forecast call for a key
    gets models[n] while n < len(models), and the last model after that. With
    models = [strong, cheap, cheap] a post gets at most one strong forecast in this
    process, even when it is a conditional question with several sub-questions or is
    forecast twice (PR #7 review). Counts are never reset."""

    def __init__(self, models: list) -> None:
        if not models:
            raise ValueError("ModelRotation needs at least one model")
        self.models = list(models)
        self._counts: dict[object, int] = {}

    def next(self, key: object):
        n = self._counts.get(key, 0)
        self._counts[key] = n + 1
        return self.models[min(n, len(self.models) - 1)]


# ---- 4. Prediction markets (2026-12-13) ------------------------------------------
# Manifold's public search API (no key). Polymarket's API was unreachable from the
# bot PC on 2026-12-13, so it is not used. Search is fuzzy, so markets are kept only
# when they share enough distinctive words with the question.

_STOPWORDS = {
    "will", "what", "when", "which", "who", "whom", "does", "the", "and", "for", "from",
    "with", "that", "this", "than", "more", "less", "before", "after", "between", "into",
    "over", "under", "about", "above", "below", "have", "has", "been", "being", "their",
    "there", "they", "least", "most", "much", "many", "how", "according", "report",
    "reported", "official", "data", "value", "close", "closing", "end", "date", "year",
    "month", "week", "day", "per", "cent", "percent", "number", "total", "first", "last",
    "next", "new", "any", "its", "his", "her", "out", "not", "yes",
}
MIN_SHARED_WORDS = 2
MIN_SHARED_SHARE = 0.4
MAX_MARKETS = 3


def keywords(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z\-']+", text)
    out: list[str] = []
    for w in words:
        lw = w.lower().strip("-'")
        if len(lw) > 2 and lw not in _STOPWORDS and lw not in out:
            out.append(lw)
    return out


def relevant_markets(question_text: str, markets: list[dict]) -> list[dict]:
    """Open binary markets sharing enough distinctive words with the question."""
    q_words = set(keywords(question_text))
    if not q_words:
        return []
    kept = []
    for m in markets:
        if m.get("isResolved") or m.get("outcomeType") != "BINARY":
            continue
        prob = m.get("probability")
        if not _is_number(prob):
            continue
        shared = q_words & set(keywords(str(m.get("question", ""))))
        if len(shared) >= MIN_SHARED_WORDS and len(shared) / len(q_words) >= MIN_SHARED_SHARE:
            kept.append({**m, "_shared": len(shared)})
    kept.sort(key=lambda m: (-m["_shared"], -(m.get("volume") or 0)))
    return kept[:MAX_MARKETS]


def search_manifold(term: str, timeout: float = 10.0) -> list[dict]:
    url = "https://api.manifold.markets/v0/search-markets?" + urllib.parse.urlencode(
        {"term": term, "limit": 20, "filter": "open"}
    )
    req = urllib.request.Request(url, headers={"User-Agent": "metac-bot"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    return data if isinstance(data, list) else []


def format_prediction_markets(markets: list[dict], fetched_at: datetime) -> str:
    if not markets:
        return ""
    lines = [
        f"## Prediction markets (Manifold, fetched {fetched_at.strftime('%Y-%m-%d %H:%M UTC')})",
        "These may ask a slightly different question. Use one only if it is about the same "
        "event and resolution; play-money markets with little volume are weak evidence.",
    ]
    for m in markets:
        vol = m.get("volume")
        vol_txt = f", volume {vol:,.0f}" if _is_number(vol) else ""
        lines.append(f"- \"{m.get('question', '')}\": {m['probability']:.0%}{vol_txt} ({m.get('url', '')})")
    return "\n".join(lines)


async def prediction_market_block(question_text: str, search=search_manifold) -> str:
    """Never raises: missing market data must not block a forecast."""
    try:
        words = keywords(question_text)
        if len(words) < MIN_SHARED_WORDS:
            return ""
        markets = await asyncio.to_thread(search, " ".join(words[:6]))
        return format_prediction_markets(
            relevant_markets(question_text, markets), datetime.now(timezone.utc)
        )
    except Exception as e:
        logger.warning(f"PREDICTION_MARKETS_FAILED: {e!r}")
        return ""


# ---- 5. Free-tier model quota (2026-12-13) ---------------------------------------
# Google AI Studio's free tier for gemini-4-hydrogen allowed 5 requests/minute and
# 20/day per project (AI Studio screen, 2026-12-13). Days reset at midnight Pacific
# time; we use UTC-8 all year, which during PDT resets an hour after Google does
# (safe side). The count lives in a file because each scheduled run is a new process.

PACIFIC = timezone(timedelta(hours=-8))


class DailyQuota:
    def __init__(self, path: Path, daily_cap: int, min_interval_s: float, clock=None) -> None:
        self.path = Path(path)
        self.daily_cap = daily_cap
        self.min_interval_s = min_interval_s
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    def _today(self) -> str:
        return self._clock().astimezone(PACIFIC).strftime("%Y-%m-%d")

    def used_today(self) -> int:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        if not isinstance(data, dict) or data.get("date") != self._today():
            return 0
        used = data.get("used")
        return used if isinstance(used, int) and used >= 0 else 0

    def take(self) -> bool:
        """Count one request if today's cap allows it. Counted before the call, so a
        failed request still uses a slot, as it does at Google."""
        used = self.used_today()
        if used >= self.daily_cap:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"date": self._today(), "used": used + 1}), encoding="utf-8"
            )
        except OSError as e:
            logger.warning(f"FREE_QUOTA_WRITE_FAILED: {e!r}")
            return False  # cannot count, so do not spend
        return True

    async def wait_turn(self, monotonic=None, sleep=asyncio.sleep) -> None:
        """Space calls at least min_interval_s apart within this process."""
        now_fn = monotonic or __import__("time").monotonic
        async with self._lock:
            wait = self._last_call + self.min_interval_s - now_fn()
            if wait > 0:
                await sleep(wait)
            self._last_call = now_fn()


# ---- 6. Resolution-criteria search terms (2026-12-13) ----------------------------
# AskNews was searched with the question title only. The worst loss in our log
# (Dail Second Stage, -50.9) hinged on names and dates that are in the resolution
# criteria, not the title. Same number of AskNews calls: the terms are appended to
# the one query the library already sends.

MAX_CRITERIA_TERMS = 8
_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
)
_DATE_RE = re.compile(
    rf"\b(?:\d{{1,2}} (?:{_MONTHS})(?: \d{{4}})?|(?:{_MONTHS}) \d{{1,2}}(?:, \d{{4}})?)\b"
)
_NAME_RE = re.compile(r"\b(?:[A-Z][\w'À-ɏ\-]+|[A-Z]{2,}\d*)(?: (?:[A-Z][\w'À-ɏ\-]+|of|de|for))*")
_GENERIC = {
    "The", "This", "If", "In", "On", "For", "A", "An", "It", "Any", "Otherwise", "Yes",
    "No", "Note", "Questions", "Question", "Metaculus", "UTC", "Resolution", "Resolves",
    "Will", "What", "When", "Which", "How", "Who", "Each", "All", "See", "Fine", "Print",
}


def criteria_terms(title: str, *texts: str | None) -> list[str]:
    """Dates and proper names from the criteria that the title does not already have."""
    title_l = title.lower()
    out: list[str] = []

    def add(term: str) -> None:
        term = term.strip(" .,;:")
        words = term.split()
        while words and words[0] in _GENERIC:
            words = words[1:]
        while words and words[-1] in ("of", "de", "for"):
            words = words[:-1]
        term = " ".join(words)
        if len(term) < 3 or term.lower() in title_l:
            return
        if any(term.lower() in t.lower() for t in out):
            return  # already covered, e.g. "December" inside "December 31, 2026"
        out.append(term)

    for text in texts:
        if not text:
            continue
        for m in _DATE_RE.finditer(text):
            add(m.group(0))
        for m in _NAME_RE.finditer(text):
            add(m.group(0))
        if len(out) >= MAX_CRITERIA_TERMS:
            break
    return out[:MAX_CRITERIA_TERMS]


def criteria_query(title: str, criteria: str | None, fine_print: str | None) -> str:
    terms = criteria_terms(title, criteria, fine_print)
    return f"{title} ({'; '.join(terms)})" if terms else title


# ---- 7. Resolution source pages (2026-12-13) --------------------------------------
# Many questions name the page that decides them (a statistics office, a court list,
# a press release). Reading its current text gives the latest value that news search
# often misses. Free: plain HTTP. Pages that fail, are not text, or are huge are skipped.

MAX_SOURCE_URLS = 2
MAX_SOURCE_BYTES = 1_500_000
MAX_SOURCE_CHARS = 2500  # per page; ~1.3k tokens for 2 pages
_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\}]+")
_SKIP_HOSTS = ("metaculus.com", "twitter.com", "x.com", "facebook.com", "instagram.com",
               "youtube.com", "tiktok.com", "linkedin.com")


def source_urls(*texts: str | None) -> list[str]:
    out: list[str] = []
    for text in texts:
        for u in _URL_RE.findall(text or ""):
            u = u.rstrip(".,;:!?*_")
            host = urllib.parse.urlparse(u).netloc.lower()
            if not host or any(host == h or host.endswith("." + h) for h in _SKIP_HOSTS):
                continue
            if u.lower().endswith((".pdf", ".xlsx", ".xls", ".zip", ".csv", ".png", ".jpg")):
                continue
            if u not in out:
                out.append(u)
    return out[:MAX_SOURCE_URLS]


def html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|noscript|svg|head|nav|footer)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h[1-6])>", "\n", html)
    text = re.sub(r"<[^>]+>", " ", html)
    import html as _html

    text = _html.unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def fetch_page_text(url: str, timeout: float = 15.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (metac-bot)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ctype = (r.headers.get("Content-Type") or "").lower()
        if not any(t in ctype for t in ("text/html", "text/plain", "json", "xml")):
            raise ValueError(f"not text: {ctype or 'unknown'}")
        raw = r.read(MAX_SOURCE_BYTES + 1)
        if len(raw) > MAX_SOURCE_BYTES:
            raise ValueError("page too large")
        charset = r.headers.get_content_charset() or "utf-8"
    text = raw.decode(charset, errors="replace")
    return html_to_text(text) if "html" in ctype or "<html" in text[:500].lower() else text


def useful_text(text: str) -> str:
    """Drop menu-like short lines so the truncated snippet holds content."""
    keep = [
        ln.strip() for ln in text.splitlines()
        if len(ln.split()) >= 6 or (re.search(r"\d", ln) and len(ln.split()) >= 2)
    ]
    return "\n".join(keep)


def format_source_pages(pages: list[tuple[str, str]], fetched_at: datetime) -> str:
    if not pages:
        return ""
    parts = [
        f"## Resolution source pages (fetched {fetched_at.strftime('%Y-%m-%d %H:%M UTC')})",
        "Current text of pages named in the resolution criteria, truncated. They may be "
        "out of date or not yet updated for the period in question.",
    ]
    for url, text in pages:
        snippet = text[:MAX_SOURCE_CHARS]
        more = " [...]" if len(text) > MAX_SOURCE_CHARS else ""
        parts.append(f"### {url}\n{snippet}{more}")
    return "\n\n".join(parts)


async def source_pages_block(*texts: str | None, fetch=fetch_page_text) -> str:
    """Never raises: a page that cannot be read is skipped."""
    pages: list[tuple[str, str]] = []
    try:
        for url in source_urls(*texts):
            try:
                text = await asyncio.to_thread(fetch, url)
            except Exception as e:
                logger.info(f"SOURCE_PAGE_SKIPPED {url}: {e!r}")
                continue
            text = useful_text(text or "")
            if len(text) >= 200:
                pages.append((url, text))
        return format_source_pages(pages, datetime.now(timezone.utc))
    except Exception as e:
        logger.warning(f"SOURCE_PAGES_FAILED: {e!r}")
        return ""


# ---- 8. Similar resolved Metaculus questions (2026-12-13) -------------------------
# MiniBench repeats question templates (weekly InfoGripe bulletins, weekly case
# counts, stock closes). The outcomes of earlier questions in the same series are a
# free reference class. Metaculus API with the bot's own token; never raises.

MAX_SIMILAR = 3
MIN_SIMILAR_SHARED = 3
MIN_SIMILAR_SHARE = 0.5


def similar_candidates(title: str, posts: list[dict], exclude_post_id: int | None) -> list[dict]:
    q_words = set(keywords(title))
    if len(q_words) < MIN_SIMILAR_SHARED:
        return []
    kept = []
    for p in posts:
        if not isinstance(p, dict) or p.get("id") == exclude_post_id:
            continue
        if p.get("status") != "resolved":
            continue
        shared = q_words & set(keywords(str(p.get("title", ""))))
        if len(shared) >= MIN_SIMILAR_SHARED and len(shared) / len(q_words) >= MIN_SIMILAR_SHARE:
            kept.append({**p, "_shared": len(shared)})
    kept.sort(key=lambda p: -p["_shared"])
    return kept[:MAX_SIMILAR]


def _metaculus_json(path: str, token: str | None, timeout: float = 20.0):
    headers = {"User-Agent": "metac-bot"}
    if token:
        headers["Authorization"] = f"Token {token}"
    req = urllib.request.Request("https://www.metaculus.com" + path, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def format_resolution(q: dict) -> str | None:
    res = q.get("resolution")
    if res is None or res in ("annulled", "ambiguous"):
        return None
    unit = q.get("unit") or ""
    return f"{res} {unit}".strip()


def format_similar(rows: list[tuple[str, str, str]]) -> str:
    if not rows:
        return ""
    lines = [
        "## Similar resolved Metaculus questions",
        "Earlier questions with similar titles and how they resolved. Same series is a "
        "useful reference class; check that the definition and period really match.",
    ]
    for closed, title, res in rows:
        lines.append(f"- ({closed}) {title} -> resolved: {res}")
    return "\n".join(lines)


async def similar_questions_block(
    title: str, exclude_post_id: int | None, token: str | None, get_json=_metaculus_json
) -> str:
    try:
        words = keywords(title)
        if len(words) < MIN_SIMILAR_SHARED:
            return ""
        query = urllib.parse.urlencode(
            {"search": " ".join(words[:6]), "statuses": "resolved", "limit": 10}
        )
        found = await asyncio.to_thread(get_json, f"/api/posts/?{query}", token)
        cands = similar_candidates(title, (found or {}).get("results", []), exclude_post_id)
        rows = []
        for p in cands:
            try:
                detail = await asyncio.to_thread(get_json, f"/api/posts/{p['id']}/", token)
            except Exception as e:
                logger.info(f"SIMILAR_DETAIL_SKIPPED {p.get('id')}: {e!r}")
                continue
            q = (detail or {}).get("question") or {}
            res = format_resolution(q)
            if res is None:
                continue
            closed = str(q.get("scheduled_close_time") or "")[:10]
            rows.append((closed, str(detail.get("title", p.get("title", ""))), res))
            await asyncio.sleep(1)
        return format_similar(rows)
    except Exception as e:
        logger.warning(f"SIMILAR_QUESTIONS_FAILED: {e!r}")
        return ""
