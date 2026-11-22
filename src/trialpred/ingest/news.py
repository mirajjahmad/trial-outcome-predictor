"""Biotech news from free RSS feeds -> `news` table, tagged with readout sentiment.

Feeds are listed in config/news_feeds.csv (name,url) so the owner can add or remove sources.
Fierce Biotech blocks automated clients on its own RSS URL (Cloudflare), so its headlines are read
through a Google News RSS search restricted to fiercebiotech.com. Per-catalyst news uses a Google
News RSS search for the company + drug/trial terms (`search`).
"""

from __future__ import annotations

import csv
import email.utils
import hashlib
import html
import re
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Callable

import httpx

from trialpred import config, readout

FEEDS_FILE = config.PROJECT_ROOT / "config" / "news_feeds.csv"
GOOGLE_NEWS = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"

SCHEMA = (
    "CREATE TABLE IF NOT EXISTS news ("
    " id TEXT PRIMARY KEY, source TEXT, feed TEXT, published TEXT, title TEXT, summary TEXT, url TEXT,"
    " sentiment INTEGER, sentiment_phrase TEXT, query TEXT, fetched_at TEXT)"
)
_TAG = re.compile(r"<[^>]+>")


def load_feeds(path=FEEDS_FILE) -> list[tuple[str, str]]:
    with open(path, encoding="utf-8") as f:
        return [(r["name"], r["url"]) for r in csv.DictReader(f) if r.get("url") and not r["name"].startswith("#")]


def _date(s: str | None) -> str | None:
    if not s:
        return None
    try:
        return email.utils.parsedate_to_datetime(s).date().isoformat()
    except (TypeError, ValueError):
        m = re.match(r"\d{4}-\d{2}-\d{2}", s.strip())
        return m.group(0) if m else None


def _clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", html.unescape(s or "")))).strip()


def parse_feed(xml: str, feed: str) -> list[dict]:
    """RSS 2.0 or Atom -> list of items."""
    root = ET.fromstring(xml)
    atom = "{http://www.w3.org/2005/Atom}"
    items = []
    for it in root.iter("item"):
        src = it.find("source")
        title = _clean(it.findtext("title"))
        source = _clean(src.text) if src is not None and src.text else feed
        if source != feed and title.endswith(f" - {source}"):  # Google News appends " - Publisher"
            title = title[: -len(source) - 3]
        items.append({"title": title, "url": (it.findtext("link") or "").strip(),
                      "published": _date(it.findtext("pubDate")), "summary": _clean(it.findtext("description"))[:1000],
                      "source": source})
    for e in root.iter(f"{atom}entry"):
        link = e.find(f"{atom}link")
        items.append({"title": _clean(e.findtext(f"{atom}title")), "url": link.get("href", "") if link is not None else "",
                      "published": _date(e.findtext(f"{atom}updated") or e.findtext(f"{atom}published")),
                      "summary": _clean(e.findtext(f"{atom}summary"))[:1000], "source": feed})
    for i in items:
        i["feed"] = feed
        # Google News summaries just repeat the headline; classify on the headline plus any real summary
        i["sentiment"], i["sentiment_phrase"] = readout.classify(f"{i['title']}. {i['summary']}")
    return [i for i in items if i["title"]]


def store(conn, items: list[dict], query: str | None = None) -> int:
    conn.execute(SCHEMA)
    rows = [(hashlib.sha1((i["url"] or i["title"]).encode()).hexdigest()[:16], i["source"], i["feed"], i["published"],
             i["title"], i["summary"], i["url"], i["sentiment"], i["sentiment_phrase"], query) for i in items]
    conn.executemany(
        "INSERT OR REPLACE INTO news (id, source, feed, published, title, summary, url, sentiment, sentiment_phrase,"
        " query, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?, datetime('now'))", rows)
    conn.commit()
    return len(rows)


def _client() -> httpx.Client:
    return httpx.Client(timeout=30, follow_redirects=True, headers={"User-Agent": config.USER_AGENT})


def ingest(conn, progress: Callable[[str], None] = print, client: httpx.Client | None = None) -> int:
    """Fetch every configured feed. A failing feed is reported and skipped."""
    client = client or _client()
    total = 0
    for name, url in load_feeds():
        try:
            r = client.get(url)
            r.raise_for_status()
            n = store(conn, parse_feed(r.text, name))
            total += n
            progress(f"{name}: {n} items")
        except (httpx.HTTPError, ET.ParseError) as e:
            progress(f"{name}: skipped ({type(e).__name__}: {str(e)[:80]})")
    return total


def search(conn, query: str, client: httpx.Client | None = None) -> list[dict]:
    """Google News RSS search (free, no key); results are stored with the query that found them."""
    client = client or _client()
    r = client.get(GOOGLE_NEWS.format(q=urllib.parse.quote_plus(query)))
    r.raise_for_status()
    items = parse_feed(r.text, "Google News")
    store(conn, items, query=query)
    return items
