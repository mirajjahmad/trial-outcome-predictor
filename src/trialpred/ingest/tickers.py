"""Listed-company universe from the free Nasdaq Trader symbol directory (Nasdaq + NYSE/other US
exchanges), and sponsor -> ticker matching.

SEC's company_tickers.json requires a User-Agent with a contact e-mail, so it is not the default.
Matching = normalised company key equality, plus manual overrides in config/ticker_overrides.csv
(subsidiaries such as Janssen -> JNJ, Genentech -> RHHBY).
"""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path

import httpx

from trialpred import config
from trialpred.textnorm import sponsor_key

SOURCES = {
    "nasdaq": "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
    "other": "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
}
OVERRIDES = config.PROJECT_ROOT / "config" / "ticker_overrides.csv"
_SKIP = re.compile(r"warrant|\bunits?\b|\bright(s)?\b|preferred|\bnotes?\b|debenture|\betf\b|trust\b|fund\b", re.I)


def company_key(name: str | None) -> str | None:
    if not name:
        return None
    s = re.split(r" - |,? Common Stock|,? Ordinary Shares|,? American Depositary|,? Class [A-C]\b|\(new\)| ADS\b",
                 name, maxsplit=1, flags=re.I)[0]
    k = sponsor_key(s)
    if not k:
        return None
    k = " ".join(w for w in k.split() if w not in {"and", "co", "s", "a"})
    return k or None


def parse_symbol_file(text: str) -> list[dict]:
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("File Creation Time")]
    rows = list(csv.DictReader(lines, delimiter="|"))
    out = []
    for r in rows:
        sym = r.get("Symbol") or r.get("ACT Symbol")
        name = r.get("Security Name") or ""
        if not sym or r.get("ETF") == "Y" or r.get("Test Issue") == "Y" or _SKIP.search(name):
            continue
        if "." in sym or "$" in sym:  # share classes / preferreds
            continue
        out.append({"ticker": sym, "name": name.strip(), "key": company_key(name)})
    return out


def ingest(conn: sqlite3.Connection, progress=print) -> int:
    rows: list[dict] = []
    with httpx.Client(headers={"User-Agent": config.USER_AGENT}, timeout=60) as c:
        for exch, url in SOURCES.items():
            r = c.get(url)
            r.raise_for_status()
            rows += [dict(x, exchange=exch) for x in parse_symbol_file(r.text)]
    conn.execute("DROP TABLE IF EXISTS listed_companies")
    conn.execute("CREATE TABLE listed_companies (ticker TEXT PRIMARY KEY, name TEXT, key TEXT, exchange TEXT)")
    conn.executemany(
        "INSERT OR IGNORE INTO listed_companies VALUES (?,?,?,?)",
        [(r["ticker"], r["name"], r["key"], r["exchange"]) for r in rows],
    )
    conn.commit()
    progress(f"{len(rows)} listed companies stored")
    return len(rows)


def load_overrides(path: Path = OVERRIDES) -> list[tuple[re.Pattern, str]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [(re.compile(r["sponsor_pattern"], re.I), r["ticker"]) for r in csv.DictReader(fh)]


class TickerMatcher:
    def __init__(self, conn: sqlite3.Connection, overrides_path: Path = OVERRIDES):
        try:
            rows = conn.execute("SELECT ticker, key FROM listed_companies ORDER BY length(ticker)").fetchall()
        except sqlite3.OperationalError:
            rows = []
        self.by_key: dict[str, str] = {}
        for t, k in rows:
            if k and k not in self.by_key:
                self.by_key[k] = t
        self.overrides = load_overrides(overrides_path)

    def match(self, sponsor: str | None) -> str | None:
        if not sponsor:
            return None
        for pat, t in self.overrides:
            if pat.search(sponsor):
                return t or None  # empty ticker = known private company
        return self.by_key.get(company_key(sponsor) or "")
