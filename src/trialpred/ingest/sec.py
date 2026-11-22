"""SEC EDGAR 8-K filings for catalyst companies -> `sec_filings` table (optional).

SEC requires automated clients to identify themselves with a contact in the User-Agent, otherwise
it returns 403. Set SEC_USER_AGENT (an app name plus a contact address); without it this step is skipped.
Free; keep under 10 requests/s. Docs: https://www.sec.gov/search-filings/edgar-application-programming-interfaces

8-K items of interest: 8.01 Other Events and 7.01 Reg FD (how most companies furnish topline trial
results), 1.01/1.02 material agreements (partnering), 2.05 restructuring (often follows a failed trial).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable

import httpx

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ITEM_NAMES = {
    "1.01": "material agreement", "1.02": "agreement terminated", "2.02": "results of operations",
    "2.05": "restructuring / exit costs", "5.02": "executive change", "7.01": "Reg FD disclosure",
    "8.01": "other events", "9.01": "exhibits",
}
SCHEMA = (
    "CREATE TABLE IF NOT EXISTS sec_filings ("
    " accession TEXT PRIMARY KEY, ticker TEXT, cik INTEGER, form TEXT, filed TEXT, items TEXT, url TEXT)"
)


def user_agent() -> str | None:
    return os.environ.get("SEC_USER_AGENT") or None


def parse_submissions(js: dict, ticker: str, since: str, forms: tuple[str, ...] = ("8-K",)) -> list[dict]:
    recent = js.get("filings", {}).get("recent", {})
    cik = int(js.get("cik", 0))
    out = []
    for i, form in enumerate(recent.get("form", [])):
        filed = recent["filingDate"][i]
        if form not in forms or filed < since:
            continue
        acc = recent["accessionNumber"][i]
        doc = recent.get("primaryDocument", [""] * (i + 1))[i]
        out.append({
            "accession": acc, "ticker": ticker, "cik": cik, "form": form, "filed": filed,
            "items": recent.get("items", [""] * (i + 1))[i] or "",
            "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}",
        })
    return out


def describe_items(items: str) -> str:
    return ", ".join(ITEM_NAMES.get(x.strip(), x.strip()) for x in items.split(",") if x.strip() and x.strip() != "9.01")


def ingest(conn, tickers: Iterable[str], since: str, progress: Callable[[str], None] = print) -> int:
    ua = user_agent()
    if not ua:
        progress("SEC step skipped: set SEC_USER_AGENT (name and contact e-mail) to enable 8-K filings.")
        return 0
    conn.execute(SCHEMA)
    client = httpx.Client(timeout=30, headers={"User-Agent": ua, "Accept-Encoding": "gzip"})
    cik_by_ticker = {v["ticker"].upper(): int(v["cik_str"]) for v in client.get(TICKERS_URL).raise_for_status().json().values()}
    total = 0
    for t in sorted({t.upper() for t in tickers if t}):
        cik = cik_by_ticker.get(t)
        if not cik:
            continue  # foreign filers (20-F / 6-K) and OTC ADRs often have no 8-Ks
        time.sleep(0.15)
        r = client.get(SUBMISSIONS_URL.format(cik=cik))
        if r.status_code != 200:
            progress(f"SEC {t}: HTTP {r.status_code}")
            continue
        rows = parse_submissions(r.json(), t, since)
        conn.executemany(
            "INSERT OR REPLACE INTO sec_filings VALUES (:accession,:ticker,:cik,:form,:filed,:items,:url)", rows)
        total += len(rows)
    conn.commit()
    progress(f"SEC: {total} 8-K filings stored")
    return total
