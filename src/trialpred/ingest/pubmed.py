"""PubMed E-utilities -> `publications` table (papers linked to a trial by its NCT number).

PubMed indexes registry numbers in the Secondary Source ID field, so `NCT01234567[si]` finds
papers that report a given trial. For each paper we keep the title, journal, date and the
abstract's conclusion, and tag it with the rule-based readout sentiment (trialpred.readout).
Protocol / design papers are kept but marked (sentiment 0) because they say nothing about outcome.

Free; no key needed (3 requests/s). Set NCBI_API_KEY for 10 requests/s.
Docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
"""

from __future__ import annotations

import os
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable

import httpx

from trialpred import config, readout

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
NCT_RE = re.compile(r"NCT\d{8}")
DESIGN_RE = re.compile(r"\b(design|rationale|protocol|baseline characteristics|methodology)\b", re.I)

SCHEMA = (
    "CREATE TABLE IF NOT EXISTS publications ("
    " pmid TEXT, nct_id TEXT, title TEXT, journal TEXT, pub_date TEXT, pub_types TEXT,"
    " conclusion TEXT, is_design INTEGER, sentiment INTEGER, sentiment_phrase TEXT,"
    " PRIMARY KEY (pmid, nct_id))"
)
SEARCHED = "CREATE TABLE IF NOT EXISTS pubmed_searched (nct_id TEXT PRIMARY KEY, searched_at TEXT, n_found INTEGER)"


class EUtils:
    def __init__(self, client: httpx.Client | None = None):
        self.key = os.environ.get("NCBI_API_KEY")
        self.delay = 0.11 if self.key else 0.35
        self.client = client or httpx.Client(timeout=60, headers={"User-Agent": config.USER_AGENT})
        self._last = 0.0

    def _get(self, endpoint: str, params: dict) -> httpx.Response:
        params = {**params, "tool": "trialpred"}
        if self.key:
            params["api_key"] = self.key
        for attempt in range(4):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            r = self.client.post(BASE + endpoint, data=params)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        r.raise_for_status()
        return r

    def search_ncts(self, ncts: list[str]) -> list[str]:
        term = " OR ".join(f"{n}[si]" for n in ncts)
        r = self._get("esearch.fcgi", {"db": "pubmed", "term": term, "retmax": 5000, "retmode": "json"})
        return r.json()["esearchresult"].get("idlist", [])

    def fetch(self, pmids: list[str]) -> str:
        return self._get("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"}).text


def _text(el: ET.Element | None) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def parse_articles(xml: str, wanted: set[str] | None = None) -> list[dict]:
    """One dict per (paper, NCT id) pair. `wanted` restricts to the trials we searched for."""
    rows = []
    for art in ET.fromstring(xml).iter("PubmedArticle"):
        pmid = _text(art.find(".//MedlineCitation/PMID"))
        a = art.find(".//Article")
        if a is None:
            continue
        title = _text(a.find("ArticleTitle"))
        abstract_parts = a.findall("Abstract/AbstractText")
        conclusion = " ".join(
            _text(p) for p in abstract_parts if (p.get("Label") or p.get("NlmCategory") or "").upper().startswith("CONCLU")
        )
        full_abstract = " ".join(_text(p) for p in abstract_parts)
        if not conclusion:  # unstructured abstract: use the last two sentences
            conclusion = " ".join(re.split(r"(?<=[.!?])\s+", full_abstract)[-2:])
        ncts = {_text(x) for x in art.iter("AccessionNumber") if NCT_RE.fullmatch(_text(x))}
        ncts |= set(NCT_RE.findall(full_abstract + " " + title))
        if wanted is not None:
            ncts &= wanted
        y = _text(a.find("Journal/JournalIssue/PubDate/Year")) or _text(art.find(".//ArticleDate/Year"))
        m = _text(a.find("Journal/JournalIssue/PubDate/Month")) or "01"
        months = {k: f"{i:02d}" for i, k in enumerate(
            ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
        m = months.get(m[:3].lower(), m.zfill(2) if m.isdigit() else "01")
        pub_types = "|".join(_text(p) for p in a.findall("PublicationTypeList/PublicationType"))
        is_design = bool(DESIGN_RE.search(title)) or "Clinical Trial Protocol" in pub_types
        sent, phrase = (0, "") if is_design else readout.classify(f"{title}. {conclusion}")
        for nct in sorted(ncts):
            rows.append({
                "pmid": pmid, "nct_id": nct, "title": title, "journal": _text(a.find("Journal/Title")),
                "pub_date": f"{y}-{m}-01" if y else None, "pub_types": pub_types,
                "conclusion": conclusion[:2000], "is_design": int(is_design),
                "sentiment": sent, "sentiment_phrase": phrase,
            })
    return rows


def ingest(conn, nct_ids: Iterable[str], batch: int = 40, skip_searched: bool = True,
           progress: Callable[[str], None] = print, eutils: EUtils | None = None) -> int:
    """Search PubMed for each NCT id (in batches) and store linked papers. Returns rows stored."""
    conn.execute(SCHEMA)
    conn.execute(SEARCHED)
    ids = sorted(set(nct_ids))
    if skip_searched:
        done = {r[0] for r in conn.execute("SELECT nct_id FROM pubmed_searched")}
        ids = [n for n in ids if n not in done]
    eu = eutils or EUtils()
    total = 0
    for i in range(0, len(ids), batch):
        chunk = ids[i : i + batch]
        pmids = eu.search_ncts(chunk)
        rows = []
        for j in range(0, len(pmids), 200):
            rows += parse_articles(eu.fetch(pmids[j : j + 200]), wanted=set(chunk))
        cols = ["pmid", "nct_id", "title", "journal", "pub_date", "pub_types", "conclusion",
                "is_design", "sentiment", "sentiment_phrase"]
        conn.executemany(
            f"INSERT OR REPLACE INTO publications ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [tuple(r[c] for c in cols) for r in rows],
        )
        found = {}
        for r in rows:
            found[r["nct_id"]] = found.get(r["nct_id"], 0) + 1
        conn.executemany(
            "INSERT OR REPLACE INTO pubmed_searched VALUES (?, datetime('now'), ?)",
            [(n, found.get(n, 0)) for n in chunk],
        )
        conn.commit()
        total += len(rows)
        if (i // batch) % 10 == 0:
            progress(f"PubMed: {i + len(chunk)}/{len(ids)} trials searched, {total} paper links")
    return total
