"""Enrichment: attach PubMed papers, news and SEC 8-Ks to trials / catalysts, and check the proxy
outcome labels against published results.

Nothing here feeds the model: papers and news describe outcomes after the fact (look-ahead), so they
are context for a human reader and an independent check on label quality.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import date, timedelta

import pandas as pd

from trialpred import config, readout
from trialpred.ingest import news as news_mod
from trialpred.ingest import pubmed, sec
from trialpred.textnorm import _NON_DRUG, sponsor_key

_GENERIC_SPONSOR_WORDS = {"bio", "medical", "health", "healthcare", "sciences", "science", "life", "clinical",
                          "oncology", "immuno", "gene", "cell", "rx", "and", "of", "de", "medicines", "innovations"}


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def sponsor_short(name: str | None) -> str | None:
    """Distinctive part of a sponsor name for news matching: 'Sellas Life Sciences Group' -> 'Sellas'."""
    k = sponsor_key(name)
    if not k:
        return None
    words = [w for w in k.split() if w not in _GENERIC_SPONSOR_WORDS]
    if not words:
        return None
    short = " ".join(words[:2]) if len(words[0]) < 4 else words[0]
    if len(short) < 3:
        return None
    # keep the sponsor's own capitalisation ('Sound', 'GSK') so matching can be case-sensitive
    m = re.search(r"\W+".join(map(re.escape, short.split())), name, re.I)
    return m.group(0) if m else short


def drug_terms(interventions_json: str | None, acronym: str | None = None) -> list[str]:
    """Searchable drug names / codes from a trial's interventions (e.g. 'MK-1654', 'clesrovimab')."""
    terms: list[str] = []
    try:
        items = json.loads(interventions_json or "[]")
    except json.JSONDecodeError:
        items = []
    for it in items:
        if it.get("type") not in (None, "DRUG", "BIOLOGICAL", "GENETIC", "COMBINATION_PRODUCT"):
            continue
        for n in [it.get("name"), *(it.get("other_names") or [])]:
            if not n or _NON_DRUG.search(n):
                continue
            n = re.sub(r"\s*\(.*?\)|\b\d+(\.\d+)?\s*(mg|mcg|mg/kg|ml)\b.*", "", n, flags=re.I).strip()
            n = re.sub(r"^(marketed|approved|commercial|licensed|investigational|experimental)\s+", "", n, flags=re.I)
            if 4 <= len(n) <= 30 and n.lower() not in (t.lower() for t in terms):
                terms.append(n)
    if acronym and 4 <= len(acronym) <= 20 and not acronym.isdigit():
        terms.append(acronym)
    return terms[:6]


def trial_terms(t: dict) -> dict:
    return {"sponsor": sponsor_short(t.get("lead_sponsor")), "drugs": drug_terms(t.get("interventions"), t.get("acronym")),
            "nct_id": t.get("nct_id")}


def related_news(conn: sqlite3.Connection, terms: dict, ticker: str | None = None, since: str | None = None,
                 limit: int = 8) -> list[dict]:
    """Stored news items that mention the trial's NCT id or a drug name, or the company (by name or
    '(NASDAQ: TICK)'). Drug / NCT matches rank above company-only matches."""
    if not _table_exists(conn, "news"):
        return []
    since = since or (date.today() - timedelta(days=365)).isoformat()
    rows = [dict(r) for r in conn.execute(
        "SELECT title, summary, source, published, url, sentiment, sentiment_phrase FROM news "
        "WHERE published IS NULL OR published >= ? ORDER BY published DESC", (since,))]
    drug_pats = [re.compile(rf"\b{re.escape(d)}\b", re.I) for d in terms.get("drugs", [])]
    if terms.get("nct_id"):
        drug_pats.append(re.compile(terms["nct_id"]))
    co_pats = []
    if terms.get("sponsor"):
        # case-sensitive (unless the name is all lower-case) so 'Sound Pharmaceuticals' does not
        # match 'light-and-sound'
        sp = terms["sponsor"]
        co_pats.append(re.compile(rf"\b{re.escape(sp)}\b", re.I if sp.islower() else 0))
    if ticker:
        co_pats.append(re.compile(rf"(nasdaq|nyse)[^:)]{{0,12}}:\s*{re.escape(ticker)}\b", re.I))
    out, seen = [], set()
    for r in rows:
        text = f"{r['title']} {r['summary'] or ''}"
        if r["title"] in seen:
            continue
        drug_hit = any(p.search(text) for p in drug_pats)
        co_hit = any(p.search(text) for p in co_pats)
        if drug_hit or co_hit:
            seen.add(r["title"])
            out.append({**r, "match": "drug" if drug_hit else "company"})
    out.sort(key=lambda r: r["match"] != "drug")  # stable: keeps newest-first within each group
    return out[:limit]


def publications(conn: sqlite3.Connection, nct_id: str) -> list[dict]:
    if not _table_exists(conn, "publications"):
        return []
    return [dict(r) for r in conn.execute(
        "SELECT pmid, title, journal, pub_date, is_design, sentiment, sentiment_phrase FROM publications "
        "WHERE nct_id = ? ORDER BY pub_date DESC", (nct_id,))]


def filings(conn: sqlite3.Connection, ticker: str | None, since: str | None = None, limit: int = 5) -> list[dict]:
    if not ticker or not _table_exists(conn, "sec_filings"):
        return []
    since = since or (date.today() - timedelta(days=180)).isoformat()
    rows = conn.execute(
        "SELECT form, filed, items, url FROM sec_filings WHERE ticker = ? AND filed >= ? ORDER BY filed DESC LIMIT ?",
        (ticker, since, limit))
    return [{**dict(r), "what": sec.describe_items(r["items"])} for r in rows]


def search_catalyst_news(conn: sqlite3.Connection, catalysts: pd.DataFrame, max_queries: int = 40,
                         progress=print, pause: float = 1.0) -> int:
    """Google News RSS search for each catalyst ('<company> <drug>'), stored in `news`."""
    trials = _trial_rows(conn, catalysts["nct_id"].tolist())
    queries: list[str] = []
    for nct in catalysts["nct_id"]:
        t = trials.get(nct)
        if not t:
            continue
        terms = trial_terms(t)
        drug = terms["drugs"][0] if terms["drugs"] else None
        q = " ".join(filter(None, [f'"{drug}"' if drug else None, terms["sponsor"]]))
        if q and q not in queries:
            queries.append(q)
    n = 0
    for q in queries[:max_queries]:
        try:
            n += len(news_mod.search(conn, f"{q} when:365d"))
        except Exception as e:  # network errors should not stop the batch
            progress(f"news search '{q}' failed: {type(e).__name__}")
        time.sleep(pause)
    progress(f"News search: {min(len(queries), max_queries)} queries, {n} items")
    return n


def _trial_rows(conn: sqlite3.Connection, ncts: list[str]) -> dict[str, dict]:
    if not ncts:
        return {}
    q = f"SELECT * FROM trials WHERE nct_id IN ({','.join('?' * len(ncts))})"
    return {r["nct_id"]: dict(r) for r in conn.execute(q, ncts)}


def add_news_columns(conn: sqlite3.Connection, catalysts: pd.DataFrame) -> pd.DataFrame:
    """news_n, latest headline and its sentiment for each catalyst row."""
    trials = _trial_rows(conn, catalysts["nct_id"].tolist())
    n, head, sent, pubs, reported = [], [], [], [], []
    for r in catalysts.itertuples():
        t = trials.get(r.nct_id, {})
        items = related_news(conn, trial_terms(t), ticker=getattr(r, "ticker", None)) if t else []
        n.append(len(items))
        head.append(items[0]["title"] if items else "")
        sent.append({1: "positive", -1: "negative", 0: ""}[items[0]["sentiment"]] if items else "")
        # a drug-specific headline with a clear readout sentiment usually means the result is already out
        rep = next((i for i in items if i["match"] == "drug" and i["sentiment"] != 0), None)
        reported.append(f"{'positive' if rep['sentiment'] > 0 else 'negative'} ({rep['published']})" if rep else "")
        pubs.append(len([p for p in publications(conn, r.nct_id) if not p["is_design"]]))
    return catalysts.assign(news_n=n, latest_news=head, news_sentiment=sent, n_papers=pubs,
                             readout_news=reported)


def trial_context(conn: sqlite3.Connection, nct_id: str, ticker: str | None = None) -> dict:
    t = _trial_rows(conn, [nct_id]).get(nct_id)
    if not t:
        return {}
    terms = trial_terms(t)
    return {"trial": t, "terms": terms, "publications": publications(conn, nct_id),
            "news": related_news(conn, terms, ticker=ticker), "filings": filings(conn, ticker)}


# ---------------------------------------------------------------- label check

def label_check(conn: sqlite3.Connection) -> pd.DataFrame:
    """Compare proxy labels with the sentiment of results papers (non-design, clear sentiment).
    One row per labelled trial with at least one classified paper."""
    if not _table_exists(conn, "publications"):
        return pd.DataFrame()
    df = pd.read_sql_query(
        "SELECT l.nct_id, l.phase_group, l.label, l.label_source, p.title, p.conclusion FROM labels l "
        "JOIN publications p ON p.nct_id = l.nct_id WHERE l.label IS NOT NULL AND p.is_design = 0", conn)
    if df.empty:
        return df
    # re-score with the current classifier (stored sentiment is from ingest time)
    df["sentiment"] = [readout.classify(f"{t}. {c or ''}")[0] for t, c in zip(df["title"], df["conclusion"])]
    # majority sentiment over a trial's papers; ties / all-unclear -> 0
    agg = df.groupby(["nct_id", "phase_group", "label", "label_source"])["sentiment"].agg(
        lambda s: int(pd.Series(s).sum() > 0) - int(pd.Series(s).sum() < 0)).reset_index(name="paper_sentiment")
    return agg


def label_check_report(chk: pd.DataFrame) -> str:
    lines = ["# Label check: proxy labels vs. published results", "", config.DISCLAIMER, "",
             "Papers found on PubMed by NCT number (`[si]` field); protocol/design papers excluded. Paper sentiment",
             "comes from the rule-based classifier in `trialpred/readout.py` applied to title + conclusion.", ""]
    if chk.empty:
        return "\n".join(lines + ["No labelled trials with papers yet. Run `trialpred ingest-pubmed --labelled`."])
    clear = chk[chk["paper_sentiment"] != 0]
    lines.append(f"Labelled trials with at least one results paper: {len(chk)}; with clear paper sentiment: {len(clear)}.")
    lines.append("")
    lines.append("| label source | proxy label | trials | papers positive | papers negative | agreement |")
    lines.append("|---|---|---|---|---|---|")
    for (src, lab), g in clear.groupby(["label_source", "label"]):
        pos = int((g["paper_sentiment"] > 0).sum())
        neg = int((g["paper_sentiment"] < 0).sum())
        agree = (pos if lab == 1 else neg) / len(g)
        lines.append(f"| {src} | {int(lab)} | {len(g)} | {pos} | {neg} | {agree:.0%} |")
    if len(clear):
        acc = ((clear["label"] == 1) == (clear["paper_sentiment"] > 0)).mean()
        lines += ["", f"Overall agreement on trials with clear paper sentiment: {acc:.0%}."]
    lines += ["", "Reading this: the proxy label measures *development success* (phase transition / approval), "
              "papers measure *readout sentiment*. A positive paper with no phase transition is common (e.g. a "
              "positive Phase 2 not taken forward for business reasons), so disagreement on label 0 is expected; "
              "disagreement on label 1 points at label errors worth inspecting."]
    return "\n".join(lines)
