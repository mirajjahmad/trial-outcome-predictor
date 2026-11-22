"""Stdio MCP server so the owner can query the project through Monty.

Run: uv run python -m trialpred.mcp_server
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from trialpred import config, db, queries

mcp = MCPServer("trial-outcome-predictor")


@mcp.tool()
def database_summary() -> str:
    """How many clinical trials are in the local database and when it was last refreshed."""
    with db.connect() as conn:
        s = queries.summary(conn)
    if not s["total"]:
        return "The database is empty. Run the ingest step first."
    top = ", ".join(f"{k.lower()} {v}" for k, v in list(s["by_status"].items())[:4])
    return f"{s['total']} industry phase 2 and 3 trials stored, last refreshed {s['last_ingest'] or 'unknown'}. Top statuses: {top}."


@mcp.tool()
def upcoming_catalysts(
    days: int = 60, sponsor: str = "", phase3_only: bool = False, sort_by: str = "date", limit: int = 10
) -> str:
    """Upcoming clinical trial readouts for stock-listed companies, with the model's probability of
    success and a confidence level. A readout is expected around the trial's primary completion date.
    days: look-ahead window. sponsor: optional company name filter. sort_by: 'date' or 'probability'.
    Research only, not financial advice."""
    from trialpred.catalysts import upcoming_catalysts as _catalysts

    with db.connect() as conn:
        try:
            df = _catalysts(conn, days=days, sponsor=sponsor or None, phase3_only=phase3_only)
        except FileNotFoundError:
            return "No trained model yet. Run: uv run trialpred refresh --full"
    if df.empty:
        return f"No listed-company readouts found in the next {days} days."
    if sort_by.startswith("prob"):
        df = df.sort_values("p_success", ascending=False)
    df = df.head(limit)
    with db.connect() as conn:
        from trialpred.enrich import add_news_columns

        df = add_news_columns(conn, df)
    lines = [
        f"{r.ticker}, {r.phases} trial {r.nct_id}, {(r.brief_title or '')[:70]}. Expected around "
        f"{r.primary_completion_date}. Success probability {r.p_success:.0%}, {r.confidence} confidence."
        + (f" A recent headline about this drug was {r.readout_news}, so results may already be out; check the news." if r.readout_news else "")
        for r in df.itertuples()
    ]
    return f"{len(df)} readouts found. " + "\n".join(lines) + "\n" + config.DISCLAIMER


@mcp.tool()
def trial_details(nct_id: str) -> str:
    """Short description of one trial by its NCT number."""
    with db.connect() as conn:
        t = queries.get_trial(conn, nct_id)
    if not t:
        return f"{nct_id} is not in the local database."
    return (
        f"{t['nct_id']}: {t['brief_title']}. Sponsor {t['lead_sponsor']}. Phase {t['phases']}. "
        f"Status {t['overall_status']}. Enrollment {t['enrollment_count']} ({t['enrollment_type']}). "
        f"Primary completion {t['primary_completion_date']}."
    )


_SENT = {1: "positive", -1: "negative", 0: "neutral"}


@mcp.tool()
def trial_news(nct_id_or_ticker: str, limit: int = 5) -> str:
    """Recent news headlines, PubMed papers and SEC 8-K filings linked to one trial (give its NCT
    number) or to a company's upcoming readouts (give its stock ticker). Headlines are tagged positive,
    negative or neutral by a simple keyword rule. Run refresh_news first for the latest headlines."""
    from trialpred import enrich
    from trialpred.ingest.tickers import TickerMatcher

    key = nct_id_or_ticker.strip().upper()
    with db.connect() as conn:
        if key.startswith("NCT"):
            t = queries.get_trial(conn, key)
            if not t:
                return f"{key} is not in the local database."
            ncts, ticker = [key], TickerMatcher(conn).match(t["lead_sponsor"])
        else:
            from trialpred.catalysts import upcoming_catalysts as _catalysts

            try:
                cat = _catalysts(conn, days=365)
            except FileNotFoundError:
                return "No trained model yet. Run: uv run trialpred refresh --full"
            ncts = cat.loc[cat["ticker"] == key, "nct_id"].tolist()[:3] if not cat.empty else []
            ticker = key
            if not ncts:
                return f"No upcoming readouts found for ticker {key} in the next year."
        parts, seen = [], set()
        for nct in ncts:
            c = enrich.trial_context(conn, nct, ticker=ticker)
            news = [n for n in c["news"] if n["title"] not in seen][:limit]
            seen |= {n["title"] for n in news}
            papers = [p for p in c["publications"] if not p["is_design"]]
            s = f"{nct}, {c['trial']['brief_title'][:80]}."
            if papers:
                s += f" {len(papers)} published papers, latest: {papers[0]['title'][:100]} ({_SENT[papers[0]['sentiment']]})."
            if news:
                s += " News: " + " ".join(f"{n['published'] or ''} {n['source']}: {n['title']} ({_SENT[n['sentiment']]})." for n in news)
            if not papers and not news:
                s += " No linked news or papers yet."
            parts.append(s)
        f = enrich.filings(conn, ticker)
        if f:
            parts.append("Recent SEC 8-K filings: " + "; ".join(f"{x['filed']} {x['what'] or '8-K'}" for x in f[:3]) + ".")
    return "\n".join(parts) + "\n" + config.DISCLAIMER


@mcp.tool()
def refresh_news() -> str:
    """Fetch the latest biotech headlines (Fierce Biotech via Google News, PR Newswire, BioSpace) and
    run a news search for upcoming phase 3 readouts. Takes about a minute."""
    import io
    from contextlib import redirect_stdout

    from trialpred.cli import ingest_news

    buf = io.StringIO()
    with redirect_stdout(buf):
        ingest_news(search=True, max_queries=25)
    with db.connect() as conn:
        n = conn.execute("SELECT COUNT(*) FROM news WHERE fetched_at >= datetime('now', '-1 hour')").fetchone()[0]
    return f"News refreshed: {n} headlines fetched or updated in the last hour."


@mcp.tool()
def predict_trial(nct_id: str, top_drivers: int = 3) -> str:
    """Predict whether one clinical trial will succeed and explain why. Give its NCT number
    (for example NCT06585787). Returns the calibrated success probability, a confidence level, how
    it compares with a typical trial of the same phase, the main drivers (sponsor track record, drug
    history, indication, modality, design, endpoints, population) in percentage points, and a warning
    if news suggests results are already out. Active trials are scored as of today; finished trials
    as of 90 days before their readout, with the known outcome. Research only, not financial advice."""
    from trialpred.enrich import add_news_columns
    from trialpred.explain import explanation_text
    from trialpred.explain import predict_trial as _predict
    from trialpred.ingest.tickers import TickerMatcher

    key = nct_id.strip().upper().replace(" ", "")
    if not key.startswith("NCT"):
        key = "NCT" + key
    with db.connect() as conn:
        try:
            e = _predict(conn, key)
        except FileNotFoundError:
            return "No trained model yet. Run: uv run trialpred refresh --full"
        except RuntimeError as err:
            return str(err)
        if e is None:
            return f"{key} is not in the local database of industry phase 2 and 3 trials."
        ticker = TickerMatcher(conn).match(e["sponsor"])
        news = ""
        if e["live"]:
            import pandas as pd

            row = add_news_columns(conn, pd.DataFrame([{"nct_id": key, "ticker": ticker}]))
            news = row.iloc[0]["readout_news"]
    return explanation_text(e, top=max(1, min(top_drivers, 7)), ticker=ticker, readout_news=news) + "\n" + config.DISCLAIMER


@mcp.tool()
def build_dashboard(days: int = 180) -> str:
    """Rebuild the catalyst dashboard: a single HTML page listing upcoming readouts for listed
    companies with success probability, confidence, ticker, top drivers and warnings such as
    'results may already be out'. Takes about a minute. Returns where the file was saved."""
    from trialpred import dashboard as dash

    with db.connect() as conn:
        try:
            path, n = dash.build(conn, days=days)
        except FileNotFoundError:
            return "No trained model yet. Run: uv run trialpred refresh --full"
    return f"Dashboard rebuilt with {n} upcoming readouts over the next {days} days. Open {path} in a browser."


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
