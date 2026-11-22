"""Command line: `uv run trialpred --help`."""

from __future__ import annotations

import json

import typer

from trialpred import config, db, labels, queries
from trialpred.ingest import ctgov, fda

app = typer.Typer(help=f"Clinical trial outcome predictor. {config.DISCLAIMER}", no_args_is_help=True)


@app.command()
def ingest(
    since: str = typer.Option(None, help="Only records updated on/after YYYY-MM-DD (incremental)."),
    max_pages: int = typer.Option(None, help="Stop after N pages of 1000 (for quick tests)."),
):
    """Download industry Phase 2/3 trials from ClinicalTrials.gov into the local DB."""
    n = ctgov.ingest(since=since, max_pages=max_pages, progress=typer.echo)
    typer.echo(f"Done: {n} studies upserted into {config.DB_PATH}")


@app.command("ingest-fda")
def ingest_fda():
    """Download openFDA Drugs@FDA approvals (used for Phase 3 -> approval labels)."""
    fda.ingest(progress=typer.echo)


@app.command("ingest-fda-labels")
def ingest_fda_labels(max_requests: int = typer.Option(900, help="openFDA allows 1,000/day without a key.")):
    """Fetch label indications for approvals that need an indication check, then rebuild labels."""
    import pandas as pd

    with db.connect() as conn:
        trials = pd.read_sql("SELECT * FROM trials", conn)
        approvals = pd.read_sql("SELECT drug_key, approval_date, application_number FROM fda_approvals", conn)
        needed: set[str] = set()
        labels.build_labels(trials, approvals, needed=needed)
        typer.echo(f"{len(needed)} applications need an indication check")
        n = fda.fetch_label_indications(conn, needed, max_requests=max_requests, progress=typer.echo)
        typer.echo(f"fetched {n} labels")
    build_labels(cutoff=None, window_years=3.0)


@app.command("build-labels")
def build_labels(
    cutoff: str = typer.Option(None, help="Data cutoff date YYYY-MM-DD (default today)."),
    window_years: float = typer.Option(3.0, help="Years after primary completion to observe an outcome."),
):
    """Derive proxy outcome labels (with resolution dates) into the `labels` table."""
    with db.connect() as conn:
        lab = labels.run(conn, cutoff=cutoff, window_years=window_years)
    known = lab[lab["label"].notna()]
    typer.echo(f"{len(lab)} trials, {len(known)} labelled, positive rate {known['label'].mean():.2f}")
    typer.echo(known.groupby(["phase_group", "label_source"]).size().to_string())


@app.command()
def backtest(first_year: int = typer.Option(2012), save_preds: bool = typer.Option(True)):
    """Walk-forward backtest (no look-ahead); writes reports/backtest.md."""
    from trialpred import model

    with db.connect() as conn:
        d = model.labelled_dataset(*model.load_tables(conn))
    preds = model.walk_forward(d, first_year=first_year, progress=typer.echo)
    if save_preds:
        out = config.DATA_DIR / "backtest_predictions.csv"
        preds.to_csv(out, index=False)
    typer.echo(model.report(preds))


@app.command()
def train():
    """Train the final model on all labelled history and save it to data/models/."""
    from trialpred import model

    with db.connect() as conn:
        d = model.labelled_dataset(*model.load_tables(conn))
    pipe = model.train_final(d)
    typer.echo(f"Trained on {pipe.n_train} labelled trials; saved to {model.MODEL_PATH}")


@app.command("ingest-tickers")
def ingest_tickers():
    """Download the listed-company universe (Nasdaq Trader symbol directory)."""
    from trialpred.ingest import tickers

    with db.connect() as conn:
        tickers.ingest(conn, progress=typer.echo)


@app.command()
def refresh(full: bool = typer.Option(False, help="Full CT.gov download instead of last 30 days.")):
    """Update everything: trials, FDA approvals, tickers, labels, model."""
    from datetime import date, timedelta

    since = None if full else (date.today() - timedelta(days=30)).isoformat()
    ingest(since=since, max_pages=None)
    ingest_fda()
    ingest_tickers()
    ingest_fda_labels(max_requests=900)  # cached: only new applications are fetched; rebuilds labels
    train()
    enrich(labelled_limit=0)


@app.command()
def catalysts(
    days: int = typer.Option(120, help="Look-ahead window in days."),
    phase3: bool = typer.Option(False, help="Phase 3 only."),
    sponsor: str = typer.Option(None, help="Filter by sponsor name substring."),
    all_sponsors: bool = typer.Option(False, help="Include unlisted / unmatched sponsors."),
    csv: str = typer.Option(None, help="Also write the table to this CSV path."),
    limit: int = typer.Option(50),
    news: bool = typer.Option(False, help="Add linked news / paper counts (run `trialpred enrich` first)."),
):
    """Upcoming readouts for listed companies with predicted success probability and confidence."""
    from trialpred.catalysts import upcoming_catalysts

    with db.connect() as conn:
        df = upcoming_catalysts(conn, days=days, listed_only=not all_sponsors, phase3_only=phase3, sponsor=sponsor)
    typer.echo(config.DISCLAIMER)
    if df.empty:
        typer.echo("No matching catalysts.")
        return
    if news:
        from trialpred.enrich import add_news_columns

        with db.connect() as conn:
            df = add_news_columns(conn, df)
    if csv:
        df.to_csv(csv, index=False)
    for r in df.head(limit).itertuples():
        typer.echo(
            f"{r.primary_completion_date}  {str(r.ticker or '-'):<6} {r.phases:<6} p={r.p_success:.2f} "
            f"({r.confidence:<6}) {r.nct_id}  {(r.brief_title or '')[:60]}"
        )
        if news and r.news_n:
            flag = f"  ** drug headline {r.readout_news}: readout may already be out" if r.readout_news else ""
            typer.echo(f"{'':>12}news[{r.news_n}] {r.news_sentiment or 'neutral'}: {r.latest_news[:90]}{flag}")
    typer.echo(f"{len(df)} catalysts (showing {min(limit, len(df))}). p = model probability of the success proxy.")


@app.command()
def dashboard(
    days: int = typer.Option(180, help="Look-ahead window in days."),
    out: str = typer.Option(None, help="Output HTML path (default data/dashboard.html)."),
    news: bool = typer.Option(True, help="Include linked news / papers (run `trialpred enrich` first)."),
):
    """Write a self-contained HTML catalyst dashboard (open it in a browser)."""
    from trialpred import dashboard as dash

    with db.connect() as conn:
        path, n = dash.build(conn, days=days, out=out, news=news)
    typer.echo(f"Dashboard with {n} upcoming readouts written to {path}")


@app.command()
def explain(nct_id: str, top: int = typer.Option(4, help="Number of drivers to show.")):
    """Predict one trial and explain the main drivers of its probability."""
    from trialpred.explain import explanation_text, predict_trial
    from trialpred.ingest.tickers import TickerMatcher

    with db.connect() as conn:
        e = predict_trial(conn, nct_id)
        if e is None:
            typer.echo(f"{nct_id} is not in the local database.")
            raise typer.Exit(1)
        ticker = TickerMatcher(conn).match(e["sponsor"])
    typer.echo(explanation_text(e, top=top, ticker=ticker))
    typer.echo("Driver contributions (points vs a typical trial of the same phase):")
    for g, v in e["drivers"]:
        typer.echo(f"  {v * 100:+5.1f}  {g:<22} {e['facts'][g]}")
    typer.echo(config.DISCLAIMER)


def _catalyst_frame(conn, days: int = 180):
    from trialpred.catalysts import upcoming_catalysts

    return upcoming_catalysts(conn, days=days)


@app.command("ingest-pubmed")
def ingest_pubmed(
    upcoming: bool = typer.Option(True, help="Search papers for upcoming catalyst trials."),
    labelled: bool = typer.Option(False, help="Search papers for labelled historical trials (for the label check)."),
    limit: int = typer.Option(None, help="Max trials to search this run (resumable; already-searched trials are skipped)."),
):
    """Find PubMed papers that report each trial (by NCT number); tag them with readout sentiment."""
    from trialpred.ingest import pubmed

    with db.connect() as conn:
        ids: list[str] = []
        if upcoming:
            ids += _catalyst_frame(conn)["nct_id"].tolist()
        if labelled:
            # most informative first: Phase 3 and trials with posted results
            ids += [r[0] for r in conn.execute(
                "SELECT l.nct_id FROM labels l JOIN trials t USING (nct_id) WHERE l.label IS NOT NULL "
                "ORDER BY (l.phase_group = 'P3') DESC, t.has_results DESC, t.primary_completion_date DESC")]
        ids = list(dict.fromkeys(ids))[:limit] if limit else list(dict.fromkeys(ids))
        n = pubmed.ingest(conn, ids, progress=typer.echo)
    typer.echo(f"PubMed: {n} new paper-trial links")


@app.command("ingest-news")
def ingest_news(
    search: bool = typer.Option(True, help="Also run a Google News search per upcoming catalyst."),
    max_queries: int = typer.Option(40, help="Cap on per-catalyst searches."),
):
    """Fetch biotech news RSS feeds (config/news_feeds.csv) and per-catalyst news searches."""
    from trialpred import enrich
    from trialpred.ingest import news

    with db.connect() as conn:
        news.ingest(conn, progress=typer.echo)
        if search:
            cat = _catalyst_frame(conn, days=120)
            if not cat.empty:
                cat = cat[cat["phases"].str.contains("3")].head(max_queries) if len(cat) > max_queries else cat
                enrich.search_catalyst_news(conn, cat, max_queries=max_queries, progress=typer.echo)


@app.command("ingest-sec")
def ingest_sec(days: int = typer.Option(365, help="Filings from the last N days.")):
    """8-K filings for catalyst companies (needs SEC_USER_AGENT='Name email')."""
    from datetime import date, timedelta

    from trialpred.ingest import sec

    with db.connect() as conn:
        tickers = _catalyst_frame(conn)["ticker"].dropna().unique().tolist()
        sec.ingest(conn, tickers, since=(date.today() - timedelta(days=days)).isoformat(), progress=typer.echo)


@app.command()
def enrich(labelled_limit: int = typer.Option(0, help="Also search PubMed for N labelled historical trials.")):
    """Run all enrichment steps: news feeds + searches, PubMed, SEC 8-Ks (if configured)."""
    ingest_news(search=True, max_queries=40)
    ingest_pubmed(upcoming=True, labelled=False, limit=None)
    if labelled_limit:
        ingest_pubmed(upcoming=False, labelled=True, limit=labelled_limit)
    ingest_sec(days=365)


@app.command("label-check")
def label_check():
    """Compare proxy outcome labels with published-paper sentiment; writes reports/label_check.md."""
    from trialpred import enrich as enrich_mod

    with db.connect() as conn:
        rep = enrich_mod.label_check_report(enrich_mod.label_check(conn))
    out = config.PROJECT_ROOT / "reports" / "label_check.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(rep + "\n", encoding="utf-8")
    typer.echo(rep)


@app.command()
def context(nct_id: str, ticker: str = typer.Option(None)):
    """Papers, news and SEC filings linked to one trial."""
    from trialpred import enrich as enrich_mod
    from trialpred.ingest.tickers import TickerMatcher

    with db.connect() as conn:
        t = queries.get_trial(conn, nct_id.upper())
        if not t:
            typer.echo(f"{nct_id} not in database")
            raise typer.Exit(1)
        ticker = ticker or TickerMatcher(conn).match(t["lead_sponsor"])
        c = enrich_mod.trial_context(conn, nct_id.upper(), ticker=ticker)
    typer.echo(f"{nct_id}  {t['lead_sponsor']} ({ticker or 'unlisted'})  {t['brief_title']}")
    typer.echo(f"Search terms: {c['terms']}")
    typer.echo(f"\nPapers ({len(c['publications'])}):")
    for p in c["publications"]:
        tag = "design" if p["is_design"] else {1: "+", -1: "-", 0: "?"}[p["sentiment"]]
        typer.echo(f"  [{tag}] {p['pub_date']} PMID {p['pmid']}  {p['title'][:90]}")
    typer.echo(f"\nNews ({len(c['news'])}):")
    for n in c["news"]:
        typer.echo(f"  [{ {1: '+', -1: '-', 0: '?'}[n['sentiment']] }] {n['published']} {n['source'][:20]:<20} {n['title'][:90]}")
    typer.echo(f"\nSEC 8-K filings ({len(c['filings'])}):")
    for f in c["filings"]:
        typer.echo(f"  {f['filed']} {f['what']}  {f['url']}")


@app.command()
def stats():
    """Show counts by status and phase."""
    with db.connect() as conn:
        s = queries.summary(conn)
    typer.echo(f"Trials: {s['total']}  (last ingest: {s['last_ingest']})")
    typer.echo("By status: " + json.dumps(s["by_status"], indent=1))
    typer.echo("By phase: " + json.dumps(s["by_phase"], indent=1))


@app.command()
def upcoming(
    days: int = typer.Option(90, help="Look-ahead window in days."),
    sponsor: str = typer.Option(None, help="Filter by sponsor name substring."),
    phase3: bool = typer.Option(False, help="Phase 3 only."),
    limit: int = typer.Option(30),
):
    """List active trials with primary completion (likely readout) in the next N days."""
    with db.connect() as conn:
        rows = queries.upcoming_readouts(conn, days=days, sponsor=sponsor, phase3_only=phase3, limit=limit)
    typer.echo(config.DISCLAIMER)
    for r in rows:
        typer.echo(
            f"{r['primary_completion_date']}  {r['nct_id']}  {r['phases']:<13} "
            f"{(r['lead_sponsor'] or '')[:28]:<28}  {(r['brief_title'] or '')[:70]}"
        )
    typer.echo(f"{len(rows)} trials")


if __name__ == "__main__":
    app()
