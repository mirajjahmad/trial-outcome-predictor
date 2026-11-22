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
    build_labels(cutoff=None, window_years=3.0)
    train()


@app.command()
def catalysts(
    days: int = typer.Option(120, help="Look-ahead window in days."),
    phase3: bool = typer.Option(False, help="Phase 3 only."),
    sponsor: str = typer.Option(None, help="Filter by sponsor name substring."),
    all_sponsors: bool = typer.Option(False, help="Include unlisted / unmatched sponsors."),
    csv: str = typer.Option(None, help="Also write the table to this CSV path."),
    limit: int = typer.Option(50),
):
    """Upcoming readouts for listed companies with predicted success probability and confidence."""
    from trialpred.catalysts import upcoming_catalysts

    with db.connect() as conn:
        df = upcoming_catalysts(conn, days=days, listed_only=not all_sponsors, phase3_only=phase3, sponsor=sponsor)
    typer.echo(config.DISCLAIMER)
    if df.empty:
        typer.echo("No matching catalysts.")
        return
    if csv:
        df.to_csv(csv, index=False)
    for r in df.head(limit).itertuples():
        typer.echo(
            f"{r.primary_completion_date}  {str(r.ticker or '-'):<6} {r.phases:<6} p={r.p_success:.2f} "
            f"({r.confidence:<6}) {r.nct_id}  {(r.brief_title or '')[:60]}"
        )
    typer.echo(f"{len(df)} catalysts (showing {min(limit, len(df))}). p = model probability of the success proxy.")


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
