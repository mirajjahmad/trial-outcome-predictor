# Trial Outcome Predictor

> **Research tool only — not financial or medical advice.** Probabilities are model estimates
> built from public data; they can be wrong, and nothing here is a recommendation to buy or sell
> any security.

Predicts calibrated probabilities that industry-sponsored Phase 2/3 clinical trials succeed, and maps
them to upcoming catalysts (expected readouts) for listed biotech companies. Uses only free public
data: ClinicalTrials.gov, openFDA, SEC EDGAR, PubMed and press-release RSS feeds.

See [PLAN.md](PLAN.md) for architecture, milestones and the leakage-control design, and
[NOTES.md](NOTES.md) for the running log of decisions and findings.

## Status
- [x] ClinicalTrials.gov ingestion (API v2 → gzipped raw pages → SQLite `trials` table)
- [x] CLI: `ingest`, `stats`, `upcoming` (readout calendar from primary completion dates)
- [x] MCP server for Monty (summary, upcoming catalysts, trial details)
- [ ] Outcome labels, point-in-time features, calibrated model + walk-forward backtest
- [ ] Ticker mapping, predictions on catalysts, dashboard; PubMed/news/SEC enrichment

## Setup
Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run trialpred ingest              # full download, ~53k trials, ~5 min, ~100 MB raw
uv run trialpred ingest --since 2026-11-01   # incremental refresh
uv run trialpred stats
uv run trialpred upcoming --days 90 --phase3
uv run pytest
```

Data goes to `data/` (override with `TRIALPRED_DATA_DIR`). Raw API pages are kept under
`data/raw/ctgov/<timestamp>/` (git-ignored) so the database can be rebuilt offline.

No API keys are needed so far.

## Using it through Monty
`monty.toml` starts the MCP server: `uv run python -m trialpred.mcp_server` (stdio). Tools:
`database_summary`, `upcoming_catalysts`, `trial_details`.
