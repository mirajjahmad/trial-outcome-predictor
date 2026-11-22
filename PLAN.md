# Plan — Trial Outcome Predictor

> Research tool only. Nothing produced by this project is financial or medical advice.

## Goal
Predict calibrated probabilities that industry-sponsored Phase 2/3 trials "succeed", and map those
predictions onto upcoming catalysts (expected readouts / PDUFA dates) for exchange-listed biotech
companies. Free/public data only; runs on a laptop.

## Architecture

```
src/trialpred/
  config.py          paths, constants (data/ dir, DB path)
  db.py              SQLite schema + helpers (data/trialpred.db)
  ingest/
    ctgov.py         ClinicalTrials.gov API v2 -> raw JSON pages (data/raw/ctgov/) -> `trials` table
    fda.py           openFDA drugs@fda approvals (later milestone)
    sec.py           SEC company_tickers.json + EDGAR sponsor->ticker mapping (later)
    pubmed.py, news.py  PubMed E-utilities + press-release / Fierce Biotech RSS (later)
  labels.py          outcome labelling (see "Labels")
  features.py        point-in-time feature builder (see "Leakage")
  model.py           training, calibration, walk-forward backtest
  catalysts.py       upcoming readouts for listed sponsors + predictions
  cli.py             `trialpred ...` command line (typer)
  mcp_server.py      stdio MCP server for Monty
dashboard/ (streamlit, optional)
tests/
```

Storage: SQLite (stdlib, zero cost). Raw API pages kept gzipped under `data/raw/` (git-ignored) so
the DB can be rebuilt offline.

## Key decisions
- **Universe:** interventional, Phase 2 / Phase 2/3 / Phase 3, lead sponsor class INDUSTRY,
  start date >= 2000 (~53k trials at session 1).
- **Labels (proxy, v1):** ClinicalTrials.gov has no "success" field. Trial-level label:
  - 0 = terminated/withdrawn/suspended with a `whyStopped` that indicates efficacy/futility/safety;
  - 1 = completed AND (has posted results or a later-phase trial of the same intervention by the same
    sponsor exists, i.e. phase transition);
  - otherwise unlabelled (business/enrolment terminations are excluded, not counted as failures).
  - Each label gets a **resolution date** (completion / last-update date) used for leakage control.
  - Later: add FDA approval label (openFDA) for Phase 3 -> approval, and PubMed/press-release readout
    sentiment as a cleaner "readout positive" label.
- **Leakage control:** features only use information knowable at the prediction date (trial start
  for design features). Sponsor/indication/class track-record features are computed from labels whose
  resolution date is strictly before the trial's as-of date. CT.gov returns the *current* record, so
  fields that change after start (actual enrolment, final status, results) are never features —
  only anticipated/registration-time fields. Documented caveat: some registration fields may have been
  edited later; the version history API could fix this in future.
- **Model:** gradient boosting (sklearn HistGradientBoosting / LightGBM) + isotonic / Platt
  calibration, compared against a logistic-regression baseline and the historical base rate by phase.
  **Backtest:** walk-forward by year (train on trials resolved before Jan 1 of year Y, test on trials
  started in Y); report Brier, log-loss, AUC, reliability curves.
- **Catalysts:** recruiting/active trials whose primary completion date falls in the next N months,
  sponsor mapped to a ticker via SEC `company_tickers.json` + fuzzy name matching (with a manual
  override CSV). Confidence = calibrated probability plus a support score (how many comparable
  historical trials back the estimate).

## Milestones
1. **Scaffold + ClinicalTrials.gov ingestion** — uv project, SQLite schema, paginated API v2 ingest,
   parser to a flat `trials` table, CLI `ingest`, tests. *(session 1)*
2. **Outcome labels** — whyStopped classifier (rules), phase-transition linkage, resolution dates,
   label stats; openFDA approvals ingest.
3. **Point-in-time features** — design quality (randomised, blinded, placebo, # arms, endpoints),
   indication/therapeutic area, modality, sponsor & class track record as-of; leakage tests.
4. **Model + walk-forward backtest + calibration report** (saved model, metrics, reliability plot).
5. **Catalyst mapping + CLI/dashboard** — SEC ticker mapping, upcoming readouts with probability and
   confidence; Streamlit page.
6. **Enrichment** — PubMed E-utilities and press-release/Fierce Biotech RSS for readout labels/news;
   SEC 8-K filings.
7. **MCP server + monty.toml + README polish** (basic MCP server is added early, extended here).
