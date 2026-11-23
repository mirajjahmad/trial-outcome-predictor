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
  ingest/tickers.py  Nasdaq Trader symbol directory + sponsor->ticker matching (config/ticker_overrides.csv)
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
- **Model:** bag of 5 shallow sklearn HistGradientBoosting models + Platt calibration (isotonic until session 4) on the
  most recent 20% of the training window, compared against a logistic-regression baseline and the historical base rate by phase.
  **Backtest:** walk-forward by year (train on trials resolved before Jan 1 of year Y, test on trials
  whose as_of is in Y); report Brier, log-loss, AUC, reliability curves. **Censoring control:**
  positives resolve faster than negatives, so training only uses trials whose whole outcome window
  (primary completion + 3y) closed before Y; without this the model was badly over-confident.
- **Catalysts:** recruiting/active trials whose primary completion date falls in the next N months,
  sponsor mapped to a ticker via SEC `company_tickers.json` + fuzzy name matching (with a manual
  override CSV). Confidence = calibrated probability plus a support score (how many comparable
  historical trials back the estimate).

## Milestones
Status after session 5: all 9 milestones done; see Future work.

1. [done] **Scaffold + ClinicalTrials.gov ingestion** — uv project, SQLite schema, paginated API v2 ingest,
   parser to a flat `trials` table, CLI `ingest`, tests. *(session 1)*
2. [done] **Outcome labels** — whyStopped classifier (rules), phase-transition linkage, resolution dates,
   label stats; openFDA approvals ingest.
3. [done] **Point-in-time features** — design quality (randomised, blinded, placebo, # arms, endpoints),
   indication/therapeutic area, modality, sponsor & class track record as-of; leakage tests.
4. [done] **Model + walk-forward backtest + calibration report** (saved model, metrics, reliability plot).
5. [done] **Catalyst mapping + CLI** — ticker mapping (Nasdaq Trader list; SEC needs a contact UA), upcoming readouts with probability and
   confidence.
6. [done] **Enrichment** — PubMed papers by NCT id, news RSS (Fierce via Google News, PR Newswire,
   BioSpace) + per-catalyst Google News search, optional SEC 8-Ks, rule-based readout classifier,
   `label-check` report, "results may already be out" flag; MCP `trial_news`, `refresh_news`. *(session 2)*
7. [done] **Dashboard + MCP polish** — self-contained static HTML dashboard (`trialpred dashboard`:
   sortable/filterable table with probability vs base rate, confidence, ticker, top drivers, warnings,
   news; backtest calibration chart), single-trial prediction with explanation (`explain.py`:
   sampled Shapley values over feature groups vs. same-phase background trials stored on the model;
   CLI `trialpred explain`, MCP `predict_trial`, `build_dashboard`). *(session 3)*
8. [done] **Model/label improvements** *(sessions 2 and 4)* — drug code-name ↔ generic ↔ brand linking
   from CT.gov other_names (labels); point-in-time synonym-aware "previously approved" feature (a link
   counts from the first posting of the trial that listed both names; KarXT now recognised);
   indication-level check for approval labels when the drug was already marketed (openFDA label
   "indications and usage" per NDA/BLA, `trialpred ingest-fda-labels`); Platt calibration replacing
   isotonic (smooth, better Brier/log loss/ECE in the backtest).

9. [done] **Optional extras** *(session 5)* — cached history context (`features.HistoryContext`,
   `cached_context`): single-trial features in milliseconds, identical output; combination products
   (`fda_combos` + `synonyms.combo_links`, exact ingredient-set match); "mature" area x phase and
   modality x phase track records (count a trial only after its outcome window closes) fixing the
   success-biased early base rates: AUC 0.691 → 0.699, Brier 0.1685 → 0.1662, ECE 0.038 → 0.022.

## Future work (not started)
- Anticipated enrolment: CT.gov API v2 has no version history; would need the classic site's
  history pages (scraping ~50k records) — skipped to keep costs and load low.
- Phase 3 readout labels from papers/press releases as a second target (topline positive/negative).
- Early backtest years (2012-14) still under-predict by ~5 points (was 8-10).
