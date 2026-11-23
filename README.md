# Trial Outcome Predictor

> **Research tool only — not financial or medical advice.** Probabilities are model estimates
> built from public data; they can be wrong, and nothing here is a recommendation to buy or sell
> any security.

Predicts calibrated probabilities that industry-sponsored Phase 2/3 clinical trials succeed, and maps
them to upcoming catalysts (expected readouts) for listed biotech and pharma companies. Uses only free
public data: ClinicalTrials.gov, openFDA Drugs@FDA, the Nasdaq Trader symbol directory, PubMed,
biotech news RSS (Fierce Biotech via Google News, PR Newswire, BioSpace) and, optionally, SEC EDGAR 8-Ks.

See [PLAN.md](PLAN.md) for architecture, milestones and the leakage-control design,
[NOTES.md](NOTES.md) for decisions and findings, and [reports/backtest.md](reports/backtest.md)
for the latest evaluation.

## What it does
1. **Ingest** ~53k industry Phase 2/3 interventional trials (2000+) from ClinicalTrials.gov API v2,
   FDA approvals (NDA/BLA originals and new-indication supplements), and ~5.5k US-listed tickers.
2. **Label** historical trials with proxy outcomes, each with a *resolution date*:
   stopped for efficacy/safety → 0; Phase 2 → a Phase 3 of the same novel drug in an overlapping
   indication within 3 years → 1 (else 0); Phase 3 with US sites → FDA approval of the drug within
   3 years → 1 (else 0). Business/enrolment stops and extension studies are left unlabelled.
3. **Features**, point-in-time: design (randomised, masking, placebo/active comparator, arms,
   endpoint type, purpose), therapeutic area, modality, number of drugs, prior FDA approval, and
   smoothed track records (sponsor, sponsor×phase, drug, area×phase, modality×phase) computed only from
   labels resolved before the prediction date. Outcome-dependent fields (actual enrolment, actual
   duration, status, results) are never used.
4. **Model**: bag of shallow gradient-boosted trees + Platt calibration; confidence from the bag's
   spread. **Walk-forward backtest** 2012–2023 trains only on labels resolved (and outcome windows
   closed) before each test year.
5. **Catalysts**: active trials with primary completion in the next N days, mapped to tickers, scored
   at today's date.
6. **Enrichment** (context, never model input — it would leak outcomes): PubMed papers linked to each
   trial by NCT number, news headlines matched by drug name / NCT id / company, and recent 8-K filings.
   Papers and headlines are tagged positive / negative / unclear by a rule-based readout classifier
   (`readout.py`). If a drug-specific headline already carries a clear readout, the catalyst is flagged
   ("results may already be out"). Papers are also used to sanity-check the proxy labels
   (`trialpred label-check` → `reports/label_check.md`).

When a Phase 3's approval match is for a drug that was already on the market, the approval only counts
if a trial condition appears in that application's FDA label indications (openFDA drug labels,
`trialpred ingest-fda-labels`) — so a failed trial in a new indication is not credited with an old
drug's supplement for something else. Code names of combination products are linked to the approved
brand when a trial lists the exact ingredient combination next to the code name (LCZ696 →
Entresto, QVA149 → Utibron; `fda_combos` table, built by `ingest-fda`).

Single-trial scoring (`explain`, MCP `predict_trial`) reuses a cached history index
(`data/models/history_context.pkl`, rebuilt automatically whenever the database changes): about 5 s
end to end, most of it start-up; the first call after a refresh takes ~15 s more.

Latest backtest (out-of-sample, 11.6k trials, session 5: mature base-rate track records, combination
products linked): AUC 0.70, Brier 0.166 (10% better than the phase base rate's 0.184), log loss 0.509,
ECE 0.022; isotonic calibration ECE 0.026, logistic regression AUC 0.69. Modest but real signal on a
noisy proxy label. Early years (2012-14) still under-predict by about 5 points (was 8-10 before the
area/modality track records waited for each trial's full outcome window). Label quality vs. published papers: [reports/label_check.md](reports/label_check.md).

## Setup
Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. No API keys needed. Optional environment
variables (see `.env.example`): `SEC_USER_AGENT` (an app name plus a contact address — SEC refuses anonymous
clients, so 8-K filings are skipped without it), `NCBI_API_KEY` (faster PubMed) and `OPENFDA_API_KEY`
(free; lifts openFDA's 1,000 requests/day limit — only needed if `ingest-fda-labels` has more to fetch).

```bash
uv sync
uv run trialpred refresh --full     # download everything, label, train (~10 min first time)
uv run trialpred catalysts --days 90            # upcoming readouts with probability + confidence
uv run trialpred catalysts --phase3 --sponsor "Vertex" --csv out.csv
uv run trialpred enrich             # news feeds + per-catalyst news, PubMed papers, SEC 8-Ks
uv run trialpred catalysts --phase3 --news      # adds latest linked headline per catalyst
uv run trialpred context NCT06468228            # papers, news and filings for one trial
uv run trialpred explain NCT06585787            # one trial: probability, confidence, drivers
uv run trialpred dashboard                      # HTML catalyst dashboard -> data/dashboard.html
uv run trialpred ingest-pubmed --no-upcoming --labelled --limit 4000 && uv run trialpred label-check
uv run trialpred backtest           # walk-forward evaluation -> reports/backtest.md
uv run trialpred refresh            # later: incremental update (last 30 days of CT.gov changes)
uv run pytest
```

Individual steps: `ingest [--since YYYY-MM-DD]`, `ingest-fda`, `ingest-fda-labels`, `ingest-tickers`, `build-labels`,
`train`, `stats`, `upcoming`, `ingest-news`, `ingest-pubmed`, `ingest-sec`. News sources are listed in
`config/news_feeds.csv` (Fierce Biotech's own RSS blocks automated clients, so it is read via a Google
News search restricted to fiercebiotech.com).

Data goes to `data/` (override with `TRIALPRED_DATA_DIR`); raw downloads are kept under `data/raw/`
so the database can be rebuilt offline. Sponsor→ticker overrides for subsidiaries (Janssen → JNJ,
Genentech → RHHBY, …) live in `config/ticker_overrides.csv` — add rows as you find misses.

## Using it through Monty
`monty.toml` starts the MCP server (`uv run python -m trialpred.mcp_server`, stdio). Tools:
- `upcoming_catalysts` — upcoming listed-company readouts with success probability and confidence
- `trial_details` — one trial by NCT number
- `database_summary` — how much data is loaded and when it was refreshed
- `trial_news` — headlines, PubMed papers and 8-Ks for a trial (NCT number) or a ticker's upcoming readouts
- `refresh_news` — pull the latest headlines and per-catalyst news (about a minute)
- `predict_trial` — one trial's success probability, confidence and main drivers, explained in plain words
- `build_dashboard` — rebuild the HTML dashboard (about a minute)

## Dashboard
`uv run trialpred dashboard [--days 180]` writes one self-contained file, `data/dashboard.html`
(no server, works offline; regenerate after `refresh`/`enrich`). It shows summary tiles, a sortable,
filterable table of upcoming readouts (expected date, ticker, phase, trial, probability bar against
the phase base rate, confidence, top drivers, warnings, linked news and papers) and the backtest's
calibration chart. Warnings: **results may already be out** (a drug-specific headline with a clear
positive/negative tone), **low confidence** (bagged models disagree), **little sponsor history**.

## Explanations
`trialpred explain NCT…` (and MCP `predict_trial`) compare the trial with typical training trials of
the same phase. Features are grouped (sponsor track record, drug history, indication, modality, trial
design, endpoints, population); each group's contribution is a sampled Shapley value — the average
change in probability when that group switches from a typical trial's values to this trial's, over
random orders and ~100 background trials. Contributions add up to the gap between this trial and the
typical one and are shown in percentage points. They explain the *model*, not biology: a big
"sponsor track record" effect means the sponsor's past trials (on the proxy label) drive the number.

## Known limitations
- Labels are proxies, not actual topline readouts; phase-transition and approval matching rely on
  drug-name matching (code names vs. generic names are missed sometimes; combination products are
  only linked when some trial lists the code name next to the exact ingredient combination). The indication check uses each drug's *current* label and word overlap,
  so it can miss synonyms ("leg" vs "lower limb") and cannot tell HER2-positive from HER2-negative.
- ClinicalTrials.gov returns the current record; a few registration fields may have been edited after
  the trial started. Anticipated enrolment is not used yet because only the current (actual) value
  is available without the version-history API.
- Readout dates are estimated primary completion dates, which often slip.
- The readout classifier is keyword rules: it misses nuance ("mixed", subgroup wins) and a drug's
  headline may concern another indication. Treat news tags as pointers to read, not verdicts.
