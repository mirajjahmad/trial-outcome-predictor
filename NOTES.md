# Notes

## Session 1 (2026-11-21)
- Plan written (PLAN.md), 7 milestones.
- uv package `trialpred` (src layout). Deps: httpx, typer, pandas, mcp.
- **mcp is 2.x**: `FastMCP` was renamed — use `from mcp.server.mcpserver import MCPServer`.
- CT.gov API v2 works without keys; universe filter (industry, interventional, Phase 2/3, start>=2000)
  returns ~53.5k studies → 54 pages of 1000. `fields=protocolSection,derivedSection,hasResults`
  skips the bulky results section.
- Dates normalised to YYYY-MM-DD (month-only dates → day 01).
- Windows gotcha: PowerShell 5.1 `Set-Content -Encoding utf8` writes a BOM, which breaks
  pyproject.toml. Use the Write tool or strip BOMs.
- `uv run` re-syncs and fails if `trialpred.exe` is in use by a running ingest; use `uv run --no-sync`.
- Labels: 19k labelled of 53k (≈23% positive). Spot checks found ANDA (generic) approvals and
  extension studies creating false links → excluded both.
- **Censoring bias** (biggest finding): positives (phase transition / approval) resolve quickly,
  negatives only after the 3-year window, so "labels resolved before Y" over-represents positives
  among recent trials. First backtest had ECE 0.16 (over-confident). Fix: train only on trials whose
  window_end < Y; evaluate only trials whose window closed by the cutoff. ECE → 0.04.
- start_year dropped from model features (drift; trees extrapolate badly).
- GBM config: shallow (depth 3, 200 iters, lr 0.03, min leaf 100) beat deeper trees by ~0.02 AUC.
  Bagging with bootstrap hurt; 90% subsamples are fine.
- Backtest pooled: GBM AUC 0.673 / Brier 0.156 / ECE 0.040; logistic AUC 0.662; base rate Brier 0.167.
  Most important features: drug_rate, sponsor_phase_rate, area, phase, prior approval.
- SEC company_tickers.json returns 403 without a contact e-mail User-Agent → used Nasdaq Trader
  symbol directory instead (nasdaqlisted.txt + otherlisted.txt). Big-pharma subsidiaries and OTC ADRs
  via config/ticker_overrides.csv.
- Isotonic calibration yields step-valued probabilities (many 0.13 / 0.21). Consider smoothing
  (e.g. Platt on top, or spline calibration) later.

## Session 2 (2026-11-21) — Milestone 6: enrichment
- New modules: `ingest/pubmed.py` (E-utilities, `NCTxxxxxxxx[si]` search, batches of 40 NCT ids,
  efetch XML; conclusion section kept), `ingest/news.py` (RSS/Atom feeds from `config/news_feeds.csv`
  + Google News RSS search per catalyst), `ingest/sec.py` (8-Ks via EDGAR submissions JSON, needs
  `SEC_USER_AGENT`), `readout.py` (rule-based positive/negative/unclear classifier), `enrich.py`
  (matching news/papers/filings to trials, label check), `synonyms.py`.
- Feed access (from this machine, 2026-11): Fierce Biotech RSS, GlobeNewswire, Endpoints → 403 to
  bots (Cloudflare/Akamai). Did not try to evade; Fierce headlines come via Google News RSS
  `site:fiercebiotech.com`. PR Newswire biotech/health RSS and BioSpace `news.rss` work. FDA RSS 401.
- News→catalyst matching: drug name / code / acronym / NCT id ("drug" match) beats company name or
  "(NASDAQ: TICK)" ("company" match). Company-name match is case-sensitive using the sponsor's own
  capitalisation ('Sound Pharmaceuticals' matched 'light-and-sound' when case-insensitive).
- Useful catch: catalysts whose primary completion is still in the future often have *already read
  out* (e.g. AbbVie lutikizumab Ph3 INTREPID positive Oct 2026). `readout_news` column flags a
  drug-specific headline with clear sentiment; wording is "results may already be out" since a drug
  headline can be about another indication (felzartamab China approval in myeloma vs. AMR trial).
- Readout classifier pitfalls fixed: "$2.7B" broke the same-sentence gap (decimal points now allowed);
  "HER2-positive ... phase 3" read as positive (biomarker exclusion added). Stored paper/news sentiment
  is from ingest time; `label-check` re-scores papers with the current classifier.
- **Label check** (PubMed papers for 4,000 labelled trials, mostly Phase 3): 2.7k trials with
  results papers, ~630 with clear sentiment. Stopped-for-efficacy → 83% negative papers (good);
  fda_approval → 83% positive papers. no_fda_approval → ~75% *positive* papers: publication bias,
  ex-US-only approvals, positive-sounding secondary analyses, and — fixable — drug-name misses.
- **Drug synonyms** (from the label check): "Farxiga™" normalised to "farxigatm" (™/®/© now stripped);
  code names (RAD001, CP-690,550, RO4368451) never matched approvals under generic names. Built a
  union-find synonym map from CT.gov intervention name + other_names (skip combo names, components
  ≤ 8 keys). First attempt applied synonyms before the focal filter → merged generics exceeded the
  3-sponsor limit and 1.2k trials became unlabelled. Fix: focal decided on raw keys, synonyms used
  for matching only. Result: fda_approval positives 1,285 → 1,847, label/paper agreement 42% → 55%.
  Synonyms are applied on the label side only, not to features (avoid later-known name links).
- Known label noise remains: big drugs with many efficacy supplements (everolimus) can get a positive
  label from an unrelated-indication supplement (BOLERO-1 failed but Afinitor had supplements in the
  window). Indication-level matching needs openFDA drug label indications — future work.
- Backtest after synonym fix (same 11,627 eval trials): GBM AUC 0.673 → 0.690, Brier skill vs phase
  base rate 6.9% → 8.2% (raw Brier 0.171 not comparable: P3 positive rate rose 0.21 → 0.31). Early
  years (2012-14) now under-predict (ECE ~0.10): fewer pre-2012 approvals in training. Watch this.
- Session 2 cost ≈ $3; PubMed for 4.4k trials took ~10 min without an API key.

## Session 3 (2026-11-21) — Milestone 7: dashboard + explanations
- **.env.example push block**: the file held an email-shaped example value for SEC_USER_AGENT,
  which the secret scan flagged. Replaced with empty placeholders and rewrote the 3 unpushed commits
  (`git filter-branch --tree-filter` on `origin/main..HEAD`, then reflog expire + gc) so the old text
  is not in the history being pushed. README/sec.py examples no longer use an email-shaped string.
- `explain.py`: first try (one median "typical" row, single-group ablation) was misleading: medians
  of track-record counts describe a never-seen drug, and group effects summed to a fraction of the
  gap. Now: background sample of 100 training rows per phase group stored on the model
  (`Pipeline.reference`, needs `trialpred train`), sampled Shapley over 7 feature groups (phase columns
  held at the trial's value), contributions sum exactly to raw gap, then rescaled to the calibrated
  gap (isotonic is monotone). Tests check the sum property with an interacting fake model.
- "Typical phase 3 trial" scores ~39% while the all-history P3 base rate is 30%: isotonic is fit on
  the most recent 20% of training, where P3 positive rates are higher (more approvals linked since
  the synonym fix). Text reports both numbers.
- Known miss: KarXT (approved as Cobenfy in 2024) does not get `drug_previously_approved` because
  drug synonyms are used only on the label side. Worth adding for live scoring (and in training with
  point-in-time synonym dates if possible).
- Dashboard = one static HTML file (embedded JSON + vanilla JS, light/dark via prefers-color-scheme,
  inline SVG reliability diagram). Chose static over Streamlit: no extra dependency or server, can be
  opened from anywhere / attached. Per-row drivers use lighter Shapley settings (25 background × 4
  orders) so 450 rows build in ~35 s. JSON is embedded with `</` escaped.
- Single-trial explain takes ~10 s (build_features over full history). Acceptable for MCP.
- Headless Chrome screenshot works for checking the page:
  `chrome --headless=new --screenshot=… file:///…/data/dashboard.html`.

## Session 4 (2026-11-21) — Milestone 8: model/label improvements
- Publishing to GitHub: the agent cannot do it (a hook blocks remote operations); Monty uploads after
  its own secret scan. Checked: `.env.example` has only empty placeholders in every commit; no
  key/token patterns (sk-, ghp_, github_pat_, AKIA, KEY=/TOKEN=/SECRET= with values) in any diff. The
  only email in tracked files is the owner's own address in pyproject `authors` (uv init default, also
  the git author) — left as is. A backtest log was committed by mistake and untracked; `data/*.log`
  is now ignored.
- **Feature-side synonyms**: `synonyms.dated_approvals` — a code-name/brand link counts from the
  first_post_date of the earliest trial listing both names (max(link date, approval date)). Feature
  `drug_previously_approved` uses it. KarXT trials are now flagged as already approved. Caveat:
  CT.gov returns current records, so other_names added later are dated to first posting.
- **Platt calibration** (logistic on logit of bag mean, C=100, clipped 0.01-0.99) replaced isotonic.
  Same labels: AUC 0.690 → 0.695, Brier 0.1712 → 0.1703, log loss 0.525 → 0.519, ECE 0.046 → 0.040.
  Isotonic is still fitted (`Pipeline.isotonic`) and reported in the backtest for comparison.
- **Indication check**: for a P3 approval hit where the drug's first approval predates the hit, the
  application's current openFDA label "indications and usage" must contain a trial condition (at
  least half of the condition's specific 6-letter stems; cancer/carcinoma/tumour must match but does
  not count; parentheticals and generic words dropped). 592 applications fetched by
  `openfda.application_number` (123 had no label → unchecked). fda_approval positives 1,847 → 1,746.
  A first strict version (all words) flipped 135; spot check showed misses like "Leg Spasticity" vs
  "lower limb spasticity", hence the half rule. Flips look right: sarilumab/canakinumab in COVID,
  vigabatrin in cocaine dependence, deferiprone in PKAN.
- Label check vs papers unchanged (fda_approval 83% agreement, overall 54%): the flipped trials rarely
  have papers with clear sentiment.
- Backtest on new labels: AUC 0.690, Brier 0.1685 vs base 0.1841 (skill 8.5%), ECE 0.038.
  Reliability: under-prediction of 3-6 points in most bins, concentrated in 2012-14 (ECE ~0.09);
  2017+ ECE 0.02-0.04.
- `refresh` now runs `ingest-fda-labels` (cached; only new applications are fetched) instead of a
  bare label rebuild.
- Not done: anticipated enrolment (API v2 has no version history), combo-product synonyms, faster
  single-trial features. Timings: backtest ~1 min, label build ~20 s, dashboard ~40 s.

## Session 5 (2026-11-23) — Milestone 9: optional extras
- **Speed**: profiling showed single-trial `build_features` spent ~10-30 s on history-wide work
  (design features of all 53k trials, synonym map, `dated_approvals`). Split into
  `history_context()` → `HistoryContext` (track-record indexes, sponsor start dates, synonym-aware
  first-approval dates). Every lookup is as-of filtered at query time, so one context serves any date.
  `cached_context` memoises in-process and pickles to `data/models/history_context.pkl`, keyed by
  (CONTEXT_VERSION, maturity settings, DB path, size, mtime_ns); `context_for(conn, …)` picks the right
  file for the connection (no caching for in-memory DBs). Verified identical to the old builder on the
  full history and on 300 live trials. `trialpred explain` ≈5 s end to end (start-up + load_tables +
  Shapley). **Bump CONTEXT_VERSION if history_context's logic changes.**
- **Combination products**: `fda_combos` (841 NDA/BLA with ≥2 ingredient keys; brand keys = brand
  names minus ingredient keys) parsed from the cached Drugs@FDA zip (`ingest-fda` refreshes it).
  `synonyms.combo_links`: an intervention entry listing a combo string whose ingredient keys equal a
  product's ingredients *exactly* links the entry's other names to that application. Dropped: arm
  placeholders (`_JUNK_KEY`), names already in fda_approvals or a prefix of one ("tenofovir"), codes
  matching >1 ingredient set, and codes that some entry lists next to exactly one of the ingredients
  (AD-4833 = pioglitazone alone; "LCZ696 (sacubitril, valsartan)" lists both so it is kept).
  ~150 code keys. Labels: approval date; features: max(approval, first posting of the linking trial).
  11 P3 labels flipped to fda_approval (LCZ696→Entresto ×3, QVA149→Utibron ×2, ATM-AVI→Emblaveo,
  DR-1011→Lybrel ×2, Dymista, Ryzodeg, Quartette). The first, looser version (subset match) produced
  wrong hits such as Symbicort→Breztri and pioglitazone trials→Actoplus Met.
- **Early-year under-prediction — root cause**: not short history. In the 2012 fold the calibration
  slice (as_of 2008) had positive rate 0.23 ≈ test 0.25, but mean prediction on the test year was 0.16.
  Raw scores drifted because track-record *rates* drifted: area×phase rate 0.52 in the 2008 slice vs
  0.35 for 2012 trials. Successes resolve early (phase transition any time), failures at the window
  end (no transition after 3 y), so labels counted at resolution are success-heavy early in the data.
  Fix: for area×phase and modality×phase, a trial enters the record at max(resolution, primary
  completion + 3 y) ("mature"). Leakage-safe (only ever later). Tried on all five records: ECE 0.018
  but AUC 0.671 (sponsor/drug recency matters) — so sponsor/drug still count at resolution.
  Backtest: AUC 0.691 → 0.699, Brier 0.1685 → 0.1662, log loss 0.515 → 0.509, ECE 0.038 → 0.022.
  Mean pred vs observed 2012-14: 0.19/0.25, 0.23/0.28, 0.20/0.26 (was 0.16/0.25, 0.18/0.28, 0.17/0.26).
- Model retrained, dashboard rebuilt. KarXT-only trials (NCT05511363) now show the drug as already
  approved (Cobenfy via the combo link) — 53% vs 32% typical.

## Session 6 — publication readiness scan (2026-11-26)
- Scanned every blob reachable from all refs for API keys/tokens (sk-, ghp_, github_pat_, AKIA, KEY=/TOKEN=/SECRET=, private keys), local paths (C:\Users, /Users, /home) and emails. No secrets or local paths found. `.env.example` holds only empty placeholders.
- `main`/`origin/main` contain old data files (model.joblib, backtest_predictions.csv, backtest_s4.log, chk_tmp.py) — public data only, no personal info. The 114 MB `data/trialpred.db.bak_s5` exists only on the local branch `backup/before-bak-removal` (not on main); delete that branch before any mirror push.
- Personal data: owner's Gmail address was in `pyproject.toml` authors (removed this session) and remains in every commit's author/committer field and in older versions of pyproject.toml. Publishing would expose it. Repo NOT made public; owner to decide (accept it, or rewrite history with a GitHub noreply address, e.g. `git filter-repo --mailmap`, then force-push).
- The session sandbox blocks remote/visibility operations, so visibility must be changed by the owner/Monty: `gh repo edit --visibility public --accept-visibility-change-consequences`.

## Session 7 — history rewrite (2026-11-26)
- Backup of the original repo (all refs incl. `backup/before-bak-removal`, old SHAs; main was af7df8c): `data/history-backup/original-all-refs.bundle` (gitignored; restore with `git clone <bundle>`).
- Rewrote `main` with git-filter-repo (`uvx git-filter-repo --partial --refs main --mailmap ... --replace-text ...`): author and committer email set to `255455529+mirajjahmad@users.noreply.github.com` (GitHub id 255455529, login mirajjahmad); old `pyproject.toml` versions had the `, email = "<gmail>"` part stripped from the authors line. Final tree identical to af7df8c. 24 commits; old tip af7df8c, new tip d2975c0.
- Deleted local branch `backup/before-bak-removal` (it is in the bundle) and `refs/original`. Re-scan of every commit on main: 0 hits in author/committer fields, file contents or commit messages; 0 hits in the working tree. Repo-local `user.email` set to the noreply address.
- The session hook blocks sending commits to GitHub, so the forced update and the visibility change are left to Monty, in this order (do NOT make it public first, or the old history with the Gmail stays visible):
  1. `git push --force-with-lease=main:af7df8c origin main`
  2. `gh repo edit --visibility public --accept-visibility-change-consequences`
  3. Check: `gh repo view --json visibility` and that `gh api repos/mirajjahmad/<repo>/commits --jq '.[].commit.author.email'` shows only the noreply address.
