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
