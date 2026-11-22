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
