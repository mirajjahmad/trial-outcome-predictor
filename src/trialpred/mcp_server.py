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
    lines = [
        f"{r.ticker}, {r.phases} trial {r.nct_id}, {(r.brief_title or '')[:70]}. Expected around "
        f"{r.primary_completion_date}. Success probability {r.p_success:.0%}, {r.confidence} confidence."
        for r in df.head(limit).itertuples()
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


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
