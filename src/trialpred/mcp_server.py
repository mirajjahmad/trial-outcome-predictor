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
def upcoming_catalysts(days: int = 60, sponsor: str = "", phase3_only: bool = True, limit: int = 10) -> str:
    """List active trials whose primary completion (a likely data readout) falls in the next `days` days.
    Optionally filter by sponsor name. Research only, not financial advice."""
    with db.connect() as conn:
        rows = queries.upcoming_readouts(
            conn, days=days, sponsor=sponsor or None, phase3_only=phase3_only, limit=limit
        )
    if not rows:
        return f"No matching readouts in the next {days} days."
    lines = [
        f"{r['lead_sponsor']}, {r['phases'].replace('|', '/').lower()}, {r['brief_title'][:80]}, "
        f"primary completion {r['primary_completion_date']} ({r['nct_id']})"
        for r in rows
    ]
    return "\n".join(lines) + "\n" + config.DISCLAIMER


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
