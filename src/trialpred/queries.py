"""Read-only queries over the local DB used by the CLI and MCP server."""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta

ACTIVE_STATUSES = ("RECRUITING", "ACTIVE_NOT_RECRUITING", "ENROLLING_BY_INVITATION", "NOT_YET_RECRUITING")


def summary(conn: sqlite3.Connection) -> dict:
    total = conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
    by_status = dict(
        conn.execute(
            "SELECT overall_status, COUNT(*) FROM trials GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
    )
    by_phase = dict(
        conn.execute("SELECT phases, COUNT(*) FROM trials GROUP BY 1 ORDER BY 2 DESC").fetchall()
    )
    last = conn.execute(
        "SELECT finished_at FROM ingest_runs WHERE source='ctgov' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return {
        "total": total,
        "by_status": by_status,
        "by_phase": by_phase,
        "last_ingest": last[0] if last else None,
    }


def upcoming_readouts(
    conn: sqlite3.Connection,
    days: int = 90,
    sponsor: str | None = None,
    phase3_only: bool = False,
    today: date | None = None,
    limit: int = 50,
) -> list[dict]:
    """Active trials whose primary completion date falls in the next `days` days."""
    today = today or date.today()
    end = today + timedelta(days=days)
    q = (
        "SELECT nct_id, brief_title, lead_sponsor, phases, overall_status, primary_completion_date,"
        " primary_completion_date_type, enrollment_count, conditions FROM trials"
        f" WHERE overall_status IN ({','.join('?' for _ in ACTIVE_STATUSES)})"
        " AND primary_completion_date BETWEEN ? AND ?"
    )
    args: list = [*ACTIVE_STATUSES, today.isoformat(), end.isoformat()]
    if sponsor:
        q += " AND lead_sponsor LIKE ?"
        args.append(f"%{sponsor}%")
    if phase3_only:
        q += " AND phases LIKE '%PHASE3%'"
    q += " ORDER BY primary_completion_date LIMIT ?"
    args.append(limit)
    return [dict(r) for r in conn.execute(q, args).fetchall()]


def get_trial(conn: sqlite3.Connection, nct_id: str) -> dict | None:
    r = conn.execute("SELECT * FROM trials WHERE nct_id = ?", (nct_id.upper(),)).fetchone()
    return dict(r) if r else None
