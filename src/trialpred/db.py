"""SQLite storage. One file, zero cost; JSON-valued columns hold lists."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from trialpred import config

TRIAL_COLUMNS: dict[str, str] = {
    "nct_id": "TEXT PRIMARY KEY",
    "brief_title": "TEXT",
    "official_title": "TEXT",
    "acronym": "TEXT",
    "lead_sponsor": "TEXT",
    "lead_sponsor_class": "TEXT",
    "collaborators": "TEXT",  # JSON list of names
    "overall_status": "TEXT",
    "why_stopped": "TEXT",
    "start_date": "TEXT",
    "start_date_type": "TEXT",
    "primary_completion_date": "TEXT",
    "primary_completion_date_type": "TEXT",
    "completion_date": "TEXT",
    "completion_date_type": "TEXT",
    "first_submit_date": "TEXT",
    "first_post_date": "TEXT",
    "last_update_post_date": "TEXT",
    "results_first_post_date": "TEXT",
    "has_results": "INTEGER",
    "phases": "TEXT",  # e.g. "PHASE2|PHASE3"
    "allocation": "TEXT",
    "intervention_model": "TEXT",
    "masking": "TEXT",
    "primary_purpose": "TEXT",
    "enrollment_count": "INTEGER",
    "enrollment_type": "TEXT",  # ESTIMATED (anticipated) or ACTUAL
    "n_arms": "INTEGER",
    "arm_types": "TEXT",  # JSON list
    "conditions": "TEXT",  # JSON list
    "condition_mesh": "TEXT",  # JSON list of MeSH terms
    "condition_ancestors": "TEXT",  # JSON list of MeSH ancestor terms (therapeutic area)
    "keywords": "TEXT",  # JSON list
    "interventions": "TEXT",  # JSON list of {"type","name","other_names"}
    "intervention_mesh": "TEXT",  # JSON list
    "primary_outcomes": "TEXT",  # JSON list of {"measure","time_frame"}
    "n_secondary_outcomes": "INTEGER",
    "healthy_volunteers": "INTEGER",
    "sex": "TEXT",
    "min_age": "TEXT",
    "max_age": "TEXT",
    "n_locations": "INTEGER",
    "countries": "TEXT",  # JSON list
    "fetched_at": "TEXT",
}


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    init_schema(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    cols = ",\n  ".join(f"{k} {v}" for k, v in TRIAL_COLUMNS.items())
    conn.execute(f"CREATE TABLE IF NOT EXISTS trials (\n  {cols}\n)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_trials_sponsor ON trials(lead_sponsor)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_trials_status ON trials(overall_status)")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS ingest_runs ("
        " id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, started_at TEXT,"
        " finished_at TEXT, n_records INTEGER, params TEXT)"
    )
    conn.commit()


def upsert_trials(conn: sqlite3.Connection, rows: list[dict]) -> int:
    if not rows:
        return 0
    cols = list(TRIAL_COLUMNS)
    placeholders = ",".join("?" for _ in cols)
    conn.executemany(
        f"INSERT OR REPLACE INTO trials ({','.join(cols)}) VALUES ({placeholders})",
        [tuple(r.get(c) for c in cols) for r in rows],
    )
    conn.commit()
    return len(rows)
