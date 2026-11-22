"""openFDA Drugs@FDA bulk download -> `fda_approvals` table.

One row per approved submission (original approvals and efficacy supplements = new indications),
with every brand / active-ingredient name normalised to a matching key.
Source: https://open.fda.gov/apis/drug/drugsfda/ (free, no key needed for bulk files).
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import httpx

from trialpred import config, db
from trialpred.textnorm import drug_key

URL = "https://download.open.fda.gov/drug/drugsfda/drug-drugsfda-0001-of-0001.json.zip"

SCHEMA = (
    "CREATE TABLE IF NOT EXISTS fda_approvals ("
    " application_number TEXT, sponsor_name TEXT, submission_type TEXT, submission_class TEXT,"
    " approval_date TEXT, drug_key TEXT, drug_name TEXT)"
)


def _date(s: str | None) -> str | None:
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if s and len(s) >= 8 else None


def parse(records: list[dict]) -> list[tuple]:
    rows = []
    for app in records:
        if not str(app.get("application_number", "")).startswith(("NDA", "BLA")):
            continue  # skip generics (ANDA): they are not evidence a sponsor's trial succeeded
        names: set[str] = set()
        for p in app.get("products", []) or []:
            if p.get("brand_name"):
                names.add(p["brand_name"])
            for ai in p.get("active_ingredients", []) or []:
                if ai.get("name"):
                    names.add(ai["name"])
        for s in app.get("submissions", []) or []:
            if s.get("submission_status") != "AP":
                continue
            stype = s.get("submission_type")
            sclass = s.get("submission_class_code")
            if not (stype == "ORIG" or (stype == "SUPPL" and sclass == "EFFICACY")):
                continue
            d = _date(s.get("submission_status_date"))
            for n in names:
                k = drug_key(n)
                if k:
                    rows.append((app.get("application_number"), app.get("sponsor_name"), stype, sclass, d, k, n))
    return rows


def ingest(db_path: Path | None = None, progress=print) -> int:
    raw = Path(config.RAW_DIR) / "openfda"
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / "drug-drugsfda.json.zip"
    progress("downloading Drugs@FDA bulk file...")
    with httpx.Client(headers={"User-Agent": config.USER_AGENT}, timeout=120, follow_redirects=True) as c:
        resp = c.get(URL)
        resp.raise_for_status()
        zpath.write_bytes(resp.content)
    with zipfile.ZipFile(io.BytesIO(zpath.read_bytes())) as z:
        data = json.loads(z.read(z.namelist()[0]))
    rows = parse(data.get("results", []))
    conn = db.connect(db_path)
    try:
        conn.execute(SCHEMA)
        conn.execute("DELETE FROM fda_approvals")
        conn.executemany("INSERT INTO fda_approvals VALUES (?,?,?,?,?,?,?)", rows)
        conn.commit()
    finally:
        conn.close()
    progress(f"{len(rows)} approval-name rows stored")
    return len(rows)


# ------------------------------------------------------------------ label indications

LABEL_URL = "https://api.fda.gov/drug/label.json"
LABEL_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS fda_label_indications ("
    " application_number TEXT PRIMARY KEY, indications TEXT, effective_time TEXT, fetched_at TEXT)"
)


def fetch_label_indications(conn, apps, max_requests: int = 900, progress=print) -> int:
    """Current 'Indications and usage' text per NDA/BLA from the openFDA drug label API, cached in
    `fda_label_indications` (apps with no label get an empty row, so they are not re-queried).
    Without OPENFDA_API_KEY openFDA allows 1,000 requests per day; reruns resume where they stopped."""
    import os
    import time
    from datetime import datetime, timezone

    conn.execute(LABEL_SCHEMA)
    done = {r[0] for r in conn.execute("SELECT application_number FROM fda_label_indications")}
    todo = sorted(set(apps) - done)[:max_requests]
    key = os.environ.get("OPENFDA_API_KEY")
    n = 0
    with httpx.Client(headers={"User-Agent": config.USER_AGENT}, timeout=30) as c:
        for i, app in enumerate(todo):
            params = {"search": f'openfda.application_number:"{app}"', "limit": 5}
            if key:
                params["api_key"] = key
            r = c.get(LABEL_URL, params=params)
            if r.status_code == 429:
                progress("openFDA rate limit reached; run again tomorrow (or set OPENFDA_API_KEY)")
                break
            text, eff = "", None
            if r.status_code == 200:
                res = sorted(r.json().get("results", []), key=lambda x: x.get("effective_time", ""), reverse=True)
                if res:
                    text = " ".join(res[0].get("indications_and_usage") or [])
                    eff = res[0].get("effective_time")
            elif r.status_code != 404:
                r.raise_for_status()
            conn.execute(
                "INSERT OR REPLACE INTO fda_label_indications VALUES (?,?,?,?)",
                (app, text, eff, datetime.now(timezone.utc).isoformat()),
            )
            n += 1
            if i % 50 == 0:
                conn.commit()
                progress(f"{i + 1}/{len(todo)} labels")
            time.sleep(0.05 if key else 0.3)
    conn.commit()
    return n
