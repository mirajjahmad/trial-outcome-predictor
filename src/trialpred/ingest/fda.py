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
