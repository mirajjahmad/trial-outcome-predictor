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


COMBO_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS fda_combos ("
    " application_number TEXT PRIMARY KEY, approval_date TEXT, brand_keys TEXT, ingredient_keys TEXT)"
)


def parse_combos(records: list[dict]) -> list[tuple]:
    """Approved NDA/BLA combination products: (application, original approval date, brand keys JSON,
    ingredient keys JSON) for applications whose products have >= 2 distinct active-ingredient keys.
    Lets a trial's code name ('LCZ696') be linked to the brand ('Entresto') when the trial lists
    the exact ingredient combination ('sacubitril/valsartan') next to the code name."""
    rows = []
    for app in records:
        num = str(app.get("application_number", ""))
        if not num.startswith(("NDA", "BLA")):
            continue
        brands, ingr = set(), set()
        for p in app.get("products", []) or []:
            if p.get("brand_name") and drug_key(p["brand_name"]):
                brands.add(drug_key(p["brand_name"]))
            for ai in p.get("active_ingredients", []) or []:
                k = drug_key(ai.get("name"))
                if k:
                    ingr.add(k)
        brands -= ingr
        dates = [_date(s.get("submission_status_date")) for s in app.get("submissions", []) or []
                 if s.get("submission_status") == "AP" and s.get("submission_type") == "ORIG"]
        dates = [d for d in dates if d]
        if len(ingr) >= 2 and brands and dates:
            rows.append((num, min(dates), json.dumps(sorted(brands)), json.dumps(sorted(ingr))))
    return rows


def _zip_path() -> Path:
    return Path(config.RAW_DIR) / "openfda" / "drug-drugsfda.json.zip"


def store_combos(conn, records: list[dict]) -> int:
    rows = parse_combos(records)
    conn.execute(COMBO_SCHEMA)
    conn.execute("DELETE FROM fda_combos")
    conn.executemany("INSERT OR REPLACE INTO fda_combos VALUES (?,?,?,?)", rows)
    conn.commit()
    return len(rows)


def load_cached_records() -> list[dict]:
    with zipfile.ZipFile(_zip_path()) as z:
        return json.loads(z.read(z.namelist()[0])).get("results", [])


def ingest(db_path: Path | None = None, progress=print) -> int:
    zpath = _zip_path()
    zpath.parent.mkdir(parents=True, exist_ok=True)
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
        n_combo = store_combos(conn, data.get("results", []))
    finally:
        conn.close()
    progress(f"{len(rows)} approval-name rows and {n_combo} combination products stored")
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
