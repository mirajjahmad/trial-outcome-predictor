"""ClinicalTrials.gov API v2 ingestion.

Fetches pages of studies (1000 per page), stores each raw page gzipped under
data/raw/ctgov/<run>/ so the DB can be rebuilt offline, and upserts a flat `trials` row per study.
Docs: https://clinicaltrials.gov/data-api/api
"""

from __future__ import annotations

import gzip
import json
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import httpx

from trialpred import config, db

API_URL = "https://clinicaltrials.gov/api/v2/studies"

# Our universe: industry-sponsored interventional Phase 2 / 2-3 / 3 trials.
DEFAULT_FILTER = (
    "AREA[Phase](PHASE2 OR PHASE3) AND AREA[StudyType]INTERVENTIONAL "
    "AND AREA[LeadSponsorClass]INDUSTRY AND AREA[StartDate]RANGE[2000-01-01,MAX]"
)
# Results and documents sections are large and not needed (results posting is captured by flags/dates).
FIELDS = "protocolSection,derivedSection,hasResults"


def build_filter(since: str | None = None, extra: str | None = None) -> str:
    """Advanced-search expression; `since` restricts to records updated on/after a date (incremental)."""
    expr = DEFAULT_FILTER
    if since:
        expr += f" AND AREA[LastUpdatePostDate]RANGE[{since},MAX]"
    if extra:
        expr += f" AND ({extra})"
    return expr


def iter_pages(
    filter_expr: str,
    page_size: int = 1000,
    max_pages: int | None = None,
    client: httpx.Client | None = None,
) -> Iterator[dict]:
    """Yield raw API pages, following nextPageToken. Retries transient errors with backoff."""
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": config.USER_AGENT}, timeout=60)
    params = {
        "format": "json",
        "pageSize": page_size,
        "fields": FIELDS,
        "filter.advanced": filter_expr,
        "countTotal": "true",
    }
    try:
        n = 0
        while True:
            for attempt in range(5):
                try:
                    resp = client.get(API_URL, params=params)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError("retryable", request=resp.request, response=resp)
                    resp.raise_for_status()
                    break
                except (httpx.TransportError, httpx.HTTPStatusError):
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)
            page = resp.json()
            yield page
            n += 1
            token = page.get("nextPageToken")
            if not token or (max_pages and n >= max_pages):
                return
            params["pageToken"] = token
            params.pop("countTotal", None)
            time.sleep(0.3)  # be polite (API limit is ~50 req/min)
    finally:
        if own:
            client.close()


# ---------------------------------------------------------------- parsing


def norm_date(s: str | None) -> str | None:
    """CT.gov dates are 'YYYY', 'YYYY-MM' or 'YYYY-MM-DD'; normalise to YYYY-MM-DD (first of period)."""
    if not s:
        return None
    parts = s.split("-")
    if len(parts) == 1:
        return f"{parts[0]}-01-01"
    if len(parts) == 2:
        return f"{parts[0]}-{parts[1]}-01"
    return s[:10]


def _date(struct: dict | None) -> tuple[str | None, str | None]:
    struct = struct or {}
    return norm_date(struct.get("date")), struct.get("type")


def _j(x) -> str:
    return json.dumps(x, ensure_ascii=False)


def parse_study(study: dict, fetched_at: str | None = None) -> dict:
    ps = study.get("protocolSection", {})
    ds = study.get("derivedSection", {})
    ident = ps.get("identificationModule", {})
    status = ps.get("statusModule", {})
    spons = ps.get("sponsorCollaboratorsModule", {})
    design = ps.get("designModule", {})
    dinfo = design.get("designInfo", {})
    arms = ps.get("armsInterventionsModule", {})
    outcomes = ps.get("outcomesModule", {})
    elig = ps.get("eligibilityModule", {})
    cond = ps.get("conditionsModule", {})
    locs = ps.get("contactsLocationsModule", {}).get("locations", []) or []

    start, start_t = _date(status.get("startDateStruct"))
    pcd, pcd_t = _date(status.get("primaryCompletionDateStruct"))
    cd, cd_t = _date(status.get("completionDateStruct"))
    enroll = design.get("enrollmentInfo", {})
    hv = elig.get("healthyVolunteers")

    return {
        "nct_id": ident.get("nctId"),
        "brief_title": ident.get("briefTitle"),
        "official_title": ident.get("officialTitle"),
        "acronym": ident.get("acronym"),
        "lead_sponsor": spons.get("leadSponsor", {}).get("name"),
        "lead_sponsor_class": spons.get("leadSponsor", {}).get("class"),
        "collaborators": _j([c.get("name") for c in spons.get("collaborators", []) or []]),
        "overall_status": status.get("overallStatus"),
        "why_stopped": status.get("whyStopped"),
        "start_date": start,
        "start_date_type": start_t,
        "primary_completion_date": pcd,
        "primary_completion_date_type": pcd_t,
        "completion_date": cd,
        "completion_date_type": cd_t,
        "first_submit_date": norm_date(status.get("studyFirstSubmitDate")),
        "first_post_date": _date(status.get("studyFirstPostDateStruct"))[0],
        "last_update_post_date": _date(status.get("lastUpdatePostDateStruct"))[0],
        "results_first_post_date": _date(status.get("resultsFirstPostDateStruct"))[0],
        "has_results": int(bool(study.get("hasResults"))),
        "phases": "|".join(design.get("phases", []) or []),
        "allocation": dinfo.get("allocation"),
        "intervention_model": dinfo.get("interventionModel"),
        "masking": dinfo.get("maskingInfo", {}).get("masking"),
        "primary_purpose": dinfo.get("primaryPurpose"),
        "enrollment_count": enroll.get("count"),
        "enrollment_type": enroll.get("type"),
        "n_arms": len(arms.get("armGroups", []) or []),
        "arm_types": _j([a.get("type") for a in arms.get("armGroups", []) or []]),
        "conditions": _j(cond.get("conditions", []) or []),
        "condition_mesh": _j([m.get("term") for m in ds.get("conditionBrowseModule", {}).get("meshes", []) or []]),
        "condition_ancestors": _j(
            [m.get("term") for m in ds.get("conditionBrowseModule", {}).get("ancestors", []) or []]
        ),
        "keywords": _j(cond.get("keywords", []) or []),
        "interventions": _j(
            [
                {"type": i.get("type"), "name": i.get("name"), "other_names": i.get("otherNames", [])}
                for i in arms.get("interventions", []) or []
            ]
        ),
        "intervention_mesh": _j(
            [m.get("term") for m in ds.get("interventionBrowseModule", {}).get("meshes", []) or []]
        ),
        "primary_outcomes": _j(
            [
                {"measure": o.get("measure"), "time_frame": o.get("timeFrame")}
                for o in outcomes.get("primaryOutcomes", []) or []
            ]
        ),
        "n_secondary_outcomes": len(outcomes.get("secondaryOutcomes", []) or []),
        "healthy_volunteers": None if hv is None else int(bool(hv)),
        "sex": elig.get("sex"),
        "min_age": elig.get("minimumAge"),
        "max_age": elig.get("maximumAge"),
        "n_locations": len(locs),
        "countries": _j(sorted({loc.get("country") for loc in locs if loc.get("country")})),
        "fetched_at": fetched_at,
    }


# ---------------------------------------------------------------- orchestration


def ingest(
    since: str | None = None,
    max_pages: int | None = None,
    page_size: int = 1000,
    db_path: Path | None = None,
    raw_dir: Path | None = None,
    progress=print,
) -> int:
    """Download and store trials. Returns number of studies upserted."""
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(raw_dir or config.RAW_DIR) / "ctgov" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    conn = db.connect(db_path)
    expr = build_filter(since)
    total = 0
    try:
        for i, page in enumerate(iter_pages(expr, page_size=page_size, max_pages=max_pages), 1):
            with gzip.open(run_dir / f"page_{i:04d}.json.gz", "wt", encoding="utf-8") as fh:
                json.dump(page, fh)
            rows = [parse_study(s, now.isoformat()) for s in page.get("studies", [])]
            total += db.upsert_trials(conn, rows)
            if i == 1 and "totalCount" in page:
                progress(f"{page['totalCount']} studies match; fetching...")
            progress(f"page {i}: {total} studies stored")
        conn.execute(
            "INSERT INTO ingest_runs (source, started_at, finished_at, n_records, params) VALUES (?,?,?,?,?)",
            ("ctgov", now.isoformat(), datetime.now(timezone.utc).isoformat(), total,
             _j({"filter": expr, "max_pages": max_pages})),
        )
        conn.commit()
    finally:
        conn.close()
    return total


def rebuild_from_raw(raw_run_dir: Path, db_path: Path | None = None) -> int:
    """Re-parse stored raw pages into the DB (no network)."""
    conn = db.connect(db_path)
    total = 0
    try:
        for f in sorted(Path(raw_run_dir).glob("page_*.json.gz")):
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                page = json.load(fh)
            total += db.upsert_trials(conn, [parse_study(s) for s in page.get("studies", [])])
    finally:
        conn.close()
    return total
