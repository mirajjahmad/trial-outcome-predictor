"""Outcome labels (proxy) with resolution dates for leakage control.

ClinicalTrials.gov has no "success" field, so we build proxy labels (see PLAN.md):

* Any phase, TERMINATED/SUSPENDED with an efficacy or safety stop reason -> 0
  (resolved at completion date).
* Phase 2 (incl. 1/2), COMPLETED, with a *focal* (novel-ish) drug:
    1 if a Phase 3 of that drug in an overlapping indication starts after this trial started and no
      later than `window_years` after its primary completion (resolved when that Phase 3 is posted);
    0 if no such Phase 3 and the window has fully elapsed before the data cutoff (resolved at the
      end of the window); otherwise pending (unlabelled).
* Phase 3 (incl. 2/3), COMPLETED, with US sites and a focal drug:
    1 if an FDA original approval or efficacy supplement for that drug is dated within
      [primary completion - 1y, primary completion + window] (resolved at approval date);
    0 if none and the window has elapsed; otherwise pending.

A drug key is "focal" when few distinct sponsors use it (default <= 3) - this filters out
background therapies (metformin, pembrolizumab in someone else's combo) that would create false
phase-transition / approval links.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from datetime import date, timedelta

import pandas as pd

from trialpred.synonyms import build as build_synonyms, combo_approval_rows
from trialpred.textnorm import classify_why_stopped, drug_keys, sponsor_key

LABEL_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS labels ("
    " nct_id TEXT PRIMARY KEY, phase_group TEXT, label INTEGER, label_source TEXT,"
    " resolution_date TEXT, stop_category TEXT, focal_drugs TEXT, evidence TEXT)"
)

# Extension / rollover / long-term-safety studies have no efficacy readout: never label them by completion.
EXTENSION_RE = re.compile(r"extension|roll-?over|continuation|long[- ]term (safety|follow)", re.I)

DRUG_TYPES = {"DRUG", "BIOLOGICAL", "GENETIC", "COMBINATION_PRODUCT"}


def phase_group(phases: str | None) -> str | None:
    p = phases or ""
    if "PHASE3" in p:
        return "P3"
    if "PHASE2" in p:
        return "P2"
    return None


def _add_years(d: str, years: float) -> str:
    return (date.fromisoformat(d) + timedelta(days=round(365.25 * years))).isoformat()


def trial_drug_keys(interventions_json: str | None) -> set[str]:
    keys: set[str] = set()
    for iv in json.loads(interventions_json or "[]"):
        if iv.get("type") in DRUG_TYPES:
            keys |= drug_keys(iv.get("name"), iv.get("other_names"))
    return keys


def _conditions(row) -> set[str]:
    mesh = set(json.loads(row["condition_mesh"] or "[]"))
    return mesh or {c.lower().strip() for c in json.loads(row["conditions"] or "[]")}


_GENERIC_WORDS = {
    "disease", "diseases", "disorder", "disorders", "syndrome", "patients", "adult", "adults", "chronic",
    "acute", "severe", "moderate", "mild", "advanced", "metastatic", "type", "with", "without", "and",
    "the", "of", "in", "or", "for", "stage", "primary", "secondary", "recurrent", "refractory",
    "relapsed", "healthy", "volunteers", "unspecified", "other", "neoplasms", "neoplasm", "children",
    "child", "pediatric", "paediatric", "subjects", "participants", "infection", "infections", "treatment",
}
_CANCER = {"cancer", "carcinoma", "tumor", "tumour", "tumors", "tumours", "malignancy", "malignant",
           "cancers", "carcinomas", "adenocarcinoma"}


def _content_stems(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = set()
    for w in words:
        if w in _GENERIC_WORDS or len(w) < 3:
            continue
        out.add("<cancer>" if w in _CANCER else w[:6])
    return out


def condition_in_indication(conditions: list[str], indication_text: str) -> bool:
    """True when, for at least one trial condition, at least half of its specific words appear in the
    label's indications text (6-letter stems; parentheticals dropped). 'cancer'/'carcinoma'/'tumour'
    must match too but does not count as a specific word, so 'Breast Cancer' needs 'breast'."""
    label = _content_stems(indication_text)
    for c in conditions:
        stems = _content_stems(re.sub(r"\([^)]*\)", " ", c))
        specific = stems - {"<cancer>"}
        if not specific or ("<cancer>" in stems and "<cancer>" not in label):
            continue
        if 2 * len(specific & label) >= len(specific):
            return True
    return False


def build_labels(
    trials: pd.DataFrame,
    approvals: pd.DataFrame | None = None,
    cutoff: str | None = None,
    window_years: float = 3.0,
    max_focal_sponsors: int = 3,
    synonyms: dict[str, str] | None = None,
    indications: dict[str, str] | None = None,
    needed: set[str] | None = None,
) -> pd.DataFrame:
    """Pure function: trials (as in the `trials` table) + approvals -> labels DataFrame.

    Indication check: when a Phase 3's approval hit is for a drug that was *already* approved before
    (a supplement or new application for a marketed molecule), the hit only counts if a trial
    condition appears in that application's current label indications (`indications`: application
    number -> text, from openFDA drug labels). Applications without label text are not checked and
    are added to `needed` so the caller can fetch them."""
    indications = indications or {}
    cutoff = cutoff or date.today().isoformat()
    t = trials.astype(object).where(trials.notna(), None)  # NaN -> None for string logic
    t["pg"] = t["phases"].map(phase_group)
    t["skey"] = t["lead_sponsor"].map(sponsor_key)
    # code name / generic / brand linking (trialpred.synonyms); outcome side only, see that module
    syn = synonyms if synonyms is not None else build_synonyms(t["interventions"])
    t["dkeys"] = t["interventions"].map(trial_drug_keys)
    t["conds"] = t.apply(_conditions, axis=1)
    t["cond_text"] = [
        json.loads(a or "[]") + json.loads(b or "[]") for a, b in zip(t["conditions"], t["condition_mesh"])
    ]

    # focal-drug filter: number of distinct sponsors per (raw) drug key. Decided on raw names so that
    # linking a code name to a widely used generic does not make the trial unlabelled; synonyms are
    # then applied for matching only (a focal 'rad001' matches approvals / P3s filed as 'everolimus').
    sponsors_per_key: dict[str, set] = defaultdict(set)
    for keys, s in zip(t["dkeys"], t["skey"]):
        for k in keys:
            sponsors_per_key[k].add(s)
    t["focal"] = t["dkeys"].map(
        lambda ks: {syn.get(k, k) for k in ks if len(sponsors_per_key[k]) <= max_focal_sponsors}
    )

    # index of Phase 3 trials by focal key, for phase-transition lookups
    p3_by_key: dict[str, list] = defaultdict(list)
    for r in t[t["pg"] == "P3"].itertuples():
        posted = min(d for d in (r.first_post_date, r.start_date) if d) if (r.first_post_date or r.start_date) else None
        for k in r.focal:
            p3_by_key[k].append((r.nct_id, r.start_date, posted, r.conds))

    appr_by_key: dict[str, list] = defaultdict(list)
    first_by_key: dict[str, str] = {}
    if approvals is not None and len(approvals):
        for k, d, app in zip(approvals["drug_key"], approvals["approval_date"], approvals["application_number"]):
            if d:
                ck = syn.get(k, k)
                appr_by_key[ck].append((d, app))
                if ck not in first_by_key or d < first_by_key[ck]:
                    first_by_key[ck] = d

    out = []
    for r in t.itertuples():
        if r.pg is None:
            continue
        stop = classify_why_stopped(r.why_stopped)
        rec = {
            "nct_id": r.nct_id, "phase_group": r.pg, "label": None, "label_source": None,
            "resolution_date": None, "stop_category": stop, "focal_drugs": json.dumps(sorted(r.focal)),
            "evidence": None,
        }
        status = r.overall_status
        end = r.completion_date or r.primary_completion_date or r.last_update_post_date

        if status in ("TERMINATED", "SUSPENDED") and stop in ("efficacy", "safety"):
            rec.update(label=0, label_source=f"stopped_{stop}", resolution_date=end)
        elif (
            status == "COMPLETED" and r.focal and r.primary_completion_date and r.start_date
            and not EXTENSION_RE.search(f"{r.brief_title or ''} {r.official_title or ''}")
        ):
            pcd = r.primary_completion_date
            window_end = _add_years(pcd, window_years)
            if r.pg == "P2":
                hits = []
                for k in r.focal:
                    for nct, start, posted, conds in p3_by_key.get(k, []):
                        if nct == r.nct_id or not start or not posted:
                            continue
                        if r.start_date < start <= window_end and (not r.conds or not conds or r.conds & conds):
                            hits.append((posted, nct))
                if hits:
                    posted, nct = min(hits)
                    rec.update(label=1, label_source="phase_transition", resolution_date=max(posted, r.start_date), evidence=nct)
                elif window_end <= cutoff:
                    rec.update(label=0, label_source="no_phase_transition", resolution_date=window_end)
            elif r.pg == "P3" and "United States" in (r.countries or ""):
                lo = _add_years(pcd, -1)
                hits = []
                for k in r.focal:
                    for d, app in appr_by_key.get(k, []):
                        if not lo <= d <= window_end:
                            continue
                        if first_by_key[k] < d:  # drug already marketed: check the indication
                            if app in indications:
                                if not condition_in_indication(r.cond_text, indications[app]):
                                    continue
                            elif needed is not None:
                                needed.add(app)
                        hits.append((d, app))
                if hits:
                    d, app = min(hits)
                    rec.update(label=1, label_source="fda_approval", resolution_date=max(d, pcd), evidence=app)
                elif window_end <= cutoff and appr_by_key:  # only if approvals were ingested
                    rec.update(label=0, label_source="no_fda_approval", resolution_date=window_end)
        out.append(rec)
    return pd.DataFrame(out)


def run(conn: sqlite3.Connection, cutoff: str | None = None, window_years: float = 3.0) -> pd.DataFrame:
    trials = pd.read_sql("SELECT * FROM trials", conn)
    try:
        approvals = pd.read_sql("SELECT drug_key, approval_date, application_number FROM fda_approvals", conn)
    except Exception:  # table not ingested yet
        approvals = None
    extra = combo_approval_rows(conn, trials, dated=False)  # code names of combination products
    if approvals is not None and extra is not None and len(extra):
        approvals = pd.concat([approvals, extra], ignore_index=True)
    try:
        ind = pd.read_sql("SELECT application_number, indications FROM fda_label_indications", conn)
        indications = dict(zip(ind["application_number"], ind["indications"].fillna("")))
    except Exception:  # not fetched yet (trialpred ingest-fda-labels)
        indications = {}
    # apps with no label on openFDA are stored with empty text: treat as unknown (not checked)
    indications = {a: t for a, t in indications.items() if t}
    labels = build_labels(trials, approvals, cutoff=cutoff, window_years=window_years, indications=indications)
    conn.execute("DROP TABLE IF EXISTS labels")
    conn.execute(LABEL_SCHEMA)
    labels.to_sql("labels", conn, if_exists="append", index=False)
    conn.commit()
    return labels
