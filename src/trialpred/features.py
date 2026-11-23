"""Point-in-time feature builder.

Every trial gets an `as_of` date: the moment the prediction is made.
* historical trials: 90 days before primary completion (a quarter before the expected readout),
  never earlier than the start date;
* live catalysts: today.

Leakage rules (tested in tests/test_features.py):
1. Design features come only from registration-time fields. Fields that change because of the
   outcome are excluded: actual enrolment (terminated trials enrol fewer), actual duration,
   status, results, why_stopped.
2. Track-record features (sponsor, drug, therapeutic area x phase, modality x phase) only count labels
   whose resolution_date < as_of, and never the trial's own label.
3. "Drug already approved" only counts FDA approvals dated before as_of, directly or via a synonym
   link first posted on CT.gov before as_of (trialpred.synonyms.dated_approvals).

The history-wide part (track-record indexes, sponsor start dates, synonym-aware approval dates) is
built once into a `HistoryContext`; every lookup in it is filtered by as_of at query time, so one
context serves any prediction date and can be cached (`cached_context`).
"""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from trialpred.config import DATA_DIR, DB_PATH
from trialpred.labels import phase_group, trial_drug_keys
from trialpred.synonyms import dated_approvals
from trialpred.textnorm import sponsor_key

AREAS = [
    "Neoplasms", "Infections", "Mental Disorders", "Nervous System Diseases", "Cardiovascular Diseases",
    "Respiratory Tract Diseases", "Nutritional and Metabolic Diseases", "Endocrine System Diseases",
    "Digestive System Diseases", "Skin and Connective Tissue Diseases", "Immune System Diseases",
    "Hemic and Lymphatic Diseases", "Urogenital Diseases", "Musculoskeletal Diseases", "Eye Diseases",
    "Genetic Diseases, Inborn",
]
MASKING = {"NONE": 0, "SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3, "QUADRUPLE": 4}
ENDPOINTS = [
    ("survival", r"overall survival|\bos\b|mortality|death"),
    ("pfs_event", r"progression[- ]free|event[- ]free|disease[- ]free|time to|relapse|recurrence|exacerbation"),
    ("response", r"response rate|\borr\b|remission|complete response|responder|acr\d0|pasi|easi"),
    ("biomarker", r"hba1c|ldl|viral load|hiv-1 rna|blood pressure|level|concentration|change from baseline in .*(serum|plasma)|fev1"),
    ("scale", r"score|scale|questionnaire|madrs|hamd|panss|adas|pain|symptom"),
    ("safety_pk", r"adverse|safety|tolerab|pharmacokinetic|\bauc\b|cmax|immunogenicity|antibody titer|seroconversion|gmt"),
]
SMOOTH_A = 5.0  # pseudo-count for smoothed track-record rates
PRIOR = 0.25


def as_of_dates(trials: pd.DataFrame, today: str | None = None, live: bool = False) -> pd.Series:
    if live:
        return pd.Series(today or date.today().isoformat(), index=trials.index)
    pcd = pd.to_datetime(trials["primary_completion_date"], errors="coerce") - timedelta(days=90)
    start = pd.to_datetime(trials["start_date"], errors="coerce")
    a = pcd.where(pcd > start, start)
    return a.dt.strftime("%Y-%m-%d")


def _area(ancestors_json, mesh_json) -> str:
    terms = set(json.loads(ancestors_json or "[]")) | set(json.loads(mesh_json or "[]"))
    for a in AREAS:
        if a in terms:
            return a
    return "Other"


def _modality(interventions_json) -> str:
    ivs = json.loads(interventions_json or "[]")
    text = " ".join(f"{i.get('type')} {i.get('name')} {' '.join(i.get('other_names') or [])}" for i in ivs).lower()
    if re.search(r"vaccin", text):
        return "vaccine"
    if re.search(r"car-?t|cell therapy|autologous|allogeneic|stem cell|gene therapy|aav|genetic", text):
        return "cell_gene"
    if re.search(r"mab\b|antibody|-mab|conjugate", text):
        return "antibody"
    if "biological" in text:
        return "other_biologic"
    if re.search(r"nib\b", text):
        return "kinase_inhibitor"
    if re.search(r"(tide|peptide)\b", text):
        return "peptide"
    return "small_molecule"


def _endpoint(primary_json) -> str:
    text = " ".join(o.get("measure") or "" for o in json.loads(primary_json or "[]")).lower()
    for name, pat in ENDPOINTS:
        if re.search(pat, text):
            return name
    return "other"


def _age_years(s) -> float:
    if not isinstance(s, str):
        return np.nan
    m = re.match(r"(\d+)\s*(year|month|week|day)", s.lower())
    if not m:
        return np.nan
    v = float(m.group(1))
    return v / {"year": 1, "month": 12, "week": 52, "day": 365}[m.group(2)]


def design_features(t: pd.DataFrame) -> pd.DataFrame:
    """Registration-time design features (no outcome-dependent fields)."""
    arms = t["arm_types"].map(lambda s: json.loads(s or "[]"))
    f = pd.DataFrame(index=t.index)
    f["phase"] = t["phases"].fillna("").str.replace("PHASE", "P").str.replace("|", "/")
    f["phase_group"] = t["phases"].map(phase_group)
    f["randomized"] = (t["allocation"] == "RANDOMIZED").astype(int)
    f["masking"] = t["masking"].map(MASKING).fillna(0)
    f["placebo_arm"] = arms.map(lambda a: int("PLACEBO_COMPARATOR" in a or "SHAM_COMPARATOR" in a))
    f["active_comparator"] = arms.map(lambda a: int("ACTIVE_COMPARATOR" in a))
    f["n_arms"] = t["n_arms"].fillna(0)
    f["single_arm"] = (t["intervention_model"] == "SINGLE_GROUP").astype(int)
    f["purpose_treatment"] = (t["primary_purpose"] == "TREATMENT").astype(int)
    f["purpose_prevention"] = (t["primary_purpose"] == "PREVENTION").astype(int)
    f["n_primary_outcomes"] = t["primary_outcomes"].map(lambda s: len(json.loads(s or "[]")))
    f["n_secondary_outcomes"] = t["n_secondary_outcomes"].fillna(0)
    f["endpoint"] = t["primary_outcomes"].map(_endpoint)
    f["healthy_volunteers"] = t["healthy_volunteers"].fillna(0)
    f["min_age"] = t["min_age"].map(_age_years)
    f["pediatric"] = (f["min_age"] < 18).astype(int)
    f["area"] = [_area(a, m) for a, m in zip(t["condition_ancestors"], t["condition_mesh"])]
    f["n_conditions"] = t["conditions"].map(lambda s: len(json.loads(s or "[]")))
    f["modality"] = t["interventions"].map(_modality)
    f["n_drugs"] = t["interventions"].map(lambda s: len(trial_drug_keys(s)))
    f["has_collaborator"] = t["collaborators"].map(lambda s: int(len(json.loads(s or "[]")) > 0))
    f["start_year"] = pd.to_datetime(t["start_date"], errors="coerce").dt.year
    return f


def _key_groups(lab: pd.DataFrame) -> dict:
    """key -> (sorted resolution dates, cumulative successes, {nct_id: (resolution_date, label)})."""
    ex = lab[["nct_id", "label", "resolution_date", "keys"]].explode("keys").dropna(subset=["keys"])
    ex = ex.sort_values("resolution_date", kind="stable")
    return {
        k: (g["resolution_date"].to_numpy(dtype=str), np.cumsum(g["label"].to_numpy(dtype=float)),
            dict(zip(g["nct_id"], zip(g["resolution_date"], g["label"]))))
        for k, g in ex.groupby("keys")
    }


def _lookup(groups: dict, query_keys, query_asof, query_ids, index) -> pd.DataFrame:
    """Count / smoothed success rate of labelled trials sharing a key, resolved strictly before as_of."""
    n_out, s_out = [], []
    for keys, asof, nid in zip(query_keys, query_asof, query_ids):
        n = s = 0.0
        if isinstance(asof, str):
            for k in set(keys or []):
                if k not in groups:
                    continue
                dates, cum, own = groups[k]
                i = int(np.searchsorted(dates, asof, side="left"))  # strictly before as_of
                n += i
                s += cum[i - 1] if i else 0.0
                if nid in own and own[nid][0] < asof:  # never count the trial's own label
                    n -= 1
                    s -= own[nid][1]
        n_out.append(n)
        s_out.append(s)
    n_arr, s_arr = np.array(n_out), np.array(s_out)
    return pd.DataFrame({"n": n_arr, "rate": (s_arr + SMOOTH_A * PRIOR) / (n_arr + SMOOTH_A)}, index=index)


def prior_stats(
    query_keys: pd.Series,  # per trial: list of keys
    query_asof: pd.Series,
    query_ids: pd.Series,
    lab: pd.DataFrame,  # columns: nct_id, label, resolution_date, keys (list)
) -> pd.DataFrame:
    """For each trial, count / success among labelled trials sharing a key, resolved strictly before as_of."""
    return _lookup(_key_groups(lab), query_keys, query_asof, query_ids, query_keys.index)


TRACK_RECORDS = ["sponsor", "sponsor_phase", "drug", "area_phase", "modality_phase"]


def _track_keys(skey, dkeys, pg, area, modality) -> dict[str, list]:
    """Keys a trial is grouped under for each track-record feature (same rule for query and history)."""
    return {
        "sponsor": [skey],
        "sponsor_phase": [f"{skey}|{pg}"],
        "drug": list(dkeys),
        "area_phase": [f"{area}|{pg}"],
        "modality_phase": [f"{modality}|{pg}"],
    }


@dataclass
class HistoryContext:
    """Everything the track-record and approval features need from the full history."""
    groups: dict  # feature name -> _key_groups
    starts: dict  # sponsor key -> sorted start dates
    first_appr: dict  # drug key -> first date it was publicly known as FDA-approved


MATURE_WINDOW_YEARS = 3.0  # = the label outcome window (labels.build_labels window_years)
MATURE_FEATURES = {"area_phase", "modality_phase"}  # broad base-rate features; see history_context


def history_context(history: pd.DataFrame, labels: pd.DataFrame, approvals: pd.DataFrame | None = None,
                    mature_years: float | None = MATURE_WINDOW_YEARS) -> HistoryContext:
    """`mature_years`: for the broad base-rate features (MATURE_FEATURES), a labelled trial enters
    the track record only once its whole outcome window
    (primary completion + mature_years) has closed, not at its resolution date. Successes resolve
    faster than failures (a phase transition can happen any time, a 'no transition' failure only
    at the window end), so counting labels as they resolve inflated early track-record rates
    (area x phase ~0.52 in 2008 vs ~0.35 in 2012) and made the backtest under-predict early years.
    Sponsor and drug records keep counting at resolution: they are sparse and recent news matters
    (making them mature too cost ~0.02 AUC). None = count everything at resolution."""
    hist = pd.DataFrame({
        "nct_id": history["nct_id"].values,
        "skey": history["lead_sponsor"].map(sponsor_key).values,
        "start": history["start_date"].values,
        "pcd": history["primary_completion_date"].values,
    })
    lab = labels[labels["label"].notna() & labels["resolution_date"].notna()][["nct_id", "label", "resolution_date"]]
    lab = lab.merge(hist[["nct_id", "skey", "pcd"]], on="nct_id", how="inner").reset_index(drop=True)
    lab["label"] = lab["label"].astype(float)
    mature = lab.copy()
    if mature_years is not None:
        pcd = pd.to_datetime(lab["pcd"], errors="coerce")
        wend = (pcd + pd.Timedelta(days=round(365.25 * mature_years))).dt.strftime("%Y-%m-%d")
        mature["resolution_date"] = np.where(wend.notna() & (wend > lab["resolution_date"]), wend, lab["resolution_date"])
    # design attributes are only needed for labelled trials
    lt = history.drop_duplicates("nct_id").set_index("nct_id").loc[lab["nct_id"]].reset_index()
    lf = design_features(lt)
    lab_keys = [
        _track_keys(s, sorted(trial_drug_keys(iv)), pg, a, m)
        for s, iv, pg, a, m in zip(lab["skey"], lt["interventions"], lf["phase_group"], lf["area"], lf["modality"])
    ]
    groups = {name: _key_groups((mature if name in MATURE_FEATURES else lab).assign(keys=[k[name] for k in lab_keys]))
              for name in TRACK_RECORDS}

    hs = hist.dropna(subset=["start"]).sort_values("start", kind="stable")
    starts = {k: g["start"].to_numpy(dtype=str) for k, g in hs.groupby("skey")}

    first_appr: dict[str, str] = {}
    if approvals is not None and len(approvals):
        first_appr = approvals.dropna(subset=["approval_date"]).groupby("drug_key")["approval_date"].min().to_dict()
        if "first_post_date" in history.columns:
            first_appr = dated_approvals(history["interventions"], history["first_post_date"], first_appr)
    return HistoryContext(groups, starts, first_appr)


def build_features(
    trials: pd.DataFrame,
    labels: pd.DataFrame,
    approvals: pd.DataFrame | None = None,
    as_of: pd.Series | None = None,
    history: pd.DataFrame | None = None,
    ctx: HistoryContext | None = None,
) -> pd.DataFrame:
    """Features for `trials` at dates `as_of`. `history` (default: trials) supplies sponsor activity
    and the trial attributes of labelled trials used for track records. Pass a precomputed `ctx`
    (`history_context` / `cached_context`) to skip the history pass; `labels`, `approvals` and
    `history` are then ignored."""
    history = trials if history is None else history
    as_of = as_of_dates(trials) if as_of is None else as_of
    ctx = ctx or history_context(history, labels, approvals)
    f = design_features(trials)
    f.insert(0, "nct_id", trials["nct_id"].values)
    f["as_of"] = as_of.values

    skeys = trials["lead_sponsor"].map(sponsor_key)
    dkeys = trials["interventions"].map(lambda s: sorted(trial_drug_keys(s)))
    qkeys = [_track_keys(s, d, pg, a, m)
             for s, d, pg, a, m in zip(skeys, dkeys, f["phase_group"], f["area"], f["modality"])]
    for name in TRACK_RECORDS:
        st = _lookup(ctx.groups[name], [k[name] for k in qkeys], as_of, trials["nct_id"], trials.index)
        f[f"{name}_n"] = np.log1p(st["n"].values)
        f[f"{name}_rate"] = st["rate"].values

    # sponsor size: trials the sponsor had started before as_of (start dates are public at start)
    empty = np.array([], dtype=str)
    f["sponsor_trials_started"] = np.log1p([
        np.searchsorted(ctx.starts.get(k, empty), a, side="left") if isinstance(a, str) else 0
        for k, a in zip(skeys, as_of)
    ])

    # drug already FDA-approved (any indication) before as_of, also via a code-name/brand synonym
    # whose link was public (first posted on CT.gov) before as_of
    fa = ctx.first_appr
    f["drug_previously_approved"] = [
        int(any(k in fa and fa[k] < a for k in ks)) if isinstance(a, str) else 0
        for ks, a in zip(dkeys, as_of)
    ]
    return f.reset_index(drop=True)


CONTEXT_PATH = Path(DATA_DIR) / "models" / "history_context.pkl"
CONTEXT_VERSION = 2  # bump when history_context's logic changes, to invalidate on-disk caches
_MEMO: dict = {}


def cached_context(trials, labels, approvals, db_path: Path | None = None, path: Path | None = None) -> HistoryContext:
    """History context cached in memory and on disk, keyed by the database file's size and mtime,
    so any ingest or label rebuild invalidates it. The pickle is a local cache written by this tool."""
    db_path = Path(db_path or DB_PATH)
    path = Path(path or CONTEXT_PATH)
    st = db_path.stat() if db_path.exists() else None
    key = (CONTEXT_VERSION, MATURE_WINDOW_YEARS, tuple(sorted(MATURE_FEATURES)), str(db_path),
           st.st_size, st.st_mtime_ns) if st else None
    if key and _MEMO.get("key") == key:
        return _MEMO["ctx"]
    ctx = None
    if key and path.exists():
        try:
            saved_key, saved = pickle.loads(path.read_bytes())
            ctx = saved if saved_key == key else None
        except Exception:
            ctx = None
    if ctx is None:
        ctx = history_context(trials, labels, approvals)
        if key:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps((key, ctx)))
    if key:
        _MEMO.update(key=key, ctx=ctx)
    return ctx


def context_for(conn, trials, labels, approvals) -> HistoryContext:
    """Cached context for the database behind `conn` (no caching for in-memory databases)."""
    row = conn.execute("PRAGMA database_list").fetchone()
    db_file = row[2] if row else ""
    if not db_file:
        return history_context(trials, labels, approvals)
    db_file = Path(db_file)
    path = CONTEXT_PATH if db_file.resolve() == Path(DB_PATH).resolve() else db_file.with_suffix(".ctx.pkl")
    return cached_context(trials, labels, approvals, db_path=db_file, path=path)


NON_FEATURES = ["nct_id", "as_of", "label", "resolution_date", "label_source", "window_end", "start_year"]
CATEGORICAL = ["phase", "phase_group", "endpoint", "area", "modality"]


def model_matrix(f: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """One-hot categoricals, drop identifiers. Pass `columns` to align with a trained model."""
    drop = [c for c in NON_FEATURES if c in f.columns]
    X = pd.get_dummies(f.drop(columns=drop), columns=CATEGORICAL, dtype=float)
    X = X.astype(float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X
