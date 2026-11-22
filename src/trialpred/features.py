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
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta

import numpy as np
import pandas as pd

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


def prior_stats(
    query_keys: pd.Series,  # per trial: list of keys
    query_asof: pd.Series,
    query_ids: pd.Series,
    lab: pd.DataFrame,  # columns: nct_id, label, resolution_date, keys (list)
) -> pd.DataFrame:
    """For each trial, count / success among labelled trials sharing a key, resolved strictly before as_of."""
    ex = lab[["nct_id", "label", "resolution_date", "keys"]].explode("keys").dropna(subset=["keys"])
    ex = ex.sort_values("resolution_date")
    groups = {
        k: (g["resolution_date"].to_numpy(dtype=str), np.cumsum(g["label"].to_numpy(dtype=float)),
            dict(zip(g["nct_id"], zip(g["resolution_date"], g["label"]))))
        for k, g in ex.groupby("keys")
    }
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
    return pd.DataFrame(
        {"n": n_arr, "rate": (s_arr + SMOOTH_A * PRIOR) / (n_arr + SMOOTH_A)}, index=query_keys.index
    )


def build_features(
    trials: pd.DataFrame,
    labels: pd.DataFrame,
    approvals: pd.DataFrame | None = None,
    as_of: pd.Series | None = None,
    history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Features for `trials` at dates `as_of`. `history` (default: trials) supplies sponsor activity
    and the trial attributes of labelled trials used for track records."""
    history = trials if history is None else history
    as_of = as_of_dates(trials) if as_of is None else as_of
    f = design_features(trials)
    f.insert(0, "nct_id", trials["nct_id"].values)
    f["as_of"] = as_of.values

    hist_f = design_features(history)
    hist = pd.DataFrame({
        "nct_id": history["nct_id"].values,
        "skey": history["lead_sponsor"].map(sponsor_key).values,
        "dkeys": history["interventions"].map(lambda s: sorted(trial_drug_keys(s))).values,
        "pg": hist_f["phase_group"].values,
        "area": hist_f["area"].values,
        "modality": hist_f["modality"].values,
        "start": history["start_date"].values,
    })
    lab = labels[labels["label"].notna() & labels["resolution_date"].notna()].merge(hist, on="nct_id", how="inner")
    lab["label"] = lab["label"].astype(float)

    skeys = trials["lead_sponsor"].map(sponsor_key)
    dkeys = trials["interventions"].map(lambda s: sorted(trial_drug_keys(s)))
    ids = trials["nct_id"]

    def add(name, qkeys, lkeys):
        lab2 = lab.assign(keys=lkeys)
        st = prior_stats(qkeys, as_of, ids, lab2)
        f[f"{name}_n"] = np.log1p(st["n"].values)
        f[f"{name}_rate"] = st["rate"].values

    add("sponsor", skeys.map(lambda k: [k]), lab["skey"].map(lambda k: [k]))
    add("sponsor_phase", pd.Series([[f"{k}|{p}"] for k, p in zip(skeys, f["phase_group"])], index=trials.index),
        lab.apply(lambda r: [f"{r.skey}|{r.pg}"], axis=1))
    add("drug", dkeys, lab["dkeys"])
    add("area_phase", pd.Series([[f"{a}|{p}"] for a, p in zip(f["area"], f["phase_group"])], index=trials.index),
        lab.apply(lambda r: [f"{r.area}|{r.pg}"], axis=1))
    add("modality_phase",
        pd.Series([[f"{m}|{p}"] for m, p in zip(f["modality"], f["phase_group"])], index=trials.index),
        lab.apply(lambda r: [f"{r.modality}|{r.pg}"], axis=1))

    # sponsor size: trials the sponsor had started before as_of (start dates are public at start)
    hs = hist.dropna(subset=["start"]).sort_values("start")
    starts = {k: g["start"].to_numpy(dtype=str) for k, g in hs.groupby("skey")}
    f["sponsor_trials_started"] = np.log1p([
        np.searchsorted(starts.get(k, np.array([], dtype=str)), a, side="left") if isinstance(a, str) else 0
        for k, a in zip(skeys, as_of)
    ])

    # drug already FDA-approved (any indication) before as_of, also via a code-name/brand synonym
    # whose link was public (first posted on CT.gov) before as_of
    first_appr: dict[str, str] = {}
    if approvals is not None and len(approvals):
        first_appr = approvals.dropna(subset=["approval_date"]).groupby("drug_key")["approval_date"].min().to_dict()
        if "first_post_date" in history.columns:
            first_appr = dated_approvals(history["interventions"], history["first_post_date"], first_appr)
    f["drug_previously_approved"] = [
        int(any(k in first_appr and first_appr[k] < a for k in ks)) if isinstance(a, str) else 0
        for ks, a in zip(dkeys, as_of)
    ]
    return f.reset_index(drop=True)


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
