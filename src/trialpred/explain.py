"""Single-trial prediction with an explanation of what drives it.

Attribution compares the trial with *typical trained-on trials of the same phase* (a background
sample of training rows stored on the model as `reference`). Features are grouped (sponsor track record,
drug history, design, ...) and each group's contribution is a sampled Shapley value: the average change
in the bag's probability when the group is switched from typical to the trial's own values, over
random orders and background trials. Contributions add up to the gap between the trial and the typical trial; they are
rescaled to the calibrated probability and reported in percentage points.
"""

from __future__ import annotations

import sqlite3
from datetime import date

import numpy as np
import pandas as pd

from trialpred import model as model_mod
from trialpred.features import context_for, as_of_dates, build_features, model_matrix
from trialpred.queries import ACTIVE_STATUSES

GROUPS: dict[str, list[str]] = {
    "sponsor track record": ["sponsor_n", "sponsor_rate", "sponsor_phase_n", "sponsor_phase_rate",
                             "sponsor_trials_started"],
    "drug history": ["drug_n", "drug_rate", "drug_previously_approved", "n_drugs"],
    "indication": ["area_", "n_conditions"],
    "modality": ["modality_"],
    "trial design": ["randomized", "masking", "placebo_arm", "active_comparator", "n_arms", "single_arm",
                     "purpose_treatment", "purpose_prevention", "has_collaborator"],
    "endpoints": ["endpoint_", "n_primary_outcomes", "n_secondary_outcomes"],
    "population": ["healthy_volunteers", "min_age", "pediatric"],
}

PROXY = {
    "P2": "a phase 3 trial of the same drug starting within 3 years",
    "P3": "FDA approval of the drug within 3 years",
}


def reference_sample(X: pd.DataFrame, phase_group: pd.Series, per_group: int = 100, seed: int = 0) -> pd.DataFrame:
    """Background trials for attribution: a random sample of training rows per phase group
    (column `__pg` holds the phase group)."""
    bg = X.assign(__pg=phase_group.values)
    parts = [g.sample(min(per_group, len(g)), random_state=seed) for _, g in bg.groupby("__pg")]
    return pd.concat(parts, ignore_index=True)


def group_columns(columns) -> dict[str, list[str]]:
    out = {}
    for g, specs in GROUPS.items():
        cols = [c for c in columns if any(c == s or (s.endswith("_") and c.startswith(s)) for s in specs)]
        if g != "indication":  # area_phase_* belongs to indication, not sponsor/modality name clashes
            cols = [c for c in cols if not c.startswith("area_")]
        if cols:
            out[g] = cols
    return out


def attributions(pipe, X: pd.DataFrame, background: pd.DataFrame, n_perm: int = 8,
                 seed: int = 0) -> tuple[dict, float, float]:
    """Group contributions for a one-row X versus typical trials *of the same phase*.

    Each background trial b gives a reference: the trial itself with every feature group switched to
    b's values (phase columns stay the trial's). Sampled Shapley values over the groups, averaged over
    background trials and random group orders, sum exactly to raw(trial) - mean raw(references); they
    are then rescaled to the calibrated scale. Returns (contributions, p_typical, p_trial)."""
    groups = group_columns(X.columns)
    names = list(groups)
    x = X.iloc[0].to_numpy(dtype=float)
    col_idx = {g: [X.columns.get_loc(c) for c in cols] for g, cols in groups.items()}
    bg = background.reindex(columns=X.columns, fill_value=0.0).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    k = len(names) + 1
    rows = np.empty((len(bg) * n_perm * k, len(x)))
    perms = []
    i = 0
    for b in bg:
        ref = x.copy()
        for g in names:
            ref[col_idx[g]] = b[col_idx[g]]
        for _ in range(n_perm):
            perm = rng.permutation(len(names))
            perms.append(perm)
            cur = ref.copy()
            rows[i] = cur
            i += 1
            for gi in perm:  # path from reference to the trial, one group at a time
                cur[col_idx[names[gi]]] = x[col_idx[names[gi]]]
                rows[i] = cur
                i += 1
    raw = pipe.raw(pd.DataFrame(rows, columns=X.columns)).mean(axis=0).reshape(-1, k)
    contrib = dict.fromkeys(names, 0.0)
    for path, perm in zip(raw, perms):
        for step, gi in enumerate(perm):
            contrib[names[gi]] += (path[step + 1] - path[step]) / len(perms)
    cal = pipe.calibrator.predict if pipe.calibrator is not None else (lambda v: v)
    r_refs, r_trial = raw[::n_perm, 0], float(raw[0, -1])
    p_typical, p_trial = float(np.mean(cal(r_refs))), float(cal(np.array([r_trial]))[0])
    # map raw-scale contributions onto the calibrated gap (isotonic is monotone)
    gap = r_trial - float(np.mean(r_refs))
    scale = (p_trial - p_typical) / gap if abs(gap) > 1e-4 else 1.0
    scale = scale if scale > 0 else 1.0
    return {g: float(v * scale) for g, v in contrib.items()}, p_typical, p_trial


def _n(x) -> int:
    return int(round(float(np.expm1(x))))


def facts(f: pd.Series) -> dict[str, str]:
    """Plain-language facts behind each driver group."""
    d = {}
    sn, spn = _n(f["sponsor_n"]), _n(f["sponsor_phase_n"])
    d["sponsor track record"] = (
        f"the sponsor has {sn} earlier trials with known outcomes ({spn} in this phase), "
        f"smoothed success rate {f['sponsor_phase_rate']:.0%} in this phase"
        if sn else "the sponsor has no earlier trials with known outcomes"
    )
    dn = _n(f["drug_n"])
    parts = ["the drug is already FDA-approved for something"] if f["drug_previously_approved"] else []
    parts.append(f"{dn} earlier trials of this drug with known outcomes, smoothed success rate {f['drug_rate']:.0%}"
                 if dn else "no earlier trials of this drug with known outcomes")
    d["drug history"] = "; ".join(parts)
    d["indication"] = (f"therapeutic area {f['area'].lower()}, where this phase historically succeeds "
                       f"{f['area_phase_rate']:.0%} of the time")
    d["modality"] = "modality " + {"cell_gene": "cell or gene therapy"}.get(f["modality"], str(f["modality"]).replace("_", " "))
    masking = {0: "open-label", 1: "single-blind", 2: "double-blind", 3: "triple-blind", 4: "quadruple-blind"}
    design = ["randomised" if f["randomized"] else "not randomised", masking.get(int(f["masking"]), "")]
    if f["placebo_arm"]:
        design.append("placebo-controlled")
    if f["active_comparator"]:
        design.append("active comparator")
    if f["single_arm"]:
        design.append("single arm")
    d["trial design"] = ", ".join(x for x in design if x) + f", {int(f['n_arms'])} arms"
    d["endpoints"] = (f"primary endpoint type {str(f['endpoint']).replace('_', ' ')}, "
                      f"{int(f['n_primary_outcomes'])} primary outcome{'s' if int(f['n_primary_outcomes']) != 1 else ''}")
    d["population"] = ("healthy volunteers" if f["healthy_volunteers"] else
                       "includes children" if f["pediatric"] else "adult patients")
    return d


def predict_trial(conn: sqlite3.Connection, nct_id: str, pipe=None, today: date | None = None) -> dict | None:
    """Prediction, confidence, base rate and ranked drivers for one trial.
    Active trials are scored at today's date; finished trials at their historical prediction date
    (90 days before primary completion) together with the known proxy outcome, if any."""
    nct_id = nct_id.strip().upper()
    trials, labels, approvals = model_mod.load_tables(conn)
    row = trials[trials["nct_id"] == nct_id]
    if row.empty:
        return None
    row = row.reset_index(drop=True)
    live = row.at[0, "overall_status"] in ACTIVE_STATUSES
    as_of = as_of_dates(row, today=(today or date.today()).isoformat(), live=live)
    f = build_features(row, labels, approvals, as_of=as_of, history=trials, ctx=context_for(conn, trials, labels, approvals))
    pipe = pipe or model_mod.load_model()
    pred = pipe.predict(f).iloc[0]
    X = model_matrix(f, pipe.columns)
    bg = getattr(pipe, "reference", None)
    if bg is None:
        raise RuntimeError("This model predates explanations; retrain with: uv run trialpred train")
    same = bg[bg["__pg"] == f.iloc[0]["phase_group"]]
    same = same if len(same) else bg
    contrib, p_typical, _ = attributions(pipe, X, same.drop(columns="__pg"))
    drivers = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))
    fr = f.iloc[0]
    lab = labels[labels["nct_id"] == nct_id]
    outcome = None
    if not lab.empty and pd.notna(lab.iloc[0]["label"]):
        outcome = {"label": int(lab.iloc[0]["label"]), "source": lab.iloc[0]["label_source"],
                   "resolved": lab.iloc[0]["resolution_date"]}
    t = row.iloc[0]
    return {
        "nct_id": nct_id, "title": t["brief_title"], "sponsor": t["lead_sponsor"], "status": t["overall_status"],
        "phase": fr["phase"], "phase_group": fr["phase_group"], "primary_completion": t["primary_completion_date"],
        "as_of": fr["as_of"], "live": bool(live),
        "p_success": float(pred["p_success"]), "confidence": pred["confidence"], "spread": float(pred["spread"]),
        "base_rate": pipe.base_rates.get(fr["phase_group"]), "p_typical": p_typical,
        "drivers": drivers, "facts": facts(fr), "outcome": outcome,
        "proxy": PROXY.get(fr["phase_group"], "phase progression or approval"),
    }


def explanation_text(e: dict, top: int = 3, ticker: str | None = None, readout_news: str = "") -> str:
    """Short spoken-style explanation."""
    phase = e["phase"].replace("P", "phase ").replace("/", " and ")
    s = f"{e['nct_id']}, {e['title'][:90]}, sponsored by {e['sponsor']}"
    s += f" ({ticker})." if ticker else "."
    when = "scored as of today" if e["live"] else f"scored as of {e['as_of']}, before its readout"
    s += (f" {phase.capitalize()}, primary completion {e['primary_completion']}, {when}. "
          f"Predicted success probability {e['p_success']:.0%}, {e['confidence']} confidence")
    if e["base_rate"] is not None:
        s += (f", against {e['p_typical']:.0%} for a typical {phase} trial"
              f" (historical base rate {e['base_rate']:.0%})")
    s += f". Success here means {e['proxy']}."
    lines = []
    for g, v in e["drivers"][:top]:
        pts = round(v * 100)
        if pts == 0:
            continue
        direction = "raises" if pts > 0 else "lowers"
        lines.append(f"{g.capitalize()} {direction} it by about {abs(pts)} points: {e['facts'][g]}.")
    if lines:
        s += " Main drivers versus that typical trial: " + " ".join(lines)
    if readout_news:
        s += f" Warning: a recent headline about this drug was {readout_news}, so results may already be out."
    if e["outcome"] is not None:
        res = "succeeded" if e["outcome"]["label"] else "did not succeed"
        s += (f" Known outcome: the trial {res} on the proxy ({str(e['outcome']['source']).replace('_', ' ')},"
              f" {e['outcome']['resolved']}). The current model may have been trained on this trial, so this is"
              " not an out-of-sample test; see the backtest for that.")
    return s
