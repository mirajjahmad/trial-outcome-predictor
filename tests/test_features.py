import json
import numpy as np

import pandas as pd

from trialpred.features import build_features, model_matrix


def _t(nct, start, pcd, drug="ABC-1", sponsor="Acme Bio", phases="PHASE2"):
    return {
        "nct_id": nct, "phases": phases, "overall_status": "COMPLETED", "start_date": start,
        "primary_completion_date": pcd, "lead_sponsor": sponsor, "allocation": "RANDOMIZED",
        "masking": "DOUBLE", "arm_types": json.dumps(["EXPERIMENTAL", "PLACEBO_COMPARATOR"]), "n_arms": 2,
        "intervention_model": "PARALLEL", "primary_purpose": "TREATMENT",
        "primary_outcomes": json.dumps([{"measure": "Overall survival"}]), "n_secondary_outcomes": 3,
        "healthy_volunteers": 0, "min_age": "18 Years", "condition_ancestors": json.dumps(["Neoplasms"]),
        "condition_mesh": json.dumps(["Lung Neoplasms"]), "conditions": json.dumps(["NSCLC"]),
        "collaborators": "[]",
        "interventions": json.dumps([{"type": "DRUG", "name": drug, "other_names": []}]),
    }


TRIALS = pd.DataFrame([
    _t("A", "2010-01-01", "2012-01-01", drug="AAA-1"),
    _t("B", "2011-01-01", "2013-01-01", drug="BBB-1"),
    _t("C", "2014-01-01", "2016-01-01", drug="CCC-1"),  # as_of = 2015-10-03
])


def _labels(resolutions):
    return pd.DataFrame([
        {"nct_id": k, "label": v[0], "resolution_date": v[1]} for k, v in resolutions.items()
    ])


def test_track_record_uses_only_past_resolutions():
    lab = _labels({"A": (1, "2013-01-01"), "B": (0, "2014-06-01"), "C": (1, "2017-01-01")})
    f = build_features(TRIALS, lab).set_index("nct_id")
    # C sees A and B (resolved before its as_of 2015-10-03): 1 success / 2
    assert abs(f.loc["C", "sponsor_n"] - np.log1p(2)) < 1e-9
    assert abs(f.loc["C", "sponsor_rate"] - (1 + 5 * 0.25) / (2 + 5)) < 1e-9
    # A (as_of 2011-10-03) sees nothing
    assert f.loc["A", "sponsor_n"] == 0
    # broad base-rate features count a trial only once its outcome window closed: A's closed
    # 2015-01-01, B's (primary completion 2013 + 3y) only in 2016, so C's area x phase record has A only
    assert abs(f.loc["C", "area_phase_n"] - np.log1p(1)) < 1e-9
    from trialpred.features import history_context
    g = build_features(TRIALS, lab, ctx=history_context(TRIALS, lab, mature_years=None)).set_index("nct_id")
    assert abs(g.loc["C", "area_phase_n"] - np.log1p(2)) < 1e-9


def test_future_labels_do_not_change_features():
    base = _labels({"A": (1, "2013-01-01"), "B": (0, "2014-06-01")})
    f1 = build_features(TRIALS, base)
    # add / flip labels that resolve after every trial's as_of: features must be identical
    later = pd.concat([base, _labels({"C": (1, "2030-01-01")})])
    later.loc[later.nct_id == "B", "resolution_date"] = "2014-06-01"
    f2 = build_features(TRIALS, later)
    pd.testing.assert_frame_equal(f1, f2)
    flipped = later.copy()
    flipped.loc[flipped.nct_id == "C", "label"] = 0
    pd.testing.assert_frame_equal(f2, build_features(TRIALS, flipped))


def test_own_label_never_counted():
    # C's own label resolved *before* its as_of (e.g. phase 3 started early) - must not leak
    lab = _labels({"C": (1, "2015-01-01")})
    f = build_features(TRIALS, lab).set_index("nct_id")
    assert f.loc["C", "sponsor_n"] == 0 and f.loc["C", "drug_n"] == 0


def test_approvals_only_before_as_of():
    appr = pd.DataFrame([{"drug_key": "ccc1", "approval_date": "2020-01-01"},
                         {"drug_key": "aaa1", "approval_date": "2005-01-01"}])
    f = build_features(TRIALS, _labels({}).reindex(columns=["nct_id", "label", "resolution_date"]), appr).set_index("nct_id")
    assert f.loc["C", "drug_previously_approved"] == 0
    assert f.loc["A", "drug_previously_approved"] == 1


def test_precomputed_context_matches_and_cache_invalidates(tmp_path):
    import os
    from trialpred import features as F

    lab = _labels({"A": (1, "2013-01-01"), "B": (0, "2014-06-01")})
    full = build_features(TRIALS, lab)
    one = TRIALS[TRIALS.nct_id == "C"].reset_index(drop=True)
    ctx = F.history_context(TRIALS, lab)
    f1 = build_features(one, None, as_of=pd.Series(["2015-10-03"]), ctx=ctx)
    pd.testing.assert_frame_equal(f1, full[full.nct_id == "C"].reset_index(drop=True))

    dbf, pkl = tmp_path / "x.db", tmp_path / "ctx.pkl"
    dbf.write_bytes(b"v1")
    F._MEMO.clear()
    c1 = F.cached_context(TRIALS, lab, None, db_path=dbf, path=pkl)
    F._MEMO.clear()
    asof = pd.Series(["2015-10-03"])
    c2 = F.cached_context(TRIALS, None, None, db_path=dbf, path=pkl)  # loaded from disk, labels unused
    pd.testing.assert_frame_equal(build_features(one, None, as_of=asof, ctx=c2), f1)
    dbf.write_bytes(b"v2 changed")  # database changed -> rebuilt from the new labels
    os.utime(dbf, ns=(1, 1))
    c3 = F.cached_context(TRIALS, _labels({"A": (0, "2013-01-01")}), None, db_path=dbf, path=pkl)
    f3 = build_features(one, None, as_of=asof, ctx=c3)
    assert f3.at[0, "sponsor_n"] == np.log1p(1) and f3.at[0, "sponsor_rate"] == (0 + 5 * 0.25) / 6
    F._MEMO.clear()


def test_model_matrix_alignment():
    f = build_features(TRIALS, _labels({"A": (1, "2013-01-01")}))
    X = model_matrix(f)
    assert "nct_id" not in X and "as_of" not in X and "area_Neoplasms" in X
    X2 = model_matrix(f.iloc[:1], columns=list(X.columns) + ["phase_P3"])
    assert X2.shape[1] == X.shape[1] + 1
