import asyncio

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from trialpred import dashboard
from trialpred.explain import attributions, explanation_text, group_columns, reference_sample


class FakeModel:
    """Logistic-style model with an interaction, so group effects are not simply additive."""

    def predict_proba(self, X):
        z = -1 + 2 * X["sponsor_rate"] + 1.5 * X["drug_previously_approved"] * X["randomized"] - 0.5 * X["masking"]
        p = 1 / (1 + np.exp(-z.to_numpy()))
        return np.c_[1 - p, p]


class FakePipe:
    def __init__(self, columns, calibrated=False):
        self.columns = columns
        self.models = [FakeModel()]
        self.calibrator = None
        if calibrated:
            xs = np.linspace(0, 1, 50)
            self.calibrator = IsotonicRegression(out_of_bounds="clip").fit(xs, xs ** 1.5)

    def raw(self, X):
        return np.vstack([m.predict_proba(X[self.columns])[:, 1] for m in self.models])


COLS = ["sponsor_rate", "drug_previously_approved", "randomized", "masking", "phase_P3"]


def _bg(n=30, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"sponsor_rate": rng.uniform(0.1, 0.5, n), "drug_previously_approved": rng.integers(0, 2, n),
                         "randomized": rng.integers(0, 2, n), "masking": rng.integers(0, 5, n),
                         "phase_P3": np.ones(n)}).astype(float)


def test_group_columns_keep_phase_out_and_area_in_indication():
    cols = ["sponsor_rate", "sponsor_phase_n", "area_phase_rate", "area_Neoplasms", "phase_P3",
            "phase_group_P3", "modality_phase_rate", "endpoint_survival", "masking"]
    g = group_columns(cols)
    assert set(g["indication"]) == {"area_phase_rate", "area_Neoplasms"}
    assert g["modality"] == ["modality_phase_rate"]
    assert "sponsor_phase_n" in g["sponsor track record"]
    assert not any(c.startswith("phase") for cols_ in g.values() for c in cols_)


def test_shapley_contributions_sum_to_gap():
    pipe = FakePipe(COLS)
    X = pd.DataFrame([{"sponsor_rate": 0.8, "drug_previously_approved": 1, "randomized": 1, "masking": 4,
                       "phase_P3": 1}]).astype(float)
    contrib, p_typ, p_trial = attributions(pipe, X, _bg(), n_perm=6)
    assert abs(sum(contrib.values()) - (p_trial - p_typ)) < 1e-9
    assert contrib["sponsor track record"] > 0  # high sponsor rate pushes up
    assert set(contrib) == {"sponsor track record", "drug history", "trial design"}


def test_contributions_rescaled_to_calibrated_gap():
    pipe = FakePipe(COLS, calibrated=True)
    X = pd.DataFrame([{"sponsor_rate": 0.9, "drug_previously_approved": 1, "randomized": 1, "masking": 0,
                       "phase_P3": 1}]).astype(float)
    contrib, p_typ, p_trial = attributions(pipe, X, _bg(), n_perm=6)
    assert abs(sum(contrib.values()) - (p_trial - p_typ)) < 1e-6


def test_reference_sample_per_phase_group():
    X = _bg(200)
    pg = pd.Series(["P2"] * 150 + ["P3"] * 50)
    ref = reference_sample(X, pg, per_group=40)
    assert ref["__pg"].value_counts().to_dict() == {"P2": 40, "P3": 40}


def _explanation(**kw):
    e = {"nct_id": "NCT00000001", "title": "A trial", "sponsor": "Acme", "phase": "P3", "live": True,
         "as_of": "2026-01-01", "primary_completion": "2026-02-01", "p_success": 0.42, "confidence": "high",
         "base_rate": 0.3, "p_typical": 0.35, "proxy": "FDA approval of the drug within 3 years",
         "drivers": [("sponsor track record", 0.06), ("trial design", -0.02), ("modality", 0.001)],
         "facts": {"sponsor track record": "lots of history", "trial design": "open-label", "modality": "x"},
         "outcome": None}
    e.update(kw)
    return e


def test_explanation_text_mentions_drivers_and_warning():
    s = explanation_text(_explanation(), ticker="ACME", readout_news="positive (2026-01-05)")
    assert "42%" in s and "(ACME)" in s and "raises it by about 6 points" in s and "lowers it by about 2" in s
    assert "modality" not in s.lower().split("main drivers")[1].split("warning")[0]  # 0-point driver skipped
    assert "may already be out" in s


def test_dashboard_render_escapes_and_flags():
    rows = [{"primary_completion_date": "2026-12-01", "primary_completion_date_type": "ESTIMATED", "days_away": 10,
             "ticker": "ACME", "lead_sponsor": "Acme", "nct_id": "NCT00000001", "phases": "P3",
             "brief_title": "</script><b>x</b>", "p_success": 0.4, "base_rate": 0.3, "confidence": "low",
             "drivers": [["sponsor track record", 5]], "warnings": [], "latest_news": "", "news_sentiment": "",
             "news_n": 0, "n_papers": 0}]
    rows[0]["warnings"] = dashboard._warnings({**rows[0], "readout_news": "negative (2026-11-01)", "sponsor_history_n": 1})
    cal = {"bins": [{"bin": "0.1-0.2", "n": 100, "mean_pred": 0.15, "observed": 0.17}], "n": 100, "auc": 0.7,
           "brier": 0.17, "ece": 0.03, "brier_base": 0.19, "years": "2012-2023"}
    html = dashboard.render(rows, cal, 90, "2026-11-21")
    assert "</script><b>" not in html  # embedded JSON cannot close the script tag
    assert "not financial" in html.lower() and "Backtest AUC" in html and "<svg" in html
    labels = [w["label"] for w in rows[0]["warnings"]]
    assert labels == ["Results may already be out", "Low confidence", "Little sponsor history"]


def test_mcp_server_lists_tools():
    from trialpred.mcp_server import mcp

    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    assert {"predict_trial", "build_dashboard", "upcoming_catalysts"} <= names
