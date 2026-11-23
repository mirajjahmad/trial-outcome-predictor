"""Model training, calibration and walk-forward backtest.

Pipeline (`fit_pipeline`): a bag of shallow gradient-boosted tree models (90% subsamples of the earliest
80% of the training window, by as_of) whose mean prediction is calibrated with Platt scaling (logistic
regression on the logit of the raw score) fitted on the most recent 20%. Platt replaced isotonic in
session 4: smooth, no flat steps that give many trials the same probability, less overfit on a small
calibration slice. Isotonic is still fitted and scored in the backtest for comparison. The spread across the bag gives a confidence signal.

Backtest (`walk_forward`): for each year Y, train only on labels *resolved* before Jan 1 of Y
(and as_of before Y), then score trials whose as_of falls in Y. Compared against the historical
base rate per phase and a logistic-regression baseline.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trialpred import config
from trialpred.synonyms import combo_approval_rows
from trialpred.features import build_features, model_matrix

MODEL_PATH = config.DATA_DIR / "models" / "model.joblib"
REPORT_PATH = config.PROJECT_ROOT / "reports" / "backtest.md"


# ------------------------------------------------------------------ data


def load_tables(conn: sqlite3.Connection):
    trials = pd.read_sql("SELECT * FROM trials", conn)
    labels = pd.read_sql("SELECT * FROM labels", conn)
    try:
        approvals = pd.read_sql("SELECT drug_key, approval_date FROM fda_approvals", conn)
    except Exception:
        approvals = None
    extra = combo_approval_rows(conn, trials, dated=True)  # code names of combination products
    if approvals is not None and extra is not None and len(extra):
        approvals = pd.concat([approvals, extra[["drug_key", "approval_date"]]], ignore_index=True)
    return trials, labels, approvals


def labelled_dataset(trials, labels, approvals, window_years: float = 3.0) -> pd.DataFrame:
    """Features + labels. `window_end` = primary completion + outcome window: the date by which the
    trial's label (positive or negative) is guaranteed to be observable."""
    f = build_features(trials, labels, approvals)
    pcd = pd.to_datetime(trials["primary_completion_date"], errors="coerce")
    f["window_end"] = (pcd + pd.Timedelta(days=round(365.25 * window_years))).dt.strftime("%Y-%m-%d").values
    lab = labels[labels["label"].notna()][["nct_id", "label", "resolution_date", "label_source"]]
    d = f.merge(lab, on="nct_id", how="inner").dropna(subset=["as_of", "resolution_date"])
    d["label"] = d["label"].astype(int)
    return d.sort_values("as_of").reset_index(drop=True)


# ------------------------------------------------------------------ model


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """p = sigmoid(a * logit(raw) + b). Smooth and monotone (explain.py relies on monotone)."""

    def fit(self, raw, y):
        self.lr = LogisticRegression(C=100.0).fit(_logit(raw)[:, None], y)
        return self

    def predict(self, raw):
        return np.clip(self.lr.predict_proba(_logit(raw)[:, None])[:, 1], 0.01, 0.99)


@dataclass
class Pipeline:
    columns: list[str]
    models: list = field(default_factory=list)
    calibrator: PlattCalibrator | IsotonicRegression | None = None
    isotonic: IsotonicRegression | None = None  # kept for backtest comparison
    base_rates: dict = field(default_factory=dict)
    trained_through: str | None = None
    n_train: int = 0
    reference: pd.DataFrame | None = None  # background trials used by explain.py

    def raw(self, X: pd.DataFrame) -> np.ndarray:
        return np.vstack([m.predict_proba(X[self.columns])[:, 1] for m in self.models])

    def predict(self, f: pd.DataFrame) -> pd.DataFrame:
        X = model_matrix(f, self.columns)
        r = self.raw(X)
        mean = r.mean(axis=0)
        p = self.calibrator.predict(mean) if self.calibrator is not None else mean
        # spread of calibrated bag members around the ensemble = model uncertainty
        cal = np.vstack([self.calibrator.predict(x) for x in r]) if self.calibrator is not None else r
        spread = cal.std(axis=0)
        conf = np.where(spread < 0.04, "high", np.where(spread < 0.08, "medium", "low"))
        return pd.DataFrame({"nct_id": f["nct_id"].values, "p_success": p, "spread": spread, "confidence": conf})


def fit_pipeline(d: pd.DataFrame, n_bag: int = 5, seed: int = 0) -> Pipeline:
    d = d.sort_values("as_of")
    X = model_matrix(d)
    y = d["label"].to_numpy()
    split = int(len(d) * 0.8)
    rng = np.random.default_rng(seed)
    pipe = Pipeline(columns=list(X.columns), n_train=len(d), trained_through=str(d["resolution_date"].max()))
    for i in range(n_bag):
        idx = rng.choice(split, int(split * 0.9), replace=False)  # 90% subsample per member
        m = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=100,
            l2_regularization=1.0, random_state=seed + i,
        )
        m.fit(X.iloc[idx], y[idx])
        pipe.models.append(m)
    raw_cal = pipe.raw(X.iloc[split:]).mean(axis=0)
    pipe.calibrator = PlattCalibrator().fit(raw_cal, y[split:])
    pipe.isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(raw_cal, y[split:])
    pipe.base_rates = d.groupby("phase_group")["label"].mean().to_dict()
    from trialpred.explain import reference_sample

    pipe.reference = reference_sample(X, d["phase_group"])
    return pipe


def fit_logistic(d: pd.DataFrame):
    X = model_matrix(d)
    m = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=2000, C=0.3))
    m.fit(X, d["label"])
    return m, list(X.columns)


# ------------------------------------------------------------------ evaluation


def ece(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return {
        "n": len(y), "pos_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": ece(y, p),
    }


def reliability_table(y, p, bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = [
        {"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int((idx == b).sum()),
         "mean_pred": float(p[idx == b].mean()), "observed": float(y[idx == b].mean())}
        for b in range(bins) if (idx == b).any()
    ]
    return pd.DataFrame(rows)


def walk_forward(d: pd.DataFrame, first_year: int = 2012, last_year: int | None = None,
                 cutoff: str | None = None, progress=print):
    cutoff = cutoff or date.today().isoformat()
    years = pd.to_datetime(d["as_of"]).dt.year
    last_year = last_year or int(years.max())
    preds = []
    for Y in range(first_year, last_year + 1):
        start = f"{Y}-01-01"
        # Censoring control: positives (phase transitions, approvals) resolve faster than negatives,
        # so only train on trials whose whole outcome window closed before Y.
        train = d[(d["resolution_date"] < start) & (d["window_end"] < start)]
        # Evaluate only trials whose outcome is fully observable by the data cutoff.
        test = d[(years == Y) & (d["window_end"] <= cutoff)]
        if len(train) < 500 or len(test) < 50:
            continue
        pipe = fit_pipeline(train)
        out = pipe.predict(test).assign(
            year=Y, label=test["label"].values, phase_group=test["phase_group"].values,
            label_source=test["label_source"].values,
        )
        out["p_isotonic"] = pipe.isotonic.predict(pipe.raw(model_matrix(test, pipe.columns)).mean(axis=0))
        out["p_base"] = test["phase_group"].map(pipe.base_rates).fillna(train["label"].mean()).values
        lr, cols = fit_logistic(train)
        out["p_logit"] = lr.predict_proba(model_matrix(test, cols))[:, 1]
        preds.append(out)
        progress(f"{Y}: train {len(train)}, test {len(test)}, AUC {metrics(out.label, out.p_success)['auc']:.3f}")
    return pd.concat(preds, ignore_index=True)


def report(preds: pd.DataFrame, path: Path = REPORT_PATH) -> str:
    y = preds["label"].to_numpy()
    lines = [
        "# Walk-forward backtest", "",
        f"> {config.DISCLAIMER}", "",
        "Each year Y: models are trained only on labels resolved before Jan 1 of Y and scored on trials "
        "whose prediction date (90 days before primary completion) falls in Y. Labels are proxies "
        "(see PLAN.md), so this measures how well we predict the proxy, not true readouts.", "",
        "## Pooled out-of-sample metrics", "",
        "| model | n | AUC | Brier | log loss | ECE |", "|---|---|---|---|---|---|",
    ]
    for name, col in [("GBM bag + Platt (used)", "p_success"), ("GBM bag + isotonic", "p_isotonic"),
                      ("logistic regression", "p_logit"),
                      ("base rate by phase", "p_base")]:
        m = metrics(y, preds[col].to_numpy())
        lines.append(f"| {name} | {m['n']} | {m['auc']:.3f} | {m['brier']:.4f} | {m['log_loss']:.4f} | {m['ece']:.4f} |")
    lines += ["", "## By year (GBM)", "", "| year | n | pos rate | AUC | Brier | ECE |", "|---|---|---|---|---|---|"]
    for Y, g in preds.groupby("year"):
        m = metrics(g["label"], g["p_success"])
        lines.append(f"| {Y} | {m['n']} | {m['pos_rate']:.2f} | {m['auc']:.3f} | {m['brier']:.4f} | {m['ece']:.4f} |")
    lines += ["", "## By phase group (GBM)", "", "| phase | n | pos rate | AUC | Brier |", "|---|---|---|---|---|"]
    for pg, g in preds.groupby("phase_group"):
        m = metrics(g["label"], g["p_success"])
        lines.append(f"| {pg} | {m['n']} | {m['pos_rate']:.2f} | {m['auc']:.3f} | {m['brier']:.4f} |")
    lines += ["", "## Reliability (GBM, pooled)", "", "| predicted bin | n | mean predicted | observed |",
              "|---|---|---|---|"]
    for r in reliability_table(y, preds["p_success"].to_numpy()).itertuples():
        lines.append(f"| {r.bin} | {r.n} | {r.mean_pred:.3f} | {r.observed:.3f} |")
    lines += ["", "## Confidence buckets (GBM)", "", "| confidence | n | Brier |", "|---|---|---|"]
    for c, g in preds.groupby("confidence"):
        lines.append(f"| {c} | {len(g)} | {brier_score_loss(g['label'], g['p_success']):.4f} |")
    text = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def train_final(d: pd.DataFrame, path: Path = MODEL_PATH, cutoff: str | None = None) -> Pipeline:
    cutoff = cutoff or date.today().isoformat()
    pipe = fit_pipeline(d[d["window_end"] <= cutoff])  # same censoring control as the backtest
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    return pipe


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    return joblib.load(path)
