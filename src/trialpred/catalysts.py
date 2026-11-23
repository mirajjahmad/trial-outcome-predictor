"""Upcoming catalysts: active trials with a primary completion (likely readout) in the window,
scored with the saved model at as_of = today, mapped to listed tickers."""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd

from trialpred import model as model_mod
from trialpred.features import context_for, build_features
from trialpred.ingest.tickers import TickerMatcher
from trialpred.labels import EXTENSION_RE
from trialpred.queries import ACTIVE_STATUSES


def upcoming_catalysts(
    conn: sqlite3.Connection,
    days: int = 120,
    listed_only: bool = True,
    phase3_only: bool = False,
    sponsor: str | None = None,
    today: date | None = None,
    pipe=None,
    return_features: bool = False,
):
    """Scored upcoming readouts. With return_features=True returns (table, features) where the
    feature frame is row-aligned with the table (used for explanations)."""
    today = today or date.today()
    trials, labels, approvals = model_mod.load_tables(conn)
    end = (today + timedelta(days=days)).isoformat()
    live = trials[
        trials["overall_status"].isin(ACTIVE_STATUSES)
        & trials["primary_completion_date"].between(today.isoformat(), end)
        & trials["phases"].str.contains("PHASE2|PHASE3", na=False)
    ]
    # extension / long-term safety studies are not efficacy readouts (and were never labelled)
    titles = live["brief_title"].fillna("") + " " + live["official_title"].fillna("")
    live = live[~titles.map(lambda s: bool(EXTENSION_RE.search(s)))]
    if phase3_only:
        live = live[live["phases"].str.contains("PHASE3")]
    if sponsor:
        live = live[live["lead_sponsor"].str.contains(sponsor, case=False, na=False)]
    matcher = TickerMatcher(conn)
    live = live.assign(ticker=live["lead_sponsor"].map(matcher.match))
    if listed_only:
        live = live[live["ticker"].notna()]
    if live.empty:
        return (pd.DataFrame(), pd.DataFrame()) if return_features else pd.DataFrame()
    live = live.reset_index(drop=True)
    as_of = pd.Series(today.isoformat(), index=live.index)
    f = build_features(live, labels, approvals, as_of=as_of, history=trials, ctx=context_for(conn, trials, labels, approvals))
    pipe = pipe or model_mod.load_model()
    pred = pipe.predict(f)
    out = live[["primary_completion_date", "ticker", "lead_sponsor", "nct_id", "phases", "brief_title",
                "primary_completion_date_type"]].copy()
    out["phases"] = out["phases"].str.replace("PHASE", "P").str.replace("|", "/")
    out["p_success"] = pred["p_success"].values
    out["confidence"] = pred["confidence"].values
    out["base_rate"] = f["phase_group"].map(pipe.base_rates).values
    out["sponsor_history_n"] = np.rint(np.expm1(f["sponsor_n"].to_numpy())).astype(int)
    order = out.sort_values(["primary_completion_date", "ticker"]).index
    out = out.loc[order].reset_index(drop=True)
    if return_features:
        return out, f.loc[order].reset_index(drop=True)
    return out
