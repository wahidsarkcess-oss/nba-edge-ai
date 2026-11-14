"""Historical model-vs-market backtesting on genuinely time-aligned data.

Eligible = saved prediction with (a) a verified settled result and (b) at least one bookmaker with a
complete DECISION-TIME moneyline snapshot. The market probability for a prediction is the median
no-vig home probability across bookmakers at decision time. The model's saved probability is used
unchanged; nothing is retrained.

Closing-line movement compares each bookmaker's decision-time no-vig probability with its closing
no-vig probability (a different, later snapshot). A separate closing benchmark compares the model with
the closing market for settled predictions - closing prices were not available when predicting, so
this is a benchmark of information, not a tradable result.

No profit simulation is included: there are no decision-time prices for any settled prediction yet,
so any staking result would be empty or anecdotal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.markets import config
from nba_edge.markets.intelligence import build_alignment
from nba_edge.ml.evaluation import calibration_table, classification_metrics


def _home_rows(a: pd.DataFrame, t: str) -> pd.DataFrame:
    if a.empty:
        return a
    return a[(a["comparison_type"] == t) & (a["selection"] == "home") & a["no_vig_probability"].notna()]


def run_market_backtest(db_path: Path | None = None, now=None) -> dict:
    res = build_alignment(db_path, now=now)
    preds, a = res["predictions"], res["assessments"]
    settled = preds[preds["settled_at"].notna() & preds["actual_home_pts"].notna()]
    dec = _home_rows(a, "decision")
    clo = _home_rows(a, "closing")
    has_dec = set(dec["prediction_id"]) if len(dec) else set()
    out = {
        "predictions": int(len(preds)),
        "excluded_missing_results": int(len(preds) - len(settled)),
        "excluded_missing_decision_odds": int(len(settled[~settled["prediction_id"].isin(has_dec)])),
        "min_sample": config.min_backtest_sample(),
    }
    valid = settled[settled["prediction_id"].isin(has_dec)].copy()
    out["valid_comparisons"] = int(len(valid))
    out["small_sample"] = out["valid_comparisons"] < out["min_sample"]
    if len(valid):
        mkt = dec.groupby("prediction_id")["no_vig_probability"].median()
        valid["market_home_prob"] = valid["prediction_id"].map(mkt)
        y = (valid["actual_home_pts"] > valid["actual_away_pts"]).astype(int).to_numpy()
        out["model"] = classification_metrics(y, valid["home_win_prob"].to_numpy())
        out["market"] = classification_metrics(y, valid["market_home_prob"].to_numpy())
        out["calibration_model"] = calibration_table(y, valid["home_win_prob"], bins=5).to_dict(orient="records")
        out["calibration_market"] = calibration_table(y, valid["market_home_prob"], bins=5).to_dict(orient="records")
        out["rows"] = valid[["prediction_id", "game_id", "game_date", "home_team", "away_team", "model_version",
                             "home_win_prob", "market_home_prob", "actual_home_pts", "actual_away_pts"]]
    # closing-line movement: same bookmaker, decision snapshot vs a different closing snapshot
    if len(dec) and len(clo):
        m = dec.merge(clo, on=["prediction_id", "bookmaker"], suffixes=("_dec", "_clo"))
        m = m[m["snapshot_id_dec"] != m["snapshot_id_clo"]]
        if len(m):
            move = (m["no_vig_probability_clo"] - m["no_vig_probability_dec"]) * 100
            toward_model = np.sign(m["model_probability_dec"] - m["no_vig_probability_dec"]) == np.sign(move)
            out["closing_line"] = {"pairs": int(len(m)), "mean_move_pp": float(move.mean()),
                                   "share_moving_toward_model": float(toward_model[move != 0].mean())
                                   if (move != 0).any() else None}
    # closing benchmark (information benchmark, not tradable)
    if len(clo):
        cb = settled[settled["prediction_id"].isin(set(clo["prediction_id"]))].copy()
        if len(cb):
            cb["closing_home_prob"] = cb["prediction_id"].map(clo.groupby("prediction_id")["no_vig_probability"].median())
            y = (cb["actual_home_pts"] > cb["actual_away_pts"]).astype(int).to_numpy()
            out["closing_benchmark"] = {"n": int(len(cb)),
                                        "model": classification_metrics(y, cb["home_win_prob"].to_numpy()),
                                        "closing_market": classification_metrics(y, cb["closing_home_prob"].to_numpy())}
    out["counts"] = {"with_decision_odds": len(has_dec), "with_closing_odds": int(clo["prediction_id"].nunique())
                     if len(clo) else 0}
    return out
