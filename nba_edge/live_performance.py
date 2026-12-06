"""Live performance monitoring from ``market_settlements`` (one immutable outcome per prediction x market).

Every figure is computed for ONE market and ONE model version at a time; markets are never pooled into a single
accuracy number. Two kinds of figures are kept apart:

* Prediction accuracy - did the selection win, how far was the forecast from the result, how well calibrated
  were the stated probabilities. Uses every settled row (also NO BET and unpriced rows).
* Betting performance - units, ROI, average odds, CLV and drawdown at flat 1 unit, ONLY for rows staked at a
  verified decision-time bookmaker price. No price is ever invented or back-filled.

One row per game, market and model version counts (the earliest prediction of that model for the game: the
record it made first), so re-predictions cannot double-count a game.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.market_settlement import load_settlements
from nba_edge.performance import PERIODS, max_drawdown

MARKETS = ("moneyline", "spread", "total")
MARKET_LABELS = {"moneyline": "Moneyline", "spread": "Spread", "total": "Totals"}
BUCKETS = [(0.50, 0.55, "50–55%"), (0.55, 0.60, "55–60%"), (0.60, 0.65, "60–65%"), (0.65, 0.70, "65–70%"),
           (0.70, 0.75, "70–75%"), (0.75, 0.80, "75–80%"), (0.80, 1.0001, "80%+")]
EPS = 1e-6


def records(db_path: Path | None = None, settlements: pd.DataFrame | None = None) -> pd.DataFrame:
    """Settled rows, one per (game, market, model version) - the earliest prediction of that model."""
    s = load_settlements(db_path) if settlements is None else settlements.copy()
    if s.empty:
        return s
    s = s[s["status"] == "settled"].sort_values(["prediction_created_at", "settlement_id"]
                                                if "settlement_id" in s else ["prediction_created_at"])
    return s.drop_duplicates(["game_id", "market", "model_version"]).reset_index(drop=True)


# ------------------------------------------------------------------ metric blocks

def probability_metrics(prob: pd.Series, won: pd.Series) -> dict:
    """Brier, log loss and calibration error (bucketed ECE) for P(selection) vs the outcome (pushes excluded)."""
    p = prob.astype(float).clip(EPS, 1 - EPS).to_numpy()
    y = won.astype(float).to_numpy()
    if len(p) == 0:
        return {"prob_n": 0, "brier": None, "log_loss": None, "ece": None, "avg_prob": None}
    cal = calibration_buckets(pd.DataFrame({"model_prob": p, "won": y}))
    ece = float((cal["n"] * cal["gap"].abs()).sum() / cal["n"].sum()) if len(cal) else None
    return {"prob_n": int(len(p)), "brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), "ece": ece,
            "avg_prob": float(p.mean())}


def calibration_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """Stated P(selection) vs realised hit rate per confidence bucket, with sample sizes. Expects columns
    model_prob and won (1/0); rows below 50% go to their own '<50%' bucket."""
    cols = ["bucket", "n", "avg_prob", "hit_rate", "gap"]
    d = df.dropna(subset=["model_prob", "won"])
    if d.empty:
        return pd.DataFrame(columns=cols)
    out = []
    edges = [(0.0, 0.50, "<50%")] + BUCKETS
    for lo, hi, label in edges:
        g = d[(d["model_prob"] >= lo) & (d["model_prob"] < hi)]
        if len(g):
            out.append({"bucket": label, "n": int(len(g)), "avg_prob": float(g["model_prob"].mean()),
                        "hit_rate": float(g["won"].mean()), "gap": float(g["won"].mean() - g["model_prob"].mean())})
    return pd.DataFrame(out, columns=cols)


def error_metrics(predicted: pd.Series, actual: pd.Series) -> dict:
    d = (predicted.astype(float) - actual.astype(float)).dropna()
    if d.empty:
        return {"error_n": 0, "mae": None, "rmse": None, "bias": None}
    return {"error_n": int(len(d)), "mae": float(d.abs().mean()), "rmse": float(np.sqrt((d ** 2).mean())),
            "bias": float(d.mean())}


def financial(df: pd.DataFrame) -> dict:
    """Flat 1 unit per selection staked at a verified decision-time price (rows without a price are excluded)."""
    b = df[df["decimal_odds"].notna() & df["result"].notna()].sort_values(["game_date", "prediction_created_at"])
    if b.empty:
        return {"bets": 0, "units": None, "roi": None, "avg_odds": None, "break_even": None, "clv_mean": None,
                "clv_n": 0, "beat_close": None, "max_drawdown": None}
    c = b["clv"].dropna()
    return {"bets": int(len(b)), "units": float(b["units"].sum()), "roi": float(b["units"].sum() / len(b)),
            "avg_odds": float(b["decimal_odds"].mean()), "break_even": float((1 / b["decimal_odds"]).mean()),
            "clv_mean": float(c.mean()) if len(c) else None, "clv_n": int(len(c)),
            "beat_close": float((c > 0).mean()) if len(c) else None,
            "max_drawdown": max_drawdown(b["units"].reset_index(drop=True))}


def _record(d: pd.DataFrame) -> dict:
    graded = d[d["result"].notna()]
    w, l, p = (graded["result"] == "win").sum(), (graded["result"] == "loss").sum(), (graded["result"] == "push").sum()
    return {"settled": int(len(d)), "graded": int(len(graded)), "wins": int(w), "losses": int(l), "pushes": int(p),
            "no_line": int(d["result"].isna().sum()), "accuracy": float(w / (w + l)) if w + l else None}


# ------------------------------------------------------------------ market reports

def market_report(rec: pd.DataFrame, market: str, model_version: str | None = None) -> dict:
    """All metrics for one market (and one model version when given). Keys are market specific:
    moneyline: wins/losses/accuracy + Brier/log loss/ECE (+ betting)
    spread:    covers/misses/pushes/accuracy + margin MAE/RMSE/bias + Brier/log loss (+ betting)
    total:     over/under accuracy, pushes + total MAE/RMSE/bias + Brier/log loss/ECE (+ betting)"""
    d = rec[rec["market"] == market]
    if model_version is not None:
        d = d[d["model_version"] == model_version]
    out = {"market": market, "model_version": model_version if model_version is not None else
           ", ".join(sorted(d["model_version"].unique())), **_record(d)}
    decided = d[d["result"].isin(["win", "loss"]) & d["model_prob"].notna()]
    out.update(probability_metrics(decided["model_prob"], decided["result"] == "win"))
    if market == "spread":
        out.update(covers=out["wins"], misses=out["losses"])
    if market in ("spread", "total"):
        out.update(error_metrics(d["predicted_value"], d["actual_value"]))
    if market == "total":
        for side in ("over", "under"):
            g = d[(d["selection"] == side) & d["result"].isin(["win", "loss"])]
            out[f"{side}_n"] = int(len(g))
            out[f"{side}_accuracy"] = float((g["result"] == "win").mean()) if len(g) else None
    out["betting"] = financial(d)
    return out


def calibration(rec: pd.DataFrame, market: str, model_version: str) -> pd.DataFrame:
    d = rec[(rec["market"] == market) & (rec["model_version"] == model_version)
            & rec["result"].isin(["win", "loss"])]
    return calibration_buckets(d.assign(won=(d["result"] == "win").astype(float)))


TABLE_COLS = ["market", "model_version", "settled", "wins", "losses", "pushes", "no_line", "accuracy", "brier",
              "log_loss", "ece", "mae", "rmse", "bias", "bets", "units", "roi", "avg_odds", "clv_mean", "clv_n",
              "max_drawdown"]


def summary_table(rec: pd.DataFrame, period: str = "all-time") -> pd.DataFrame:
    """One row per (period, market, model version): accuracy and betting columns side by side, never pooled
    across markets or models. ``period``: daily / weekly / monthly / all-time (US-Eastern game date)."""
    if rec.empty:
        return pd.DataFrame(columns=["period", *TABLE_COLS])
    d = rec.copy()
    freq = PERIODS[period]
    d["period"] = "all-time" if freq is None else d["game_date"].dt.to_period(freq).astype(str)
    out = []
    for (per, market, mv), g in d.groupby(["period", "market", "model_version"], sort=True):
        r = market_report(g, market, mv)
        out.append({"period": per, **{k: r.get(k) for k in TABLE_COLS if k not in r.get("betting", {})},
                    **{k: r["betting"].get(k) for k in ("bets", "units", "roi", "avg_odds", "clv_mean", "clv_n",
                                                        "max_drawdown")}})
    t = pd.DataFrame(out).reindex(columns=["period", *TABLE_COLS])
    return t.sort_values(["period", "market", "model_version"], ascending=[False, True, True]).reset_index(drop=True)


def error_analysis(rec: pd.DataFrame, market: str, model_version: str) -> dict:
    """Forecast error (predicted - actual) for spread margins or game totals: distribution and largest misses."""
    d = rec[(rec["market"] == market) & (rec["model_version"] == model_version)].dropna(
        subset=["predicted_value", "actual_value"]).copy()
    if d.empty or market == "moneyline":
        return {"n": 0, "quantiles": {}, "within": {}, "worst": d.iloc[0:0]}
    d["error"] = d["predicted_value"] - d["actual_value"]
    a = d["error"].abs()
    return {"n": int(len(d)), "quantiles": {q: float(d["error"].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "within": {k: float((a <= k).mean()) for k in (5, 10, 15, 20)},
            "worst": d.assign(abs_error=a).sort_values("abs_error", ascending=False).head(10),
            "errors": d[["game_date", "game_id", "predicted_value", "actual_value", "error"]]}


def coverage(db_path: Path | None = None, now=None) -> dict:
    """Settlement coverage: settled / void rows by market and model, and what is still pending and why
    (cheap: game states only, no ledger build)."""
    from nba_edge.db import read_sql
    from nba_edge.market_settlement import game_states
    s = load_settlements(db_path)
    done = s.groupby(["market", "model_version", "status"]).size().rename("rows").reset_index() if len(s) else \
        pd.DataFrame(columns=["market", "model_version", "status", "rows"])
    states = game_states(db_path, now)
    settled_games = set(s["game_id"]) if len(s) else set()
    preds = read_sql("""SELECT game_id FROM predictions WHERE game_id IS NOT NULL
                        UNION SELECT game_id FROM market_predictions""", path=db_path)["game_id"]
    pend = pd.Series([states[g]["reason"] for g in preds if g in states and states[g]["state"] == "pending"
                      and g not in settled_games], dtype=object)
    awaiting = [g for g in preds if g in states and states[g]["state"] != "pending" and g not in settled_games]
    return {"settled": done, "pending_games_by_reason": pend.value_counts().to_dict(),
            "final_games_not_yet_settled": len(awaiting)}
