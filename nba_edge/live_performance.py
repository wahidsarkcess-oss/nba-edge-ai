"""Live performance monitoring from ``market_settlements`` (one immutable outcome per prediction x market).

Every figure is computed for ONE market and ONE model version at a time; markets are never pooled into a single
accuracy number. Two kinds of figures are kept apart:

* Prediction accuracy - did the selection win, how far was the forecast from the result, how well calibrated
  were the stated probabilities. Uses every settled row (also NO BET and unpriced rows).
* Betting performance - units, ROI, average odds, CLV and drawdown at flat 1 unit, ONLY for rows staked at a
  verified decision-time bookmaker price. No price is ever invented or back-filled.

Three kinds of record are reported under their own names (Phase 4 audit D1, D2, D7), never mixed up:

* predictions - every settled prediction (the game has a verified final score);
* graded - predictions that also had a line and a result (accuracy, Brier and log loss use these);
* simulated bets - a paper stake of 1 unit on every graded prediction with a decision-time price. This is a
  tracking baseline: the app never offered most of these as bets (the old every-game winner, spread and total
  sides). Published bets (tier HIGH) are counted separately.
* price-rule bets - the moneyline bets the app actually recommends (``markets.moneyline_rule``), read from the
  performance ledger because they are not frozen in ``market_settlements``. ``price_rule_table``.

One row per game, market and model version counts (the earliest prediction of that model for the game: the
record it made first), so re-predictions cannot double-count a game.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.market_settlement import load_settlements
from nba_edge.performance import PERIODS, max_drawdown
from nba_edge.selection import PUBLISHED_TIERS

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


TABLE_COLS = ["market", "model_version", "predictions", "graded", "wins", "losses", "pushes", "no_line", "accuracy",
              "prob_n", "brier", "log_loss", "ece", "error_n", "mae", "rmse", "bias", "sim_bets", "sim_units", "sim_roi",
              "avg_odds", "clv_mean", "clv_n", "close_coverage", "max_drawdown", "running_max_drawdown",
              "published_bets", "published_units"]

# What each column counts, so every number is read against its own denominator (Phase 4 audit D7).
COLUMN_NOTES = {
    "predictions": "Settled predictions: every prediction whose game has a verified final score.",
    "graded": "Predictions with a line and a result. Predictions minus graded = no decision-time line (no_line).",
    "accuracy": "Wins / (wins + losses) among graded predictions; pushes excluded.",
    "prob_n": "Graded win/loss predictions with a stated probability: the sample for Brier, log loss and ECE.",
    "error_n": "Spread and total forecasts compared with the final margin or total: the sample for MAE/RMSE/bias.",
    "sim_bets": "Simulated bets (tracking baseline): 1 unit on every graded prediction with a decision-time price. "
                "Most were never offered as bets by the app.",
    "sim_units": "Units won or lost by the simulated bets.",
    "sim_roi": "sim_units / sim_bets.",
    "clv_n": "Simulated bets with a closing price at the same line: the sample for mean CLV.",
    "clv_mean": "Decision odds x closing no-vig chance - 1. An unchanged price scores about minus the bookmaker "
                "margin (about -4.5% at -110), so negative CLV is mostly margin.",
    "close_coverage": "clv_n / sim_bets: the share of simulated bets that have a comparable closing price.",
    "max_drawdown": "Largest fall in simulated units within this period only (it restarts each period).",
    "running_max_drawdown": "Largest fall in simulated units from the first game up to the end of this period.",
    "published_bets": "Bets the app published (tier HIGH) with a decision-time price.",
    "published_units": "Units won or lost by the published bets.",
}


def _period_column(d: pd.DataFrame, period: str) -> pd.Series:
    freq = PERIODS[period]
    return pd.Series("all-time", index=d.index) if freq is None else d["game_date"].dt.to_period(freq).astype(str)


def summary_table(rec: pd.DataFrame, period: str = "all-time") -> pd.DataFrame:
    """One row per (period, market, model version): predictions, graded and simulated bets side by side, each with
    its own count, never pooled across markets or models. ``period``: daily / weekly / monthly / all-time
    (US-Eastern game date). Column meanings: ``COLUMN_NOTES``."""
    if rec.empty:
        return pd.DataFrame(columns=["period", *TABLE_COLS])
    d = rec.copy()
    d["period"] = _period_column(d, period)
    out = []
    for (per, market, mv), g in d.groupby(["period", "market", "model_version"], sort=True):
        r = market_report(g, market, mv)
        b = r["betting"]
        upto = d[(d["market"] == market) & (d["model_version"] == mv) & (d["period"] <= per)]
        pub = financial(g[g["tier"].isin(PUBLISHED_TIERS)]) if "tier" in g else financial(g.iloc[0:0])
        out.append({"period": per, "market": market, "model_version": mv, "predictions": r["settled"],
                    "graded": r["graded"], "wins": r["wins"], "losses": r["losses"], "pushes": r["pushes"],
                    "no_line": r["no_line"], "accuracy": r["accuracy"], "prob_n": r["prob_n"], "brier": r["brier"],
                    "log_loss": r["log_loss"], "ece": r["ece"], "error_n": r.get("error_n"), "mae": r.get("mae"),
                    "rmse": r.get("rmse"), "bias": r.get("bias"), "sim_bets": b["bets"], "sim_units": b["units"],
                    "sim_roi": b["roi"], "avg_odds": b["avg_odds"], "clv_mean": b["clv_mean"], "clv_n": b["clv_n"],
                    "close_coverage": b["clv_n"] / b["bets"] if b["bets"] else None,
                    "max_drawdown": b["max_drawdown"], "running_max_drawdown": financial(upto)["max_drawdown"],
                    "published_bets": pub["bets"], "published_units": pub["units"]})
    t = pd.DataFrame(out).reindex(columns=["period", *TABLE_COLS])
    return t.sort_values(["period", "market", "model_version"], ascending=[False, True, True]).reset_index(drop=True)


# ------------------------------------------------------------------ price-rule bets (what the app recommends)

PRICE_RULE_STRATEGY = "Moneyline price rule"
PRICE_RULE_COLS = ["period", "strategy", "market", "model_version", "bets", "wins", "losses", "pushes", "accuracy",
                   "units", "roi", "avg_odds", "clv_mean", "clv_n", "close_coverage", "max_drawdown",
                   "running_max_drawdown", "pending"]
PRICE_RULE_BET_COLS = ["game_date", "away_team", "home_team", "selection", "bookmaker", "decimal_odds", "fair_prob",
                       "expected_value", "model_prob", "result", "units", "closing_odds", "closing_fair_prob", "clv",
                       "status",
                       "model_version", "prediction_ref"]


def price_rule_ledger(db_path: Path | None = None, now=None) -> pd.DataFrame:
    """The moneyline price-rule bets from the performance ledger (source ``ml_value``). Read only: computed from
    stored predictions and prices, never written to ``market_settlements``."""
    from nba_edge.performance import build_ledger
    return build_ledger(db_path, now=now, sources=("ml_value",))


def _price_rule_rows(ledger: pd.DataFrame) -> pd.DataFrame:
    if ledger is None or ledger.empty or "source" not in ledger:
        return pd.DataFrame(columns=PRICE_RULE_BET_COLS)
    return ledger[ledger["source"] == "ml_value"]


def price_rule_bets(ledger: pd.DataFrame) -> pd.DataFrame:
    """Every price-rule bet, settled and pending, newest first, with its price, result and units."""
    d = _price_rule_rows(ledger)
    if d.empty:
        return pd.DataFrame(columns=PRICE_RULE_BET_COLS)
    return d.reindex(columns=PRICE_RULE_BET_COLS).sort_values(["game_date", "prediction_ref"], ascending=False) \
        .reset_index(drop=True)


def price_rule_table(ledger: pd.DataFrame, period: str = "all-time") -> pd.DataFrame:
    """Settled price-rule bets per period and model version, in the same flat-1-unit terms as the simulated bets.
    ``pending`` counts bets whose game has no verified final yet (never in units)."""
    d = _price_rule_rows(ledger)
    if d.empty:
        return pd.DataFrame(columns=PRICE_RULE_COLS)
    d = d.copy()
    d["prediction_created_at"] = d.get("created_at")
    d["period"] = _period_column(d, period)
    s = d[d["status"] == "settled"]
    out = []
    for (per, mv), g in d.groupby(["period", "model_version"], sort=True):
        gs = s[(s["period"] == per) & (s["model_version"] == mv)]
        b = financial(gs)
        rec = _record(gs)
        upto = s[(s["model_version"] == mv) & (s["period"] <= per)]
        out.append({"period": per, "strategy": PRICE_RULE_STRATEGY, "market": "moneyline", "model_version": mv,
                    "bets": b["bets"], "wins": rec["wins"], "losses": rec["losses"], "pushes": rec["pushes"],
                    "accuracy": rec["accuracy"], "units": b["units"], "roi": b["roi"], "avg_odds": b["avg_odds"],
                    "clv_mean": b["clv_mean"], "clv_n": b["clv_n"],
                    "close_coverage": b["clv_n"] / b["bets"] if b["bets"] else None,
                    "max_drawdown": b["max_drawdown"], "running_max_drawdown": financial(upto)["max_drawdown"],
                    "pending": int((g["status"] == "pending").sum())})
    t = pd.DataFrame(out).reindex(columns=PRICE_RULE_COLS)
    return t.sort_values(["period", "model_version"], ascending=[False, True]).reset_index(drop=True)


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
