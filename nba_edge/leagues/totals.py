"""Over/under picks for other leagues (tracking mode, read-only).

Uses what every league prediction already stores: the model's projected total (``pred_total``) and the
bookmaker's over/under line at prediction time (``total_line``, from ESPN). The lean is the side of the line the
projection falls on; its probability uses the league model's own score distribution:

    basketball (normal)   P(over) = 1 - Phi((line - pred_total) / total_sigma)
    hockey (Poisson)      P(over) = P(N > line), N ~ Poisson(pred_total) total goals

Settled games are graded against the final score (a total equal to the line is a push). No over/under prices
are stored for these leagues, so there is no EV - the lean is tracked, not rated.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from scipy.stats import norm, poisson

from nba_edge.leagues import LEAGUES
from nba_edge.leagues.model import params_for


def _p_over(league: str, proj: float, line: float) -> float:
    cfg = LEAGUES.get(league, {})
    if cfg.get("model") == "hockey" or cfg.get("three_way"):   # goals: Poisson
        return float(1 - poisson.cdf(math.floor(line), max(proj, 0.1)))
    return float(1 - norm.cdf((line - proj) / params_for(league).total_sigma))


def add_over_under(p: pd.DataFrame) -> pd.DataFrame:
    """Add ou_side, ou_prob, ou_edge, ou_actual, ou_result and ou_correct to league prediction rows."""
    p = p.copy()
    cols = {"ou_side": None, "ou_prob": float("nan"), "ou_edge": float("nan"), "ou_actual": float("nan"),
            "ou_result": None, "ou_correct": float("nan")}
    for c, v in cols.items():
        p[c] = v
    if p.empty:
        return p
    has = p["total_line"].notna() & p["pred_total"].notna()
    for i, r in p[has].iterrows():
        line, proj = float(r["total_line"]), float(r["pred_total"])
        if proj == line:
            continue  # no lean
        po = _p_over(r["league"], proj, line)
        side = "over" if proj > line else "under"
        p.at[i, "ou_side"], p.at[i, "ou_prob"], p.at[i, "ou_edge"] = side, po if side == "over" else 1 - po, proj - line
        if pd.notna(r.get("home_score")) and pd.notna(r.get("away_score")):
            actual = float(r["home_score"]) + float(r["away_score"])
            result = "push" if actual == line else ("over" if actual > line else "under")
            p.at[i, "ou_actual"], p.at[i, "ou_result"] = actual, result
            if result != "push":
                p.at[i, "ou_correct"] = float(result == side)
    return p


def summary(league: str, db_path: Path | None = None) -> dict:
    """{"picks", "graded", "wins", "losses", "pushes", "hit_rate"} for the league's over/under leans."""
    from nba_edge.leagues.daily import load_predictions
    p = add_over_under(load_predictions(league, db_path))
    p = p[p["ou_side"].notna()]
    g = p[p["ou_correct"].notna()]
    w = int(g["ou_correct"].sum())
    return {"picks": len(p), "graded": len(g), "wins": w, "losses": len(g) - w,
            "pushes": int((p["ou_result"] == "push").sum()), "hit_rate": (w / len(g)) if len(g) else None}
