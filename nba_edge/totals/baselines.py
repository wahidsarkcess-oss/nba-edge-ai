"""Non-fitted reference predictions. Each uses only information available before the game (fit-period
statistics or pre-game features), so they are fair comparisons for the model.

historical_average    mean total / margin of all fit-period games
last_season_average   mean total / margin of the latest fit season
league_recent         league average total over the previous N games (era-aware, no fitting);
                      margin = fit-period average home margin
pace_ratings          expected possessions x (offensive + opposing defensive ratings), league-adjusted,
                      season to date (falls back to last-10 then league_recent); margin from the same ratings
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_edge.totals.model import derive_sides


def _frame(total, margin, index) -> pd.DataFrame:
    total = np.asarray(total, float)
    margin = np.asarray(margin, float)
    home, away = derive_sides(total, margin)
    return pd.DataFrame({"pred_total": total, "pred_margin": margin, "pred_home_pts": home, "pred_away_pts": away},
                        index=index)


def compute_baselines(fit: pd.DataFrame, score: pd.DataFrame, league_window: int) -> dict[str, pd.DataFrame]:
    n = len(score)
    hist_t, hist_m = fit["total"].mean(), fit["margin"].mean()
    last = fit[fit["season"] == fit["season"].max()]
    out = {
        "historical_average": _frame(np.full(n, hist_t), np.full(n, hist_m), score.index),
        "last_season_average": _frame(np.full(n, last["total"].mean()), np.full(n, last["margin"].mean()),
                                      score.index),
    }
    lg = score[f"lg_total_l{league_window}"].fillna(last["total"].mean())
    out["league_recent"] = _frame(lg, np.full(n, hist_m), score.index)
    pr_t = score["exp_total_adj_season"].fillna(score["exp_total_l10"]).fillna(lg)
    pr_m = score["exp_margin_season"].fillna(score["exp_margin_l10"]).fillna(hist_m)
    out["pace_ratings"] = _frame(pr_t, pr_m, score.index)
    return out
