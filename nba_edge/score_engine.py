"""Score estimates for NBA and football, each with a model suited to the sport (part 2 of the engine review).

NBA (points are many and roughly normal around the expected score)
    The champion's score columns (ML regressors) stay exactly as they are. A *challenger* score is the 50/50
    average of the champion and the team points ratings in ``nba_edge.points`` (ridge attack/defence, time
    decay), fitted on games strictly before the game date. On identical games this average was never
    significantly worse than the champion and was better on one target in each sample:
      * live record (v004, 188 games, Nov 13 - Dec 15 2026): margin MAE -0.25 [-0.49, -0.01], total +0.02 (n.s.)
      * 2025-26 season vs v006 (1,230 games, scored before each game): margin +0.05 (n.s.), total -0.26
        [-0.37, -0.15]
    Margin and total get normal intervals (spreads measured on held-out games: margin about 14 points,
    total about 18.5) and chances against any line. It is shown beside the champion; it replaces the headline
    only when ``NBA_EDGE_NBA_SCORES=blend`` is set, and that switch is off by default.

Football (goals are few and discrete: a Poisson grid, never a normal curve)
    Walk-forward over 13,996 games in 28 competitions (Nov 2024 - Dec 2026, weekly blocks, fitted only on
    earlier games): the current additive goals model predicts the *home* side's goals better, the Dixon-Coles
    multiplicative model predicts the *away* side's goals better (Poisson deviance -0.015 per game, stable in
    both halves). Mixing them (home from the current model, away from Dixon-Coles) improved the 1X2 log loss
    by 0.0022 [0.0008, 0.0036] per game. ``football_goal_rates`` gives those rates and ``football_summary``
    the scoreline grid (expected goals, total, goal difference, over/under, both teams to score, likely
    scores). The daily football run uses the mixed rates only when ``NBA_EDGE_FOOTBALL_RATES=mixed`` is set
    (off by default), and then under its own model version so the records never mix.

Numpy/scipy only, no network, no bookmaker prices.
"""

from __future__ import annotations

import os
from math import erf, sqrt

import numpy as np
import pandas as pd

NBA_BLEND_WEIGHT = 0.5        # weight on the points ratings; fixed before testing, not tuned per sample
SD_MARGIN = 14.0              # held-out residual spread of the final margin (2025-26 and live record)
SD_TOTAL = 18.5               # held-out residual spread of the total points
INTERVAL_LEVEL = 0.8
_Z80 = 1.2815515655446004     # normal quantile for an 80% central interval

W_HOME_DC = 0.0               # football: weight on Dixon-Coles for the home side's goals (0 = current model)
W_AWAY_DC = 1.0               # and for the away side's goals (1 = Dixon-Coles)

NBA_SCORES_ENV = "NBA_EDGE_NBA_SCORES"            # "champion" (default) or "blend"
FOOTBALL_RATES_ENV = "NBA_EDGE_FOOTBALL_RATES"    # "current" (default) or "mixed"
MIXED_VERSION_SUFFIX = "+dc-away"


def nba_score_mode() -> str:
    v = (os.environ.get(NBA_SCORES_ENV) or "champion").strip().lower()
    return "blend" if v == "blend" else "champion"


def football_rates_mode() -> str:
    v = (os.environ.get(FOOTBALL_RATES_ENV) or "current").strip().lower()
    return "mixed" if v == "mixed" else "current"


# ----------------------------------------------------------------------------------------------- NBA

def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def prob_above(expected: float, line: float, sd: float) -> float:
    """Chance a normally distributed result finishes above ``line``."""
    if sd <= 0:
        return 1.0 if expected > line else 0.0
    return 1 - _norm_cdf((line - expected) / sd)


def points_frame_from_team_games(tg: pd.DataFrame) -> pd.DataFrame:
    """The ``points.team_frame`` layout built from an already loaded team_games frame (no second query)."""
    need = {"game_id", "team_id", "game_date", "is_home", "pts"}
    if tg is None or tg.empty or not need.issubset(tg.columns):
        return pd.DataFrame(columns=["game_id", "game_date", "home_id", "away_id", "home_pts", "away_pts"])
    t = tg[list(need)]
    h = t[t["is_home"] == 1].rename(columns={"team_id": "home_id", "pts": "home_pts"}).drop(columns="is_home")
    a = t[t["is_home"] == 0].rename(columns={"team_id": "away_id", "pts": "away_pts"})[["game_id", "away_id", "away_pts"]]
    g = h.merge(a, on="game_id").dropna(subset=["home_pts", "away_pts"])
    g["game_date"] = pd.to_datetime(g["game_date"])
    return g.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)


_FIT_CACHE: dict = {}


def points_fit_as_of(games: pd.DataFrame, game_date):
    """Points ratings fitted on games strictly before ``game_date``; cached per date and data state."""
    from nba_edge import points
    day = pd.Timestamp(game_date).normalize()
    last = pd.to_datetime(games["game_date"]).max() if len(games) else None
    key = (day, len(games), last)
    if key not in _FIT_CACHE:
        if len(_FIT_CACHE) > 64:
            _FIT_CACHE.clear()
        _FIT_CACHE[key] = points.fit(games, day) if len(games) else None
    return _FIT_CACHE[key]


def nba_blend(champ_home: float, champ_away: float, points_home: float, points_away: float,
              weight: float = NBA_BLEND_WEIGHT, sd_margin: float = SD_MARGIN, sd_total: float = SD_TOTAL,
              widen: dict | None = None, margin_line: float | None = None, total_line: float | None = None) -> dict:
    """Blend two score estimates and describe the uncertainty with normal curves.

    ``widen`` (from ``nba_edge.uncertainty``) multiplies the spreads, e.g. {"margin": 1.04, "total": 1.10}."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be between 0 and 1")
    w = widen or {}
    hp = (1 - weight) * champ_home + weight * points_home
    ap = (1 - weight) * champ_away + weight * points_away
    sm, st = sd_margin * float(w.get("margin", 1.0)), sd_total * float(w.get("total", 1.0))
    margin, total = hp - ap, hp + ap
    out = {
        "method": f"{1 - weight:.0%} champion score model + {weight:.0%} team points ratings",
        "pred_home_pts": hp, "pred_away_pts": ap, "pred_margin": margin, "pred_total": total,
        "sd_margin": sm, "sd_total": st, "interval_level": INTERVAL_LEVEL,
        "intervals": {"margin": [margin - _Z80 * sm, margin + _Z80 * sm],
                      "total": [total - _Z80 * st, total + _Z80 * st],
                      # each side's score: half the total's variance plus half the margin's
                      "home": [hp - _Z80 * sqrt((sm ** 2 + st ** 2) / 4), hp + _Z80 * sqrt((sm ** 2 + st ** 2) / 4)],
                      "away": [ap - _Z80 * sqrt((sm ** 2 + st ** 2) / 4), ap + _Z80 * sqrt((sm ** 2 + st ** 2) / 4)]},
        "home_win_prob_from_margin": prob_above(margin, 0.0, sm),
        "components": {"champion": {"home": champ_home, "away": champ_away},
                       "points_ratings": {"home": points_home, "away": points_away}},
    }
    if margin_line is not None:   # home side covers a spread of -line when margin > line
        out["p_margin_above_line"] = {"line": float(margin_line), "prob": prob_above(margin, margin_line, sm)}
    if total_line is not None:
        out["p_total_over_line"] = {"line": float(total_line), "prob": prob_above(total, total_line, st)}
    return out


def nba_score_challenger(tg: pd.DataFrame, home_id, away_id, game_date, champ_home: float, champ_away: float,
                         neutral: bool = False, widen: dict | None = None) -> dict | None:
    """The side-by-side challenger for one game, or None when the points ratings cannot be fitted yet."""
    games = points_frame_from_team_games(tg)
    fit = points_fit_as_of(games, game_date)
    if fit is None:
        return None
    ph, pa = fit.predict(home_id, away_id, int(bool(neutral)))
    out = nba_blend(champ_home, champ_away, ph, pa, widen=widen)
    out["teams_known"] = bool(fit.known(home_id) and fit.known(away_id))
    out["fitted_on_games"] = int(fit.n_games)
    return out


# ------------------------------------------------------------------------------------------ football

def football_goal_rates(current_home: float, current_away: float, dc_home: float | None, dc_away: float | None,
                        w_home_dc: float = W_HOME_DC, w_away_dc: float = W_AWAY_DC) -> tuple[float, float]:
    """Expected goals for each side; falls back to the current model where Dixon-Coles has no estimate."""
    h = current_home if dc_home is None else (1 - w_home_dc) * current_home + w_home_dc * dc_home
    a = current_away if dc_away is None else (1 - w_away_dc) * current_away + w_away_dc * dc_away
    return max(float(h), 0.05), max(float(a), 0.05)


def football_summary(home_rate: float, away_rate: float, rho: float = 0.0, top: int = 5) -> dict:
    """Scoreline grid summary: goals, total, goal difference, over/under and both teams to score."""
    from nba_edge.leagues.dixon_coles import score_grid
    g = score_grid(max(home_rate, 0.05), max(away_rate, 0.05), rho)
    n = g.shape[0]
    hg, ag = np.arange(n)[:, None], np.arange(n)[None, :]
    total, diff = hg + ag, hg - ag
    exp_h, exp_a = float((g.sum(1) * np.arange(n)).sum()), float((g.sum(0) * np.arange(n)).sum())
    diff_dist = {}
    for d in range(-3, 4):
        if d == -3:
            diff_dist["away by 3+"] = float(g[diff <= -3].sum())
        elif d == 3:
            diff_dist["home by 3+"] = float(g[diff >= 3].sum())
        else:
            diff_dist[str(d)] = float(g[diff == d].sum())
    flat = sorted(((g[i, j], f"{i}-{j}") for i in range(n) for j in range(n)), reverse=True)[:top]
    return {
        "exp_home_goals": exp_h, "exp_away_goals": exp_a, "exp_total_goals": exp_h + exp_a,
        "exp_goal_difference": exp_h - exp_a,
        "home_win": float(g[diff > 0].sum()), "draw": float(np.trace(g)), "away_win": float(g[diff < 0].sum()),
        "over": {str(l): float(g[total > l].sum()) for l in (0.5, 1.5, 2.5, 3.5, 4.5)},
        "btts_yes": float(g[1:, 1:].sum()),
        "goal_difference": diff_dist,
        "likely_scores": [{"score": s, "prob": float(p)} for p, s in flat],
    }
