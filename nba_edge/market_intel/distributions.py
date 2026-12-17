"""Score distributions behind each market probability.

NBA. A saved prediction holds a projected margin (home - away), total and team scores, each with an interval
(``interval_level``, 80% by default) built from out-of-sample errors. Each is turned into a normal distribution
(sigma = interval width / (2 z)) and then into whole points: P(X = k) = Phi(k + 0.5) - Phi(k - 0.5). Whole points
matter because an NBA spread or total on a whole number can push. A final NBA margin is never 0 (overtime), so the
margin distribution has no mass at 0. The moneyline itself uses the saved (calibrated) win probability, not this
normal approximation.

Football. A saved prediction holds expected goals for each side and the 1X2 probabilities the app showed (with
its draw adjustment). An independent-Poisson score grid is built from the expected goals and then rescaled so that
its home / draw / away totals equal the saved 1X2 probabilities exactly; every other football market (double chance,
draw no bet, Asian handicap, goals totals, both teams to score) is read from that one grid, so the markets never
contradict each other or the 1X2 the user saw.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from nba_edge.leagues.dixon_coles import score_grid

DEFAULT_LEVEL = 0.8


def sigma_from_interval(lo, hi, level=None) -> float | None:
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return None
    z = norm.ppf(0.5 + float(level or DEFAULT_LEVEL) / 2)
    return (hi - lo) / (2 * z)


def discrete_normal(mu: float, sigma: float, exclude_zero: bool = False, width: float = 6.0):
    """Whole-number values and probabilities of a normal(mu, sigma) rounded to the nearest integer."""
    lo, hi = math.floor(mu - width * sigma), math.ceil(mu + width * sigma)
    k = np.arange(lo, hi + 1, dtype=float)
    p = norm.cdf((k + 0.5 - mu) / sigma) - norm.cdf((k - 0.5 - mu) / sigma)
    if exclude_zero:
        p = np.where(k == 0, 0.0, p)
    return k, p / p.sum()


def nba_distributions(pred: dict) -> dict:
    """{'margin': (values, probs), 'total': ..., 'home_pts': ..., 'away_pts': ...}; a key is missing when the
    prediction has no usable projection or interval for it."""
    level = pred.get("interval_level") or DEFAULT_LEVEL
    out = {}
    for key, mu, lo, hi, excl in (("margin", "pred_margin", "margin_lo", "margin_hi", True),
                                  ("total", "pred_total", "total_lo", "total_hi", False),
                                  ("home_pts", "pred_home_pts", "home_pts_lo", "home_pts_hi", False),
                                  ("away_pts", "pred_away_pts", "away_pts_lo", "away_pts_hi", False)):
        m = pred.get(mu)
        s = sigma_from_interval(pred.get(lo), pred.get(hi), level)
        if m is None or s is None or (isinstance(m, float) and math.isnan(m)):
            continue
        out[key] = discrete_normal(float(m), s, exclude_zero=excl)
    return out


def football_grid(home_xg: float, away_xg: float, p_home: float | None = None, p_draw: float | None = None,
                  p_away: float | None = None, n: int = 10) -> np.ndarray:
    """Score grid P(home = i, away = j), rescaled to the saved 1X2 probabilities when they are given."""
    g = score_grid(max(float(home_xg), 0.05), max(float(away_xg), 0.05), 0.0, n)
    if p_home is None or p_draw is None:
        return g
    p_away = 1.0 - p_home - p_draw if p_away is None else p_away
    i = np.arange(n + 1)
    hw, dr, aw = i[:, None] > i[None, :], i[:, None] == i[None, :], i[:, None] < i[None, :]
    out = g.copy()
    for mask, target in ((hw, p_home), (dr, p_draw), (aw, p_away)):
        s = g[mask].sum()
        if s > 0:
            out[mask] = g[mask] * (target / s)
    return out / out.sum()


def grid_stats(grid: np.ndarray) -> dict:
    """Distributions read from a score grid: margin, total, home goals, away goals, and event probabilities."""
    n = grid.shape[0]
    i = np.arange(n)
    margin = np.subtract.outer(i, i)
    total = np.add.outer(i, i)

    def dist(stat):
        vals = np.unique(stat)
        return vals.astype(float), np.array([grid[stat == v].sum() for v in vals])
    return {
        "margin": dist(margin), "total": dist(total),
        "home_pts": (i.astype(float), grid.sum(1)), "away_pts": (i.astype(float), grid.sum(0)),
        "home": float(grid[margin > 0].sum()), "draw": float(np.trace(grid)), "away": float(grid[margin < 0].sum()),
        "btts_yes": float(grid[1:, 1:].sum()),
    }
