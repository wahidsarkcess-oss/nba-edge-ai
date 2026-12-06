"""Sequential opponent-adjusted team ratings (leak-free, data-driven home advantage and scoring level).

Fixes two assumptions found in the 2026-12 audit:
  * Elo's fixed 100-point home advantage implies ~62 % home wins; home teams won 54-55 % in recent seasons.
  * Score models assumed a stationary scoring level; league scoring drifted from 200 to 231 points.

State before every game (all learned from earlier games only):
  L      league scoring level (points per team per game)
  h      home advantage in points
  o_t    team offence  (points scored above L, opponent-adjusted)
  d_t    team defence  (points allowed above L, opponent-adjusted; lower is better)

Expectations:  home = L + o_H + d_A + h/2      away = L + o_A + d_H - h/2
Updates after the game (e = actual - expected):
  o_H += k e_home   d_A += k e_home   o_A += k e_away   d_H += k e_away
  L   += k_level * mean(e_home, e_away)     h += k_home * (e_home - e_away)
At a team's first game of a new season, o and d are shrunk by ``season_regression``.

The pre-game state is recorded *before* the game updates it, so every feature is pre-game.
Hyper-parameters are chosen by ``fit_params`` on training games only.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from nba_edge.ml.elo import game_table

RATING_FEATURES = ["rt_exp_home_pts", "rt_exp_away_pts", "rt_exp_margin", "rt_exp_total", "rt_home_adv",
                   "rt_league_pts", "rt_home_net", "rt_away_net", "rt_home_off", "rt_home_def", "rt_away_off",
                   "rt_away_def"]


@dataclass(frozen=True)
class RatingParams:
    k: float = 0.03                 # team rating step per point of error
    season_regression: float = 0.35  # shrink toward 0 at a team's first game of a season
    k_level: float = 0.008          # league scoring level step
    k_home: float = 0.002           # home advantage step
    init_level: float = 100.0       # starting league level (first games only)
    init_home: float = 3.0          # starting home advantage (points)

    def to_dict(self) -> dict:
        return asdict(self)


def compute_ratings(tg: pd.DataFrame | None, params: RatingParams | None = None,
                    games: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per game (incl. placeholder games without scores) with pre-game rating features.

    ``games`` (output of ``elo.game_table``) may be passed to avoid rebuilding it.
    """
    p = params or RatingParams()
    games = game_table(tg) if games is None else games
    if games.empty:
        return pd.DataFrame(columns=["game_id", *RATING_FEATURES])
    off: dict[int, float] = {}
    de: dict[int, float] = {}
    season_of: dict[int, str] = {}
    level, home = p.init_level, p.init_home
    first_level = True
    rows = np.empty((len(games), len(RATING_FEATURES)))
    for i, r in enumerate(games.itertuples(index=False)):
        for tid in (r.home_team_id, r.away_team_id):
            if tid not in off:
                off[tid], de[tid] = 0.0, 0.0
            elif season_of[tid] != r.season:
                off[tid] *= 1 - p.season_regression
                de[tid] *= 1 - p.season_regression
            season_of[tid] = r.season
        hca = home if r.venue_known else 0.0
        oh, dh, oa, da = off[r.home_team_id], de[r.home_team_id], off[r.away_team_id], de[r.away_team_id]
        eh = level + oh + da + hca / 2
        ea = level + oa + dh - hca / 2
        rows[i] = (eh, ea, eh - ea, eh + ea, hca, level, oh - dh, oa - da, oh, dh, oa, da)
        if pd.isna(r.home_pts) or pd.isna(r.away_pts):
            continue
        if first_level:  # anchor the level on the first real game instead of an arbitrary constant
            level = (r.home_pts + r.away_pts) / 2
            first_level = False
            eh, ea = level + oh + da + hca / 2, level + oa + dh - hca / 2
        e_h, e_a = r.home_pts - eh, r.away_pts - ea
        off[r.home_team_id] = oh + p.k * e_h
        de[r.away_team_id] = da + p.k * e_h
        off[r.away_team_id] = oa + p.k * e_a
        de[r.home_team_id] = dh + p.k * e_a
        level += p.k_level * (e_h + e_a) / 2
        if r.venue_known:
            home += p.k_home * (e_h - e_a)
    out = pd.DataFrame(rows, columns=RATING_FEATURES)
    out.insert(0, "game_id", games["game_id"].to_numpy())
    return out


def rating_errors(tg: pd.DataFrame | None, params: RatingParams, seasons: list[str] | None = None,
                  games: pd.DataFrame | None = None) -> dict:
    """Mean squared pre-game error of margin and total over played games (optionally only ``seasons``)."""
    games = game_table(tg) if games is None else games
    r = compute_ratings(None, params, games).merge(games[["game_id", "season", "home_pts", "away_pts"]],
                                                   on="game_id")
    r = r[r["home_pts"].notna()]
    if seasons is not None:
        r = r[r["season"].isin(seasons)]
    m_err = (r["home_pts"] - r["away_pts"]) - r["rt_exp_margin"]
    t_err = (r["home_pts"] + r["away_pts"]) - r["rt_exp_total"]
    return {"n": int(len(r)), "margin_mse": float(np.mean(m_err ** 2)), "total_mse": float(np.mean(t_err ** 2)),
            "margin_bias": float(np.mean(-m_err)), "total_bias": float(np.mean(-t_err))}


GRID = {"k": (0.015, 0.02, 0.03, 0.045, 0.06), "season_regression": (0.2, 0.35, 0.5),
        "k_level": (0.004, 0.008, 0.012, 0.02)}


def fit_params(tg: pd.DataFrame, fit_seasons: list[str], grid: dict | None = None) -> tuple[RatingParams, dict]:
    """Grid search on games of ``fit_seasons`` only (pass the training seasons of a split).

    Games from later seasons may be present in ``tg`` - ratings are sequential, so they cannot influence the
    pre-game state of earlier games - but they are excluded from the objective. The first fit season is a
    burn-in and is not scored. Objective: margin MSE + total MSE.
    """
    grid = grid or GRID
    scored = sorted(fit_seasons)[1:] or sorted(fit_seasons)
    last = max(fit_seasons)
    games = game_table(tg[tg["season"] <= last])   # nothing after the fit period is even processed
    best, best_loss, trials = None, np.inf, []
    for k, sr, kl in itertools.product(grid["k"], grid["season_regression"], grid["k_level"]):
        prm = RatingParams(k=k, season_regression=sr, k_level=kl)
        e = rating_errors(None, prm, scored, games)
        loss = e["margin_mse"] + e["total_mse"]
        trials.append({**prm.to_dict(), **e, "loss": loss})
        if loss < best_loss:
            best, best_loss = prm, loss
    return best, {"scored_seasons": scored, "trials": trials, "best_loss": float(best_loss)}


def add_rating_features(m: pd.DataFrame, tg: pd.DataFrame, params: RatingParams | None = None) -> pd.DataFrame:
    r = compute_ratings(tg, params)
    return m.drop(columns=[c for c in RATING_FEATURES if c in m.columns]).merge(r, on="game_id", how="left")
