"""Football draw calibration from the live record.

The goals model predicted draws 25% of the time on its first 355 settled live games (Dec 3-16 2026), while 31.5%
of those games were drawn, so it almost never picked a draw. This step scales the draw chance by one factor ``k``
(then renormalises home / draw / away) so the stated chances match what actually happened:

* ``k`` is fitted on settled three-way predictions from **before** the day being predicted (no peeking),
  pooled over every football competition (each league alone has too few games);
* the model's own chances are rebuilt from the stored expected goals, so the fit never feeds on its own
  adjusted output;
* a ridge penalty pulls ``k`` toward 1 (no change), ``k`` stays within ``K_RANGE``, and nothing changes until
  ``MIN_GAMES`` settled games exist.

Walk-forward check on the live record (fit on earlier days, score the next day, 252 games): three-way Brier
0.6345 raw, 0.6297 adjusted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql

MIN_GAMES = 100
RIDGE = 2.0
K_RANGE = (0.67, 1.6)
_GRID = np.exp(np.linspace(np.log(K_RANGE[0]), np.log(K_RANGE[1]), 241))


def scale_draw(home: float, draw: float, k: float) -> tuple[float, float, float]:
    """(home, draw, away) after multiplying the draw chance by ``k`` and renormalising."""
    away = max(1.0 - home - draw, 0.0)
    d = draw * k
    s = home + d + away
    return home / s, d / s, away / s


def _base_params(league: str):
    from nba_edge.leagues import LEAGUES
    from nba_edge.leagues import model as M
    return M.SOCCER_DEFAULT if LEAGUES.get(league, {}).get("pooled") else M.params_for(league)


def load_record(db_path: Path | None = None, before=None) -> pd.DataFrame:
    """Settled three-way predictions (first per game) with the model's own chances rebuilt from the stored
    expected goals. Columns: league, game_id, game_date, p_home, p_draw, p_away, outcome (0 home, 1 draw, 2 away)."""
    from nba_edge.leagues import model as M
    q = """SELECT p.league, p.game_id, p.game_date, p.created_at, p.pred_home_pts, p.pred_away_pts,
                  g.home_score, g.away_score
           FROM league_predictions p JOIN league_games g ON g.league = p.league AND g.game_id = p.game_id
           WHERE p.draw_prob IS NOT NULL AND g.status = 'final' AND g.home_score IS NOT NULL
             AND g.away_score IS NOT NULL"""
    params: tuple = ()
    if before is not None:
        q += " AND p.game_date < ?"
        params = (str(pd.Timestamp(before).date()),)
    try:
        d = read_sql(q, params, path=db_path)
    except Exception:  # noqa: BLE001 - an old database without these tables simply has no record
        return pd.DataFrame(columns=["league", "game_id", "game_date", "p_home", "p_draw", "p_away", "outcome"])
    d = d.sort_values(["created_at"]).drop_duplicates(["league", "game_id"], keep="first")
    probs = [M.outcome_probs(float(h), float(a), _base_params(lg))
             for lg, h, a in zip(d["league"], d["pred_home_pts"], d["pred_away_pts"])]
    p = np.array(probs, float).reshape(-1, 3)
    out = d[["league", "game_id", "game_date"]].reset_index(drop=True)
    out["p_home"], out["p_draw"], out["p_away"] = p[:, 0], p[:, 1], p[:, 2]
    hs, as_ = d["home_score"].to_numpy(float), d["away_score"].to_numpy(float)
    out["outcome"] = np.where(hs > as_, 0, np.where(hs == as_, 1, 2))
    return out


def fit_k(p: np.ndarray, outcome: np.ndarray, ridge: float = RIDGE) -> float:
    """Draw factor maximising the three-way likelihood, with a ridge pull toward 1 (on the log scale)."""
    p = np.asarray(p, float).reshape(-1, 3)
    y = np.asarray(outcome, int)
    if len(y) == 0:
        return 1.0
    best, best_obj = 1.0, np.inf
    rows = np.arange(len(y))
    for k in _GRID:
        q = p.copy()
        q[:, 1] *= k
        q /= q.sum(axis=1, keepdims=True)
        obj = -np.sum(np.log(np.clip(q[rows, y], 1e-12, 1))) + ridge * np.log(k) ** 2
        if obj < best_obj:
            best, best_obj = float(k), obj
    return best


def draw_calibration(before, db_path: Path | None = None, record: pd.DataFrame | None = None) -> dict:
    """The draw factor to use for games on ``before`` (fitted on settled games strictly earlier)."""
    rec = load_record(db_path, before) if record is None else record[record["game_date"] < str(pd.Timestamp(before).date())]
    n = int(len(rec))
    out = {"games": n, "min_games": MIN_GAMES, "k": 1.0, "active": False,
           "through": str(rec["game_date"].max()) if n else None}
    if n < MIN_GAMES:
        out["note"] = f"needs {MIN_GAMES} settled football games before it adjusts draws ({n} so far)"
        return out
    k = fit_k(rec[["p_home", "p_draw", "p_away"]].to_numpy(), rec["outcome"].to_numpy())
    out.update(k=k, active=True, predicted_draw_rate=float(rec["p_draw"].mean()),
               actual_draw_rate=float((rec["outcome"] == 1).mean()),
               note=f"draw chance x{k:.2f}, fitted on {n} settled football games")
    return out
