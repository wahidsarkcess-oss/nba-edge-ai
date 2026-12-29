"""Linked accumulator legs: more than one selection from the same football match.

Legs from the same match move together. Over 2.5 goals and both teams to score usually win or lose together, while
a home win and an away win can never both win. Multiplying their chances, as for legs from different matches, gets
that wrong.

The Dixon-Coles score model (``nba_edge.leagues.dixon_coles``) gives a chance for every final score of a match.
The chance that every leg wins together is the sum over the scores where they all win. The page keeps showing each
leg's own chance (from the goals screener or the match model), so the combined chance for a match is

    product of the legs' own chances x (score model's joint chance / product of the score model's leg chances)

capped at the smallest leg chance. The ratio carries only how the legs move together; with no link it is 1.
Only full-time football markets can be linked, also those of ``nba_edge.football_markets`` that never give the stake back;
first-half markets and other sports keep one leg per match.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import football_markets as F
from nba_edge.leagues import LEAGUES

LINKABLE = ("home", "draw", "away", "dc1x", "dc12", "dcx2", "o05", "o15", "o25", "u35", "u45", "u55", "btts")


def masks(n: int) -> dict[str, np.ndarray]:
    """For an n x n score grid (home goals down, away goals across): where each selection wins."""
    from nba_edge.leagues.goals import _extra_hits, _hits
    hg, ag = np.arange(n)[:, None], np.arange(n)[None, :]
    out = {"home": hg > ag, "draw": hg == ag, "away": hg < ag}
    out |= _hits(hg, ag) | _extra_hits(hg, ag)
    return {k: np.broadcast_to(v, (n, n)) for k, v in out.items() if k in LINKABLE} | F.masks(n)


def can_link(sport, side) -> bool:
    return sport == "Soccer" and (side in LINKABLE or F.can_link(side))


def joint(grid: np.ndarray, sides) -> tuple[float, float]:
    """(chance that every selection wins, product of their separate chances), both from the score grid."""
    m = masks(grid.shape[0])
    g = grid / grid.sum()
    each = [float(g[m[s]].sum()) for s in sides]
    together = np.ones_like(g, dtype=bool)
    for s in sides:
        together &= m[s]
    return float(g[together].sum()), float(np.prod(each))


def linked_prob(probs, sides, grid: np.ndarray) -> float:
    """Combined chance of same-match legs, keeping the legs' own chances and the score model's link between them."""
    probs = [float(p) for p in probs]
    together, apart = joint(grid, sides)
    if together <= 0 or apart <= 0:
        return 0.0
    return float(min(np.prod(probs) * together / apart, min(probs)))


class GridSource:
    """Score grid for an upcoming football match, keyed ``league:game_id``; one model fit per league and day."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path
        self.games: dict = {}
        self.fits: dict = {}

    def __call__(self, match_key: str) -> np.ndarray | None:
        from nba_edge.leagues import dixon_coles as DC
        from nba_edge.leagues.store import load_games
        league, _, game_id = match_key.partition(":")
        if not LEAGUES.get(league, {}).get("three_way"):
            return None
        if league not in self.games:
            self.games[league] = load_games(league, self.db_path)
        g = self.games[league]
        row = g[g["game_id"].astype(str) == game_id]
        if row.empty:
            return None
        r = row.iloc[0]
        day = pd.Timestamp(r["game_date"])
        if (league, day) not in self.fits:
            self.fits[(league, day)] = DC.fit(g, day)
        f = self.fits[(league, day)]
        if f is None or not (f.known(r["home_id"]) and f.known(r["away_id"])):
            return None
        neutral = r.get("neutral")
        return f.grid(r["home_id"], r["away_id"], 0 if neutral is None or pd.isna(neutral) else int(neutral))
