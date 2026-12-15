"""Research-log experiment: live football chances at half-time, checked on stored half-time scores.

For every finished football game with a stored half-time score, two forecasts are made from half-time only:

* baseline - "what usually happens from this half-time score": the share of earlier games (all leagues) at the
  same half-time score that ended in the outcome (smoothed toward the overall rate; scores above 3 are grouped);
* challenger - the live model (``nba_edge.live``): the half-time score plus second-half goals from Dixon-Coles
  ratings fitted only on games before the match date, scaled by the share of goals scored after half-time in
  earlier games.

Three markets are compared: home win, draw and over 2.5 goals. Games are walked forward in expanding blocks, so
nothing from a game's own date or later is used. Recording only: this changes no prediction or pick.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import experiments as E
from nba_edge import live as L

MARKETS = {"ht_home": "home", "ht_draw": "draw", "ht_over_2_5": "over_2.5"}
TARGETS = {
    "ht_home": lambda h, a: (h > a).astype(int),
    "ht_draw": lambda h, a: (h == a).astype(int),
    "ht_over_2_5": lambda h, a: (h + a > 2.5).astype(int),
}
CHALLENGER = "live Dixon-Coles from half-time"
BASELINE = "half-time score table"
HYPOTHESIS = ("From the half-time score, the live model (team ratings for the second half) gives better {market} "
              "probabilities than what usually happens from the same half-time score.")
SMOOTH = 20       # games' worth of pull toward the overall rate in the score table


def frame(db_path: Path | None = None) -> pd.DataFrame:
    from nba_edge.db import read_sql
    d = read_sql("""SELECT g.league, g.game_id, g.game_date, g.home_id, g.away_id, g.neutral, g.home_score,
                           g.away_score, h.home_ht, h.away_ht
                    FROM league_halftime h JOIN league_games g ON g.league = h.league AND g.game_id = h.game_id
                    WHERE g.status = 'final'""", path=db_path)
    d = d.dropna(subset=["home_score", "away_score", "home_ht", "away_ht"])
    d = d[(d["home_ht"] <= d["home_score"]) & (d["away_ht"] <= d["away_score"])]
    return d.sort_values(["game_date", "league", "game_id"], kind="stable").reset_index(drop=True)


def _state(h, a):
    return np.minimum(np.asarray(h, int), 3) * 4 + np.minimum(np.asarray(a, int), 3)


def score_table(train: pd.DataFrame, test: pd.DataFrame, target: str) -> np.ndarray:
    y = train[target].to_numpy(float)
    overall = y.mean() if len(y) else 0.5
    s_tr, s_te = _state(train["home_ht"], train["away_ht"]), _state(test["home_ht"], test["away_ht"])
    sums = np.bincount(s_tr, weights=y, minlength=16)
    counts = np.bincount(s_tr, minlength=16)
    rate = (sums + SMOOTH * overall) / (counts + SMOOTH)
    return rate[s_te]


class _Live:
    """Dixon-Coles fits per league and test block, shared by the three markets."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path
        self.games: dict = {}
        self.cache: dict = {}

    def probs(self, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        from nba_edge.leagues import dixon_coles as DC
        from nba_edge.leagues.store import load_games
        key = tuple(test.index)
        if key in self.cache:
            return self.cache[key]
        as_of = pd.Timestamp(test["game_date"].min())
        tot = float((train["home_score"] + train["away_score"]).sum())
        share = 1 - float((train["home_ht"] + train["away_ht"]).sum()) / tot if tot > 0 else L.SECOND_HALF_SHARE
        out = pd.DataFrame(np.nan, index=test.index, columns=["home", "draw", "over_2.5"])
        for league, g in test.groupby("league"):
            if league not in self.games:
                self.games[league] = load_games(league, self.db_path, finals_only=True)
            f = DC.fit(self.games[league], as_of)
            if f is None:
                continue
            for r in g.itertuples():
                if not (f.known(r.home_id) and f.known(r.away_id)):
                    continue
                lh, la = f.rates(r.home_id, r.away_id, int(r.neutral or 0))
                x = L.football_live(lh, la, int(r.home_ht), int(r.away_ht), 45, half=2, second_half=share)
                out.loc[r.Index, ["home", "draw", "over_2.5"]] = [x["home"], x["draw"], x["over_2.5"]]
        self.cache[key] = out
        return out


def walk(db_path: Path | None = None, n_folds: int = 6) -> pd.DataFrame | None:
    d = frame(db_path)
    if len(d) < 400 or d["game_date"].nunique() < n_folds * 2:
        return None
    for m in MARKETS:
        d[m] = TARGETS[m](d["home_score"], d["away_score"])
    live = _Live(db_path)
    out = []
    for m, col in MARKETS.items():
        oos = E.walk_forward(d, m, lambda tr, te, m=m: score_table(tr, te, m),
                             lambda tr, te, c=col: live.probs(tr, te)[c].to_numpy(), n_folds=n_folds)
        out.append(oos.assign(market=m))
    res = pd.concat(out, ignore_index=True)
    return res.dropna(subset=["p_baseline", "p_challenger"])


def run(db_path: Path | None = None, now=None, progress=print) -> dict:
    res = walk(db_path)
    if res is None or res.empty:
        progress("live half-time: skipped (too few games with half-time scores)")
        return {}
    results = {}
    for m in MARKETS:
        oos = res[res["market"] == m]
        exp_id = E.register(HYPOTHESIS.format(market=m.removeprefix("ht_").replace("_", " ")), "football", m,
                            BASELINE, CHALLENGER, db_path, now, notes=f"{oos['row'].nunique()} games, all leagues")
        results[m] = (exp_id, E.record(exp_id, oos, db_path, now=now))
    return results


def due(db_path: Path | None = None, now=None, days: int = 28) -> bool:
    log = E.load(db_path)
    if log.empty:
        return True
    mine = log[(log["challenger"] == CHALLENGER) & (log["status"] == "done")]
    if mine.empty:
        return True
    last = pd.to_datetime(mine["created_at_utc"], utc=True, format="ISO8601").max()
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    return (now - last) >= pd.Timedelta(days=days)


if __name__ == "__main__":       # python -m nba_edge.leagues.live_experiment
    for mk, (eid, r) in run().items():
        print(mk, eid, r["verdict"], r["n_test"], r["baseline"]["brier"], r["challenger"]["brier"])
