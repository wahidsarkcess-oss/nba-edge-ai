"""Research-log experiment: Dixon-Coles score model vs the current football model, on unseen games.

For every football league, games are walked forward in blocks of about a week: both models are fitted only on
games before the block and scored on the same games inside it. Four yes/no markets are compared, each logged as
its own experiment: home win, draw, over 2.5 goals and both teams to score.

The current model (``nba_edge.leagues.model``) rates goals with a ridge regression and turns its expected goals
into probabilities with independent Poisson goals (its draw boost applies to 1X2). Recording only: this changes no
live prediction, pick or champion.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import experiments as E
from nba_edge.leagues import LEAGUES
from nba_edge.leagues import dixon_coles as DC
from nba_edge.leagues import model as M

MARKETS = {"1x2_home": "home", "1x2_draw": "draw", "over_2_5": "over_2.5", "btts": "btts_yes"}
TARGETS = {
    "1x2_home": lambda h, a: (h > a).astype(int),
    "1x2_draw": lambda h, a: (h == a).astype(int),
    "over_2_5": lambda h, a: (h + a > 2.5).astype(int),
    "btts": lambda h, a: ((h > 0) & (a > 0)).astype(int),
}
HYPOTHESIS = ("The Dixon-Coles score model (Poisson attack and defence ratings, time decay, low-score correction) "
              "gives better {market} probabilities than the current football model on unseen games.")


def football_leagues() -> list[str]:
    return [k for k, v in LEAGUES.items() if v.get("three_way")]


def baseline_probs(hp: float, ap: float, p: M.Params) -> dict:
    """Current model's probabilities from its expected goals: independent Poisson, draw boost on 1X2 only."""
    g = DC.score_grid(max(hp, 0.05), max(ap, 0.05), 0.0)
    n = g.shape[0]
    hg, ag = np.arange(n)[:, None], np.arange(n)[None, :]
    home, draw, away = g[hg > ag].sum(), np.trace(g) * p.draw_boost, g[hg < ag].sum()
    s = home + draw + away
    return {"home": home / s, "draw": draw / s, "over_2.5": g[hg + ag > 2.5].sum(), "btts_yes": g[1:, 1:].sum()}


class _Cache:
    """Each model is fitted once per test block; every market reads from the same fit."""

    def __init__(self, league: str):
        self.p = M.params_for(league)
        self.base: dict = {}
        self.dc: dict = {}

    def baseline(self, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        key = tuple(test.index)
        if key not in self.base:
            as_of = pd.Timestamp(test["game_date"].min())
            f = M.fit(M.prepare(train), as_of, int(test["season"].iloc[0]), self.p)
            rows = []
            for r in test.itertuples():
                if f is None:
                    rows.append({"home": np.nan, "draw": np.nan, "over_2.5": np.nan, "btts_yes": np.nan})
                    continue
                pr = f.predict(r.home_id, r.away_id, int(r.neutral or 0), self.p)
                rows.append(baseline_probs(pr["pred_home_pts"], pr["pred_away_pts"], self.p))
            self.base[key] = pd.DataFrame(rows, index=test.index)
        return self.base[key]

    def challenger(self, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        key = tuple(test.index)
        if key not in self.dc:
            f = DC.fit(train, pd.Timestamp(test["game_date"].min()))
            rows = []
            for r in test.itertuples():
                if f is None:
                    rows.append({"home": np.nan, "draw": np.nan, "over_2.5": np.nan, "btts_yes": np.nan})
                    continue
                m = DC.markets(f.grid(r.home_id, r.away_id, int(r.neutral or 0)))
                rows.append({k: m[k] for k in ("home", "draw", "over_2.5", "btts_yes")})
            self.dc[key] = pd.DataFrame(rows, index=test.index)
        return self.dc[key]


def league_frame(league: str, db_path: Path | None = None) -> pd.DataFrame:
    from nba_edge.leagues.store import load_games
    g = load_games(league, db_path, finals_only=True).dropna(subset=["home_score", "away_score"])
    g = g.assign(neutral=g["neutral"].fillna(0).astype(int))
    return g.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)


def walk_league(league: str, db_path: Path | None = None, min_games: int = 300,
                block_days: int = 6) -> pd.DataFrame | None:
    """Out-of-sample probabilities from both models for one league, every market, identical games."""
    g = league_frame(league, db_path)
    if len(g) < min_games:
        return None
    days = g["game_date"].nunique()
    n_folds = max(4, (days - int(days * 0.4)) // block_days)
    cache = _Cache(league)
    out = []
    for market, col in MARKETS.items():
        g[market] = TARGETS[market](g["home_score"], g["away_score"])
        oos = E.walk_forward(g, market, lambda tr, te, c=col: cache.baseline(tr, te)[c].to_numpy(),
                             lambda tr, te, c=col: cache.challenger(tr, te)[c].to_numpy(), n_folds=n_folds)
        out.append(oos.assign(league=league, market=market))
    res = pd.concat(out, ignore_index=True)
    return res.dropna(subset=["p_baseline", "p_challenger"])


def run(db_path: Path | None = None, leagues: list[str] | None = None, now=None,
        progress=print) -> dict[str, tuple[str, dict]]:
    """Walk every football league forward, then log one experiment per market in the research log."""
    leagues = leagues or football_leagues()
    frames, used = [], []
    for lg in leagues:
        try:
            r = walk_league(lg, db_path)
        except ValueError as e:              # too few dates for folds
            progress(f"{lg}: skipped ({e})")
            continue
        if r is None or r.empty:
            progress(f"{lg}: skipped (too few finished games)")
            continue
        frames.append(r)
        used.append(lg)
        progress(f"{lg}: {r['row'].nunique()} games tested")
    if not frames:
        return {}
    allres = pd.concat(frames, ignore_index=True)
    results = {}
    for market in MARKETS:
        oos = allres[allres["market"] == market]
        exp_id = E.register(HYPOTHESIS.format(market=market.replace("_", " ")), "football", market,
                            "current football model", "Dixon-Coles", db_path, now,
                            notes=f"{len(used)} leagues: {', '.join(used)}")
        results[market] = (exp_id, E.record(exp_id, oos, db_path, now=now))
        results[market][1]["by_league"] = by_league(oos)
    return results


def by_league(oos: pd.DataFrame) -> pd.DataFrame:
    """Brier score of both models per league (positive improvement = Dixon-Coles better)."""
    def one(d):
        y = d["y"].to_numpy()
        bb = float(np.mean((d["p_baseline"] - y) ** 2))
        bc = float(np.mean((d["p_challenger"] - y) ** 2))
        return pd.Series({"n": len(d), "brier_current": bb, "brier_dixon_coles": bc, "improvement": bb - bc})
    return oos.groupby("league").apply(one, include_groups=False).sort_values("n", ascending=False)


def due(db_path: Path | None = None, now=None, days: int = 28) -> bool:
    """Rerun the comparison every four weeks, so the research log follows the models as data grows."""
    log = E.load(db_path)
    if log.empty:
        return True
    mine = log[(log["challenger"] == "Dixon-Coles") & (log["status"] == "done")]
    if mine.empty:
        return True
    last = pd.to_datetime(mine["created_at_utc"], utc=True, format="ISO8601").max()
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    return (now - last) >= pd.Timedelta(days=days)


if __name__ == "__main__":       # python -m nba_edge.leagues.score_experiment
    for mk, (eid, res) in run().items():
        print(mk, eid, res["verdict"], res["n_test"], res["baseline"]["brier"], res["challenger"]["brier"])
