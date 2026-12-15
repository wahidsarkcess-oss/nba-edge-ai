"""Research-log experiment: do linked same-match legs give better combined chances than multiplying the legs?

For four common pairs of legs from the same football match, every league is walked forward in blocks of about a
week. The score model is fitted only on games before the block. For each game in the block it gives each leg's
chance and the chance that both win together. The baseline multiplies the two legs' chances, as an accumulator of
unrelated legs does; the challenger is the joint chance. Both are scored on whether both legs won. Each pair is
logged as its own experiment. Recording only: nothing live changes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import experiments as E
from nba_edge import linked_legs as L
from nba_edge.leagues import dixon_coles as DC
from nba_edge.leagues.score_experiment import football_leagues, league_frame

PAIRS = {"o25+btts": ("o25", "btts"), "home+o25": ("home", "o25"), "home+btts": ("home", "btts"),
         "u35+btts": ("u35", "btts")}
NAMES = {"o25": "over 2.5 goals", "btts": "both teams to score", "home": "home win", "u35": "under 3.5 goals"}
CHALLENGER = "Dixon-Coles joint chance"
HYPOTHESIS = ("For {a} and {b} in the same match, the score model's chance of both winning together is closer to "
              "the results than multiplying the two legs' separate chances.")


def _wins(sides, hs, as_) -> np.ndarray:
    n = int(max(hs.max(), as_.max())) + 1
    m = L.masks(n)
    hs, as_ = hs.astype(int), as_.astype(int)
    out = np.ones(len(hs), dtype=bool)
    for s in sides:
        out &= m[s][hs, as_]
    return out.astype(int)


def walk_league(league: str, db_path: Path | None = None, min_games: int = 300,
                block_days: int = 6) -> pd.DataFrame | None:
    g = league_frame(league, db_path)
    if len(g) < min_games:
        return None
    days = g["game_date"].nunique()
    n_folds = max(4, (days - int(days * 0.4)) // block_days)
    cache: dict = {}

    def probs(train, test):
        key = tuple(test.index)
        if key not in cache:
            f = DC.fit(train, pd.Timestamp(test["game_date"].min()))
            rows = {}
            for r in test.itertuples():
                grid = None if f is None else f.grid(r.home_id, r.away_id, int(r.neutral or 0))
                rows[r.Index] = {p: ((np.nan, np.nan) if grid is None else L.joint(grid, s)) for p, s in PAIRS.items()}
            cache[key] = rows
        return cache[key]

    out = []
    for pair, sides in PAIRS.items():
        g[pair] = _wins(sides, g["home_score"].to_numpy(), g["away_score"].to_numpy())
        oos = E.walk_forward(
            g, pair,
            lambda tr, te, p=pair: [probs(tr, te)[i][p][1] for i in te.index],
            lambda tr, te, p=pair: [probs(tr, te)[i][p][0] for i in te.index], n_folds=n_folds)
        out.append(oos.assign(league=league, market=pair))
    return pd.concat(out, ignore_index=True).dropna(subset=["p_baseline", "p_challenger"])


def run(db_path: Path | None = None, leagues: list[str] | None = None, now=None,
        progress=print) -> dict[str, tuple[str, dict]]:
    leagues = leagues or football_leagues()
    frames, used = [], []
    for lg in leagues:
        try:
            r = walk_league(lg, db_path)
        except ValueError as e:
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
    for pair, (a, b) in PAIRS.items():
        oos = allres[allres["market"] == pair]
        exp_id = E.register(HYPOTHESIS.format(a=NAMES[a], b=NAMES[b]), "football", f"same-match {pair}",
                            "legs multiplied", CHALLENGER, db_path, now,
                            notes=f"{len(used)} leagues: {', '.join(used)}")
        results[pair] = (exp_id, E.record(exp_id, oos, db_path, now=now))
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


if __name__ == "__main__":       # python -m nba_edge.leagues.linked_experiment
    for pr, (eid, res) in run().items():
        print(pr, eid, res["verdict"], res["n_test"], res["baseline"]["brier"], res["challenger"]["brier"])
