"""Are the chances of the football markets in ``nba_edge.football_markets`` right? A test on past matches.

Every week of matches is predicted from the results before that week only: the match model (``leagues.model``) for home, draw and
away and the expected goals, and the goals screener (``leagues.goals``) for the goals, exactly as the app does. From these
``football_markets`` works out every market, and the stated chances are set against what happened.

A market passes if all three hold. The limits were set before the first full run.
  * over all matches the stated chance and the share that won are at most 3 points apart
  * so they are, on average, in groups of equally many matches from the least to the most likely (10 groups, 5 for the halves,
    which have fewer matches)
  * the chances are not worse than always stating the market's own average (Brier score, at most 0.5% worse)

Reads the app's database only and writes nothing to it. Usage: python scripts/football_markets_backtest.py data/nba_edge.db [out.csv]
"""

from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_edge import football_markets as F
from nba_edge.db import read_sql
from nba_edge.leagues import SOCCER, goals, model, store

MIN_GAMES, LEARN = 300, 0.35              # results a competition needs, and the first part of them that is only learned from
OVERALL, GROUPED, WORSE = 0.03, 0.03, 0.005
SHOWN = ("o05", "o15", "o25", "u35", "u45", "u55", "btts")


def league(job: tuple[str, Path]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray] | None:
    """(days, stated chance, chance that the stake comes back, result: 1 won, 0 lost, -1 back or not known) for one competition."""
    warnings.filterwarnings("ignore")
    name, db = job
    games = model.prepare(store.load_games(name, db))
    done = games[games["status"].eq("final")].dropna(subset=["home_score", "away_score"]).sort_values("date")
    if len(done) < MIN_GAMES:
        return None
    p, start = model.params_for(name), done["date"].iloc[int(len(done) * LEARN)]
    said = goals.screen_league(name, db).set_index("game_id")
    half = read_sql("SELECT game_id, home_ht, away_ht FROM league_halftime WHERE league = ?", (name,), path=db)
    half = {r.game_id: (r.home_ht, r.away_ht) for r in half.itertuples()}
    tested = done[done["date"] >= start]
    codes, days, stated, back, won = [m.code for m in F.ALL], [], [], [], []
    for _, week in tested.groupby([(tested["date"] - start).dt.days // 7, "season"]):
        fit = model.fit(done, week["date"].min(), int(week["season"].iloc[0]), p)
        for r in week.itertuples():
            x = fit.predict(r.home_id, r.away_id, int(r.neutral or 0), p)
            if not x["known"]:
                continue
            row = said.loc[r.game_id]
            shown = {k: row[f"p_{k}"] for k in SHOWN} | {"home": x["home_win_prob"], "draw": x["draw_prob"],
                                                       "away": 1 - x["home_win_prob"] - x["draw_prob"]}
            if (g := F.grid(x["pred_home_pts"], x["pred_away_pts"], shown)) is None:
                continue
            c = F.chances(g, row["p_h1o05"], every=True)
            first = half.get(r.game_id)
            end = [F.result(k, r.home_score, r.away_score, first) for k in codes]
            days.append(str(r.date)[:10])
            stated.append([c[k][0] / (1 - c[k][1]) for k in codes])
            back.append([c[k][1] for k in codes])
            won.append([{"won": 1, "lost": 0}.get(e, -1) for e in end])
    return days, np.array(stated, np.float32), np.array(back, np.float32), np.array(won, np.int8)


def judge(p: np.ndarray, y: np.ndarray, groups: int) -> dict:
    """The three tests for one market."""
    parts = np.array_split(np.argsort(p, kind="stable"), groups)
    gaps = [abs(p[i].mean() - y[i].mean()) for i in parts]
    base = y.mean() * (1 - y.mean())
    worse = ((p - y) ** 2).mean() / base - 1 if base else 0.0
    out = {"matches": len(p), "stated": p.mean(), "won": y.mean(), "off": y.mean() - p.mean(), "grouped": np.mean(gaps), "better": -worse}
    return out | {"passes": bool(abs(out["off"]) <= OVERALL and out["grouped"] <= GROUPED and worse <= WORSE)}


def table(db: Path) -> pd.DataFrame:
    with ProcessPoolExecutor(4) as ex:
        got = [x for x in ex.map(league, [(k, db) for k in SOCCER]) if x]
    days = np.concatenate([np.array(x[0], "datetime64[D]") for x in got])
    p, _, y = (np.concatenate([x[i] for x in got]).astype(float) for i in (1, 2, 3))
    print(f"{len(days):,} matches of {len(got)} competitions, {days.min()} to {days.max()}")
    late, rows = days >= np.sort(days)[len(days) // 2], []
    for i, m in enumerate(F.ALL):
        ok = y[:, i] >= 0
        row = {"code": m.code, "group": m.group, "market": m.name, "pick": m.pick} | judge(p[ok, i], y[ok, i], 5 if m.half else 10)
        for name, part in (("off_older", ok & ~late), ("off_newer", ok & late)):
            row[name] = y[part, i].mean() - p[part, i].mean() if part.sum() >= 1000 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = table(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        t.to_csv(sys.argv[2], index=False, float_format="%.4f")
    show = t.copy()
    for col in ("stated", "won", "off", "grouped", "better", "off_older", "off_newer"):
        show[col] = (show[col] * 100).round(1)
    print(show.drop(columns=["group"]).to_string(index=False))
    failed = tuple(t.loc[~t["passes"], "code"])
    print(f"{int(t['passes'].sum())} of {len(t)} pass. Not: {', '.join(failed)}")
    if set(failed) != set(F.FAILED):
        print(f"football_markets.FAILED has others: {', '.join(F.FAILED)}")
