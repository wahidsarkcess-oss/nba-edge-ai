"""Are the chances of the markets in ``nba_edge.stats_markets`` right? A test on past matches: corners, cards, shots, goal times and players.

Every week of matches is worked out from the matches before that week only, with the app's own code: the expected goals and the chances
the app shows as in ``football_markets_backtest``, then the ratings and players of ``leagues.match_stats``. The stated chances are set
against what happened, graded as the app does. Only picks that the app would show are counted (between 2% and 98%).

A market passes if all three hold, the same limits as for the goal markets, set before the first run:
  * over all matches the stated chance and the share that won are at most 3 points apart
  * so they are, on average, in 10 groups of equally many matches from the least to the most likely (5 below 6,000)
  * the chances are not worse than always stating the market's own average (Brier score, at most 0.5% worse)
and it was shown for at least 500 matches or players.

The weights in ``stats_model`` and ``goal_times`` were chosen on matches before July 2026. The matches since then were kept apart. They were
looked at twice: the first run showed that matches had changed, and ``stats_model.Levels`` came from that. The facts of past
matches come from ESPN's free match summaries, one line of JSON per match as ``match_facts.small`` makes them: the app's own database only
has them once it has collected them.

Usage: python scripts/football_stats_backtest.py nba_edge.db matches.jsonl.gz [first day, 2026-07-01] [day after the last]
"""

from __future__ import annotations

import gzip
import json
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from football_markets_backtest import LEARN, MIN_GAMES, SHOWN, judge

from nba_edge import football_markets as F
from nba_edge import match_facts as A
from nba_edge import match_facts as MF
from nba_edge import stats_markets as S
from nba_edge import stats_model as M
from nba_edge.leagues import goals, match_stats, model, store

FEWEST, FEW = 500, 6000        # below the second number 5 groups, as for the halves of the goal markets


def load(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        rows = [{"league": x["lg"], "game_id": x["id"], "game_date": x["day"], "home_id": x["h"], "away_id": x["a"], "neutral": x["neutral"] or 0,
                 "home_score": x["hs"], "away_score": x["as"], "facts": x, "season": int(x["day"][:4]) + (x["day"][5:7] >= "07")} for x in map(json.loads, f)]
    return sorted(rows, key=lambda x: (x["game_date"], x["game_id"]))


def before(name: str, db: Path, since: str) -> dict[str, tuple]:
    """{game id: (expected goals of the home and the away team, chances the app shows)} as known before each week."""
    games = model.prepare(store.load_games(name, db))
    done = games[games["status"].eq("final")].dropna(subset=["home_score", "away_score"]).sort_values("date")
    if len(done) < MIN_GAMES:
        return {}
    p, start = model.params_for(name), max(done["date"].iloc[int(len(done) * LEARN)], pd.Timestamp(since))
    said, tested, out = goals.screen_league(name, db).set_index("game_id"), done[done["date"] >= start], {}
    for _, week in tested.groupby([(tested["date"] - start).dt.days // 7, "season"]):
        fit = model.fit(done, week["date"].min(), int(week["season"].iloc[0]), p)
        for r in week.itertuples():
            x = fit.predict(r.home_id, r.away_id, int(r.neutral or 0), p)
            if x["known"]:
                shown = {k: said.at[r.game_id, f"p_{k}"] for k in (*SHOWN, "h1o05")}
                out[r.game_id] = (x["pred_home_pts"], x["pred_away_pts"], shown | {"home": x["home_win_prob"], "draw": x["draw_prob"],
                                                                                  "away": 1 - x["home_win_prob"] - x["draw_prob"]})
    return out


def _expected(job: tuple[str, Path, str]) -> dict[tuple[str, str], float]:
    return {(job[0], i): x[0] + x[1] for i, x in before(*job).items()}


def goals_levels(db: Path, path: Path, since: str) -> dict[str, float]:
    """{first day of a week: ``match_stats.goals_level`` as known then}, from the predictions that ``before`` makes for earlier matches."""
    games, start = load(path), str(pd.Timestamp(since) - pd.Timedelta(days=M.LATELY_DAYS + 7))[:10]
    with ProcessPoolExecutor(4) as ex:
        said = {k: v for x in ex.map(_expected, [(k, db, start) for k in sorted({g["league"] for g in games})]) for k, v in x.items()}
    d = pd.DataFrame([(pd.Timestamp(g["game_date"]), g["home_score"] + g["away_score"], said[g["league"], g["game_id"]]) for g in games
                      if (g["league"], g["game_id"]) in said], columns=["date", "scored", "expected"])
    out = {}
    for week in pd.date_range(pd.Timestamp(since).to_period("W").start_time, max(d["date"].max(), pd.Timestamp(since)), freq="7D"):
        x = d[(d["date"] < week) & (d["date"] >= week - pd.Timedelta(days=M.LATELY_DAYS))]
        out[str(week)[:10]] = match_stats.goals_level(float(x["scored"].sum()), float(x["expected"].sum()))
    print("goals for every expected one:", {k: round(v, 3) for k, v in list(out.items())[::4]})
    return out


def leagues(job: tuple[list[str], Path, Path, str, str, dict]) -> dict[str, tuple[list, list]]:
    """{code, or kind of player pick: (stated chances, won)} for the matches of these competitions."""
    warnings.filterwarnings("ignore")
    names, db, path, since, until, more = job
    games = load(path)
    teams, out, unknown = defaultdict(list), defaultdict(lambda: ([], [])), defaultdict(int)
    mine = {k: [g for g in games if g["league"] == k and (g["facts"]["pl"] or g["facts"]["ev"])] for k in names}
    everything = match_stats.frame([g for g in games if g["facts"]["pl"] or g["facts"]["ev"]])       # in the order of their days
    count = {k: everything[everything["league"] == k] for k in names}
    known = {k: before(k, db, since) for k in names}
    day, waiting, at = "", [], defaultdict(int)
    rated: dict = {}
    level = lru_cache(maxsize=None)(lambda week: M.Levels(everything[everything["date"] >= week - pd.Timedelta(days=match_stats.DAYS)], week))
    for g in games:
        if g["game_date"] != day:                                     # what a team did on a day is known from the next one on
            for team, x in waiting:
                teams[team] = [*teams[team][1 - M.KEEP:], x]
            day, waiting = g["game_date"], []
        name = g["league"]
        if since <= day < until and name in mine and g["game_id"] in known[name]:
            all_ = mine[name]
            while at[name] < len(all_) and all_[at[name]]["game_date"] < day:
                at[name] += 1
            week = pd.Timestamp(day).to_period("W").start_time
            if rated.get(name, (None,))[0] != week:
                past = [x for x in all_[max(0, at[name] - 700):at[name]] if x["game_date"] < str(week)[:10]]
                rated[name] = week, match_stats.Teams(count[name], week, g["season"], level(week), name), match_stats.checked(past), match_stats.penalty_rates(past)
            _, ratings, can, penalties = rated[name]
            home, away, shown = known[name][g["game_id"]]
            grid = F.grid(home, away, shown)
            if can and grid is not None:
                played = MF.players(g["facts"])
                numbers = match_stats.numbers(ratings, can, penalties, g["home_id"], g["away_id"], int(g["neutral"]), home, away,
                                              {"home": teams[g["home_id"]], "away": teams[g["away_id"]]}, more[str(week)[:10]])
                for code, (_, p) in S.offers(S.Before(numbers, grid, F.first_half_share(grid, shown["h1o05"])), every=True).items():
                    kind = S.parse(code)
                    if kind and (played.get(kind[1]) or [0] * 4)[3] != 1:            # the chance is for a match that the player starts
                        continue
                    said = S.result(code, g["home_score"], g["away_score"], g["facts"])
                    k = f"player {kind[0].kind}" if kind else code
                    if said in ("won", "lost"):
                        out[k][0].append(p)
                        out[k][1].append(said == "won")
                    else:
                        unknown[k, said] += 1
        for side, x in match_stats.did(g).items():
            waiting.append((g[f"{side}_id"], x))
    return {k: (np.array(p, np.float32), np.array(y, bool), unknown[k, "pending"], unknown[k, "void"]) for k, (p, y) in out.items()}


def table(db: Path, path: Path, since: str, until: str) -> pd.DataFrame:
    sizes = pd.Series([g["league"] for g in load(path) if since <= g["game_date"] < until]).value_counts()
    jobs = [[], [], [], []]
    for k in sizes.index:                                             # the big ones spread over four processes
        min(jobs, key=lambda x: sum(sizes[i] for i in x)).append(k)
    more = goals_levels(db, path, since)
    with ProcessPoolExecutor(4) as ex:
        got = list(ex.map(leagues, [(x, db, path, since, until, more) for x in jobs]))
    rows = []
    for k in [m.code for m in S.ALL] + [f"player {x}" for x in S.EVERY_PLAYER]:
        x = [z[k] for z in got if k in z]
        if not x:
            continue
        m = S.EVERY_PLAYER[k[7:]] if k.startswith("player ") else S.of(k)
        p, y = np.concatenate([z[0] for z in x]).astype(float), np.concatenate([z[1] for z in x]).astype(float)
        row = {"code": k, "group": m.group, "market": m.name} | judge(p, y, 10 if len(p) >= FEW else 5) | {"pending": sum(z[2] for z in x) / (len(p) + sum(z[2] for z in x))}
        rows.append(row | {"passes": row["passes"] and len(p) >= FEWEST})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    first, last = (sys.argv + ["2026-07-01", "2100-01-01"][len(sys.argv) - 3:])[3:5] if len(sys.argv) < 5 else sys.argv[3:5]
    t = table(Path(sys.argv[1]), Path(sys.argv[2]), first, last)
    print("=====BEGIN")
    print(f"matches from {first} to {last}")
    for r in t.itertuples():
        print(f"{r.code:24} {r.matches:6} {100 * r.stated:5.1f} {100 * r.won:5.1f} {100 * r.off:5.1f} {100 * r.grouped:4.1f} {100 * r.better:6.2f} {100 * r.pending:4.1f}{'' if r.passes else ' FAILS'}")
    print(f"{int(t['passes'].sum())} of {len(t)} pass. Not: {', '.join(t.loc[~t['passes'], 'code'])}")
    print("=====END")
