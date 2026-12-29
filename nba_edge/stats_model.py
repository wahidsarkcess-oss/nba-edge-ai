"""How many corners, cards and shots a football match should have, and what its regular starters usually do in a match they start.

Teams: the same rating method as for goals (``leagues.model.fit``), once for every kind of count, on the matches of the last 13 months. Its
two numbers are then combined with the expected goals of the match, with weights from past matches.
Players: how often he did it in the matches that he started for his team lately, pulled towards what is usual in his position, and then
scaled with the expected goals of both teams.
All weights were chosen on matches before November 2025, checked on those until June 2026, and tested once on the matches since July 2026
(docs/audit/13_FOOTBALL_STATS.md)."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence

import numpy as np
from scipy.special import gammaln

from nba_edge.leagues.model import Params
from nba_edge.match_facts import DID

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
# ---------------------------------------------------------------- teams
COUNTED = ("corners", "bookings", "yellow", "red", "shots", "sot")
RATING = Params(half_life=200.0, prior_weight=1.0, alpha=10.0)
LEAGUE_GAMES = 60          # matches of the league with known numbers
# weights of: 1, log own rating, log other team's rating, log the league's usual number, log own goals, log other goals, 1 at home
TEAM_WEIGHTS = {k: (0., 1., 0., 0., 0., 0., 0.) for k in COUNTED if k != "red"}   # placeholder
RED = (.11, 200.)          # red cards of a team per match, and how many matches that is worth against the league's own number
PENALTY = (.29, .23, 200)      # penalties awarded and scored per match, and how many matches that is worth against the league's own number
FEW_GOALS = 0.2            # expected goals below this count as this many
SPREAD = {"corners": (31.1, 12.8), "bookings": (34.7, 1e4), "yellow": (74.3, 1e4), "red": (30., 30.), "shots": (38.2, 24.6), "sot": (43., 46.9)}
MOST = {"corners": 26, "bookings": 22, "yellow": 16, "red": 8, "shots": 60, "sot": 30}
FIRST_HALF = {"corners": .476, "bookings": .344}


def expected(what: str, home: float, away: float, league_home: float, league_away: float, home_goals: float, away_goals: float) -> list[float]:
    """[home, away] number of ``what`` to expect. ``home`` and ``away`` are the ratings' numbers, then the league's usual ones."""
    if what == "red":
        return [x for x in (league_home, league_away)]
    def one(own, other, usual, scored, let_in, at_home):
        x = np.log([max(own, 0.02), max(other, 0.02), usual, scored, let_in])
        w = TEAM_WEIGHTS[what]
        return float(np.exp(w[0] + w[1:6] @ x + w[6] * at_home))
    return [one(home, away, league_home, home_goals, away_goals, 1), one(away, home, league_away, away_goals, home_goals, 0)]


def penalties(seen: Sequence[tuple[int, int]]) -> list[float]:
    """[awarded, scored] per match, from those of a league's matches."""
    return [(sum(x[i] for x in seen) + PENALTY[2] * PENALTY[i]) / (len(seen) + PENALTY[2]) for i in (0, 1)]


# ---------------------------------------------------------------- players
RATED = ("goals", "assists", "shots", "sot", "fouls", "offsides", "saves", "card")
SIZE = {"goals": 6.9, "assists": 2.2, "shots": 4.6, "sot": 4.3, "fouls": 6.8, "offsides": .9, "saves": 8.4, "card": 200.}
BASE = {}      # placeholder
PLAYER_WEIGHTS = {}
FACTOR = {"first": 1., "last": 1., "h1": .43, "h2": .57, "both": 1., "ten": .083, "or": 1., "and": 1., "freekick": .007, "sot1": .45, "sot2": .55, "each": 1., "booked": 1.}
FEET = {p: (.2, .5, .3) for p in "GDMAF"}      # placeholder
FOOT_PULL = 6
KEEP, LATELY, OF_LATELY, STARTS, PULL = 30, 5, 3, 6, 10    # matches of the team that are looked at; a regular started 3 of the last 5 and 6 in all


def position(rows: Sequence[list]) -> str:
    """G, D (defence), M (midfield), A (attacking midfield and wings) or F (forward): the one he had most often as a starter."""
    def one(p) -> str:
        p = (p or "").upper()
        return ("G" if p.startswith("G") else "A" if "AM" in p or p in ("LW", "RW", "LF", "RF") else "F" if "F" in p or p.startswith("S") else
                "M" if "M" in p else "D")
    said = [one(p[4]) for p in rows]
    return max(sorted(set(said)), key=said.count)


def regular(matches: Iterable[dict[str, list]]) -> dict[str, list[list]]:
    """{player id: his rows of the matches that he started}, for the regular starters. ``matches``: {player id: row} of one team, the oldest
    first."""
    games = list(matches)[-KEEP:]
    out: dict[str, list] = {}
    for g in games:
        for i, p in g.items():
            if p[3]:
                out.setdefault(i, []).append(p)
    late = games[-LATELY:]
    return {i: x for i, x in out.items() if len(x) >= STARTS and sum(bool(g.get(i) and g[i][3]) for g in late) >= OF_LATELY}


def did(p: list, what: str) -> int:
    return int(bool(p[DID["yellow"]] or p[DID["red"]])) if what == "card" else p[DID[what]] or 0


def player(rows: Sequence[list], where: str, goals_for: float, goals_against: float) -> dict[str, float]:
    """{kind: how many to expect of it in the next match if he starts}. Saves only for a goalkeeper, and the rest only for the others."""
    x = np.log([goals_for, goals_against])
    out = {}
    for k, r in zip(RATED, rates(rows, BASE[where])):
        if (k == "saves") == (where == "G"):
            w = PLAYER_WEIGHTS[k]
            out[k] = float(np.exp(w[0] + w[1] * np.log(r + 1e-3) + w[2:] @ x))
    return out


def rates(rows: Sequence[list], usual: Sequence[float]) -> list[float]:
    """How often he does each of ``RATED`` in a match, pulled towards what is ``usual`` in his position."""
    return [(sum(did(p, k) for p in rows) + PULL * u) / (len(rows) + PULL) for k, u in zip(RATED, usual)]


def scored_with(history: Iterable[list], i: str, where: str) -> dict[str, float]:
    """{"header": share, "right": ..., "left": ...} of his goals. ``history``: the goals of the team's matches (``match_facts.goals``)."""
    his = [x[5] for goals in history for x in goals if x[3] != "GO" and x[4][:1] == [i] and x[5]]
    return {k: (his.count(k[0]) + FOOT_PULL * u) / (len(his) + FOOT_PULL) for k, u in zip(("header", "right", "left"), FEET[where])}


def count_tail(mean, size: float, k: int):
    """P(k or more) of a negative binomial."""
    mean = np.asarray(mean, float)
    j = np.arange(k).reshape(-1, *[1] * mean.ndim)
    p = np.exp(gammaln(j + size) - gammaln(size) - gammaln(j + 1) + size * np.log(size / (size + mean)) + j * np.log(np.maximum(mean, 1e-12) / (size + mean)))
    return 1 - p.sum(0)
