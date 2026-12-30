"""How many corners, cards and shots a football match should have, and what its regular starters usually do in a match they start.

Teams: the same rating method as for goals (``leagues.model.fit``), once for every kind of count, on the matches of the last 13 months. Its
two numbers are then combined with the expected goals of the match, with weights from past matches.
Players: how often a player did it in the matches started for the team lately, pulled towards what is usual in that position, and then
scaled with the expected goals of both teams.
All weights were chosen on matches before November 2025, checked on those until June 2026, and tested once on the matches since July 2026
(docs/audit/13_FOOTBALL_STATS.md)."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.special import gammaln

from nba_edge.leagues.model import Params
from nba_edge.match_facts import DID

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
# ---------------------------------------------------------------- teams
COUNTED = ("corners", "bookings", "yellow", "red", "shots", "sot")            # bookings: a yellow card is 1, a red one 2; sot: shots on target
RATING = Params(half_life=200.0, prior_weight=1.0, alpha=10.0)
RATINGS = {"red": Params(half_life=200.0, prior_weight=1.0, alpha=30.0)}      # red cards are rare: held closer to the league's number
LEAGUE_GAMES = 60          # matches of the league with known numbers
# weights of: 1, log own rating, log other team's rating, log the league's usual number, log own goals, log other goals, 1 at home
TEAM_WEIGHTS = {
    "corners": (0.744, 0.576, -0.048, -0.021, 0.186, -0.102, 0.005),
    "bookings": (0.017, 0.61, 0.091, 0.258, -0.048, 0.077, 0.01),
    "yellow": (0.021, 0.594, 0.091, 0.261, -0.045, 0.075, 0.008),
    "red": (-0.245, 0.209, 0.274, 0.384, -0.165, 0.165, -0.025),
    "shots": (0.476, 0.986, 0.004, -0.179, 0.08, -0.069, 0.001),
    "sot": (0.361, 0.8, 0.001, -0.05, 0.111, -0.1, -0.004)}
SPREAD = {"corners": (60.64, 13.0, 0.0), "bookings": (31.97, 1e4, 0.6), "yellow": (1e4, 1e4, 0.8), "red": (3.75, 1e4, 0.6), "shots": (91.22, 25.56, 0.0),
          "sot": (80.99, 42.35, 0.0)}                                         # size, tie and even of ``counts.joint``
MOST = {"corners": 26, "bookings": 22, "yellow": 16, "red": 8, "shots": 60, "sot": 30}
FIRST_HALF = {"corners": (0.474, 0.07), "bookings": (0.337, 0.09)}              # part that falls in it, and how much matches differ in that
PENALTY = (0.212, 0.151, 200)   # penalties awarded and scored per match, and how many matches that is worth against the league's own number
LATELY_DAYS, PLAYER_DAYS, LEVEL_PULL = 90, 270, 150   # see ``Levels``; the pull is in matches
FEW_GOALS = 0.2                 # expected goals below this count as this many


def expected(what: str, home: float, away: float, league_home: float, league_away: float, home_goals: float, away_goals: float) -> list[float]:
    """[home, away] number of ``what`` to expect. ``home`` and ``away`` are the ratings' numbers, then the league's usual ones."""
    def one(own, other, usual, scored, let_in, at_home):
        x = np.log([max(own, 0.02), max(other, 0.02), max(usual, 0.02), scored, let_in])
        w = TEAM_WEIGHTS[what]
        return float(np.exp(w[0] + w[1:6] @ x + w[6] * at_home))
    return [one(home, away, league_home, home_goals, away_goals, 1), one(away, home, league_away, away_goals, home_goals, 0)]


class Levels:
    """How the numbers of a league changed lately. The ratings look back a year, but a season can bring more shots or fewer cards everywhere:
    from June to October 2026 matches went from 25 to 28 shots. So what they expect is multiplied with: the average of the last ``LATELY_DAYS``
    days, divided by the average that the ratings start from. A league's own ratio is pulled towards that of all leagues together."""

    def __init__(self, d: pd.DataFrame, day: pd.Timestamp):
        """``d``: one row per match before ``day`` with date, league and the counts of both teams (``leagues.match_stats.frame``)."""
        self.all_, self.own, self.year = {}, {}, {}
        d = d[d["date"] < day] if len(d) else d
        if not len(d):
            return
        age = (day - d["date"]).dt.days.to_numpy(float)
        for k in COUNTED:
            n = (d[f"h_{k}"] + d[f"a_{k}"]).to_numpy(float)
            ok, new = np.isfinite(n), age <= LATELY_DAYS
            x = pd.DataFrame({"league": d["league"].to_numpy(), "n": n, "w": 0.5 ** (age / RATING.half_life)})
            by = x[ok].assign(n=x["n"] * x["w"]).groupby("league")[["n", "w"]].sum()
            late = x[ok & new].groupby("league")["n"].agg(["sum", "size"])
            late["usual"] = by["n"] / by["w"]
            late = late[late["usual"] > 0]
            if late["size"].sum() < LEAGUE_GAMES:
                continue
            self.all_[k] = float(late["sum"].sum() / (late["size"] * late["usual"]).sum())
            self.own[k] = ((late["sum"] / late["usual"] + LEVEL_PULL * self.all_[k]) / (late["size"] + LEVEL_PULL)).to_dict()
            flat = x[ok & (age <= PLAYER_DAYS)].groupby("league")["n"].mean().reindex(late.index)
            self.year[k] = float(late["sum"].sum() / (late["size"] * flat).sum())

    def team(self, what: str, league: str) -> float:
        return self.own.get(what, {}).get(league, self.all_.get(what, 1.0))

    def player(self, what: str) -> float:
        """The same for a player's own rate, which comes from about the last ``PLAYER_DAYS`` days."""
        return self.year.get({"shots": "shots", "sot": "sot", "saves": "sot", "card": "yellow"}.get(what, ""), 1.0)


def penalties(seen: Sequence[tuple[int, int]]) -> list[float]:
    """[awarded, scored] per match, from those of a league's matches."""
    return [(sum(x[i] for x in seen) + PENALTY[2] * PENALTY[i]) / (len(seen) + PENALTY[2]) for i in (0, 1)]


# ---------------------------------------------------------------- players
RATED = ("goals", "assists", "shots", "sot", "fouls", "offsides", "saves", "card")
# what a starter does in a match, by position: G, D (defence), M (midfield), A (attacking midfield and wings), F (forward)
BASE = {"G": (0.0005, 0.0039, 0.0032, 0.0014, 0.0189, 0.0, 2.9061, 0.0701), "D": (0.0389, 0.0421, 0.5187, 0.1419, 0.9414, 0.0379, 0.0, 0.1927),
        "M": (0.0804, 0.0834, 0.9767, 0.2982, 1.1151, 0.0466, 0.0, 0.187), "A": (0.1757, 0.1322, 1.6349, 0.5834, 0.9552, 0.0939, 0.0, 0.1352),
        "F": (0.277, 0.0987, 1.9471, 0.7661, 1.1366, 0.1431, 0.0, 0.1327)}
# weights of: 1, log of the player's own rate, log of the team's expected goals, log of the other team's
PLAYER_WEIGHTS = {"goals": (-0.387, 0.83, 0.355, -0.163), "assists": (-0.974, 0.626, 0.481, -0.15), "shots": (-0.014, 1.018, 0.213, -0.141),
                  "sot": (-0.056, 0.952, 0.245, -0.148), "fouls": (-0.005, 1.042, -0.018, 0.014), "offsides": (0.383, 1.198, 0.073, 0.065),
                  "saves": (0.583, 0.406, -0.14, 0.313), "card": (-0.666, 0.608, -0.107, 0.078)}
SIZE = {"goals": 19.27, "assists": 3.39, "shots": 10.79, "sot": 10.27, "fouls": 24.37, "offsides": 1.51, "saves": 14.86, "card": 1000.0}
# parts of a player's goals (shots on target) that fall into a half and so on, and corrections for what goes together or for being taken off
FACTOR = {"first": 1.095, "last": 0.85, "h1": 0.51, "h2": 0.486, "ten": 0.091, "both": 1.062, "or": 0.975, "and": 1.201, "freekick": 0.0078,
          "header": 0.892, "right": 0.916, "left": 0.861, "sot1": 0.486, "sot2": 0.429, "each": 1.033, "booked": 1.145}
FEET = {"G": (0.0, 0.6, 0.4), "D": (0.397, 0.331, 0.271), "M": (0.127, 0.557, 0.316), "A": (0.077, 0.543, 0.38), "F": (0.156, 0.557, 0.287)}
FOOT_PULL = 6              # goals: a player's own share of headers and so on is pulled that much towards the usual one above
KEEP, LATELY, OF_LATELY, STARTS, PULL = 30, 5, 3, 6, 10    # matches of the team that are looked at; a regular started 3 of the last 5 and 6 in all


def position(rows: Sequence[list]) -> str:
    """G, D (defence), M (midfield), A (attacking midfield and wings) or F (forward): the most frequent one as a starter."""
    def one(p) -> str:
        p = (p or "").upper()
        return ("G" if p.startswith("G") else "A" if "AM" in p or p in ("LW", "RW", "LF", "RF") else "F" if "F" in p or p in ("S", "ST", "SS") else
                "M" if "M" in p else "D")
    said = [one(p[4]) for p in rows]
    return max(sorted(set(said)), key=said.count)


def regular(matches: Iterable[dict[str, list]]) -> dict[str, list[list]]:
    """{player id: rows of the matches started}, for the regular starters. ``matches``: {player id: row} of one team, the oldest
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


def without_offsides(p: list) -> list:
    """The row of a match in which nobody's offsides were counted: until June 2026 half of the leagues had none."""
    return [*p[:DID["offsides"]], None, *p[DID["offsides"] + 1:]]


def player(rows: Sequence[list], where: str, goals_for: float, goals_against: float, levels: Levels | None = None) -> dict[str, float]:
    """{kind: how many to expect of it in the next match, after a start}. Saves only for a goalkeeper, and the rest only for the others."""
    x = np.log([goals_for, goals_against])
    out = {}
    for k, r in zip(RATED, rates(rows, BASE[where])):
        if (k == "saves") == (where == "G"):
            w = PLAYER_WEIGHTS[k]
            out[k] = float(np.exp(w[0] + w[1] * np.log(r + 1e-3) + w[2:] @ x)) * (levels.player(k) if levels else 1.0)
    return out


def rates(rows: Sequence[list], usual: Sequence[float]) -> list[float]:
    """How often the player does each of ``RATED`` in a match, pulled towards what is ``usual`` in that position."""
    out = []
    for k, u in zip(RATED, usual):
        some = [p for p in rows if p[DID["offsides"]] is not None] if k == "offsides" else rows
        out.append((sum(did(p, k) for p in some) + PULL * u) / (len(some) + PULL))
    return out


def scored_with(history: Iterable[list], i: str, where: str) -> dict[str, float]:
    """{"header": share, "right": ..., "left": ...} of the player's goals. ``history``: the goals of the team's matches (``match_facts.goals``)."""
    feet = [x[5] for goals in history for x in goals if x[3] != "GO" and x[4][:1] == [i] and x[5]]
    return {k: (feet.count(k[0]) + FOOT_PULL * u) / (len(feet) + FOOT_PULL) for k, u in zip(("header", "right", "left"), FEET[where])}


def count_tail(mean, size: float, k: int):
    """P(k or more) of a negative binomial."""
    mean = np.asarray(mean, float)
    j = np.arange(k).reshape(-1, *[1] * mean.ndim)
    p = np.exp(gammaln(j + size) - gammaln(size) - gammaln(j + 1) + size * np.log(size / (size + mean)) + j * np.log(np.maximum(mean, 1e-12) / (size + mean)))
    return 1 - p.sum(0)
