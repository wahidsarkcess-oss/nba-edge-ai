"""More football markets for one match: team goals, halves, handicaps, combinations and exact scores.

The list of selections (``accumulator.pool``) has 14 picks per match, and stays exactly as it is. This module works out the
other markets that follow from goals, for one match at a time and only when somebody asks for them.

Where a chance comes from
  1. The expected goals of the saved result prediction (``league_predictions``) give a chance for every final score.
  2. These are scaled until they say exactly what the app already shows for the match: home, draw and away, over and under
     0.5 to 5.5 goals, and both teams to score. So no new market can contradict a pick that is on the list.
  3. For the halves every goal falls in the first half with one share, about 43%, chosen so that the chance of a first-half
     goal is the one the app already shows.
A match without a saved result prediction has none of these markets: that prediction is made about a day and a half before the
kick-off. ``scripts/football_markets_backtest.py`` compares the stated chances with what happened in past matches; a market is
only here because it passed (docs/audit/12_FOOTBALL_MARKETS.md).

A pick is graded from stored scores only: the score after 90 minutes and, for the halves, the half-time score. Some handicaps
and Draw No Bet give the stake back. Their chance is the one of winning when the stake does not come back, so 1 / chance is
still the fair price, and such a leg is void when it does come back. Quarter handicaps (-0.75) can win half, which the app can't
grade, so they are left out.

No bookmaker price is known for any of these markets, and none is made up. No network requests.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql
from nba_edge.leagues.dixon_coles import score_grid

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
SOURCE = "score model"
RESULTS, GOALS, TEAMS, HALVES, HANDICAP, COMBOS, SCORES = GROUPS = (
    "Result", "Goals", "Team goals", "Halves", "Handicap", "Combinations", "Exact score")
_N = 11                                  # goals of one side in the grid: 0 to 10
_M = 7                                   # and of one side in one half: 0 to 6
SHARE, SHARE_RANGE = 0.43, (0.30, 0.60)  # goals in the first half (5,928 matches with a stored half-time score: 43.1%)
FAR = 0.01                               # the scaled scores must give the app's own chances to within one point

Rule = Callable[..., np.ndarray]


@dataclass(frozen=True)
class Market:
    """One selection. ``win`` and ``back`` (the stake comes back) take the goals of the home and the away team, or for ``half``
    those of the first half and then those of the second half."""
    code: str
    group: str
    name: str                            # the market, as the user's own list of SportyBet's markets calls it
    pick: str                            # the outcome; {home} and {away} are filled with the team names
    label: str                           # both in a few words, for the lists
    win: Rule
    back: Rule | None = None
    half: bool = False


def _line(x: float) -> str:
    return f"{x:+g}"


def _signed(x: float) -> str:
    """A handicap in a code, which has no plus sign: "m1.5" is -1.5 and "p1" is +1."""
    return f"{'m' if x < 0 else 'p'}{abs(x):g}"


def _results() -> Iterable[Market]:
    refund = " (stake back on a draw)"
    yield Market("dnb-home", RESULTS, "Draw No Bet", "Home: {home}", "{home}, draw no bet" + refund, lambda h, a: h > a, lambda h, a: h == a)
    yield Market("dnb-away", RESULTS, "Draw No Bet", "Away: {away}", "{away}, draw no bet" + refund, lambda h, a: a > h, lambda h, a: h == a)
    for side, s in (("home", 1), ("away", -1)):
        for by in (1, 2):
            yield Market(f"by{by}-{side}", RESULTS, "Winning Margin", f"{{{side}}} by {by}", f"{{{side}}} to win by exactly {by}",
                         lambda h, a, s=s, by=by: s * (h - a) == by)
        yield Market(f"by3-{side}", RESULTS, "Winning Margin", f"{{{side}}} by 3 or more", f"{{{side}}} to win by 3 or more",
                     lambda h, a, s=s: s * (h - a) >= 3)


def _goals() -> Iterable[Market]:
    for n in (3, 4, 5):
        yield Market(f"o{n}5", GOALS, "Over/Under", f"Over {n}.5", f"Over {n}.5", lambda h, a, n=n: h + a > n)
    yield Market("u05", GOALS, "Over/Under", "Under 0.5 (No Goal)", "Under 0.5 (no goal)", lambda h, a: h + a == 0)
    for n in (1, 2):
        yield Market(f"u{n}5", GOALS, "Over/Under", f"Under {n}.5", f"Under {n}.5", lambda h, a, n=n: h + a <= n)
    yield Market("nobtts", GOALS, "GG/NG", "No", "Both teams to score: No", lambda h, a: (h == 0) | (a == 0))
    yield Market("gg2", GOALS, "Both Teams to Score 2+", "Yes", "Both teams to score 2 or more", lambda h, a: (h > 1) & (a > 1))
    yield Market("nogg2", GOALS, "Both Teams to Score 2+", "No", "Both teams to score 2 or more: No", lambda h, a: (h < 2) | (a < 2))
    for n in range(6):
        yield Market(f"goals-{n}", GOALS, "Exact Total Goals", f"{n}", f"Exactly {n} goal{'' if n == 1 else 's'}",
                     lambda h, a, n=n: h + a == n)
    yield Market("goals-6", GOALS, "Exact Total Goals", "6+", "6 or more goals", lambda h, a: h + a >= 6)


def _team_goals() -> Iterable[Market]:
    for side, name in (("home", "Home Team Over/Under"), ("away", "Away Team Over/Under")):
        code = f"team-{side}"
        of = (lambda h, a: h) if side == "home" else (lambda h, a: a)
        for n in (0, 1, 2):
            yield Market(f"{code}-o{n}5", TEAMS, name, f"Over {n}.5", f"{{{side}}} over {n}.5 goals", lambda h, a, n=n, of=of: of(h, a) > n)
        for n in (1, 2):
            yield Market(f"{code}-u{n}5", TEAMS, name, f"Under {n}.5", f"{{{side}}} under {n}.5 goals", lambda h, a, n=n, of=of: of(h, a) <= n)
    yield Market("clean-home", TEAMS, "Team to Keep a Clean Sheet", "{home}: Yes", "{home} to keep a clean sheet", lambda h, a: a == 0)
    yield Market("clean-away", TEAMS, "Team to Keep a Clean Sheet", "{away}: Yes", "{away} to keep a clean sheet", lambda h, a: h == 0)


def _halves() -> Iterable[Market]:
    for i, half, short in ((1, "1st Half", "first half"), (2, "2nd Half", "second half")):
        def of(rule: Rule, i=i) -> Rule:
            return (lambda a, b, c, d: rule(a, b)) if i == 1 else (lambda a, b, c, d: rule(c, d))

        def add(code: str, name: str, pick: str, label: str, rule: Rule, i=i, half=half, short=short, of=of) -> Market:
            return Market(f"h{i}{code}", HALVES, f"{half} - {name}", pick, f"{label} in the {short}", of(rule), half=True)
        yield add("-home", "1X2", "Home: {home}", "{home} to win", lambda h, a: h > a)
        yield add("-draw", "1X2", "Draw", "Draw", lambda h, a: h == a)
        yield add("-away", "1X2", "Away: {away}", "{away} to win", lambda h, a: a > h)
        for n in ((1, 2) if i == 1 else (0, 1, 2)):                                       # the list has the first half's Over 0.5
            yield add(f"o{n}5", "Over/Under", f"Over {n}.5", f"Over {n}.5", lambda h, a, n=n: h + a > n)
        for n in (0, 1, 2):
            yield add(f"u{n}5", "Over/Under", f"Under {n}.5", f"Under {n}.5", lambda h, a, n=n: h + a <= n)
        yield add("gg", "GG/NG", "Yes", "Both teams to score", lambda h, a: (h > 0) & (a > 0))
        yield add("ng", "GG/NG", "No", "Not both teams to score", lambda h, a: (h == 0) | (a == 0))
    at = {"1": (lambda h, a: h > a, "{home}"), "x": (lambda h, a: h == a, "Draw"), "2": (lambda h, a: a > h, "{away}")}
    for x, (first, one) in at.items():
        for y, (full, two) in at.items():
            yield Market(f"htft-{x}{y}", HALVES, "Half Time/Full Time", f"{one} / {two}", f"Half-time {one}, full-time {two}".replace("time Draw", "time draw"),
                         lambda a, b, c, d, first=first, full=full: first(a, b) & full(a + c, b + d), half=True)
    yield Market("both-halves", HALVES, "Goal in Both Halves", "Yes", "A goal in both halves", lambda a, b, c, d: (a + b > 0) & (c + d > 0), half=True)
    yield Market("not-both-halves", HALVES, "Goal in Both Halves", "No", "A goal in both halves: No",
                 lambda a, b, c, d: (a + b == 0) | (c + d == 0), half=True)
    yield Market("either-home", HALVES, "Team to Win Either Half", "{home}", "{home} to win either half", lambda a, b, c, d: (a > b) | (c > d), half=True)
    yield Market("either-away", HALVES, "Team to Win Either Half", "{away}", "{away} to win either half", lambda a, b, c, d: (b > a) | (d > c), half=True)
    yield Market("both-home", HALVES, "Team to Win Both Halves", "{home}", "{home} to win both halves", lambda a, b, c, d: (a > b) & (c > d), half=True)
    yield Market("both-away", HALVES, "Team to Win Both Halves", "{away}", "{away} to win both halves", lambda a, b, c, d: (b > a) & (d > c), half=True)


def _handicaps() -> Iterable[Market]:
    def refund(x: float) -> str:
        return " (stake can come back)" if x == int(x) else ""
    for side, s in (("home", 1), ("away", -1)):
        for x in (-2.5, -2.0, -1.5, -1.0, 1.0, 1.5, 2.0, 2.5):               # -0.5 is the win and +0.5 the double chance
            yield Market(f"ah-{side}-{_signed(x)}", HANDICAP, "Asian Handicap", f"{side.title()} ({_line(x)}): {{{side}}}",
                         f"{{{side}}} {_line(x)}{refund(x)}", lambda h, a, s=s, x=x: s * (h - a) + x > 0,
                         (lambda h, a, s=s, x=x: s * (h - a) + x == 0) if refund(x) else None)
    for x in (-2, -1, 1, 2):                                               # three-way: the goals are added to the score
        start = f"0:{-x}" if x < 0 else f"{x}:0"
        for out, (rule, one) in {"1": (lambda d: d > 0, "{home}"), "x": (lambda d: d == 0, "Draw"), "2": (lambda d: d < 0, "{away}")}.items():
            yield Market(f"eh{start.replace(':', '')}-{out}", HANDICAP, "European Handicap", f"Handicap {start}, {one}",
                         f"Handicap {start}, {one}", lambda h, a, x=x, rule=rule: rule(h - a + x))
    for i, half, short in ((1, "1st Half", "first half"), (2, "2nd Half", "second half")):
        for side, s in (("home", 1), ("away", -1)):
            for x in (-1.5, -1.0, 0.0, 0.5, 1.0, 1.5):
                shown = "0" if x == 0 else _line(x)
                rule = lambda a, b, c, d, i=i, s=s, x=x: s * ((a - b) if i == 1 else (c - d)) + x       # noqa: E731
                yield Market(f"h{i}ah-{side}-{_signed(x)}", HANDICAP, f"{half} - Handicap", f"{side.title()} ({shown}): {{{side}}}",
                             f"{{{side}}} {shown} in the {short}{refund(x)}", lambda a, b, c, d, r=rule: r(a, b, c, d) > 0,
                             (lambda a, b, c, d, r=rule: r(a, b, c, d) == 0) if refund(x) else None, half=True)


def _combos() -> Iterable[Market]:
    lines = [(f"{'o' if over else 'u'}{n}5", f"{'over' if over else 'under'} {n}.5", (lambda h, a, n=n: h + a > n) if over else
              (lambda h, a, n=n: h + a <= n)) for over in (True, False) for n in (1, 2, 3)]
    results = {"home": ("{home} to win", "{home}", lambda h, a: h > a), "draw": ("Draw", "Draw", lambda h, a: h == a),
               "away": ("{away} to win", "{away}", lambda h, a: a > h)}
    doubles = {"1x": ("{home} or draw", "1X", lambda h, a: h >= a), "12": ("No draw", "12", lambda h, a: h != a),
               "x2": ("{away} or draw", "X2", lambda h, a: a >= h)}
    for said, name in ((results, "1X2 & Over/Under"), (doubles, "Double Chance & Over/Under")):
        for code, (words, pick, one) in said.items():
            for line, text, two in lines:
                if (code, line) != ("draw", "u15"):                       # a draw with one goal at most is 0-0
                    yield Market(f"{code}-{line}", COMBOS, name, f"{pick} & {text.title()}", f"{words} and {text}",
                                 lambda h, a, one=one, two=two: one(h, a) & two(h, a))
    for code, (words, pick, one) in doubles.items():
        yield Market(f"{code}-gg", COMBOS, "Double Chance & GG/NG", f"{pick} & Yes", f"{words} and both teams score",
                     lambda h, a, one=one: one(h, a) & (h > 0) & (a > 0))
        yield Market(f"{code}-ng", COMBOS, "Double Chance & GG/NG", f"{pick} & No", f"{words} and not both teams score",
                     lambda h, a, one=one: one(h, a) & ((h == 0) | (a == 0)))


def _scores() -> Iterable[Market]:
    for i in range(5):
        for j in range(5):
            yield Market(f"score-{i}-{j}", SCORES, "Correct Score", f"{i}:{j}", f"Correct score {i}-{j}",
                         lambda h, a, i=i, j=j: (h == i) & (a == j))
    for i in range(3):
        for j in range(3):
            yield Market(f"htscore-{i}-{j}", SCORES, "Half Time Correct Score", f"{i}:{j}", f"Half-time score {i}-{j}",
                         lambda a, b, c, d, i=i, j=j: (a == i) & (b == j), half=True)


ALL: tuple[Market, ...] = tuple(m for make in (_results, _goals, _team_goals, _halves, _handicaps, _combos, _scores) for m in make())
_EVERY: dict[str, Market] = {m.code: m for m in ALL}
# These did not pass the test on past matches (docs/audit/12_FOOTBALL_MARKETS.md), so the app does not offer them.
FAILED = ("team-away-o15", "team-away-u15", "h1o15", "h1u15", "draw-o25", "draw-o35", "score-2-2", "score-3-1")
MARKETS: dict[str, Market] = {c: m for c, m in _EVERY.items() if c not in FAILED}


def known(side) -> bool:
    """Whether this is one of the markets of this module."""
    return isinstance(side, str) and side in MARKETS


def can_link(side) -> bool:
    """Whether the pick can join another one of the same match: only full-time picks that never give the stake back, because the
    score model links final scores."""
    m = MARKETS.get(side) if isinstance(side, str) else None
    return m is not None and not m.half and m.back is None


# ---------------------------------------------------------------- the chances
@lru_cache(maxsize=4)
def masks(n: int = _N) -> dict[str, np.ndarray]:
    """For an n x n score grid (home goals down, away goals across): where each full-time pick wins that ``can_link``."""
    h, a = np.indices((n, n))
    out = {c: np.asarray(m.win(h, a), bool) for c, m in MARKETS.items() if can_link(c)}
    for x in out.values():
        x.setflags(write=False)
    return out


@lru_cache(maxsize=2)
def _tables(every: bool = False) -> dict[bool, tuple[list[str], np.ndarray, np.ndarray]]:
    """{half: (codes, where each wins, where each gives the stake back)}, one row per market, the scores flattened."""
    out = {}
    for half in (False, True):
        at = np.indices((_M,) * 4 if half else (_N, _N))
        rows = [m for m in (_EVERY if every else MARKETS).values() if m.half == half]
        win = np.array([np.asarray(m.win(*at), bool).ravel() for m in rows], float)
        back = np.array([np.asarray(m.back(*at), bool).ravel() if m.back else np.zeros(at[0].size) for m in rows], float)
        out[half] = [m.code for m in rows], win, back
    return out


@lru_cache(maxsize=1)
def _parts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, a = np.indices((_N, _N))
    return np.where(h > a, 0, np.where(h == a, 1, 2)), np.minimum(h + a, 6), ((h > 0) & (a > 0)).astype(int)


def grid(home_goals: float, away_goals: float, shown: dict[str, float]) -> np.ndarray | None:
    """The chance of every final score that agrees with the chances the app shows (``shown``: home, draw, away, o05, o15, o25,
    u35, u45, u55 and btts). None if one is missing, or if no scores can give all of them."""
    try:
        p = {k: float(shown[k]) for k in ("home", "draw", "away", "o05", "o15", "o25", "u35", "u45", "u55", "btts")}
        goals = float(home_goals), float(away_goals)
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite([*p.values(), *goals]).all():
        return None
    g = score_grid(max(goals[0], 0.05), max(goals[1], 0.05), 0.0, _N - 1)
    upto = np.array([1 - p["o05"], 1 - p["o15"], 1 - p["o25"], p["u35"], p["u45"], p["u55"], 1.0])
    total = np.maximum(np.diff(np.r_[0.0, np.maximum.accumulate(upto)]), 0.002)
    want = [total / total.sum(), np.array([1 - p["btts"], p["btts"]]), np.array([p["home"], p["draw"], p["away"]])]
    result, total_goals, both = _parts()
    parts = (total_goals, both, result)
    if abs(want[2].sum() - 1) > FAR or min(x.min() for x in want) <= 0:
        return None
    for _ in range(60):
        for part, target in zip(parts, want):
            now = np.bincount(part.ravel(), g.ravel(), len(target))
            g = g * (target / np.maximum(now, 1e-12))[part]
    g /= g.sum()
    said = [np.bincount(part.ravel(), g.ravel(), len(target)) for part, target in zip(parts, want)]
    after = np.cumsum(said[0])[:6]
    far = max(np.abs(after - upto[:6]).max(), *(np.abs(x - y).max() for x, y in zip(said[1:], want[1:])))
    return g if far <= FAR else None


def first_half_share(g: np.ndarray, first_half_goal: float | None) -> float:
    """The share of the goals that fall in the first half with which a goal there is as likely as the app shows."""
    if first_half_goal is None or not np.isfinite(first_half_goal):
        return SHARE
    h, a = np.indices(g.shape)
    total = np.bincount((h + a).ravel(), g.ravel())
    k = np.arange(len(total))
    low, high = SHARE_RANGE
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if 1 - float(total @ (1 - mid) ** k) < first_half_goal else (low, mid)
    return (low + high) / 2


@lru_cache(maxsize=1)
def _splits() -> tuple[np.ndarray, ...]:
    """For every split of the goals over the halves: the final score, the goals of the first half, of all, and in how many ways."""
    from math import comb
    a, b, c, d = np.indices((_M,) * 4)
    ways = np.array([[comb(i + j, i) for j in range(_M)] for i in range(_M)], float)
    fits = (a + c < _N) & (b + d < _N)
    return np.minimum(a + c, _N - 1), np.minimum(b + d, _N - 1), a + b, c + d, ways[a, c] * ways[b, d] * fits


def by_half(g: np.ndarray, share: float) -> np.ndarray:
    """P(home and away goals of the first half, home and away goals of the second half), from the final scores."""
    home, away, first, second, ways = _splits()
    out = g[home, away] * ways * share ** first * (1 - share) ** second
    return out / out.sum()


def chances(g: np.ndarray, first_half_goal: float | None = None, every: bool = False) -> dict[str, tuple[float, float]]:
    """{code: (chance to win, chance that the stake comes back)} of the markets; ``every``: with those that failed the test."""
    out = {}
    for half, (codes, win, back) in _tables(every).items():
        p = (by_half(g, first_half_share(g, first_half_goal)) if half else g).ravel()
        out |= dict(zip(codes, zip((win @ p).tolist(), (back @ p).tolist())))
    return out


# ---------------------------------------------------------------- the picks of a match
def _expected(match_keys: list[str], db_path: Path | None) -> dict[str, tuple[float, float]]:
    """{match key: the expected goals of the newest saved result prediction}."""
    ids = sorted({k.partition(":")[2] for k in match_keys})
    if not ids:
        return {}
    try:
        p = read_sql("SELECT league, game_id, pred_home_pts, pred_away_pts FROM league_predictions WHERE game_id IN "
                     f"({','.join('?' * len(ids))}) ORDER BY prediction_id", tuple(ids), path=db_path)
    except Exception:  # noqa: BLE001 - a database without predictions has none of these markets
        return {}
    return {f"{r.league}:{r.game_id}": (r.pred_home_pts, r.pred_away_pts) for r in p.itertuples(index=False)}


def matches(pool: pd.DataFrame) -> pd.DataFrame:
    """One row of the ``pool`` for every football match that has a result prediction and goals estimates, the soonest first."""
    if pool.empty:
        return pool
    s = pool[pool["sport"].eq("Soccer")]
    both = set(s.loc[s["side"].eq("home"), "match_key"]) & set(s.loc[s["side"].eq("btts"), "match_key"])
    return s[s["side"].eq("home") & s["match_key"].isin(both)].sort_values(["t", "competition", "match"], kind="stable")


def grids(match_keys: Iterable[str], pool: pd.DataFrame, db_path: Path | None = None) -> Iterable[tuple[str, pd.Series, np.ndarray, dict]]:
    """(match key, its row for the home win, the chance of every final score, the chances the app shows) of these matches. The ``pool`` must
    hold the match's own picks; a match without them, or without scores that agree with them, is left out."""
    listed = ("home", "draw", "away", "o05", "o15", "o25", "u35", "u45", "u55", "btts", "h1o05")
    keys = list(dict.fromkeys(match_keys))
    own = pool[pool["match_key"].isin(keys) & pool["sport"].eq("Soccer") & pool["side"].isin(listed)] if len(pool) else pool
    goals = _expected(sorted(set(own["match_key"])) if len(own) else [], db_path)
    for key, x in own.groupby("match_key", sort=False) if len(own) else ():
        shown = dict(zip(x["side"], x["prob"].astype(float)))
        g = grid(*goals[key], shown) if key in goals else None
        if g is not None:
            yield key, x[x["side"] == "home"].iloc[0], g, shown


def picks(match_keys: Iterable[str], pool: pd.DataFrame, db_path: Path | None = None) -> pd.DataFrame:
    """Every market of these matches as rows like those of the ``pool``, with source ``SOURCE`` and no price. The ``pool`` must hold
    the match's own picks; a match without them, or without scores that agree with them, gives no row."""
    from nba_edge.accumulator import COLS
    rows = []
    for key, r, g, shown in grids(match_keys, pool, db_path):
        home, _, away = str(r["match"]).partition(" vs ")
        for code, (win, back) in chances(g, shown.get("h1o05")).items():
            m = MARKETS[code]
            if win <= 0 or win + back >= 1:
                continue
            rows.append({"key": f"{key}:{code}", "match_key": key, "sport": "Soccer", "competition": r["competition"], "match": r["match"],
                         "t": r["t"], "market": _fill(m.label, home, away), "side": code, "prob": win / (1 - back), "price": np.nan,
                         "source": SOURCE})
    return pd.DataFrame(rows, columns=COLS)


def _fill(text: str, home: str, away: str) -> str:
    return text.replace("{home}", home).replace("{away}", away)


def with_picked(pool: pd.DataFrame, keys: Iterable[str], db_path: Path | None = None) -> pd.DataFrame:
    """The ``pool`` with those of the picked ``keys`` that are markets of this module, at its end. Without any it is the same table."""
    have = set(pool["key"]) if len(pool) else set()
    asked = [k for k in dict.fromkeys(keys) if isinstance(k, str) and k not in have and known(k.rpartition(":")[2])]
    if not asked:
        return pool
    more = picks([k.rpartition(":")[0] for k in asked], pool, db_path)
    return append(pool, more, asked)


def append(pool: pd.DataFrame, more: pd.DataFrame, asked: list[str]) -> pd.DataFrame:
    """The ``pool`` with the rows of ``more`` whose key was ``asked`` at its end, in its own columns."""
    more = more[more["key"].isin(asked)]
    if more.empty:
        return pool
    out = pd.concat([pool, more.reindex(columns=pool.columns)], ignore_index=True)
    for c in pool.columns:                                                  # flags stay flags
        if pool[c].dtype == bool:
            out[c] = out[c].eq(True)
    return out


# ---------------------------------------------------------------- results
def result(side: str, home, away, first: tuple | None = None) -> str:
    """"won", "lost" or "void" (the stake comes back) from the score after 90 minutes, and for the halves from ``first``, the home and
    away goals at half-time. "pending" while that score is missing."""
    m = _EVERY[side]
    at = (home, away)
    if m.half:
        if first is None or any(x is None or pd.isna(x) for x in first) or first[0] > home or first[1] > away:
            return "pending"
        at = (first[0], first[1], home - first[0], away - first[1])
    if m.back is not None and bool(m.back(*at)):
        return "void"
    return "won" if bool(m.win(*at)) else "lost"


def now(side: str, home, away, first: tuple | None, half_over: bool) -> tuple[str, bool]:
    """How a pick stands during the match: (its result with the score as it is, whether goals can still change that)."""
    m = MARKETS[side]
    if m.half and first is None:
        return "pending", True
    more = [(x, y) for x in range(12) for y in range(12)]                 # goals still to come in this half (or in the match)
    if not m.half:
        at = result(side, home, away)
        return at, any(result(side, home + x, away + y) != at for x, y in more)
    at = result(side, home, away, first)
    if half_over:
        return at, any(result(side, home + x, away + y, first) != at for x, y in more)
    x, y, v, w = np.indices((12,) * 4)                                    # the first half goes on, and then there is a second one
    end = first[0] + x, first[1] + y, home - first[0] + v, away - first[1] + w
    won, back = np.asarray(m.win(*end), bool), np.asarray(m.back(*end) if m.back is not None else np.zeros(x.shape), bool)
    same = {"won": won & ~back, "lost": ~won & ~back, "void": back}
    return at, at not in same or not same[at].all()


# ---------------------------------------------------------------- in words
def describe(side: str, match: str) -> tuple[str, str]:
    """(market to find, outcome to pick) of a pick in plain words."""
    m = MARKETS[side]
    home, _, away = (match or "").partition(" vs ")
    when = "" if m.half else " (90 minutes)"
    return f"{m.name}{when}", _fill(m.pick, home or "home team", away or "away team")
