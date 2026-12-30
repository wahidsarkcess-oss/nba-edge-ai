"""Football markets on what happens in a match besides its score: corners, cards, shots, when the goals fall, and players.

Where a chance comes from
  Goal times   from the chance of every final score (``football_markets.grid``, which agrees with the chances the app shows), moved a little when
               matches lately had more or fewer goals than expected, and from how the goals of past matches are spread over the minutes
               (``goal_times``).
  Corners, cards, shots   from how many each team should have in this match (``stats_model``) and how much matches differ (``counts``).
  Players      from what a regular starter did in the matches started lately (``stats_model``).
The numbers for a match are worked out once by the football update, together with the result prediction, and stored with their date
(``leagues.match_stats``). A match, a team or a player without enough numbers has none of these markets.

``scripts/football_stats_backtest.py`` compares the stated chances with what happened in past matches; a market is only here because it
passed (docs/audit/13_FOOTBALL_STATS.md). A pick is graded from the match's own numbers (``match_facts``); while they are missing it waits.

How they are counted: 90 minutes with stoppage time. A second yellow card counts as the red one alone, and cards for coaches and players off
the pitch don't count. In the card markets a yellow card is 1 and a red one 2, except where the name says yellow or red. So do SportyBet
Ghana's own rules (How to play, Football; read 2026-12-30). A player's chance is for a match that the player starts. By those rules a pick
on shots, shots on target, assists or a card is void otherwise, and every other one is void only if the player never comes on (``result``).

No bookmaker price is known for any of these markets, and none is made up. No network requests."""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np

from nba_edge import counts as C
from nba_edge import goal_times as T
from nba_edge import match_facts as A
from nba_edge import stats_model as M

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
TIMES, CORNERS, CARDS, SHOTS, SPECIAL, PLAYERS = GROUPS = ("Goal times", "Corners", "Cards", "Shots", "Penalties and own goals", "Players")
SIDES = ("home", "away")
FAR = 0.02                               # a pick with a lower chance, or the other side of one, is not shown


# ---------------------------------------------------------------- one match before it is played, and after it
class Before:
    """Everything that the chances of one match need. ``numbers``: the stored numbers of ``leagues.match_stats``; ``grid``: the chance of every
    final score; ``share``: the part of the goals that falls in the first half."""

    def __init__(self, numbers: dict, grid: np.ndarray | None, share: float):
        self.numbers, self.share = numbers, min(share + T.LATER, 0.65)
        self.grid = None if grid is None else T.with_more(grid, numbers.get("more_goals", 1.0))

    @cached_property
    def goals(self) -> np.ndarray:
        return T.totals(self.grid)

    def table(self, what: str, half: int | None = None) -> np.ndarray:
        """P(home = i, away = j) of a count, in the match or in one half."""
        key = f"_{what}{half}"
        if key not in self.__dict__:
            if half is None:
                self.__dict__[key] = C.joint(*self.numbers[what], *M.SPREAD[what], M.MOST[what])
            else:
                share, off = M.FIRST_HALF[what]
                self.__dict__[key] = C.thin(self.table(what), share if half == 1 else 1 - share, off)
        return self.__dict__[key]


class After:
    """What a finished match had. Every number is None while it is not known for sure."""

    def __init__(self, facts: dict | None, home: float, away: float):
        self.facts, self.score = facts, (int(home), int(away))

    @cached_property
    def goals(self) -> list | None:
        return A.goals(self.facts, *self.score)

    @cached_property
    def cards(self) -> list | None:
        return A.cards(self.facts) if self.facts else None

    @cached_property
    def corners(self) -> list | None:
        return A.corner_order(self.facts)

    @cached_property
    def players(self) -> dict:
        return A.players(self.facts) if self.facts else {}

    def count(self, what: str, half: int | None = None) -> tuple[int, int] | None:
        return A.count(self.facts, what, half)

    @cached_property
    def penalties(self) -> tuple[int, int] | None:
        return A.penalties(self.facts, *self.score)


@dataclass(frozen=True)
class Market:
    """One selection. ``chance`` takes a ``Before``, ``won`` an ``After`` and says True, False or None (not known). ``needs``: what the stored
    numbers of the match must have."""
    code: str
    group: str
    name: str                            # the market, as the user's own list of SportyBet's markets calls it
    pick: str                            # the outcome; {home} and {away} are filled with the team names
    label: str                           # both in a few words, for the lists
    needs: str
    chance: Callable[[Before], float]
    won: Callable[[After], bool | None]


def _yes_no(code: str, group: str, name: str, label: str, needs: str, chance, won) -> Iterable[Market]:
    yield Market(code, group, name, "Yes", label, needs, chance, won)
    yield Market(f"no-{code}", group, name, "No", f"{label}: No", needs, lambda b: 1 - chance(b), lambda a: None if (x := won(a)) is None else not x)


def _if(known, rule):
    """The rule on something that may be unknown."""
    return None if known is None else bool(rule(known))


# ---------------------------------------------------------------- when the goals fall
def _times() -> Iterable[Market]:
    def first(side: str):
        def p(b: Before) -> float:
            home = float((b.grid * T.first_table(b.grid.shape[0])).sum())
            return home if side == "home" else 1 - home - float(b.grid[0, 0])
        return p
    for end, name, at in (("first", "First Goal", 0), ("last", "Last Goal", -1)):
        for side in SIDES:
            yield Market(f"{end}-{side}", TIMES, name, f"{{{side}}}", f"{{{side}}} to score {end}", "times", first(side),
                         lambda a, at=at, side=side: _if(a.goals, lambda g: bool(g) and g[at][2] == side))
    for side in SIDES:
        yield Market(f"neverdown-{side}", TIMES, "1X2 - Never Down", f"{{{side}}}", f"{{{side}}} to win and never be behind", "times",
                     lambda b, side=side: float(((b.grid if side == "home" else b.grid.T) * T.never_behind_table(b.grid.shape[0])).sum()),
                     lambda a, side=side: _if(a.goals, lambda g: (a.score[0] > a.score[1]) == (side == "home") and a.score[0] != a.score[1]
                                              and not T.was_behind([x[2] for x in g], side)))
    for n in (2, 3):
        name = f"{n}+ Goals Streak"
        for i, side in enumerate(SIDES):
            yield Market(f"run{n}-{side}", TIMES, name, f"{{{side}}}", f"{{{side}}} to score {n} goals in a row", "times",
                         lambda b, n=n, i=i: float((b.grid * T.streak_table(b.grid.shape[0], n)[i]).sum()),
                         lambda a, n=n, side=side: _if(a.goals, lambda g: T.longest_runs([x[2] for x in g])[side] >= n))
        yield from _yes_no(f"run{n}", TIMES, name, f"A team to score {n} goals in a row", "times",
                           lambda b, n=n: float((b.grid * T.streak_table(b.grid.shape[0], n)[2]).sum()),
                           lambda a, n=n: _if(a.goals, lambda g: max(T.longest_runs([x[2] for x in g]).values()) >= n))
    for code, part, name, label, inside in (
            ("goal10", "0-10", "Goal in First 10 Minutes", "A goal in the first 10 minutes", lambda x: x[1] == 1 and x[0] <= 10),
            ("goal15", "1-15", "Goal in First 15 Minutes", "A goal in the first 15 minutes", lambda x: x[1] == 1 and x[0] <= 15),
            ("goal30", "1-30", "Goal in First 30 Minutes", "A goal in the first 30 minutes", lambda x: x[1] == 1 and x[0] <= 30),
            ("goal-late", "76-90", "Goal in Last 15 Minutes", "A goal from the 76th minute on", lambda x: x[1] == 2 and x[0] > 75)):
        yield from _yes_no(code, TIMES, name, label, "times", lambda b, part=part: T.at_least(b.goals, T.shares(b.share)[part]),
                           lambda a, inside=inside: _if(a.goals, lambda g: any(map(inside, g))))
    for n, nth in ((1, "first"), (2, "second"), (3, "third")):
        name = "When Will the First Goal Be Scored?" if n == 1 else f"When Will the Nth Goal Be Scored? ({nth} goal)"
        for q in (*T.INTERVALS, "none"):
            pick = f"Minute {q}" if q != "none" else "No goal" if n == 1 else f"No {nth} goal"
            yield Market(f"nth{n}-{q}", TIMES, name, pick, f"The {nth} goal in minute {q}" if q != "none" else pick, "times",
                         lambda b, n=n, q=q: T.nth_goal(b.goals, n, b.share)[q],
                         lambda a, n=n, q=q: _if(a.goals, lambda g: (T.interval(g[n - 1][0], g[n - 1][1]) if len(g) >= n else "none") == q))
    for q in T.INTERVALS:
        for n in (0, 1):
            name, label = "Over/Under Goals in Specific Time Intervals", f"{n}.5 goals in minutes {q}"
            p = lambda b, q=q, n=n: T.at_least(b.goals, T.shares(b.share)[q], n + 1)                                         # noqa: E731
            w = lambda a, q=q, n=n: _if(a.goals, lambda g: sum(T.interval(x[0], x[1]) == q for x in g) > n)                  # noqa: E731
            yield Market(f"in{q}-o{n}5", TIMES, name, f"{q}: Over {n}.5", f"Over {label}", "times", p, w)
            yield Market(f"in{q}-u{n}5", TIMES, name, f"{q}: Under {n}.5", f"Under {label}", "times", lambda b, p=p: 1 - p(b),
                         lambda a, w=w: None if (x := w(a)) is None else not x)
        for i, side in enumerate(SIDES):
            yield Market(f"in{q}-{side}", TIMES, "Team to Score in Specific Time Intervals", f"{q}: {{{side}}}", f"{{{side}}} to score in minutes {q}",
                         "times", lambda b, q=q, i=i: T.at_least(b.grid.sum(1 - i), T.shares(b.share)[q]),
                         lambda a, q=q, side=side: _if(a.goals, lambda g: any(x[2] == side and T.interval(x[0], x[1]) == q for x in g)))


# ---------------------------------------------------------------- corners, cards and shots
def _pair(what: str, half: int | None, rule):
    """(chance, won) of a rule on the numbers of the home and the away team."""
    def chance(b: Before) -> float:
        t = b.table(what, half)
        return float(t[_where(rule, t.shape[0])].sum())
    return chance, lambda a: _if(a.count(what, half), lambda n: rule(*n))


@lru_cache(maxsize=None)
def _where(rule, n: int) -> np.ndarray:
    h, a = np.indices((n, n))
    return np.asarray(rule(h, a), bool)


def _over_under(what: str, group: str, code: str, name: str, words: str, lines: Iterable[int], half: int | None, of, needs: str) -> Iterable[Market]:
    for n in lines:
        yield Market(f"{code}-o{n}5", group, name, f"Over {n}.5", f"Over {n}.5 {words}", needs, *_pair(what, half, lambda h, a, n=n: of(h, a) > n))
        yield Market(f"{code}-u{n}5", group, name, f"Under {n}.5", f"Under {n}.5 {words}", needs, *_pair(what, half, lambda h, a, n=n: of(h, a) <= n))


_BOTH, _TEAM = (lambda h, a: h + a), {"home": lambda h, a: h, "away": lambda h, a: a}


def _teams(what: str, group: str, code: str, name: str, words: str, lines, half: int | None, needs: str) -> Iterable[Market]:
    for side in SIDES:
        for m in _over_under(what, group, f"{code}-{side}", name.format(side=side.title()), words, lines, half, _TEAM[side], needs):
            yield Market(m.code, m.group, m.name, m.pick, f"{{{side}}} {m.label[0].lower()}{m.label[1:]}", m.needs, m.chance, m.won)


def _handicap(what: str, group: str, name: str, words: str, lines, needs: str) -> Iterable[Market]:
    for side, s in (("home", 1), ("away", -1)):
        for x in lines:
            yield Market(f"{what}-hc-{side}-{'m' if x < 0 else 'p'}{abs(x):g}", group, name, f"{side.title()} ({x:+g}): {{{side}}}", f"{{{side}}} {x:+g} {words}",
                         needs, *_pair(what, None, lambda h, a, s=s, x=x: s * (h - a) + x > 0))


def _first_last(what: str, group: str, thing: str, order, needs: str) -> Iterable[Market]:
    def chance(side: str):
        def p(b: Before) -> float:
            t = b.table(what)
            home = float((t * T.first_table(t.shape[0])).sum())
            return home if side == "home" else 1 - home - float(t[0, 0])
        return p
    for end, at in (("first", 0), ("last", -1)):
        for side in SIDES:
            yield Market(f"{what}-{end}-{side}", group, f"{end.title()} {thing.title()}", f"{{{side}}}", f"{{{side}}} to have the {end} {thing}", needs,
                         chance(side), lambda a, at=at, side=side: _if(order(a), lambda o: bool(o) and o[at] == side))


def _corners() -> Iterable[Market]:
    yield from _over_under("corners", CORNERS, "corners", "Total Match Corners Over/Under", "corners", range(6, 14), None, _BOTH, "corners")
    yield from _teams("corners", CORNERS, "corners", "{side} Team Corners Over/Under", "corners", range(2, 9), None, "corners")
    for i, half, short in ((1, "1st Half", "first half"), (2, "2nd Half", "second half")):
        yield from _over_under("corners", CORNERS, f"h{i}corners", f"{half} Total Corners Over/Under", f"corners in the {short}", range(2, 8), i, _BOTH, "corner_order")
        yield from _teams("corners", CORNERS, f"h{i}corners", f"{half} {{side}} Team Corners Over/Under", f"corners in the {short}", range(5), i, "corner_order")
    yield from _first_last("corners", CORNERS, "corner", lambda a: a.corners, "corner_order")
    for to in (3, 5, 7, 9):
        for i, side in enumerate(SIDES):
            def won(a: After, to=to, side=side) -> bool | None:
                if a.corners is None:
                    n = a.count("corners")                                  # nobody got there: known without the order
                    return False if n is not None and n[SIDES.index(side)] < to else None
                at = {s: [k for k, x in enumerate(a.corners) if x == s][to - 1:to] for s in SIDES}
                other = SIDES[1 - SIDES.index(side)]
                return bool(at[side]) and (not at[other] or at[side] < at[other])
            yield Market(f"race{to}-{side}", CORNERS, f"Race to {to} Corners", f"{{{side}}}", f"{{{side}}} first to {to} corners", "corner_order",
                         lambda b, to=to, i=i: float((b.table("corners") * C.race(to, b.table("corners").shape[0] - 1)[i]).sum()), won)
    yield from _handicap("corners", CORNERS, "Corner Handicap", "corners", (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5), "corners")
    for n in range(4, 16):
        yield Market(f"corners-{n}", CORNERS, "Exact Corner Count", f"{n}", f"Exactly {n} corners", "corners", *_pair("corners", None, lambda h, a, n=n: h + a == n))


def _cards() -> Iterable[Market]:
    count = "(a red card is 2)"
    yield from _over_under("yellow", CARDS, "yellow", "Total Yellow Cards Over/Under", "yellow cards", range(1, 8), None, _BOTH, "cards")
    yield from _over_under("red", CARDS, "red", "Total Red Cards Over/Under", "red cards", (0, 1), None, _BOTH, "cards")
    yield from _yes_no("redcard", CARDS, "Red Card in Match", "A red card in the match", "cards", *_pair("red", None, lambda h, a: h + a > 0))
    yield from _teams("bookings", CARDS, "cards", "{side} Team Cards", f"cards {count}", range(6), None, "cards")
    for i, half, short in ((1, "1st Half", "first half"), (2, "2nd Half", "second half")):
        yield from _over_under("bookings", CARDS, f"h{i}cards", f"{half} Cards", f"cards in the {short} {count}", range(6), i, _BOTH, "cards")
    yield from _first_last("bookings", CARDS, "card", lambda a: None if a.cards is None else [c[2] for c in a.cards], "cards")
    yield from _handicap("bookings", CARDS, "Card Handicap", f"cards {count}", (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5), "cards")
    yield from _yes_no("both-cards", CARDS, "Both Teams to Receive Cards", "Both teams to get a card", "cards", *_pair("bookings", None, lambda h, a: (h > 0) & (a > 0)))


def _shots() -> Iterable[Market]:
    yield from _over_under("shots", SHOTS, "shots", "Total Shots Over/Under", "shots", range(16, 34), None, _BOTH, "shots")
    yield from _teams("shots", SHOTS, "shots", "{side} Team Shots", "shots", range(5, 21), None, "shots")
    yield from _over_under("sot", SHOTS, "sot", "Total Shots on Target", "shots on target", range(4, 14), None, _BOTH, "sot")
    yield from _teams("sot", SHOTS, "sot", "{side} Team Shots on Target", "shots on target", range(1, 9), None, "sot")


def _special() -> Iterable[Market]:
    yield from _yes_no("owngoal", SPECIAL, "Own Goal", "An own goal", "times", lambda b: 1 - float(b.goals @ (1 - T.OWN) ** np.arange(len(b.goals))),
                       lambda a: _if(a.goals, lambda g: any(x[3] == "GO" for x in g)))
    for i, (code, name, label) in enumerate((("penalty", "Penalty Awarded", "A penalty in the match"), ("penalty-goal", "Penalty Scored", "A goal from a penalty"))):
        yield from _yes_no(code, SPECIAL, name, label, "penalties", lambda b, i=i: 1 - float(np.exp(-b.numbers["penalties"][i])),
                           lambda a, i=i: _if(a.penalties, lambda n: n[i] > 0))


# ---------------------------------------------------------------- players
@dataclass(frozen=True)
class Player:
    """A kind of player pick. ``chance`` takes the match and the player's expected numbers in it, ``won`` the finished match and the player's row of
    ``match_facts``, which is only asked for if the player played."""
    kind: str
    group: str
    name: str
    pick: str                            # {player} is filled with the name
    label: str
    needs: str
    chance: Callable[[Before, dict], float]
    won: Callable[[After, list], bool | None]
    starts: bool = False                 # SportyBet Ghana's rules: the pick is void if the player only came on later, not only if they never played


def _at_least(kind: str, name: str, what: str, words: str, upto: Iterable[int], needs: str, group: str = PLAYERS) -> Iterable[Player]:
    for n in upto:
        yield Player(f"{kind}{n}", group, name, f"{{player}}: {n} or more", f"{{player}} {n}+ {words}", needs,
                     lambda b, m, n=n: float(M.count_tail(m[what], M.SIZE[what], n)),
                     lambda a, p, n=n: None if p[A.DID[what]] is None else M.did(p, what) >= n, kind in ("shots", "sot", "assist"))


def _his(a: After, p: list) -> list | None:
    """The player's goals without own goals, when the events have as many as the player's own numbers."""
    if a.goals is None:
        return None
    g = [x for x in a.goals if x[3] != "GO" and x[4][:1] == [p[0]]]
    return g if len(g) == p[A.DID["goals"]] else None


def _part(m: dict, share: float) -> float:
    """P(the player scores in a part of the match with this share of the player's goals)."""
    return float(M.count_tail(m["goals"] * share, M.SIZE["goals"], 1))


def _his_feet(a: After, p: list) -> list | None:
    """The same, when the commentary says how every goal of the match was scored."""
    return _his(a, p) if a.goals is not None and all(x[5] or x[3] == "GO" for x in a.goals) else None


def _his_shots(a: After, p: list) -> dict[int, int] | None:
    """{half: shots on target of the player}, when the commentary has as many as the player's own numbers."""
    if a.corners is None:                                        # no complete commentary
        return None
    at = [x[1] for x in a.facts["shot"] if x[2] == p[2] and x[3] == p[1] and x[4]
          and ("On Target" in x[4] or x[4].startswith(("Goal", "Penalty - S")))]
    return {1: at.count(1), 2: at.count(2)} if len(at) == p[A.DID["sot"]] else None


def _first_scorer(b: Before, m: dict, end: str) -> float:
    home = float((b.grid * T.first_table(b.grid.shape[0])).sum())
    side = home if m["side"] == "home" else 1 - home - float(b.grid[0, 0])
    team = float(b.grid.sum(1 if m["side"] == "home" else 0) @ np.arange(b.grid.shape[0]))
    return min(side * m["goals"] / team * M.FACTOR[end], 0.99)


def _players() -> Iterable[Player]:
    def by(rule):
        return lambda a, p: _if(_his(a, p), rule)
    yield Player("goal", PLAYERS, "Anytime Goalscorer", "{player}", "{player} to score", "times", lambda b, m: _part(m, 1.0),
                 lambda a, p: None if p[A.DID["goals"]] is None else p[A.DID["goals"]] > 0)
    for end, name, at in (("first", "First Goalscorer", 0), ("last", "Last Goalscorer", -1)):
        yield Player(f"goal-{end}", PLAYERS, name, "{player}", f"{{player}} to score {end}", "times", lambda b, m, end=end: _first_scorer(b, m, end),
                     lambda a, p, at=at: _if(a.goals, lambda g: bool(g) and g[at][3] != "GO" and g[at][4][:1] == [p[0]]))
    for h, half in ((1, "1st Half"), (2, "2nd Half")):
        yield Player(f"goal-h{h}", PLAYERS, f"Player to Score in {half}", "{player}", f"{{player}} to score in the {'first' if h == 1 else 'second'} half", "times",
                     lambda b, m, h=h: _part(m, M.FACTOR[f"h{h}"]), by(lambda g, h=h: any(x[1] == h for x in g)))
    yield Player("goal-both", PLAYERS, "Player to Score in Both Halves", "{player}", "{player} to score in both halves", "times",
                 lambda b, m: _part(m, M.FACTOR["h1"]) * _part(m, M.FACTOR["h2"]) * M.FACTOR["both"], by(lambda g: {x[1] for x in g} == {1, 2}))
    yield Player("goal-10", PLAYERS, "Player to Score in First 10 Minutes", "{player}", "{player} to score in the first 10 minutes", "times",
                 lambda b, m: _part(m, M.FACTOR["ten"]), by(lambda g: any(x[1] == 1 and x[0] <= 10 for x in g)))
    yield Player("goal-or-assist", PLAYERS, "Player to Score or Assist", "{player}", "{player} to score or assist", "players",
                 lambda b, m: 1 - float(np.exp(-(m["goals"] + m["assists"]) * M.FACTOR["or"])), lambda a, p: M.did(p, "goals") + M.did(p, "assists") > 0)
    yield Player("goal-and-assist", PLAYERS, "Player to Score and Assist", "{player}", "{player} to score and assist", "players",
                 lambda b, m: min(_part(m, 1.0) * float(M.count_tail(m["assists"], M.SIZE["assists"], 1)) * M.FACTOR["and"], 0.99),
                 lambda a, p: M.did(p, "goals") > 0 and M.did(p, "assists") > 0)
    yield from _at_least("assist", "Player Assists", "assists", "assists", (1,), "players")
    for foot, mark, name, words in (("header", "h", "Player to Score a Header", "to score a header"), ("right", "r", "Player to Score with Right Foot", "to score with the right foot"),
                                    ("left", "l", "Player to Score with Left Foot", "to score with the left foot")):
        yield Player(f"goal-{foot}", PLAYERS, name, "{player}", f"{{player}} {words}", "feet", lambda b, m, foot=foot: _part(m, m[foot] * M.FACTOR[foot]),
                     lambda a, p, mark=mark: _if(_his_feet(a, p), lambda g: any(x[5] == mark for x in g)))
    yield Player("goal-freekick", PLAYERS, "Player to Score a Free Kick", "{player}", "{player} to score from a free kick", "times",
                 lambda b, m: _part(m, M.FACTOR["freekick"]), by(lambda g: any(x[3] == "GF" for x in g)))
    yield from _at_least("shots", "Player Shots", "shots", "shots", (1, 2, 3, 4), "players", SHOTS)
    yield from _at_least("sot", "Player Shots on Target", "sot", "shots on target", (1, 2, 3), "players", SHOTS)
    for h, half in ((1, "1st Half"), (2, "2nd Half")):
        yield Player(f"sot-h{h}", SHOTS, f"Player Shots on Target in {half}", "{player}: 1 or more", f"{{player}} 1+ shots on target in the {'first' if h == 1 else 'second'} half",
                     "corner_order", lambda b, m, h=h: float(M.count_tail(m["sot"] * M.FACTOR[f"sot{h}"], M.SIZE["sot"], 1)), lambda a, p, h=h: _if(_his_shots(a, p), lambda n: n[h] > 0), True)
    yield Player("sot-each", SHOTS, "Player Shots on Target Each Half", "{player}: 1 or more", "{player} 1+ shots on target in each half", "corner_order",
                 lambda b, m: min(1.0, float(np.prod([M.count_tail(m["sot"] * M.FACTOR[f"sot{h}"], M.SIZE["sot"], 1) for h in (1, 2)])) * M.FACTOR["each"]),
                 lambda a, p: _if(_his_shots(a, p), lambda n: n[1] > 0 and n[2] > 0), True)
    yield from _at_least("fouls", "Player Fouls", "fouls", "fouls", (1, 2, 3), "players")
    yield from _at_least("offsides", "Player Offsides", "offsides", "offsides", (1, 2), "offsides")
    yield from _at_least("saves", "Player Saves", "saves", "saves", range(1, 7), "players")
    yield Player("card", CARDS, "Player to Be Carded", "{player}", "{player} to get a card", "cards", lambda b, m: float(M.count_tail(m["card"], M.SIZE["card"], 1)),
                 lambda a, p: M.did(p, "card") > 0, True)
    yield Player("card-first", CARDS, "First Player Booked", "{player}", "{player} to be the first player booked", "cards", _first_booked,
                 lambda a, p: _if(a.cards, lambda c: bool(c) and c[0][3] == p[0]))


def _first_booked(b: Before, m: dict) -> float:
    """The player gets a card, and none of the other cards comes before it."""
    others = max(sum(b.numbers["yellow"]) + sum(b.numbers["red"]) - m["card"], 0.1)
    return float(M.count_tail(m["card"], M.SIZE["card"], 1) * (1 - np.exp(-others)) / others * M.FACTOR["booked"])


ALL: tuple[Market, ...] = tuple(m for make in (_times, _corners, _cards, _shots, _special) for m in make())
_EVERY: dict[str, Market] = {m.code: m for m in ALL}
# These did not pass the test on past matches (docs/audit/13_FOOTBALL_STATS.md), so the app does not offer them. The last one was never likely
# enough to be tested.
FAILED: tuple[str, ...] = ("nth3-none", "in61-75-o05", "in61-75-u05", "h1corners-home-o25", "h1corners-home-u25", "h1corners-away-o15",
                           "h1corners-away-u15", "h2corners-o55", "h2corners-u55", "h2corners-o65", "h2corners-u65", "h2corners-home-o45",
                           "h2corners-home-u45", "race7-home", "h1cards-o55", "h1cards-u55", "nth3-1-15")
MARKETS: dict[str, Market] = {c: m for c, m in _EVERY.items() if c not in FAILED}
EVERY_PLAYER: dict[str, Player] = {p.kind: p for p in _players()}
FAILED_PLAYER: tuple[str, ...] = ("goal-freekick",)             # under 2% for every player, so it was never tested
PLAYER_MARKETS: dict[str, Player] = {k: p for k, p in EVERY_PLAYER.items() if k not in FAILED_PLAYER}
_CODE = re.compile(r"player-([a-z0-9-]+)_(\d+)_([A-Za-z0-9._-]+)")
_PLAIN = str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ð": "d", "Ð": "D", "ı": "i", "ß": "ss", "æ": "ae", "Æ": "Ae", "œ": "oe", "þ": "th",
                        "Þ": "Th", "'": "--", "’": "--", " ": "_"})


def player_code(kind: str, i: str, name: str) -> str:
    """The code of a player pick. It carries the player's name, so that a saved pick can always say who it is about; in plain letters, which are
    the only ones that a picked leg keeps on the phone."""
    plain = unicodedata.normalize("NFKD", name.translate(_PLAIN)).encode("ascii", "ignore").decode()
    return f"player-{kind}_{i}_{re.sub(r'[^A-Za-z0-9._-]', '', plain) or 'Unknown'}"


def parse(side) -> tuple[Player, str, str] | None:
    """(kind of pick, player id, name) of a player pick's code."""
    m = _CODE.fullmatch(side) if isinstance(side, str) else None
    return (EVERY_PLAYER[m[1]], m[2], m[3].replace("--", "'").replace("_", " ")) if m and m[1] in EVERY_PLAYER else None


def known(side) -> bool:
    """Whether this is one of the markets of this module."""
    return isinstance(side, str) and (side in _EVERY or parse(side) is not None)


def of(side: str) -> Market | Player:
    return _EVERY[side] if side in _EVERY else parse(side)[0]


def has(numbers: dict, needs: str) -> bool:
    """Whether the stored numbers of a match have what a market needs. A list says for which leagues the results can be checked later."""
    return needs in (numbers.get("checked") or ())


def offers(b: Before, every: bool = False) -> dict[str, tuple[str, float]]:
    """{code: (label, chance)} of every market that this match has. Without the ones that are as good as certain or as good as impossible.
    ``every``: with those that failed the test."""
    out = {}
    for m in (_EVERY if every else MARKETS).values():
        if has(b.numbers, m.needs) and (b.grid is not None or m.needs != "times"):
            out[m.code] = m.label, m.chance(b)
    for x in b.numbers.get("players") or []:
        for k in (EVERY_PLAYER if every else PLAYER_MARKETS).values():
            if not has(b.numbers, k.needs) or (b.grid is None and k.needs == "times") or (x["pos"] == "G") != k.kind.startswith("saves"):
                continue
            out[player_code(k.kind, x["id"], x["name"])] = k.label.replace("{player}", x["name"]), k.chance(b, x)
    return {c: (label, p) for c, (label, p) in out.items() if FAR <= p <= 1 - FAR}


def result(side: str, home, away, facts: dict | None) -> str:
    """"won", "lost", "void" or "pending" while the match's own numbers are missing. A player who never played is void, and one who came on
    later is where SportyBet Ghana's rules say so: for shots, shots on target, assists and cards. The first scorer is also void if they came on
    after the first goal. The numbers don't say when that was, so the app leaves such a pick open unless the player scored it."""
    a = After(facts, home, away)
    if side in _EVERY:
        won = _EVERY[side].won(a)
    else:
        kind, i, _ = parse(side)
        if not a.players:
            return "pending"
        p = a.players.get(i)
        if p is None or (kind.starts and not p[3]):
            return "void"
        won = kind.won(a, p)
        if kind.kind == "goal-first" and not p[3] and won is False and a.goals:
            return "pending"
    return "pending" if won is None else "won" if won else "lost"


def describe(side: str, home: str, away: str) -> tuple[str, str]:
    """(market to find, outcome to pick) of a pick in plain words."""
    m = of(side)
    pick = m.pick.replace("{home}", home).replace("{away}", away)
    return (m.name, pick) if side in _EVERY else (m.name, pick.replace("{player}", parse(side)[2]))
