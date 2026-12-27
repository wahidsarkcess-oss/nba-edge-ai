"""One long slip or several short ones: the same picks and the same money, split in different ways. Only arithmetic with chances and odds
that are given; nothing is predicted, saved or sent.

A long slip pays most and wins least. Short slips win something more often, but one of them alone may bring back less than all of them
cost. So every way shows both: how likely it is that something comes back, and that more comes back than was staked.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
SINGLES = 20                            # so many slips at most in one way: the money that comes back is worked out for every outcome


@dataclass(frozen=True)
class Pick:
    name: str
    match_key: str
    sport: str
    side: str | None                    # as the pool writes it; None if the pool has no such pick
    prob: float
    odds: float | None = None


@dataclass(frozen=True)
class Unit:
    """What stays together: one pick, or all picks of one match."""
    name: str
    prob: float
    odds: float
    picks: int = 1


@dataclass(frozen=True)
class Way:
    slips: tuple[tuple[Unit, ...], ...]
    stake: float                        # on each slip
    something: float                    # the chance that at least one slip wins
    ahead: float                        # the chance that more comes back than was staked in all
    most: float                         # what comes back if every slip wins
    least: float                        # and if only one wins, the one that pays least
    back: float                         # what comes back on average, for every 1 staked

    @property
    def name(self) -> str:
        """"3 slips of 4 picks"."""
        n, sizes = len(self.slips), sorted({sum(u.picks for u in s) for s in self.slips})
        size = f"{sizes[0]}" if len(sizes) == 1 else f"{sizes[0]} {'to' if sizes[-1] - sizes[0] > 1 else 'or'} {sizes[-1]}"
        return f"{n} slip{'s' if n > 1 else ''} of {size} pick{'s' if size != '1' else ''}"


def chance(slip: Iterable[Unit]) -> float:
    """That every pick of this slip wins."""
    return math.prod(u.prob for u in slip)


def group(picks: Iterable[Pick], grid_fn: Callable | None = None) -> tuple[list[Unit], int, bool]:
    """(the picks as units, how many can't be used, whether every one has odds of its own). Picks of one match go through the score model
    (``accumulator.combine``); without a chance for them together they are left out. Missing odds are the fair ones."""
    from nba_edge import accumulator as A
    by_match: dict[str, list[Pick]] = {}
    for p in picks:
        same = by_match.setdefault(p.match_key, [])
        if p.side is None or p.side not in [x.side for x in same]:
            same.append(p)
    units, gone, real = [], 0, True
    for same in by_match.values():
        prob, odds = same[0].prob, same[0].odds
        if len(same) > 1:
            rows = pd.DataFrame([{"match_key": p.match_key, "match": p.name, "sport": p.sport, "side": p.side, "prob": p.prob,
                                  "price": None} for p in same])
            try:
                prob, odds = A.combine(rows, grid_fn)["prob"], None
            except ValueError:
                prob = 0
        if not prob > 0:
            gone += len(same)
            continue
        real = real and bool(odds)
        units.append(Unit(" + ".join(p.name for p in same), prob, odds or 1 / prob, len(same)))
    return units, gone, real


def deal(units: Iterable[Unit], n: int) -> tuple[tuple[Unit, ...], ...]:
    """The picks in ``n`` slips of about the same length and the same chance: dealt from the likeliest to the least likely, first to the
    last slip and then back."""
    slips: list[list[Unit]] = [[] for _ in range(n)]
    for i, u in enumerate(sorted(units, key=lambda u: -u.prob)):
        turn, at = divmod(i, n)
        slips[at if turn % 2 == 0 else n - 1 - at].append(u)
    return tuple(map(tuple, slips))


def _way(slips: Sequence[tuple[Unit, ...]], stake: float) -> Way:
    wins = [(chance(s), math.prod(u.odds for u in s)) for s in slips]
    n = len(wins)
    back, likely = np.zeros(1), np.ones(1)                 # every outcome: the odds of its winning slips added up, and its chance
    for p, odds in wins:
        back, likely = np.concatenate([back, back + odds]), np.concatenate([likely * (1 - p), likely * p])
    return Way(tuple(slips), stake / n, 1 - math.prod(1 - p for p, _ in wins), float(likely[back > n + 1e-9].sum()),
               sum(o for _, o in wins) * stake / n, min(o for _, o in wins) * stake / n, sum(p * o for p, o in wins) / n)


def ways(units: Iterable[Unit], stake: float) -> list[Way]:
    """One slip of all picks; two, three and four slips, as long as each has two picks or more; and every pick alone."""
    units = list(units)
    if len(units) < 2:
        return []
    counts = [1, *(n for n in (2, 3, 4) if len(units) // n >= 2), *([len(units)] if len(units) <= SINGLES else [])]
    return [_way(deal(units, n), stake) for n in dict.fromkeys(counts)]
