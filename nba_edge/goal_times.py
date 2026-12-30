"""Chances for when and in what order the goals of a football match fall, from the chance of every final score.

Every goal gets its minute on its own, from the shape measured on past matches (``SHAPE``), and which team scores next is as likely as the
goals left would have it: with a 2-1 the first goal is the home team's in two of three cases. ``share`` is the part of the goals that
falls in the first half."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
# how the goals of a half are spread over it: up to minute 10, 15 and 30 and the rest with stoppage time; then up to 60, 75 and the rest
SHAPE = {1: (0.181, 0.102, 0.312, 0.405), 2: (0.296, 0.283, 0.421)}
LATER = 0.039    # more of the goals fall in the first half than ``football_markets`` has it: with this added, a goal there is as likely as it was
OWN = 0.0296     # own goals per goal


def shares(share: float) -> dict[str, float]:
    """{period: part of all goals that falls into it}."""
    a, b = SHAPE[1], SHAPE[2]
    return {"0-10": share * a[0], "1-15": share * (a[0] + a[1]), "1-30": share * (a[0] + a[1] + a[2]), "16-30": share * a[2], "31-45": share * a[3],
            "46-60": (1 - share) * b[0], "61-75": (1 - share) * b[1], "76-90": (1 - share) * b[2]}


INTERVALS = ("1-15", "16-30", "31-45", "46-60", "61-75", "76-90")


def interval(minute: float, half: int) -> str:
    """The quarter hour of a goal, by the minute that is shown for it. Stoppage time belongs to the last quarter hour of its half."""
    if half == 1:
        return "1-15" if minute <= 15 else "16-30" if minute <= 30 else "31-45"
    return "46-60" if minute <= 60 else "61-75" if minute <= 75 else "76-90"


def totals(g: np.ndarray) -> np.ndarray:
    h, a = np.indices(g.shape)
    return np.bincount((h + a).ravel(), g.ravel())


def with_more(g: np.ndarray, level: float) -> np.ndarray:
    """The chances of the final scores with ``level`` times as many goals on average, and otherwise as near to these as can be."""
    if abs(level - 1) < 1e-6:
        return g
    h, a = np.indices(g.shape)
    n, want = h + a, level * float((g * (h + a)).sum())
    low, high = 0.5, 2.0
    for _ in range(40):
        mid = (low + high) / 2
        x = g * mid ** n
        low, high = (mid, high) if float((x * n).sum() / x.sum()) < want else (low, mid)
    return x / x.sum()


def at_least(goals: np.ndarray, q: float, n: int = 1) -> float:
    """P(n or more goals in a period), from P(0, 1, 2... goals) in the match and the period's part ``q`` of them. ``n`` is 1 or 2."""
    k = np.arange(len(goals))
    none = float(goals @ (1 - q) ** k)
    return 1 - none if n == 1 else 1 - none - float(goals @ (k * q * (1 - q) ** np.maximum(k - 1, 0)))


def nth_goal(goals: np.ndarray, n: int, share: float) -> dict[str, float]:
    """{quarter hour: P(the n-th goal falls into it)}, and "none"."""
    from math import comb
    s, out, before, done = shares(share), {}, 0.0, 0.0
    for name in INTERVALS:
        before += s[name]
        f = min(before, 1.0)
        now = sum(p * sum(comb(t, k) * f ** k * (1 - f) ** (t - k) for k in range(n, t + 1)) for t, p in enumerate(goals) if t >= n)
        out[name], done = now - done, now
    return out | {"none": 1 - done}


@lru_cache(maxsize=4)
def first_table(n: int) -> np.ndarray:
    """P(the first goal, or the last one, is the home team's) for every final score."""
    h, a = np.indices((n, n))
    return np.where(h + a > 0, h / np.maximum(h + a, 1), 0.0)


@lru_cache(maxsize=4)
def never_behind_table(n: int) -> np.ndarray:
    """P(the home team was never behind) for every final score that it won, if every order is equally likely (the ballot theorem), else 0.
    The transposed table is the away team's."""
    h, a = np.indices((n, n))
    return np.where(h > a, (h - a + 1) / (h + 1), 0.0)


def was_behind(order: list[str], side: str) -> bool:
    """Whether this side was behind at some point, from the goals in their order."""
    lead = 0
    for x in order:
        lead += 1 if x == side else -1
        if lead < 0:
            return True
    return False


@lru_cache(maxsize=8)
def streak_table(n: int, run: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P(the home team, the away team, one of them scores ``run`` goals in a row) for every final score, if every order is equally likely."""
    from math import comb
    none_h, none_a, none_any = (np.zeros((n, n)) for _ in range(3))
    for h in range(n):
        for a in range(n):
            for out, lim_h, lim_a in ((none_h, run - 1, 99), (none_a, 99, run - 1), (none_any, run - 1, run - 1)):
                out[h, a] = _orders(h, a, lim_h, lim_a) / comb(h + a, h)
    return 1 - none_h, 1 - none_a, 1 - none_any


@lru_cache(maxsize=None)
def _orders(h: int, a: int, lim_h: int, lim_a: int, last: str = "", run: int = 0) -> int:
    """Orders of h home and a away goals without a longer run than the limits."""
    if h == a == 0:
        return 1
    out = 0
    for side, left, lim in (("h", h, lim_h), ("a", a, lim_a)):
        now = run + 1 if last == side else 1
        if left and now <= lim:
            out += _orders(h - (side == "h"), a - (side == "a"), lim_h, lim_a, side, now)
    return out


def longest_runs(order: list[str]) -> dict[str, int]:
    """{"home": the longest run of home goals, "away": ...} of the goals in their order."""
    best, last, run = {"home": 0, "away": 0}, "", 0
    for side in order:
        run = run + 1 if side == last else 1
        last, best[side] = side, max(best[side], run)
    return best
