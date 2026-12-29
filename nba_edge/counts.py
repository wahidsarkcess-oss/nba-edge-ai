"""Chances for things that are counted in a football match, such as corners, cards and shots: how many each team gets, in what order, and
in which half. Numbers in, numbers out; ``nba_edge.stats_markets`` says which markets come from them.

The total of both teams is a negative binomial (more spread than a Poisson), and given the total the home team's part is a beta-binomial. Both
spreads are measured on past matches. Given how many each team gets, every order is equally likely, and each one falls in the first half with
one share."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from scipy.special import betaln, gammaln

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file


def negative_binomial(mean: float, size: float, n: int) -> np.ndarray:
    """P(0..n) with this mean and variance mean + mean^2 / size; the last one holds the rest. A huge size is a Poisson."""
    k = np.arange(n + 1)
    p = np.exp(gammaln(k + size) - gammaln(size) - gammaln(k + 1) + size * np.log(size / (size + mean)) + k * np.log(mean / (size + mean)))
    p[-1] += max(0.0, 1 - p.sum())
    return p / p.sum()


def joint(home: float, away: float, size: float, tie: float, even: float, n: int) -> np.ndarray:
    """P(home count = i, away count = j) for i + j <= n. ``size``: of the total's negative binomial. ``tie``: how firmly the split keeps to
    home / (home + away); a huge one makes it binomial. ``even`` above 0 draws it closer still: cards come to both teams more evenly than
    that, because one brings another."""
    total, share = negative_binomial(home + away, size, n), home / (home + away)
    a, b = share * tie, (1 - share) * tie
    out = np.zeros((n + 1, n + 1))
    for t in range(n + 1):
        h = np.arange(t + 1)
        p = np.exp(gammaln(t + 1) - gammaln(h + 1) - gammaln(t - h + 1) + betaln(h + a, t - h + b) - betaln(a, b) - even * (h - share * t) ** 2 / max(t, 1))
        out[h, t - h] = total[t] * p / p.sum()
    return out


@lru_cache(maxsize=64)
def race(to: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(home first to ``to``, away first to ``to``) for every (home, away) count up to ``n``, if every order is equally likely."""
    from math import comb
    home = np.zeros((n + 1, n + 1))
    for h in range(to, n + 1):
        for a in range(n + 1 - h):
            ways = sum(comb(to - 1 + j, j) * comb(h - to + a - j, a - j) for j in range(min(to - 1, a) + 1))
            home[h, a] = ways / comb(h + a, h)
    return home, home.T.copy()


def thin(p: np.ndarray, share: float, off: float = 0.0) -> np.ndarray:
    """The same table for the part that falls into a period with this ``share`` of them, each on its own. ``off``: matches differ in it, half of
    them have so much more and half so much less."""
    return (_thin(p, share - off) + _thin(p, share + off)) / 2 if off else _thin(p, share)


def _thin(p: np.ndarray, share: float) -> np.ndarray:
    n = p.shape[0] - 1
    k = np.arange(n + 1)
    t = np.zeros((n + 1, n + 1))                                    # [part, all]
    for m in k:
        i = np.arange(m + 1)
        t[i, m] = np.exp(gammaln(m + 1) - gammaln(i + 1) - gammaln(m - i + 1) + i * np.log(share) + (m - i) * np.log(1 - share))
    return t @ p @ t.T
