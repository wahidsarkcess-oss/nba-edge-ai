"""Settlement and money. Every result is one of: 1.0 win, 0.0 loss, 0.5 stake back (push or void), NaN not playable or unknown.

Definitions follow the basketball help page of football.com/gh (read 27 Dec 2026), the sister site of SportyBet: a market counts regular time
only unless its name says "incl. overtime"; "draw no bet" voids on a tie; a player market voids if the player does not take part.
That page does not say what happens when a total or handicap lands exactly on a whole line; the usual rule, stake back, is used.
"""
from __future__ import annotations

import numpy as np

WIN, LOSS, BACK = 1.0, 0.0, 0.5
ASSUMED = 1 + 100 / 110          # -110, the usual US price of a main line. Used only where a line has no stored price, and always said so


def _known(*xs):
    k = True
    for x in xs:
        k = k & ~np.isnan(np.asarray(x, float))
    return k


def _sign(d, known):
    return np.where(known, np.where(d > 0, WIN, np.where(d < 0, LOSS, BACK)), np.nan)


def handicap(own, other, line):
    """A side with its own handicap: own + line against the other side."""
    own, other, line = (np.asarray(x, float) for x in (own, other, line))
    return _sign(own + line - other, _known(own, other, line))


def total(points, line, over: bool):
    points, line = np.asarray(points, float), np.asarray(line, float)
    return _sign((points - line) if over else (line - points), _known(points, line))


def two_way(own, other):
    """Winner with a tie impossible (incl. overtime) or void (draw no bet)."""
    return handicap(own, other, np.zeros(np.shape(own)))


def three_way(home, away, pick: str):
    """1X2 of a period: pick is 'home', 'draw' or 'away'. A draw loses for both teams."""
    h, a = np.asarray(home, float), np.asarray(away, float)
    hit = {"home": h > a, "draw": h == a, "away": h < a}[pick]
    return np.where(_known(h, a), hit.astype(float), np.nan)


def yes(event, *known):
    return np.where(_known(*known), np.asarray(event, float), np.nan)


def odd(points):
    p = np.asarray(points, float)
    return np.where(_known(p), p % 2, np.nan)


def profit(result, odds):
    """Units won on a stake of one: odds - 1, 0 or -1. NaN without a result or a price above 1."""
    r, o = np.broadcast_arrays(np.asarray(result, float), np.asarray(odds, float))
    p = np.where(r == WIN, o - 1, np.where(r == BACK, 0.0, -1.0))
    return np.where(np.isnan(r) | np.isnan(o) | (o <= 1), np.nan, p)


def fair(a, b):
    """Chance of the first of two outcomes with the margin taken out in proportion."""
    a, b = 1 / np.asarray(a, float), 1 / np.asarray(b, float)
    return a / (a + b)


def margin(*odds):
    """The bookmaker's margin of a full market: 0.05 means that the prices add up to 105%."""
    return sum(1 / np.asarray(o, float) for o in odds) - 1


def half_line(x):
    """The x.5 line around an expected number. It is above and below the number equally often, so it has no lean of its own."""
    return np.floor(np.asarray(x, float)) + 0.5
