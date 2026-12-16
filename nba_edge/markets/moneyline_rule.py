"""The moneyline rule: a winner bet is shown only when a bookmaker's PRICE beats the market's fair price.

Why (review of the 135 priced moneyline picks, Nov 15 - Dec 15 2026): the old engine picked the model's winner in
every game at whatever price was on offer. It went 78-57 (57.8 %) at average odds of 1.53, which needs 67.7 % to break
even: -21 units, ROI -15.6 % (95 % range -28 % to -3 %). The bookmakers' no-vig chances were more accurate than the
model's (Brier 0.233 vs 0.246), the picks lost about 4.9 % to the closing price, and the larger the model's
disagreement with the market the worse it did (10+ points: 3-14). Rules that leaned on the model's edge (blends,
thresholds, caps, favourites or underdogs only) were tuned on the first half of those games and tested on the second
half: none held up. So the model's chance alone never makes a moneyline bet.

What did not lose on those games: a price at one bookmaker that beats the fair chance of the market as a whole (the
median no-vig chance of at least ``MIN_BOOKS`` bookmakers, or Pinnacle's no-vig chance when known) by at least
``min_value()`` - 15 such bets went 7-8 for +6.6 units. That is far too few to prove anything, which is why these
bets are tracked in their own record ("ml_value" in the Performance Ledger). A price more than ``max_value()``
above fair is treated as a stale or wrong quote, not a bet.

Settings (environment):
  NBA_EDGE_ML_MIN_VALUE   smallest margin over the fair price to call a price value (default 0.02 = 2 %)
  NBA_EDGE_ML_MAX_VALUE   above this the quote is treated as stale (default 0.10 = 10 %, 0 = no cap)
"""

from __future__ import annotations

import os
from statistics import median

MIN_BOOKS = 3
SIDES = ("home", "away")


def _env(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.environ.get(name, "") or default))
    except ValueError:
        return default


def min_value() -> float:
    return _env("NBA_EDGE_ML_MIN_VALUE", 0.02)


def max_value() -> float:
    return _env("NBA_EDGE_ML_MAX_VALUE", 0.10)


def no_vig_home(home_odds: float, away_odds: float) -> float | None:
    try:
        h, a = 1 / float(home_odds), 1 / float(away_odds)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not (float(home_odds) > 1 and float(away_odds) > 1):
        return None
    return h / (h + a)


def fair_home(books: dict[str, tuple[float, float]], pinnacle: tuple[float, float] | None = None) -> dict:
    """The market's fair chance of a home win: Pinnacle's no-vig chance when given, else the median no-vig chance of
    at least ``MIN_BOOKS`` bookmakers. ``books`` = {bookmaker: (home_odds, away_odds)}."""
    if pinnacle is not None:
        p = no_vig_home(*pinnacle)
        if p is not None:
            return {"fair_home": p, "fair_source": "Pinnacle"}
    nv = [p for p in (no_vig_home(h, a) for h, a in books.values()) if p is not None]
    if len(nv) < MIN_BOOKS:
        return {"fair_home": None, "fair_source": None}
    return {"fair_home": float(median(nv)), "fair_source": f"{len(nv)} bookmakers"}


def assess(books: dict[str, tuple[float, float]], pinnacle: tuple[float, float] | None = None,
           exclude=("pinnacle",)) -> dict | None:
    """The best price per side compared with the fair price, and whether it is a bet under the rule.

    Returns {side, bookmaker, odds, other_odds, fair, value, is_value, fair_source, books} for the side whose best
    price is furthest above fair (None when the fair price cannot be set). ``value`` = odds x fair chance - 1."""
    f = fair_home(books, pinnacle)
    if f["fair_home"] is None:
        return None
    lo, hi = min_value(), max_value()
    best = None
    for side in SIDES:
        fair = f["fair_home"] if side == "home" else 1 - f["fair_home"]
        cands = [(float(o[0] if side == "home" else o[1]), b, float(o[1] if side == "home" else o[0]))
                 for b, o in books.items() if b.lower() not in exclude and no_vig_home(*o) is not None]
        if not cands:
            continue
        odds, book, other = max(cands, key=lambda x: (x[0], x[1]))
        value = odds * fair - 1
        cand = {"side": side, "bookmaker": book, "odds": odds, "other_odds": other, "fair": fair, "value": value,
                "is_value": value >= lo and (hi <= 0 or value <= hi), "fair_source": f["fair_source"],
                "books": len(books)}
        if best is None or value > best["value"]:
            best = cand
    return best
