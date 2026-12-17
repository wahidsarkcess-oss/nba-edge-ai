"""Raw implied probability versus fair (margin-free) probability.

raw implied p_i = 1 / decimal_odds_i. Its sum over a complete market is the overround (> 1 = bookmaker margin).
Fair probability removes that margin, and needs EVERY selection of the market: with a selection missing the margin
cannot be measured, so no fair probability is given (never guessed).

Methods (all return probabilities that sum to 1):
  proportional  q_i = p_i / sum(p)                        (the app's standard "no-vig"; default)
  power         q_i = p_i ** k, k solved so sum(q) = 1    (puts more of the margin on long shots)
  additive      q_i = p_i - (sum(p) - 1) / n              (equal margin per selection; can fail for long shots)
"""

from __future__ import annotations

import math

METHODS = ("proportional", "power", "additive")


def implied(odds: float) -> float:
    o = float(odds)
    if not math.isfinite(o) or o <= 1.0:
        raise ValueError(f"decimal odds must be > 1, got {odds!r}")
    return 1.0 / o


def overround(odds: list[float]) -> float:
    return sum(implied(o) for o in odds)


def fair_probabilities(odds: list[float], method: str = "proportional") -> list[float]:
    """Fair probabilities for a COMPLETE market (all selections). Raises ValueError for bad input."""
    if len(odds) < 2:
        raise ValueError("a market needs at least two selections")
    p = [implied(o) for o in odds]
    s = sum(p)
    if method == "proportional":
        return [x / s for x in p]
    if method == "additive":
        q = [x - (s - 1.0) / len(p) for x in p]
        if min(q) <= 0:
            raise ValueError("additive margin removal gives a probability <= 0 for this market")
        return q
    if method == "power":
        lo, hi = 0.2, 5.0
        for _ in range(200):
            k = (lo + hi) / 2
            t = sum(x ** k for x in p)
            if abs(t - 1.0) < 1e-12:
                break
            lo, hi = (k, hi) if t > 1.0 else (lo, k)
        q = [x ** k for x in p]
        t = sum(q)
        return [x / t for x in q]
    raise ValueError(f"unknown method {method!r}; use one of {METHODS}")


def fair_odds(probability: float | None) -> float | None:
    if probability is None or not 0.0 < probability < 1.0:
        return None
    return 1.0 / probability


def market_fair(quotes: dict[str, float], required: tuple[str, ...], method: str = "proportional") -> dict:
    """``quotes`` maps selection -> decimal odds. Returns raw implied per selection present and, only when every
    ``required`` selection is there, the overround and fair probabilities."""
    raw = {s: implied(o) for s, o in quotes.items() if s in required and o is not None}
    missing = [s for s in required if s not in raw]
    out = {"raw": raw, "missing": missing, "overround": None, "fair": None, "complete": not missing}
    if missing:
        return out
    vals = fair_probabilities([quotes[s] for s in required], method)
    out["overround"] = sum(raw[s] for s in required)
    out["fair"] = dict(zip(required, vals, strict=True))
    return out
