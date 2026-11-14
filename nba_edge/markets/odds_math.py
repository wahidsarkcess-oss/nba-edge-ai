"""Decimal-odds arithmetic and market completeness.

implied probability   p_i = 1 / decimal_odds_i
overround (2-way)     O   = sum(p_i)              (> 1 means the bookmaker's margin)
no-vig probability    q_i = p_i / O               (only when every required selection is present)
"""

from __future__ import annotations

import math

from nba_edge.markets.markets import MARKETS


class InvalidOdds(ValueError):
    pass


def parse_decimal_odds(value) -> float:
    try:
        x = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise InvalidOdds(f"not a number: {value!r}") from exc
    if not math.isfinite(x) or x <= 1.0:
        raise InvalidOdds(f"decimal odds must be > 1, got {value!r}")
    return x


def implied_probability(decimal_odds: float) -> float:
    p = 1.0 / parse_decimal_odds(decimal_odds)
    if not 0.0 < p < 1.0:  # pragma: no cover - guaranteed by odds > 1
        raise InvalidOdds(f"implied probability out of range: {p}")
    return p


def overround(odds: list[float]) -> float:
    return sum(implied_probability(o) for o in odds)


def market_summary(market_key: str, quotes: dict[str, dict]) -> dict:
    """Summarise one bookmaker market. ``quotes`` maps selection -> {"decimal_odds", "line"}.

    Returns implied probabilities for the selections present, and overround / no-vig probabilities
    only if the market is complete and consistent. Missing selections are never invented.
    """
    spec = MARKETS[market_key]
    required = spec["selections"]
    implied = {s: implied_probability(q["decimal_odds"]) for s, q in quotes.items() if s in required}
    missing = [s for s in required if s not in implied]
    out = {"market_key": market_key, "implied": implied, "missing": missing, "status": "complete",
           "overround": None, "no_vig": None, "line": None, "problem": None}
    if missing:
        out["status"] = "incomplete"
        out["problem"] = "missing selection(s): " + ", ".join(missing)
        return out
    lines = {s: quotes[s].get("line") for s in required}
    if spec["has_line"]:
        a, b = (lines[s] for s in required)
        if a is None or b is None:
            out.update(status="incomplete", problem="line missing")
            return out
        consistent = (a == -b) if spec["line_rule"] == "opposite" else (a == b)
        if not consistent:
            out.update(status="inconsistent", problem=f"lines do not pair up ({a} / {b})")
            return out
        out["line"] = lines[required[0]]
    total = sum(implied.values())
    out["overround"] = total
    out["no_vig"] = {s: p / total for s, p in implied.items()}
    return out
