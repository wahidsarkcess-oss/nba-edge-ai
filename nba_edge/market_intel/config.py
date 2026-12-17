"""Settings for the market intelligence layer (environment overrides). Values were fixed before any backtest."""

from __future__ import annotations

import os

from nba_edge.markets import config as mconfig


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def stale_minutes() -> int:
    """A price older than this (at the decision time, or now for upcoming games) is stale. Default: the app's
    decision-time window (NBA_EDGE_DECISION_MAX_AGE_MINUTES, 60)."""
    return mconfig.decision_max_age_minutes()


def min_calibration_rows() -> int:
    """Settled selections needed before a market's calibration can be judged (NBA_EDGE_MI_MIN_CAL_ROWS, 100)."""
    return int(_f("NBA_EDGE_MI_MIN_CAL_ROWS", 100))


def max_ece() -> float:
    """Largest expected calibration error accepted (NBA_EDGE_MI_MAX_ECE, 0.05 = 5 percentage points)."""
    return _f("NBA_EDGE_MI_MAX_ECE", 0.05)


def uncertainty_floor() -> float:
    """Smallest uncertainty assumed on any model probability (NBA_EDGE_MI_UNCERTAINTY_FLOOR, 0.02)."""
    return _f("NBA_EDGE_MI_UNCERTAINTY_FLOOR", 0.02)


def max_price_edge() -> float:
    """A price this far above the market's fair price (EV vs market fair > 10%) is treated as a stale or wrong quote
    (NBA_EDGE_MI_MAX_PRICE_EDGE, 0.10; the moneyline review found 10+ point disagreements went 3-14)."""
    return _f("NBA_EDGE_MI_MAX_PRICE_EDGE", 0.10)


def min_price_edge() -> float:
    """Smallest margin over the market's fair price for the "beats the market price" check (0.02)."""
    return _f("NBA_EDGE_MI_MIN_PRICE_EDGE", 0.02)


def require_market_evidence() -> bool:
    """Call a selection value only in a market where the model's probabilities have scored better (log loss) than the
    market's own fair prices on at least ``min_calibration_rows`` settled games (NBA_EDGE_MI_REQUIRE_MARKET_EVIDENCE,
    on). A quality gate: it can only withhold the "value" label, never add one."""
    return os.environ.get("NBA_EDGE_MI_REQUIRE_MARKET_EVIDENCE", "1").strip().lower() not in ("0", "false", "no", "off")


MIN_CONSENSUS_BOOKS = 3
