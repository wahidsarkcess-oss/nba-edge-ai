"""Market-data configuration (environment overrides)."""

from __future__ import annotations

import os


def stale_minutes() -> int:
    """Odds older than this are flagged stale (NBA_EDGE_ODDS_STALE_MINUTES, default 60)."""
    return int(os.environ.get("NBA_EDGE_ODDS_STALE_MINUTES", "60"))


def request_timeout() -> int:
    return int(os.environ.get("NBA_EDGE_ODDS_TIMEOUT", "30"))


def min_refresh_interval_seconds() -> int:
    """Rate limit: minimum seconds between two refreshes of the same provider (default 60)."""
    return int(os.environ.get("NBA_EDGE_ODDS_MIN_INTERVAL", "60"))


# a CSV/manual event without a game id matches a fixture only if its tipoff is within this window
COMMENCE_TOLERANCE_HOURS = 3.0


# ---------------------------------------------------------------- market intelligence (Phase 2)

def decision_max_age_minutes() -> int:
    """A decision-time snapshot older than this at prediction time is stale and not used
    (NBA_EDGE_DECISION_MAX_AGE_MINUTES, default = odds stale threshold)."""
    return int(os.environ.get("NBA_EDGE_DECISION_MAX_AGE_MINUTES", str(stale_minutes())))


def closing_max_gap_minutes() -> int:
    """The last pre-tipoff snapshot counts as the closing price only if captured within this many
    minutes before tipoff (NBA_EDGE_CLOSING_MAX_GAP_MINUTES, default 60)."""
    return int(os.environ.get("NBA_EDGE_CLOSING_MAX_GAP_MINUTES", "60"))


def disagreement_thresholds() -> tuple[float, float, float]:
    """Percentage-point boundaries small|moderate|large|very large (NBA_EDGE_DISAGREEMENT_PP, default '3,5,8')."""
    a, b, c = (float(x) for x in os.environ.get("NBA_EDGE_DISAGREEMENT_PP", "3,5,8").split(","))
    if not 0 < a < b < c:
        raise ValueError("NBA_EDGE_DISAGREEMENT_PP must be three increasing positive numbers, e.g. 3,5,8")
    return a, b, c


def min_backtest_sample() -> int:
    """Below this many valid comparisons, market-backtest results are flagged as anecdotal."""
    return int(os.environ.get("NBA_EDGE_MIN_MARKET_SAMPLE", "200"))
