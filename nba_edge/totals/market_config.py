"""Configuration for reading bookmaker TOTAL markets (research use).

BOOKMAKERS is an explicit allowlist: canonical bookmaker name -> accepted aliases (compared case-insensitively,
after removing a trailing country code such as " (US)" that the NBA CDN feed appends). A snapshot whose bookmaker
is not listed is rejected as "unverified bookmaker" - it stays stored, it is just not used. Extend this list
deliberately; never add a name only to make data pass.

Thresholds are plausibility bounds for genuine full-game NBA totals markets. They never use the model's
projection (that would be circular).
"""

from __future__ import annotations

import re

BOOKMAKERS: dict[str, tuple[str, ...]] = {
    "Pinnacle": ("pinnacle",),
    "DraftKings": ("draftkings",),
    "FanDuel": ("fanduel",),
    "BetMGM": ("betmgm",),
    "Caesars": ("caesars", "williamhill_us", "william hill us"),
    "bet365": ("bet365",),
    "Betway": ("betway",),
    "1xBet": ("1xbet", "onexbet"),
    "Betfair Sportsbook": ("betfair sportsbook", "betfair_sb_uk"),
    "William Hill": ("william hill", "williamhill"),
    "Unibet": ("unibet", "unibet_eu", "unibet_uk"),
    "bwin": ("bwin", "bwin.es"),
    "Novibet": ("novibet",),
    "Mozzartbet": ("mozzartbet", "mozzart"),
    "SportyBet": ("sportybet",),
}

# plausibility bounds
MIN_LINE, MAX_LINE = 150.0, 300.0        # NBA full-game totals
LINE_STEP = 0.5                          # totals are quoted in half points
MAX_DECIMAL_ODDS = 10.0                  # a two-way totals price above this is not credible
MIN_OVERROUND, MAX_OVERROUND = 1.0, 1.15  # sum of implied probabilities of over + under
CLOCK_SKEW_MINUTES = 5                   # a capture/observation later than now + this is an incorrect timestamp

# order used when one reference line is needed (e.g. later stages); the first listed bookmaker with a valid
# decision-time snapshot wins. Purely a tie-break rule - every valid bookmaker is still reported.
REFERENCE_ORDER: tuple[str, ...] = ("Pinnacle", "Betfair Sportsbook", "bet365", "DraftKings", "FanDuel", "BetMGM",
                                    "Caesars", "Unibet", "William Hill", "Betway", "1xBet", "bwin", "Novibet",
                                    "Mozzartbet", "SportyBet")

_ALIAS = {alias: canon for canon, aliases in BOOKMAKERS.items() for alias in (canon.lower(), *aliases)}
_COUNTRY = re.compile(r"\s*\([A-Za-z]{2,3}\)\s*$")


def canonical_bookmaker(name) -> str | None:
    """Canonical allowlisted name, or None if the bookmaker is not on the allowlist."""
    if name is None:
        return None
    key = _COUNTRY.sub("", str(name)).strip().lower()
    return _ALIAS.get(key)
