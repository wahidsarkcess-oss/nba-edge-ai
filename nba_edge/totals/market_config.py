"""Configuration for reading bookmaker TOTAL markets (research use).

BOOKMAKERS is an explicit allowlist: canonical bookmaker name -> accepted aliases (compared case-insensitively,
after removing a trailing country code such as " (US)" that the NBA CDN feed appends). A snapshot whose bookmaker
is not listed is rejected as "unverified bookmaker" - it stays stored, it is just not used. Extend this list
deliberately; never add a name only to make data pass. Evidence is grouped by ``bookmaker_identity`` (provider +
region + canonical name), never by the canonical name alone.

Thresholds are plausibility bounds for genuine full-game NBA totals markets. They never use the model's
projection (that would be circular).
"""

from __future__ import annotations

import os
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

# decision-time freshness limit for totals evidence (minutes). Independent of the shared market settings; it can only
# be made stricter.
DECISION_MAX_AGE_DEFAULT = 60
DECISION_MAX_AGE_LIMIT = 60
TOTALS_DECISION_ENV = "NBA_EDGE_TOTALS_DECISION_MAX_AGE_MINUTES"
SHARED_DECISION_ENVS = "NBA_EDGE_DECISION_MAX_AGE_MINUTES / NBA_EDGE_ODDS_STALE_MINUTES"


class TotalsConfigError(ValueError):
    """An invalid totals-specific setting. Raised only by totals code; unrelated market features are unaffected."""


def _totals_setting() -> int:
    """NBA_EDGE_TOTALS_DECISION_MAX_AGE_MINUTES: ASCII digits only (surrounding spaces allowed), a whole number of
    minutes from 1 to 60; unset means the default 60. Anything else - empty or whitespace-only values, signs, decimals,
    exponents, non-ASCII digits (Arabic-Indic, full-width, superscript) - raises ``TotalsConfigError``."""
    raw = os.environ.get(TOTALS_DECISION_ENV)
    if raw is None:
        return DECISION_MAX_AGE_DEFAULT
    text = raw.strip(" \t\r\n")
    if not re.fullmatch(r"[0-9]+", text) or not 1 <= int(text) <= DECISION_MAX_AGE_LIMIT:
        raise TotalsConfigError(f"{TOTALS_DECISION_ENV}={raw!r} is invalid: use a whole number of minutes from 1 to "
                                f"{DECISION_MAX_AGE_LIMIT}; totals evidence is never evaluated with a weakened or "
                                "invalid freshness rule")
    return int(text)


def _shared_setting() -> tuple[int | None, str | None]:
    """The shared decision-age setting (NBA_EDGE_DECISION_MAX_AGE_MINUTES, else NBA_EDGE_ODDS_STALE_MINUTES) as
    (minutes, None) when it parses as a positive whole number, else (None, raw value)."""
    from nba_edge.markets import config as mcfg
    raw = os.environ.get("NBA_EDGE_DECISION_MAX_AGE_MINUTES", os.environ.get("NBA_EDGE_ODDS_STALE_MINUTES"))
    try:
        v = mcfg.decision_max_age_minutes()
    except ValueError:
        return None, raw
    return (v, None) if v > 0 else (None, raw)


def decision_limit() -> dict:
    """The effective totals decision-time limit and how it was derived.

    minutes = min(totals setting, shared setting when it is a positive whole number). A shared value longer than the
    totals setting is ignored for totals (it never disables or weakens totals evidence); a stricter shared value
    (e.g. 30 or 45) applies; an invalid shared value is ignored for totals. Only an invalid totals-specific setting
    raises (``TotalsConfigError``)."""
    totals = _totals_setting()
    shared, shared_raw = _shared_setting()
    out = {"minutes": totals, "totals_setting": totals, "shared_setting": shared, "source": "totals", "note": None}
    if shared is not None and shared < totals:
        out.update(minutes=shared, source="shared (stricter)",
                   note=f"Stricter shared decision-time limit applies: decision-time lines must be at most {shared} "
                        f"min old ({SHARED_DECISION_ENVS}; totals setting {totals} min).")
    elif shared is not None and shared > totals:
        out["note"] = (f"Shared decision-time setting of {shared} min ({SHARED_DECISION_ENVS}) is longer than the "
                       f"totals limit and is ignored for totals; decision-time lines must be at most {totals} min old.")
    elif shared is None and shared_raw is not None:
        out["note"] = (f"Shared decision-time setting {shared_raw!r} ({SHARED_DECISION_ENVS}) is not a positive whole "
                       f"number and is ignored for totals; decision-time lines must be at most {totals} min old.")
    if out["note"] is None and totals != DECISION_MAX_AGE_DEFAULT:
        out["note"] = (f"Non-default setting active: decision-time lines must be at most {totals} min old "
                       f"({TOTALS_DECISION_ENV}; default {DECISION_MAX_AGE_DEFAULT} min).")
    elif totals != DECISION_MAX_AGE_DEFAULT and out["source"] == "totals":
        out["note"] += f" Non-default {TOTALS_DECISION_ENV}={totals} (default {DECISION_MAX_AGE_DEFAULT})."
    return out


def decision_max_age_minutes() -> int:
    """Effective decision-time limit for totals evidence in minutes (1-60); see ``decision_limit``."""
    return decision_limit()["minutes"]


def decision_age_note() -> str | None:
    """A visible note when the totals limit is not the plain default or a shared setting was applied or ignored."""
    return decision_limit()["note"]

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


# ---------------------------------------------------------------- bookmaker identity (provider, region, bookmaker)
#
# The canonical NAME says which brand a quote claims to be from; it is NOT an identity. The same brand from a
# different source or region can quote different lines (e.g. Betway UK via an API vs Betway Ghana typed into a CSV,
# Unibet UK vs Unibet France), so evidence is grouped by IDENTITY = provider + region + canonical bookmaker:
#     key "<provider>:<region or ->:<canonical>"   e.g. "the_odds_api:uk:Unibet", "manual_csv:gh:Betway"
# Identity is derived on read from the stored snapshot's provider and bookmaker fields - stored rows are never
# rewritten. Region comes only from what the source states: a trailing country code "Name (GH)" (CSV, NBA CDN) or a
# documented regional suffix on a provider bookmaker key ("unibet_uk"); otherwise it is unknown ("-"), never guessed.

UNKNOWN_REGION = "-"
_REGION_SUFFIX = re.compile(r"_(uk|eu|us|us2|au|ca|fr|se|nl|de|it|es|dk|fi|ie|gh|ng|ke|za)$")
_REGION_SUFFIX_PROVIDERS = frozenset({"the_odds_api"})


def bookmaker_region(provider, name) -> str | None:
    if name is None:
        return None
    s = str(name).strip()
    m = re.search(r"\(([A-Za-z]{2,3})\)\s*$", s)
    if m:
        return m.group(1).lower()
    if str(provider) in _REGION_SUFFIX_PROVIDERS:
        m = _REGION_SUFFIX.search(s.lower())
        if m:
            return m.group(1)
    return None


def bookmaker_identity(provider, name) -> dict | None:
    """Identity of a stored bookmaker quote source, or None if the bookmaker is not on the allowlist."""
    canon = canonical_bookmaker(name)
    if canon is None or provider is None or str(provider).strip() == "":
        return None
    region = bookmaker_region(provider, name)
    prov = str(provider).strip()
    return {"key": f"{prov}:{region or UNKNOWN_REGION}:{canon}", "provider": prov, "region": region,
            "bookmaker_name": canon, "source_bookmaker": str(name)}


def reference_rank(identity_key: str) -> tuple:
    """Sort key for the reference tie-break: REFERENCE_ORDER of the canonical name, then the identity key."""
    canon = identity_key.rsplit(":", 1)[-1]
    order = REFERENCE_ORDER.index(canon) if canon in REFERENCE_ORDER else len(REFERENCE_ORDER)
    return (order, identity_key)
