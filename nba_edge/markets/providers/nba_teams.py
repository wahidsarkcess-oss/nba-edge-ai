"""Explicit NBA team table for odds providers that identify teams by name.

``NBA_TEAMS`` (tricode -> NBA team id, official name) was checked on 2026-11-16 against the project's stored game
data (latest ``team_games`` row per team) and the fixture tricodes: 30 teams, 30 distinct ids.

``PROVIDER_TEAM_NAMES`` lists, per provider, the exact team names that resolve to a team. Names are compared after
trimming, collapsing whitespace and case-folding; anything else is UNKNOWN and is rejected - never fuzzy-matched or
guessed. Each alias is listed deliberately; add one only after seeing it in a genuine provider response.
"""

from __future__ import annotations

NBA_TEAMS: dict[str, tuple[int, str]] = {
    "ATL": (1610612737, "Atlanta Hawks"),
    "BOS": (1610612738, "Boston Celtics"),
    "BKN": (1610612751, "Brooklyn Nets"),
    "CHA": (1610612766, "Charlotte Hornets"),
    "CHI": (1610612741, "Chicago Bulls"),
    "CLE": (1610612739, "Cleveland Cavaliers"),
    "DAL": (1610612742, "Dallas Mavericks"),
    "DEN": (1610612743, "Denver Nuggets"),
    "DET": (1610612765, "Detroit Pistons"),
    "GSW": (1610612744, "Golden State Warriors"),
    "HOU": (1610612745, "Houston Rockets"),
    "IND": (1610612754, "Indiana Pacers"),
    "LAC": (1610612746, "LA Clippers"),
    "LAL": (1610612747, "Los Angeles Lakers"),
    "MEM": (1610612763, "Memphis Grizzlies"),
    "MIA": (1610612748, "Miami Heat"),
    "MIL": (1610612749, "Milwaukee Bucks"),
    "MIN": (1610612750, "Minnesota Timberwolves"),
    "NOP": (1610612740, "New Orleans Pelicans"),
    "NYK": (1610612752, "New York Knicks"),
    "OKC": (1610612760, "Oklahoma City Thunder"),
    "ORL": (1610612753, "Orlando Magic"),
    "PHI": (1610612755, "Philadelphia 76ers"),
    "PHX": (1610612756, "Phoenix Suns"),
    "POR": (1610612757, "Portland Trail Blazers"),
    "SAC": (1610612758, "Sacramento Kings"),
    "SAS": (1610612759, "San Antonio Spurs"),
    "TOR": (1610612761, "Toronto Raptors"),
    "UTA": (1610612762, "Utah Jazz"),
    "WAS": (1610612764, "Washington Wizards"),
}

# The Odds API: full team names. ASSUMPTION (confirm in E5c with a genuine response): names are the official full
# names; the Clippers may appear as "Los Angeles Clippers" (listed explicitly) as well as the official "LA Clippers".
_ODDS_API_EXTRA = {"Los Angeles Clippers": "LAC"}

PROVIDER_TEAM_NAMES: dict[str, dict[str, str]] = {
    "the_odds_api": {**{name: tri for tri, (_, name) in NBA_TEAMS.items()}, **_ODDS_API_EXTRA},
}


def _norm(name) -> str:
    return " ".join(str(name).split()).casefold()


_INDEX = {prov: {_norm(n): tri for n, tri in names.items()} for prov, names in PROVIDER_TEAM_NAMES.items()}


def resolve_team(provider: str, name) -> tuple[str, int] | None:
    """(tricode, NBA team id) for an exact provider team name, else None (unknown names are never guessed)."""
    if name is None or not isinstance(name, str) or not name.strip():
        return None
    tri = _INDEX.get(provider, {}).get(_norm(name))
    return (tri, NBA_TEAMS[tri][0]) if tri else None
