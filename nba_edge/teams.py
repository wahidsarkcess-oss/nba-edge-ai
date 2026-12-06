"""NBA team names from nba_api's bundled (offline) team list: tricode -> full name."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _names() -> dict[str, str]:
    try:
        from nba_api.stats.static import teams
        return {t["abbreviation"]: t["full_name"] for t in teams.get_teams()}
    except Exception:  # noqa: BLE001 - names are cosmetic; fall back to the code
        return {}


def full_name(code) -> str:
    """'GSW' -> 'Golden State Warriors' (unknown codes are returned unchanged)."""
    return _names().get(str(code), str(code))


def matchup(away, home, sep: str = " @ ") -> str:
    """'Golden State Warriors @ Memphis Grizzlies'."""
    return f"{full_name(away)}{sep}{full_name(home)}"
