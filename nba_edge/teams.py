"""NBA team names from nba_api's bundled (offline) team list: tricode -> full name."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _names() -> dict[str, str]:
    try:
        from nba_api.stats.static import teams
        return {t["abbreviation"]: t["full_name"] for t in teams.get_teams()}
    except Exception:  # noqa: BLE001 - names are cosmetic; fall back to the code
        return dict(NBA_TEAMS)


def full_name(code) -> str:
    """'GSW' -> 'Golden State Warriors' (unknown codes are returned unchanged)."""
    return _names().get(str(code), str(code))


def matchup(away, home, sep: str = " @ ") -> str:
    """'Golden State Warriors @ Memphis Grizzlies'."""
    return f"{full_name(away)}{sep}{full_name(home)}"


# ---------------------------------------------------------------- offline name -> tricode (no nba_api needed)

NBA_TEAMS: dict[str, str] = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets", "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons", "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "Los Angeles Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans",
    "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers",
    "PHX": "Phoenix Suns", "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}
# other spellings seen in feeds (the NBA injury report writes "LA Clippers")
_ALIASES = {"LA Clippers": "LAC", "LA Lakers": "LAL", "Philadelphia Sixers": "PHI", "Portland Trailblazers": "POR",
            "GS Warriors": "GSW", "NY Knicks": "NYK", "Okla City Thunder": "OKC"}
_ABBR_ALIASES = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS", "BRK": "BKN",
                 "PHO": "PHX", "CHO": "CHA", "NOR": "NOP"}


def _norm(s: str) -> str:
    return " ".join(str(s).replace(".", "").split()).lower()


_BY_NAME = {_norm(v): k for k, v in NBA_TEAMS.items()} | {_norm(k): v for k, v in _ALIASES.items()}
_BY_NICK = {_norm(v.rsplit(" ", 1)[-1]): k for k, v in NBA_TEAMS.items() if k not in ("POR",)} | {"trail blazers": "POR"}


def tricode_for(name=None, abbr=None) -> str | None:
    """'Los Angeles Lakers' / 'LA Clippers' / 'Lakers' / abbreviation 'GS' -> NBA tricode; None when unknown."""
    if abbr:
        a = str(abbr).strip().upper()
        a = _ABBR_ALIASES.get(a, a)
        if a in NBA_TEAMS:
            return a
    if not name:
        return None
    n = _norm(name)
    if n in _BY_NAME:
        return _BY_NAME[n]
    if n.upper() in NBA_TEAMS:
        return n.upper()
    for nick, code in _BY_NICK.items():          # 'Lakers', 'Golden State Warriors (NBA)'
        if n == nick or n.endswith(" " + nick) or f" {nick} " in f" {n} ":
            return code
    return None
