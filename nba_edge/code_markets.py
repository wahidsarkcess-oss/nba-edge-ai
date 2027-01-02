"""Which of the other football markets (``more_football``) a booking code can have, and under which name.

The names are those of the provider's public list (GET /v1/markets, which needs no key; read 2026-12-30, 954 entries). A pick is here only if
an entry has the same meaning, the same part of the match and the same line. What a market means at SportyBet Ghana is on its own rules
page (How to play, Football; read 2026-12-30). Everything else is refused with its reason, never replaced by a similar market.

Nobody has seen the provider's answer for one of these yet. ``booking.workflow`` refuses an answer that names another market, line or
selection, so a wrong guess about a line can't become a wrong pick in a code."""

from __future__ import annotations

import os

from nba_edge import football_markets as G
from nba_edge import stats_markets as S

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
_F = "football:"
_SIDES = ("home", "away")
Name = tuple[str, str, str | None]               # the provider's market key, its outcome, the line


def _yes_no(code: str, against: str, key: str) -> dict[str, Name]:
    return {code: (key, "yes", None), against: (key, "no", None)}


def _lines(prefix: str, key: str, lines) -> dict[str, Name]:
    """Over and under of "x.5" lines, whose codes end in "o" or "u" and the line without its point."""
    return {f"{prefix}{word[0]}{n}5": (key, word, f"{n}.5") for n in lines for word in ("over", "under")}


def _names() -> dict[str, Name]:
    out = {f"dnb-{s}": (f"{_F}full:goals:draw_no_bet:any", s, None) for s in _SIDES}
    out |= {f"by{n}-{s}": (f"{_F}full:goals:winning_margin:any", f"{s}_{n}{'_plus' if n == 3 else ''}", None) for s in _SIDES for n in (1, 2, 3)}
    out |= {"nobtts": (f"{_F}full:goals:btts:any", "no", None)} | _yes_no("gg2", "nogg2", f"{_F}full:goals:btts:combo=gg_ng_2plus:any")
    out |= _lines("", f"{_F}full:goals:total:any", range(6))
    out |= {f"goals-{n}": (f"{_F}full:goals:exact:any", "6+" if n == 6 else str(n), None) for n in range(7)}
    for s in _SIDES:
        out |= _lines(f"team-{s}-", f"{_F}full:goals:team_total:{s}", range(3))
        out[f"clean-{s}"] = f"{_F}full:goals:clean_sheet:{s}", "yes", None
        out[f"either-{s}"] = f"{_F}full:goals:yes_no_prop:combo=win_either_half:{s}", "yes", None
        out[f"both-{s}"] = f"{_F}full:goals:yes_no_prop:combo=win_both_halves:{s}", "yes", None
        out |= {f"{s}-{word[0]}{n}5": (f"{_F}full:goals:combo:combo=result_3way+total:any", f"{s}_{word}", f"{n}.5")
                for word in ("over", "under") for n in (1, 2, 3)}
        out |= _lines(f"corners-{s}-", f"{_F}full:corners:team_total:{s}", range(20)) | _lines(f"h1corners-{s}-", f"{_F}h1:corners:team_total:{s}", range(10))
        out |= _lines(f"shots-{s}-", f"{_F}full:shots:team_total:{s}", range(40)) | _lines(f"sot-{s}-", f"{_F}full:shots_on_target:team_total:{s}", range(20))
        out[f"first-{s}"] = f"{_F}full:goals:next_goal:any", s, "1"          # "which team will score the Nth goal", and this is the first
        out[f"last-{s}"] = f"{_F}full:goals:last_event:any", s, None
        out[f"corners-last-{s}"] = f"{_F}full:corners:last_event:any", s, None
        out |= {f"race{n}-{s}": (f"{_F}full:corners:race:any", s, str(n)) for n in (3, 5, 7, 9)}
    for h in ("h1", "h2"):
        out |= {f"{h}-{x}": (f"{_F}{h}:goals:result_3way:any", x, None) for x in ("home", "draw", "away")}
        out |= _lines(h, f"{_F}{h}:goals:total:any", range(3)) | _yes_no(f"{h}gg", f"{h}ng", f"{_F}{h}:goals:btts:any")
    result = {"1": "1", "x": "X", "2": "2"}
    out |= {f"htft-{a}{b}": (f"{_F}full:goals:htft:any", f"{result[a]}/{result[b]}", None) for a in result for b in result}
    out |= {f"score-{h}-{a}": (f"{_F}full:goals:correct_score:any", f"{h}:{a}", None) for h in range(5) for a in range(5)}
    out |= {f"htscore-{h}-{a}": (f"{_F}h1:goals:correct_score:any", f"{h}:{a}", None) for h in range(3) for a in range(3)}
    out |= _yes_no("both-halves", "not-both-halves", f"{_F}both_halves:goals:yes_no_prop:any")
    out |= {"goal10": (f"{_F}first_10_minutes:goals:total:any", "over", "0.5"), "no-goal10": (f"{_F}first_10_minutes:goals:total:any", "under", "0.5")}
    out |= _lines("corners-", f"{_F}full:corners:total:any", range(30)) | _lines("h1corners-", f"{_F}h1:corners:total:any", range(20))
    out |= _lines("shots-", f"{_F}full:shots:total:any", range(60)) | _lines("sot-", f"{_F}full:shots_on_target:total:any", range(30))
    out |= _yes_no("redcard", "no-redcard", f"{_F}full:red_cards:yes_no_prop:any") | _yes_no("both-cards", "no-both-cards", f"{_F}full:cards:yes_no_prop:any")
    out |= _yes_no("owngoal", "no-owngoal", f"{_F}full:goals:yes_no_prop:combo=own_goal:any")
    out |= _yes_no("penalty", "no-penalty", f"{_F}full:goals:yes_no_prop:combo=penalty_awarded:any")
    out |= {f"neverdown-{s}": (f"{_F}full:goals:result_3way:any:never_down", s, None) for s in _SIDES}
    return {c: x for c, x in out.items() if c in G.MARKETS or c in S.MARKETS}


NAMES: dict[str, Name] = _names()

HANDICAP = "The booking service doesn't say how it writes a handicap, so the app could pick the wrong side of it."
COUNT = "The booking service has two card counts and doesn't say which one is SportyBet's."
MIXED = "The booking service's list doesn't have this combination by name."
PLAYER = "The booking service doesn't say how it names a player, so the app couldn't check that the code has the right one."
MISSING = "The booking service's list doesn't have this market."
EXACT = "The booking service has two names for an exact number of corners and doesn't say which one is right."
STREAK = "The booking service's names for goals in a row are not clear."


def checked_at_sportybet_only(side: str) -> bool:
    """Corners, shots, cards and what happens when: another bookmaker may count these in its own way. The goals of a match are the same everywhere."""
    return side in NAMES and S.known(side)


def why_not(side: str) -> str | None:
    """Why this pick can't be in a booking code. None if it can, or if it is not one of these markets."""
    if side in NAMES or not (G.known(side) or S.known(side)):
        return None
    if S.parse(side):
        return PLAYER
    name = side.partition("-")[0]
    if name in ("ah", "h1ah", "h2ah") or name.startswith("eh") or "-hc-" in side:
        return HANDICAP
    if name in ("cards", "h1cards"):
        return COUNT
    if name in ("1x", "x2", "12", "draw"):
        return MIXED
    if name == "corners" and side.rpartition("-")[2].isdigit():
        return EXACT
    return STREAK if name.startswith("run") or side.startswith("no-run") else MISSING


# ---------------------------------------------------------------- by the names of the user's own list (``football_coverage``)
_MAIN = "Match Winner", "Full Time Result", "1X2 (Home / Draw / Away)", "Double Chance (1X, X2, 12)"      # the picks that always had codes
_CALLED = {"Half Time Result": "1st Half 1X2", "Both Teams to Score (GG/NG)": "GG/NG", "Winning Team and Over/Under": "1X2 & Over/Under",
           "Double Chance and Over/Under": "Double Chance & Over/Under", "Double Chance and GG/NG": "Double Chance & GG/NG", "Next Goal": "First Goal",
           "No Goal": "Over/Under", "Player to Receive a Card": "Player to Be Carded", "Goal in Each Half": "Goal in Both Halves",
           "When Will the Nth Goal Be Scored?": "When Will the Nth Goal Be Scored? (second goal)", "Home Team Handicap": "Asian Handicap",
           "Away Team Handicap": "Asian Handicap", "Goals Handicap": "Asian Handicap", "Team to Score First": "First Goal",
           "Team to Score Last": "Last Goal"}


def _plain(name: str) -> str:
    return "".join(c for c in name.lower().replace("goals", "") if c.isalnum() or c == "+")


def of_market(name: str) -> tuple[str, str]:
    """("yes", "part" or "no", why not) for a market of the user's list: whether a booking code can have its picks."""
    if name in _MAIN:
        return "yes", ""
    name = _plain(_CALLED.get(name, name))
    codes = [c for c, m in (G.MARKETS | S.MARKETS).items() if _plain(m.name) == name]
    if not codes:
        return "no", PLAYER if any(_plain(p.name) == name for p in S.PLAYER_MARKETS.values()) else MISSING
    no = sorted({why for c in codes if (why := why_not(c))})
    return ("yes", "") if not no else ("no" if len(no) and not any(c in NAMES for c in codes) else "part", " ".join(no))
