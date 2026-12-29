"""What happened in a finished football match besides the score: corners, cards, shots, the minute of every goal and what each player did.

It comes from the match summary of ESPN's free feed, which the app already asks for once per finished match to know the half-time score, so
nothing new is requested for it. ``small`` keeps the few numbers that the markets of ``stats_markets`` need. A number that ESPN does not
give stays unknown and is never taken for a zero.

    {"team": {"home": [corners, yellow cards, ...], "away": [...]},       in the order of TEAM
     "ev":   [[minute, half, kind, side, [player, second player], foot]],  goals, cards and missed penalties; kinds as in KINDS, foot r, l or h
     "corner": [[minute, half, side]],                                     only where ESPN has a live commentary
     "shot": [[minute, half, side, player's name, kind]],                  the same
     "pl":   [[id, name, side, started, position, goals, assists, ...]]}   everybody who played, in the order of PLAYER

A minute is the one that is shown for the event: 45 also for stoppage time of the first half, 90 for that of the second."""

from __future__ import annotations

import os
import re
import unicodedata

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
TEAM = ("wonCorners", "yellowCards", "redCards", "totalShots", "shotsOnTarget", "foulsCommitted", "offsides", "saves", "penaltyKickShots", "penaltyKickGoals")
PLAYER = ("totalGoals", "goalAssists", "totalShots", "shotsOnTarget", "foulsCommitted", "offsides", "saves", "yellowCards", "redCards", "ownGoals")
KINDS = {"Goal": "G", "Goal - Header": "GH", "Goal - Free-kick": "GF", "Goal - Volley": "GV", "Penalty - Scored": "GP", "Own Goal": "GO", "Yellow Card": "Y",
         "Red Card": "R", "Penalty - Saved": "PM", "Penalty - Missed": "PM", "Penalty - Hit Woodwork": "PM"}
_FOOT = re.compile(r"(right foot|left foot|header|headed)")
_MINUTE = re.compile(r"^\s*(\d+)")
_CORNER, _BY = re.compile(r"^Corner,\s*(.+?)\.\s"), re.compile(r"\(([^()]+)\)")


def _num(x) -> int | None:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def _minute(clock: dict | None, half: int | None) -> int | None:
    m = _MINUTE.match(str((clock or {}).get("displayValue") or ""))
    if not m:
        return None
    return min(int(m[1]), 45) if half == 1 else min(max(int(m[1]), 46), 90) if half == 2 else int(m[1])


def _words(name: str | None) -> set[str]:
    """The words of a team's name without accents: the commentary writes Atletico and Alaves where the feed has Atlético and Alavés."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", str(name or "").lower()) if not unicodedata.combining(c))
    return set(re.findall(r"\w{3,}", plain))


def _when(clock: dict | None, period: dict | None) -> list[int | None]:
    """[minute, half] of a line of the commentary. Older ones often leave the half out; the minute shows it: 45'+2' is in the first."""
    half, minute = _num((period or {}).get("number")), _minute(clock, None)
    if half is None and minute is not None:
        half = 1 if minute <= 45 else 2
    return [_minute(clock, half), half]


def small(d: dict) -> dict | None:
    """The facts of one match summary, or None if it doesn't say who played whom."""
    comp = ((d.get("header") or {}).get("competitions") or [{}])[0].get("competitors") or []
    side = {str((c.get("team") or {}).get("id")): c.get("homeAway") for c in comp}
    if set(side.values()) != {"home", "away"}:
        return None
    names = {n: c["homeAway"] for c in comp for k in ("displayName", "shortDisplayName", "name", "location") if (n := (c.get("team") or {}).get(k))}
    words = {s: set().union(*(_words(n) for n, x in names.items() if x == s)) for s in ("home", "away")}

    def whose(*said) -> str | None:                                         # the text first: older matches have the wrong team beside it
        for n in said:
            if n in names:
                return names[n]
        for n in said:
            hit = {s: len(_words(n) & (words[s] - words[o])) for s, o in (("home", "away"), ("away", "home"))}
            if hit["home"] != hit["away"]:
                return max(hit, key=hit.get)
        return None

    out = {"team": {}, "ev": [], "corner": [], "shot": [], "pl": []}
    for t in (d.get("boxscore") or {}).get("teams") or []:
        s = {x.get("name"): x.get("displayValue") for x in t.get("statistics") or []}
        if s and (where := side.get(str((t.get("team") or {}).get("id")))):
            out["team"][where] = [_num(s.get(k)) for k in TEAM]
    for e in d.get("keyEvents") or []:
        kind = KINDS.get((e.get("type") or {}).get("text"))
        if kind and not e.get("shootout"):
            foot, half = _FOOT.search(e.get("text") or ""), _num((e.get("period") or {}).get("number"))
            who = [str((p.get("athlete") or {}).get("id")) for p in e.get("participants") or []][:2]
            out["ev"].append([_minute(e.get("clock"), half), half, kind, side.get(str((e.get("team") or {}).get("id"))), who, foot[1][0] if foot else ""])
    for c in d.get("commentary") or []:
        text, p = c.get("text") or "", c.get("play") or {}
        at, team = _when(p.get("clock") or c.get("time"), p.get("period")), (p.get("team") or {}).get("displayName")
        if text.startswith("Corner,"):
            said = _CORNER.match(text)
            out["corner"].append([*at, whose(said[1] if said else None, team)])
        elif text.startswith(("Attempt", "Goal!", "Penalty saved", "Penalty missed")):
            who = ((p.get("participants") or [{}])[0].get("athlete") or {}).get("displayName")
            out["shot"].append([*at, whose(*_BY.findall(text)[:1], team), who, (p.get("type") or {}).get("text")])
    for r in d.get("rosters") or []:
        for p in r.get("roster") or []:
            s, a = {x.get("name"): x.get("value") for x in p.get("stats") or []}, p.get("athlete") or {}
            if (p.get("starter") or p.get("subbedIn")) and a.get("id") is not None:
                out["pl"].append([str(a["id"]), a.get("displayName"), r.get("homeAway"), int(bool(p.get("starter"))),
                                  (p.get("position") or {}).get("abbreviation"), *[_num(s.get(k)) for k in PLAYER]])
    return out


# ---------------------------------------------------------------- reading them
SIDES = ("home", "away")
_AT = {k: i for i, k in enumerate(("corners", "yellow", "red", "shots", "sot", "fouls", "offsides", "saves", "penalties", "penalty_goals"))}
DID = {k: i + 5 for i, k in enumerate(("goals", "assists", "shots", "sot", "fouls", "offsides", "saves", "yellow", "red", "own"))}


def _box(f: dict, what: str) -> tuple[int, int] | None:
    t = [((f.get("team") or {}).get(s) or [None] * len(TEAM))[_AT[what]] for s in SIDES]
    return None if None in t else (t[0], t[1])


def players(f: dict) -> dict[str, list]:
    """{player id: his row} of everybody who played; {} when a line-up is missing."""
    rows = {p[0]: p for p in f.get("pl") or []}
    return rows if all(sum(p[2] == s for p in rows.values()) >= 11 for s in SIDES) else {}


def cards(f: dict) -> list[list] | None:
    """[[half, minute, side, player id, "Y" or "R"]] in their order: the first yellow card and the red card of everybody who played. As
    on betting sites a second yellow card counts as the red one alone, and cards for coaches and players off the pitch don't count. None when
    the events don't tell all of the cards that the player numbers have."""
    who, box = players(f), _box(f, "red")
    if not who or box is None or any(p[DID[k]] is None for p in who.values() for k in ("yellow", "red")):
        return None
    want = {(i, k) for i, p in who.items() for k, n in (("Y", p[DID["yellow"]]), ("R", p[DID["red"]])) if n}
    out, seen = [], set()
    for e in sorted((e for e in f.get("ev") or [] if e[2] in ("Y", "R")), key=lambda e: (e[1] or 0, e[0] or 0)):
        i = (e[4] or [None])[0]
        if (i, e[2]) in want and (i, e[2]) not in seen and e[1] in (1, 2):
            seen.add((i, e[2]))
            out.append([e[1], e[0], who[i][2], i, e[2]])
    return out if seen == want else None


def _tally(rows) -> tuple[int, int]:
    out = {"home": 0, "away": 0}
    for side, n in rows:
        out[side] += n
    return out["home"], out["away"]


def count(f: dict | None, what: str, half: int | None = None) -> tuple[int, int] | None:
    """(home, away) number of ``what``: corners, shots, sot (shots on target), yellow, red or bookings (a yellow card is 1, a red one 2), in the
    match or in one half. None when it is not known for sure."""
    if not f:
        return None
    if what in ("yellow", "red", "bookings"):
        c = cards(f)
        if c is None:
            return None
        worth = {"yellow": {"Y": 1, "R": 0}, "red": {"Y": 0, "R": 1}, "bookings": {"Y": 1, "R": 2}}[what]
        return _tally((x[2], worth[x[4]]) for x in c if half in (None, x[0]))
    all_ = _box(f, what)
    if all_ is None or (sum(_box(f, "shots") or (0,)) == 0) or (what == "corners" and sum(all_) == 0):          # nobody had a shot, no corner: not filled in
        return None
    if half is None:
        return all_
    if what != "corners" or corner_order(f) is None:
        return None
    return _tally((c[2], 1) for c in f["corner"] if c[1] == half)


def corner_order(f: dict | None) -> list[str] | None:
    """Whose corners they were, in their order. None unless the commentary has exactly those of the team numbers."""
    c = (f or {}).get("corner") or []
    if not c or any(x[2] not in SIDES or x[1] not in (1, 2) for x in c) or _box(f, "corners") != _tally((x[2], 1) for x in c):
        return None
    return [x[2] for x in sorted(c, key=lambda x: (x[1], x[0] or 0))]


def goals(f: dict | None, home, away) -> list[list] | None:
    """[[minute, half, side, kind, [scorer, helper], foot]] of every goal in its order. None unless they give the final score."""
    g = [[e[0], e[1], e[3], e[2], e[4], e[5]] for e in (f or {}).get("ev") or [] if e[2][0] == "G"]
    if any(x[0] is None or x[1] not in (1, 2) or x[2] not in SIDES for x in g) or _tally((x[2], 1) for x in g) != (home, away):
        return None
    return sorted(g, key=lambda x: (x[1], x[0]))


def penalties(f: dict | None, home, away) -> tuple[int, int] | None:
    """(awarded, scored) of both teams together. None unless the team numbers and the events agree."""
    box = [_box(f, x) for x in ("penalties", "penalty_goals")] if f else [None]
    if None in box or goals(f, home, away) is None or count(f, "shots") is None:
        return None
    ev = [e[2] for e in f["ev"]]
    n = ev.count("GP") + ev.count("PM"), ev.count("GP")
    return n if n == (sum(box[0]), sum(box[1])) else None
