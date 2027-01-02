"""The operator's structured request: a strict schema, validated before anything is retrieved.

Every value is either typed by the user or a documented default (a 5-day window; from the existing Accumulator Lab, 0.70
minimum leg probability and at most 50 legs; for a request with a number of selections, the Accumulator Builder's
smallest odds). Defaults that were used are listed in ``defaults_used`` so the interpretation shown to the user never
hides one. ``from_dict`` is the only way structured input from anywhere other
than ``parser`` (for example a future AI provider) may enter: unknown fields and wrong types are refused, never
guessed.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from nba_edge import accumulator as A
from nba_edge.system_operator import hours as H
from nba_edge.system_operator import names as NM

API = 7   # interface version; must equal freshness.EXPECTED_API (see freshness.py)
SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)

# the window is the operator's own: it only offers saved predictions, which are made about 36 hours before kick-off, so the
# Accumulator Builder's month would bring it nothing more. The Accumulator Lab's settings (app_pages/accumulator.py):
# minimum leg probability slider 0.50-0.99 (default 0.70), at most 50 legs
DEFAULT_DAYS = 5
MAX_DAYS = 5
WHY_DAYS = ("only saved predictions are offered here, and those are made about 36 hours before kick-off; the Accumulator "
            "Builder shows football goals up to a month ahead")
DEFAULT_MIN_PROB = 0.70
# the smallest odds a number of selections starts at: the Accumulator Builder's start, or its next step down when the
# request rules that out ("at least 85%" is worth 1.18 at most). Under 5.5 and Over 0.5 goals would otherwise come first
# for almost every match, and pay about 1.03
START_ODDS = (A.MIN_ODDS, 1.10)
MIN_PROB_RANGE = (0.50, 0.99)
# a college over/under is about 66% likely, so the Builder's quick filter for them starts here too
COLLEGE_MIN_PROB = 0.65
MAX_LEGS = 50                # as in the Accumulator Builder (``ui.slip.MAX_LEGS``)
FIRST = 20                   # a search for every pick that fits lists so many at first, and more on request
TIMEZONE = "Africa/Accra"

# the sports of a request that names none, and every sport the operator reads: college basketball only when it is named
SPORTS = ("NBA", "Soccer")
ALL_SPORTS = (*SPORTS, "NCAAB")
SPORT_LABEL = {"NBA": "NBA", "Soccer": "Football", "NCAAB": "College basketball"}
INTENTS = ("proposal", "list", "saved", "walkthrough")
SCOPES = ("window", "today", "tomorrow")
# market filters by the pool's ``side`` codes
MARKETS = {"win": ("home", "away"), "draw": ("draw",), "double_chance": ("dc1x", "dc12", "dcx2"),
           "result": ("home", "draw", "away"), "dc_1x": ("dc1x",), "dc_12": ("dc12",), "dc_x2": ("dcx2",)}
MARKET_LABEL = {"win": "match winner", "draw": "draw", "double_chance": "double chance",
                "result": "match result (1X2)", "dc_1x": "double chance 1X", "dc_12": "double chance 12",
                "dc_x2": "double chance X2"}


def _goal_markets() -> dict:
    """Football goals markets exactly as the goals screener defines them (``leagues.goals.MARKETS`` / ``EXTRA``):
    {(half, 'over' or 'under', line): side}, half 'match' or 'first_half'. Only these lines exist in the pool."""
    from nba_edge.leagues import goals as G
    out = {}
    for side, label in {**G.MARKETS, **G.EXTRA}.items():
        m = re.fullmatch(r"(first-half\s+)?(over|under)\s+(\d+(?:\.\d+)?)", label.strip().lower())
        if m:
            out[("first_half" if m.group(1) else "match", m.group(2), float(m.group(3)))] = side
    return out


GOAL_LINES = _goal_markets()
for (_half, _kind, _line), _side in GOAL_LINES.items():
    MARKETS[f"goals_{_side}"] = (_side,)
    MARKET_LABEL[f"goals_{_side}"] = f"{'first-half ' if _half == 'first_half' else ''}{_kind} {_line:g} goals"
MARKETS["btts"], MARKET_LABEL["btts"] = ("btts",), "both teams to score (yes)"
NAMED_LINES = {f"goals_{_side}": _side for _side in GOAL_LINES.values()}      # "over 1.5": one line, named by the user
# "over/under", "overs", "unders" without a line: every full-time line of that kind
for _key, _label, _kinds in (("over_under", "over/under goals", ("over", "under")), ("overs", "over goals", ("over",)),
                             ("unders", "under goals", ("under",))):
    MARKETS[_key] = tuple(s for (half, kind, _x), s in GOAL_LINES.items() if half == "match" and kind in _kinds)
    MARKET_LABEL[_key] = f"{_label} (any line)"
# college basketball's over/under on total points. Its line is in the pick's own side ("over141.5"), so there is no
# list of sides: ``has_market`` tells
POINTS = {"points": ("over", "under"), "points_over": ("over",), "points_under": ("under",)}
for _key, _label in (("points", "college over/under"), ("points_over", "college overs"), ("points_under", "college unders")):
    MARKETS[_key], MARKET_LABEL[_key] = (), f"{_label} (total points)"
# goals markets: traceable only once their estimate is saved (goals_predictions, ~36 h before kick-off); further
# ahead the pool has only the goals screener's live estimates, which are never offered
GOALS_SIDES = frozenset({*GOAL_LINES.values(), "btts"})
# NBA rows in the pool carry only the match-winner sides
NBA_SIDES = frozenset({"home", "away"})


def has_market(market: str, sport: str | None, side: str | None) -> bool:
    """Whether a pool row is a selection of this market."""
    if market in POINTS:
        line = A.points_line(side)
        return sport == "NCAAB" and line is not None and line[0] in POINTS[market]
    return side in MARKETS[market]


def market_sports(market: str) -> frozenset:
    """The sports that have selections of this market."""
    if market in POINTS:
        return frozenset({"NCAAB"})
    return frozenset(ALL_SPORTS if set(MARKETS[market]) & NBA_SIDES else {"Soccer"})


def leaves_all_out(c: Constraints, market: str) -> bool:
    """Whether a request leaves out every selection of a market ("overs" without over 1.5 are still overs)."""
    sides = [f"{kind}100.5" for kind in POINTS[market]] if market in POINTS else MARKETS[market]
    there = [(sport, s) for sport in market_sports(market) & set(c.sports) for s in sides if has_market(market, sport, s)
             and (sport == "Soccer" or s in NBA_SIDES or market in POINTS)]
    return bool(there) and all(c.leaves_out(sport, s) for sport, s in there)


def market_group(sport: str | None, side: str | None) -> str:
    """The market a pool row belongs to, for "different markets" / "at most N per market": NBA match winner, college
    match winner, college over/under, football match winner, draw, double chance (1X, 12 and X2 together), each goals
    line, both teams to score."""
    if sport == "NBA":
        return "NBA match winner"
    if sport == "NCAAB":
        return "college over/under" if A.points_line(side) else "college match winner"
    if side in ("home", "away"):
        return "football match winner"
    if side == "draw":
        return "draw"
    if str(side).startswith("dc"):
        return "double chance"
    if side == "btts":
        return MARKET_LABEL["btts"]
    return MARKET_LABEL.get(f"goals_{side}", str(side))


def in_group(key: str, sport: str | None, side: str | None) -> bool:
    """Whether a pool row counts towards a group of ``market_counts`` (a sport or a market)."""
    return sport == key if key in ALL_SPORTS else has_market(key, sport, side)


def groups_overlap(a: str, b: str) -> bool:
    """Whether one pool row could count towards both groups (they must not, so every row has one group)."""
    if a in ALL_SPORTS and b in ALL_SPORTS:
        return a == b
    if a in ALL_SPORTS or b in ALL_SPORTS:     # a sport and a market: overlap when that sport has the market
        sport, market = (a, b) if a in ALL_SPORTS else (b, a)
        return sport in market_sports(market)
    if a in POINTS or b in POINTS:
        return bool(set(POINTS.get(a, ())) & set(POINTS.get(b, ())))
    return bool(set(MARKETS[a]) & set(MARKETS[b]))


def group_label(key: str) -> str:
    return SPORT_LABEL[key] if key in ALL_SPORTS else MARKET_LABEL[key]


SAVED_KINDS = ("accumulator", "mixed slip")
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december")


@dataclass(frozen=True)
class SavedQuery:
    """Which saved slip a saved-slip request means. Every field is optional; with none set the request is for the
    latest slip (or every slip, for a listing). Dates and times are Ghana time (Africa/Accra, which is UTC+0), the
    time the saved slips are stored and listed in.

    ``relative_day`` is 0 for "today" and -1 for "yesterday" (resolved against the clock when the request runs).
    ``time`` is "HH:MM", or "HH" when only an hour was given (for example "7am"). ``ref`` is a saved slip's ID or a
    mixed slip's booking code. ``latest`` with other details means the newest slip that matches them."""
    year: int | None = None
    month: int | None = None
    day: int | None = None
    relative_day: int | None = None
    time: str | None = None
    legs: int | None = None
    kind: str | None = None
    ref: str | None = None
    latest: bool = False

    @property
    def specific(self) -> bool:
        """True when the request names a particular slip (anything beyond 'the latest')."""
        return any(getattr(self, k) is not None for k in ("year", "month", "day", "relative_day", "time", "legs",
                                                           "kind", "ref"))

    def describe(self) -> str:
        bits = []
        if self.ref:
            bits.append(f"ID or booking code {self.ref}")
        if self.relative_day == 0:
            bits.append("saved today")
        elif self.relative_day == -1:
            bits.append("saved yesterday")
        elif self.month is not None:
            bits.append(f"saved on {self.day} {MONTHS[self.month - 1].title()}{f' {self.year}' if self.year else ''}")
        if self.time:
            bits.append(f"at {self.time}{':xx' if len(self.time) == 2 else ''} UTC (Ghana time)")
        if self.legs is not None:
            bits.append(f"{self.legs} leg{'s' if self.legs != 1 else ''}")
        if self.kind:
            bits.append(f"{self.kind}s only")
        if not bits:
            return "the latest saved slip"
        return ("the latest saved slip with " if self.latest else "") + ", ".join(bits)


def saved_problems(q: SavedQuery) -> list[str]:
    p: list[str] = []
    ints = ("year", "month", "day", "relative_day", "legs")
    if any(getattr(q, k) is not None and (not isinstance(getattr(q, k), int) or isinstance(getattr(q, k), bool))
           for k in ints):
        return ["saved-slip date, day and leg count must be whole numbers"]
    if (q.month is None) != (q.day is None):
        p.append("a saved date needs both a day and a month")
    if q.year is not None and q.month is None:
        p.append("a saved date needs a day and a month, not only a year")
    if q.year is not None and not 2000 <= q.year <= 2100:
        p.append("the saved date's year is not valid")
    if q.month is not None and q.day is not None:
        import calendar
        if not 1 <= q.month <= 12 or not 1 <= q.day <= calendar.monthrange(q.year or 2024, q.month)[1]:
            p.append("the saved date is not a real calendar date")
    if q.relative_day is not None and (q.relative_day not in (0, -1) or q.month is not None):
        p.append("give either today, yesterday or a date for the saved slip, not both")
    if q.time is not None and (not isinstance(q.time, str) or not re.fullmatch(r"(?:[01]\d|2[0-3])(?::[0-5]\d)?",
                                                                               q.time)):
        p.append("the saved time must be a 24-hour time such as 07:59")
    if q.legs is not None and not 1 <= q.legs <= 99:
        p.append("the saved slip's number of legs must be 1 to 99")
    if q.kind is not None and q.kind not in SAVED_KINDS:
        p.append("the saved slip type must be accumulator or mixed slip")
    if q.ref is not None and (not isinstance(q.ref, str) or not re.fullmatch(r"[A-Za-z0-9]{4,32}", q.ref)):
        p.append("a saved slip ID or booking code is 4 to 32 letters or digits")
    if not isinstance(q.latest, bool):
        p.append("latest must be true or false")
    return p


class ConstraintError(ValueError):
    """The request's filters are not valid; ``problems`` lists each one in plain words."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Constraints:
    intent: str = "proposal"
    sports: tuple[str, ...] = SPORTS
    scope: str = "window"
    days: int = DEFAULT_DAYS
    count: int | None = None
    min_prob: float = DEFAULT_MIN_PROB
    min_odds: float | None = None
    max_odds: float | None = None
    min_combined_odds: float | None = None
    max_combined_odds: float | None = None
    markets: tuple[str, ...] = ()            # empty: every market
    # (sport or market key, number of selections) for "2 over 1.5 and 2 BTTS" / "3 NBA and 3 football": the
    # selections are taken in the system's order, each group up to its own number; a short group is never filled
    market_counts: tuple[tuple[str, int], ...] = ()
    max_per_market: int | None = None        # "from different markets" (1) / "at most 2 per market" (see market_group)
    open_sports: tuple[str, ...] = ()        # named sports with no market of their own: every market of that sport
    timezone: str = TIMEZONE
    defaults_used: tuple[str, ...] = field(default=())
    saved_query: SavedQuery | None = None    # saved-slip requests only: which saved slip is meant
    # teams and leagues named in the request (``names``): league keys, teams ("epl:Everton", "nba:LAL") and matches (two
    # teams). A sport with a name of its own is limited to its names; a selection needs one of them, not all
    leagues: tuple[str, ...] = ()
    teams: tuple[str, ...] = ()
    matches: tuple[tuple[str, str], ...] = ()
    not_leagues: tuple[str, ...] = ()        # "no Premier League", "except Arsenal"
    not_teams: tuple[str, ...] = ()
    # "3 Premier League and 2 La Liga": (a sport, "league:epl" or "team:epl:Everton", number), as ``market_counts``
    name_counts: tuple[tuple[str, int], ...] = ()
    clock: H.Clock | None = None             # the kick-off's time of day in Ghana (``hours``)
    # "10 odds" without a number of selections: the first that qualify, in the system's order, until together they are
    # worth this much. Never a search for a better fit
    reach_odds: float | None = None
    any_odds: bool = False                   # "any odds": no default minimum
    not_matches: tuple[tuple[str, str], ...] = ()    # (match key, its name): matches taken out of a list by hand
    not_markets: tuple[str, ...] = ()        # "no draws", "without under 5.5"
    # of the ``count`` selections, at least this many of a sport, market, league or team, also where the filters above would
    # not take them ("5 Premier League legs", then "add 1 La Liga"). Taken in the system's order, like the others
    including: tuple[tuple[str, int], ...] = ()
    keep: tuple[str, ...] = ()               # pool keys: picks of the list before a change, which stay as long as they qualify

    @property
    def starts_at(self) -> float | None:
        """The minimum odds when they are the default (``START_ODDS``), not the user's own."""
        return self.min_odds if "min_odds" in self.defaults_used else None

    @property
    def free_sides(self) -> frozenset:
        """Goals lines the user named one by one ("over 0.5"): shown whatever they pay, unless the user sets the
        minimum odds too."""
        return frozenset(NAMED_LINES[m] for m in self.markets if m in NAMED_LINES)

    @property
    def named(self) -> bool:
        """Whether the request names a team or league to choose from."""
        return bool(self.leagues or self.teams or self.matches)

    @property
    def named_sports(self) -> set[str]:
        """The sports that are limited to the teams and leagues named ("NBA and Premier League legs": football only)."""
        return {NM.sport_of(x) for x in (*self.leagues, *self.teams, *(t for m in self.matches for t in m))}

    def wants(self, sport: str | None, side: str | None) -> bool:
        """Whether a pool row is of a market asked for."""
        return not self.markets or sport in self.open_sports or any(has_market(m, sport, side) for m in self.markets)

    def leaves_out(self, sport: str | None, side: str | None) -> bool:
        """Whether a pool row is of a market to leave out ("1X2" is said of football, not of the NBA's winners)."""
        return any(has_market(m, sport, side) and (m != "result" or sport == "Soccer") for m in self.not_markets)

    def name_refusal_of(self, row, extra: list[str]) -> str | None:
        """``name_refusal`` for a row that was also asked for as one of ``extra``: the names of the other picks do not count for
        it, and a team added by name may come from a league that was left out."""
        code = self.name_refusal(row)
        by_name = any("team:" in key for key in extra) and not any(NM.plays(t, row) for t in self.not_teams)
        return None if extra and (code == "name_not_requested" or code == "name_left_out" and by_name) else code

    def extra(self, row) -> list[str]:
        """The kinds of ``including`` that a pool row is one of. The filters still count for what a kind does not name: Arsenal,
        added to a list of over 1.5 goals, is an over 1.5 goals in Arsenal's match."""
        return [key for key, _n in self.including if counts_for(key, row) and self._extra_fits(key, row)]

    def _extra_fits(self, key: str, row) -> bool:
        sport, parts = row.get("sport"), key.split("&")
        if sport not in self.sports:           # "2 more winners" are winners of the list's own sports, "2 btts" on an NBA list football
            return any(p in ALL_SPORTS or p.startswith(_NAME_KINDS) for p in parts) or \
                not any(market_sports(p) & set(self.sports) for p in parts)
        if not any(p.startswith(_NAME_KINDS) for p in parts) and self.name_refusal(row) == "name_not_requested":
            return False
        return any(p in MARKETS for p in parts) or not any(sport in market_sports(m) for m in self.markets) or \
            self.wants(sport, row.get("side"))

    def least_prob(self, sport: str | None, side: str | None) -> float:
        """The smallest chance a selection needs. The default is lower for college over/unders (``COLLEGE_MIN_PROB``); a
        minimum of the user's own counts for every selection."""
        if "min_prob" in self.defaults_used and has_market("points", sport, side):
            return min(COLLEGE_MIN_PROB, self.min_prob)
        return self.min_prob

    def name_refusal(self, row) -> str | None:
        """Why a pool row does not fit the names in the request, as a reason code, or None when it fits."""
        if any(row.get("match_key") == key for key, _name in self.not_matches):
            return "match_left_out"
        league = str(row.get("match_key") or row.get("key") or "").partition(":")[0]
        if league in self.not_leagues or any(NM.plays(t, row) for t in self.not_teams):
            return "name_left_out"
        if row.get("sport") not in self.named_sports:
            return None
        if league in self.leagues or any(NM.plays(t, row) for t in self.teams) or \
                any(NM.plays(a, row) and NM.plays(b, row) for a, b in self.matches):
            return None
        return "name_not_requested"

    def price_required(self, sport: str) -> bool:
        """Whether a selection without a stored price is left out. Always with a combined-odds target, which multiplies
        stored prices. With odds limits of the user's own: always for the NBA, in an open search, and with a maximum
        alone. For the NBA also when the list has to reach some odds. Otherwise it counts with what its chance is worth,
        1 / chance (``accumulator.worth``): most football goals, every double chance and every college over/under are
        stored without a price."""
        if self.min_combined_odds is not None or self.max_combined_odds is not None:
            return True
        if self.reach_odds is not None and sport == "NBA":
            return True
        own_min = self.min_odds is not None and self.starts_at is None
        if not own_min and self.max_odds is None:
            return False
        open_search = self.count is None and self.reach_odds is None
        return sport == "NBA" or open_search or not own_min

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sports"], d["markets"], d["defaults_used"] = list(self.sports), list(self.markets), list(self.defaults_used)
        d["market_counts"], d["open_sports"] = [list(g) for g in self.market_counts], list(self.open_sports)
        d["matches"], d["name_counts"] = [list(m) for m in self.matches], [list(g) for g in self.name_counts]
        d["including"], d["keep"] = [list(g) for g in self.including], list(self.keep)
        d["not_matches"], d["clock"] = [list(m) for m in self.not_matches], self.clock and list(self.clock)
        d["not_markets"] = list(self.not_markets)
        d |= {k: list(getattr(self, k)) for k in NAME_LISTS}
        return d


NAME_LISTS = ("leagues", "teams", "not_leagues", "not_teams")


def name_group(key: str, row) -> bool:
    """Whether a pool row counts towards a group of ``name_counts``."""
    kind, _, rest = key.partition(":")
    if key in ALL_SPORTS:
        return row.get("sport") == key
    if kind == "team":
        return NM.plays(rest, row)
    return str(row.get("match_key") or row.get("key") or "").partition(":")[0] in rest.split("+")


def name_group_label(key: str) -> str:
    kind, _, rest = key.partition(":")
    if key in ALL_SPORTS:
        return SPORT_LABEL[key]
    return NM.team_label(rest) if kind == "team" else ", ".join(map(NM.league_label, rest.split("+")))


_NAME_KINDS = ("league:", "team:")


def counts_for(key: str, row) -> bool:
    """Whether a pool row is of a kind of ``including``: a sport, a market, "league:laliga", "team:epl:Arsenal", or several of
    them at once ("team:epl:Arsenal&win": Arsenal to win, "league:laliga&btts")."""
    parts = key.split("&")
    if not all(name_group(p, row) if p in ALL_SPORTS or p.startswith(_NAME_KINDS) else has_market(p, row.get("sport"), row.get("side"))
               for p in parts):
        return False
    teams = [p[5:] for p in parts if p.startswith("team:")]
    return "win" not in parts or not teams or any(
        NM.words(NM.split_team(t)[1]) == NM.words(NM.side_team(row) or "") for t in teams)


def kind_label(key: str) -> str:
    """"Arsenal (England), both teams to score (yes)"."""
    return ", ".join(name_group_label(p) if p.startswith(_NAME_KINDS) else group_label(p) for p in key.split("&"))


def kind_sport(key: str) -> str | None:
    """The sport of a kind when it has only one."""
    for p in key.split("&"):
        sports = {p} if p in ALL_SPORTS else {NM.sport_of(p.partition(":")[2])} if p.startswith(_NAME_KINDS) else market_sports(p)
        if len(sports) == 1:
            return next(iter(sports))
    return None


def _valid_kind(key) -> bool:
    def one(p: str) -> bool:
        kind, _, rest = p.partition(":")
        return p in ALL_SPORTS or p in MARKETS or kind == "team" and NM.valid_team(rest) or \
            kind == "league" and all(k in NM.SOCCER for k in rest.split("+"))
    return isinstance(key, str) and all(map(one, key.split("&")))


def _name_groups_overlap(a: str, b: str) -> bool:
    """Whether one match could count for both groups (two teams of one match can: it counts for the first)."""
    def parts(key):
        kind, _, rest = key.partition(":")
        return (key, None) if key in ALL_SPORTS else (NM.sport_of(rest), rest)
    (sa, xa), (sb, xb) = parts(a), parts(b)
    if sa != sb:
        return False
    if xa is None or xb is None:
        return True
    if a.startswith("team:") and b.startswith("team:"):
        return a == b
    if a.startswith("league:") and b.startswith("league:"):
        return bool(set(xa.split("+")) & set(xb.split("+")))
    team, leagues = (xa, xb) if a.startswith("team:") else (xb, xa)
    return NM.COUNTRY.get(team.partition(":")[0]) in {NM.COUNTRY.get(k) for k in leagues.split("+")}


def _name_problems(c: Constraints) -> list[str]:
    p: list[str] = []
    if any(not isinstance(getattr(c, k), tuple) for k in (*NAME_LISTS, "matches", "name_counts")):
        return ["teams and leagues must be lists of names"]
    if any(k not in NM.SOCCER for k in (*c.leagues, *c.not_leagues)):
        p.append("unknown league")
    pairs_ok = all(isinstance(m, tuple) and len(m) == 2 for m in c.matches)
    if not pairs_ok or not all(map(NM.valid_team, (*c.teams, *c.not_teams, *(t for m in c.matches for t in m)))):
        return [*p, "unknown team"]
    if p:
        return p
    if c.named_sports - set(c.sports):
        p.append("a team or league named belongs to a sport that was not requested")
    if (c.named or c.not_leagues or c.not_teams) and c.intent not in ("proposal", "list"):
        p.append("teams and leagues belong to a request for selections only")
    if set(c.leagues) & set(c.not_leagues) or set(c.teams) & set(c.not_teams):
        p.append("the same team or league was both asked for and left out")
    if not c.name_counts:
        return p
    if not all(isinstance(g, tuple) and len(g) == 2 and isinstance(g[0], str) and isinstance(g[1], int)
               and not isinstance(g[1], bool) and 1 <= g[1] <= MAX_LEGS for g in c.name_counts):
        return [*p, f"the numbers per team or league must be pairs of a name and a number from 1 to {MAX_LEGS}"]
    keys = [k for k, _n in c.name_counts]
    asked = {*c.sports, *(f"team:{t}" for t in c.teams)}
    if any(k not in asked and not (k.startswith("league:") and set(k[7:].split("+")) <= set(c.leagues)) for k in keys):
        p.append("every team or league with a number must also be requested")
    elif any(_name_groups_overlap(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]):
        p.append("the numbers per team or league overlap (one match could count for two of them)")
    if c.count is not None and c.count != sum(n for _k, n in c.name_counts):
        p.append(f"the numbers per team or league add up to {sum(n for _k, n in c.name_counts)}, not {c.count}")
    if c.market_counts or c.max_per_market is not None:
        p.append("give numbers either per team or league, or per market, not both")
    return p


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate(c: Constraints) -> Constraints:
    """``c`` unchanged if every field is valid; otherwise ConstraintError listing every problem."""
    p: list[str] = []
    if c.intent not in INTENTS:
        p.append(f"unknown request type {c.intent!r}")
    if not c.sports or any(s not in ALL_SPORTS for s in c.sports) or len(set(c.sports)) != len(c.sports):
        p.append("sports must be NBA, football and/or college basketball")
    if c.scope not in SCOPES:
        p.append(f"unknown date scope {c.scope!r}")
    if not isinstance(c.days, int) or isinstance(c.days, bool) or not 1 <= c.days <= MAX_DAYS:
        p.append(f"the window must be 1 to {MAX_DAYS} days ({WHY_DAYS})")
    if c.count is not None and (not isinstance(c.count, int) or isinstance(c.count, bool)
                                or not 1 <= c.count <= MAX_LEGS):
        p.append(f"the number of selections must be 1 to {MAX_LEGS} (the Accumulator Lab's limit)")
    lo, hi = MIN_PROB_RANGE
    if not _is_num(c.min_prob) or not lo <= c.min_prob <= hi:
        p.append(f"the minimum probability must be between {lo:.0%} and {hi:.0%} (the Accumulator Lab's range)")
    for name in ("min_odds", "max_odds", "min_combined_odds", "max_combined_odds", "reach_odds"):
        v = getattr(c, name)
        if v is not None and (not _is_num(v) or v <= 1.0):
            p.append(f"{name.replace('_', ' ')} must be a decimal price above 1.00")
    if _is_num(c.min_odds) and _is_num(c.max_odds) and c.min_odds > c.max_odds:
        p.append("the minimum individual odds are above the maximum")
    if _is_num(c.min_combined_odds) and _is_num(c.max_combined_odds) and c.min_combined_odds > c.max_combined_odds:
        p.append("the minimum combined odds are above the maximum")
    if any(m not in MARKETS for m in (*c.markets, *c.not_markets)):
        p.append("unknown market filter")
    elif c.not_markets and c.intent not in ("proposal", "list"):
        p.append("markets can be left out of a list of selections only")
    elif gone := [m for m in c.markets if leaves_all_out(c, m)]:
        p.append(f"the same market was both asked for and left out ({', '.join(MARKET_LABEL[m] for m in gone)})")
    p += _group_problems(c)
    p += _name_problems(c)
    p += _list_problems(c)
    if c.timezone != TIMEZONE:
        p.append(f"the operator works in {TIMEZONE} time")
    if c.intent == "proposal" and c.count is None and c.reach_odds is None:
        p.append("an accumulator needs a number of selections")
    if c.saved_query is not None:
        if not isinstance(c.saved_query, SavedQuery):
            p.append("saved_query must be a saved-slip query")
        elif c.intent not in ("saved", "walkthrough"):
            p.append("a saved-slip query belongs to a saved-slip request only")
        else:
            p += saved_problems(c.saved_query)
    if p:
        raise ConstraintError(p)
    return c


def _list_problems(c: Constraints) -> list[str]:
    """The time of day, the odds to reach and the matches taken out by hand."""
    p: list[str] = []
    if c.clock is not None and not H.valid(c.clock):
        p.append("the time of day must be two different times from 00:00 to 24:00")
    if c.reach_odds is not None:
        if c.count is not None:
            p.append("give either a number of selections or the odds the list should reach, not both")
        if c.intent != "proposal":
            p.append("odds to reach belong to an accumulator")
        if c.min_combined_odds is not None or c.max_combined_odds is not None:
            p.append("give either the odds the list should reach or limits for the combined odds, not both")
    if not isinstance(c.any_odds, bool):
        p.append("any_odds must be true or false")
    if not isinstance(c.keep, tuple) or len(c.keep) > MAX_LEGS or not all(
            isinstance(k, str) and re.fullmatch(r"[a-z0-9_.]{2,40}:[\w.-]{1,40}:[\w.]{1,20}", k) for k in c.keep):
        p.append("the picks to keep must be keys of the pool")
    elif c.keep and c.count is None and c.reach_odds is None:
        p.append("picks can be kept in a list with a number of selections only")
    if not isinstance(c.including, tuple) or not all(
            isinstance(g, tuple) and len(g) == 2 and _valid_kind(g[0]) and isinstance(g[1], int) and not isinstance(g[1], bool)
            and 1 <= g[1] <= MAX_LEGS for g in c.including) or len({k for k, _n in c.including}) != len(c.including):
        p.append(f"the picks to include must be different sports, markets, leagues or teams, each with a number from 1 to {MAX_LEGS}")
    elif c.including and (c.count is None or c.market_counts or c.name_counts or sum(n for _k, n in c.including) > c.count):
        p.append("the picks to include must fit into the number of selections")
    if not isinstance(c.not_matches, tuple) or not all(
            isinstance(m, tuple) and len(m) == 2 and all(isinstance(x, str) for x in m) for m in c.not_matches):
        p.append("the matches taken out must be pairs of a match key and a name")
    elif any(not re.fullmatch(r"[a-z0-9_.]{2,40}:[\w.-]{1,40}", key) or not 0 < len(name) <= 200 for key, name in c.not_matches):
        p.append("unknown match")
    elif c.not_matches and c.intent not in ("proposal", "list"):
        p.append("matches can be taken out of a list of selections only")
    return p


def _group_problems(c: Constraints) -> list[str]:
    p: list[str] = []
    if not isinstance(c.market_counts, tuple) or not all(
            isinstance(g, tuple) and len(g) == 2 and isinstance(g[0], str) and isinstance(g[1], int)
            and not isinstance(g[1], bool) for g in c.market_counts):
        return ["the numbers per market must be pairs of a sport or market and a whole number"]
    keys = [k for k, _n in c.market_counts]
    if c.market_counts:
        if any(k not in ALL_SPORTS and k not in MARKETS for k, _n in c.market_counts):
            p.append("unknown sport or market in the numbers per market")
        elif len(set(keys)) != len(keys):
            p.append("a sport or market was given two numbers")
        elif any(groups_overlap(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]):
            p.append("the numbers per market overlap (one selection could count for two of them)")
        elif any(k in ALL_SPORTS and k not in c.sports for k in keys) or \
                any(k in MARKETS and k not in c.markets for k in keys):
            p.append("every sport or market with a number must also be requested")
        if any(not 1 <= n <= MAX_LEGS for _k, n in c.market_counts):
            p.append(f"each number per market must be 1 to {MAX_LEGS}")
        total = sum(n for _k, n in c.market_counts)
        if c.count is not None and c.count != total:
            p.append(f"the numbers per market add up to {total}, not {c.count}")
        if c.max_per_market is not None:
            p.append("give either numbers per market or a limit per market, not both")
    if c.max_per_market is not None and (not isinstance(c.max_per_market, int) or isinstance(c.max_per_market, bool)
                                         or not 1 <= c.max_per_market <= MAX_LEGS):
        p.append(f"the limit per market must be 1 to {MAX_LEGS}")
    if not isinstance(c.open_sports, tuple) or any(s not in c.sports for s in c.open_sports):
        p.append("a sport open to every market must be one of the requested sports")
    if (c.market_counts or c.max_per_market is not None) and c.intent not in ("proposal", "list"):
        p.append("numbers or limits per market belong to a request for selections")
    return p


def from_dict(d: dict) -> Constraints:
    """Strict construction from plain data: unknown fields or wrong types are refused, then ``validate`` runs."""
    if not isinstance(d, dict):
        raise ConstraintError(["constraints must be an object"])
    known = {f.name for f in fields(Constraints)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ConstraintError([f"unknown field(s): {', '.join(unknown)}"])
    kw = dict(d)
    if "market_counts" in kw:
        mc = kw["market_counts"]
        if not isinstance(mc, (list, tuple)) or not all(isinstance(g, (list, tuple)) and len(g) == 2 for g in mc):
            raise ConstraintError(["market_counts must be a list of [sport or market, number] pairs"])
        kw["market_counts"] = tuple(tuple(g) for g in mc)
    for k in ("matches", "name_counts", "not_matches", "including"):
        if k in kw:
            if not isinstance(kw[k], (list, tuple)) or not all(isinstance(x, (list, tuple)) for x in kw[k]):
                raise ConstraintError([f"{k} must be a list of pairs"])
            kw[k] = tuple(map(tuple, kw[k]))
    if kw.get("clock") is not None:
        if not isinstance(kw["clock"], (list, tuple)):
            raise ConstraintError(["clock must be a pair of minutes after midnight"])
        kw["clock"] = tuple(kw["clock"])
    for k in ("sports", "markets", "not_markets", "defaults_used", "open_sports", "keep", *NAME_LISTS):
        if k in kw:
            if not isinstance(kw[k], (list, tuple)) or not all(isinstance(x, str) for x in kw[k]):
                raise ConstraintError([f"{k} must be a list of names"])
            kw[k] = tuple(kw[k])
    for k in ("intent", "scope", "timezone"):
        if k in kw and not isinstance(kw[k], str):
            raise ConstraintError([f"{k} must be text"])
    if kw.get("saved_query") is not None:
        sq = kw["saved_query"]
        if not isinstance(sq, dict):
            raise ConstraintError(["saved_query must be an object"])
        bad = sorted(set(sq) - {f.name for f in fields(SavedQuery)})
        if bad:
            raise ConstraintError([f"unknown saved_query field(s): {', '.join(bad)}"])
        kw["saved_query"] = SavedQuery(**sq)
    try:
        return validate(Constraints(**kw))
    except TypeError as exc:   # pragma: no cover - dataclass guards
        raise ConstraintError([str(exc)]) from exc


def listed(c: Constraints) -> int:
    """How many picks the page lists at once: all of an accumulator, and the ``FIRST`` ones of a search for every pick that fits."""
    return FIRST if c.count is None and c.reach_odds is None else MAX_LEGS


def in_short(c: Constraints) -> str:
    """The interpretation in one line: "Football · today · 5 picks · at least 70%". ``describe`` has every detail."""
    def some(names: list[str], what: str) -> str:
        return " or ".join(names) if len(names) <= 2 else f"{len(names)} {what}"

    who = [NM.league_label(k).split(" - ")[-1] for k in c.leagues] + [NM.short(t) for t in c.teams] + \
        [f"{NM.short(a)} vs {NM.short(b)}" for a, b in c.matches]
    sports = [SPORT_LABEL[s] for s in c.sports if s not in c.named_sports]
    parts = ([some(who, "teams and leagues")] if who else []) + ([" and ".join(sports)] if sports else [])
    if c.markets:
        parts.append(some([MARKET_LABEL[m] for m in c.markets], "markets"))
    parts.append(c.scope if c.scope != "window" else f"the next {c.days} days" if c.days > 1 else "the next 24 hours")
    if c.clock is not None:
        parts.append(H.text(c.clock))
    parts.append(f"{c.count} pick{'s' * (c.count != 1)}" if c.count is not None else
                 f"up to odds of {c.reach_odds:g}" if c.reach_odds is not None else "every pick")
    parts.append(f"at least {c.min_prob:.0%}")
    if c.min_odds is not None or c.max_odds is not None:
        parts.append(f"odds {_range(c.min_odds, c.max_odds)}")
    if c.not_leagues or c.not_teams or c.not_matches or c.not_markets:
        parts.append("some left out")
    return " · ".join(parts)


def describe(c: Constraints) -> list[str]:
    """The interpretation in plain words, one line per constraint, defaults marked."""
    d = set(c.defaults_used)
    tag = lambda k: " (Accumulator Lab default)" if k in d else ""   # noqa: E731
    sports = ", ".join(SPORT_LABEL[s] for s in c.sports[:-2]) + ", " * (len(c.sports) > 2) + \
        " and ".join(SPORT_LABEL[s] for s in c.sports[-2:])
    lines = [f"Sports: {sports}{' (none named; college basketball only when you name it)' if 'sports' in d else ''}"]
    if c.leagues:
        lines.append(f"League{'s' if len(c.leagues) > 1 else ''}: " + ", ".join(map(NM.league_label, c.leagues)))
    if c.teams:
        lines.append(f"Team{'s' if len(c.teams) > 1 else ''}: " + ", ".join(map(NM.team_label, c.teams)))
    if c.matches:
        lines.append(f"Match{'es' if len(c.matches) > 1 else ''}: "
                     + ", ".join(f"{NM.short(a)} and {NM.short(b)}" for a, b in c.matches))
    if c.not_leagues or c.not_teams or c.not_matches:
        lines.append("Left out: " + ", ".join([*map(NM.league_label, c.not_leagues), *map(NM.team_label, c.not_teams),
                                               *(name for _key, name in c.not_matches)]))
    if c.named and (rest := [s for s in c.sports if s not in c.named_sports]):
        lines.append(f"{' and '.join(SPORT_LABEL[s] for s in rest)}: every team")
    if c.name_counts:
        lines.append("Selections of each: " + ", ".join(f"{n} {name_group_label(k)}" for k, n in c.name_counts)
                     + " (one that falls short is never filled from another)")
    if c.scope in ("today", "tomorrow"):
        # a night ends the next morning; "after midnight", said in the evening, is the night to come
        night = c.clock is not None and c.clock[1] < c.clock[0]
        coming = c.clock is not None and not night and c.clock[1] <= H.NIGHT_ENDS and c.scope == "today"
        lines.append(f"Dates: {c.scope} in {c.timezone} time" + (
            ", to the next morning" if night else ", or the coming night if that time has passed" if coming else " only"))
    else:
        lines.append(f"Dates: the next {c.days} day{'s' if c.days != 1 else ''} from now"
                     f"{' (default)' if 'days' in d else ''}")
    if c.clock is not None:
        lines.append(f"Kick-off: {H.text(c.clock)} Ghana time")
    if c.count is not None:
        lines.append(f"Selections: the first {c.count} that qualify, in the system's own order")
    if c.keep:
        lines.append("The picks that were in the list stay in it as long as they qualify; the others are the next in the system's "
                     "order")
    if c.reach_odds is not None:
        lines.append(f"Selections: the first that qualify, in the system's own order, until together they are worth odds of "
                     f"{c.reach_odds:g} (at most {MAX_LEGS})")
    least = f"{c.min_prob:.0%}{tag('min_prob')}"
    if "min_prob" in d and "NCAAB" in c.sports and (not c.markets or "NCAAB" in c.open_sports or set(c.markets) & set(POINTS)):
        college = f"{COLLEGE_MIN_PROB:.0%} for college over/unders, as in the Accumulator Builder"
        least = college if c.sports == ("NCAAB",) and c.markets and set(c.markets) <= set(POINTS) else f"{least}, {college}"
    lines.append(f"Minimum system probability per selection: {least}")
    if c.min_odds is not None or c.max_odds is not None:
        line = "Individual odds: " + _range(c.min_odds, c.max_odds)
        if c.starts_at is not None:
            line += (f" ({c.starts_at:.2f} is the default minimum, "
                     + ("as in the Accumulator Builder" if c.starts_at == START_ODDS[0] else
                        f"as {START_ODDS[0]:.2f} would leave little room beside your other limits")
                     + ("; the goals lines you named are shown whatever they pay" if c.free_sides else "")
                     + "; say 'any odds' to see every pick)")
        lines.append(line)
    if (c.min_odds is not None or c.reach_odds is not None) and any(not c.price_required(s) for s in c.sports):
        lines.append("A selection without a stored bookmaker price counts with what its chance is worth: 80% is 1.25")
    if c.min_combined_odds is not None or c.max_combined_odds is not None:
        lines.append("Combined odds target (reported, never optimised): "
                     + _range(c.min_combined_odds, c.max_combined_odds))
    if c.markets:
        lines.append("Markets: " + ", ".join(MARKET_LABEL[m] for m in c.markets))
    if c.not_markets:
        lines.append("Markets left out: " + ", ".join(MARKET_LABEL[m] for m in c.not_markets))
    for s in c.open_sports:
        lines.append(f"{SPORT_LABEL[s]}: any market (no {SPORT_LABEL[s]} market was named; the market filter applies "
                     f"to {' and '.join(SPORT_LABEL[x] for x in c.sports if x not in c.open_sports) or 'the other sport'}"
                     " only)")
    if c.market_counts:
        lines.append("Selections per group: " + ", ".join(f"{n} {group_label(k)}" for k, n in c.market_counts)
                     + " (each group in the system's own order; a group that falls short is never filled from "
                       "another)")
    if c.including:
        lines.append("Among them at least: " + ", ".join(f"{n} {kind_label(k)}" for k, n in c.including)
                     + (" (the filters above are for the others)" if c.markets or c.named or len(c.sports) < 2 else ""))
    if c.max_per_market is not None:
        college = "college match winner, college over/under, " if "NCAAB" in c.sports else ""
        lines.append(f"At most {c.max_per_market} selection{'s' if c.max_per_market != 1 else ''} per market (NBA "
                     f"match winner, {college}football match winner, draw, double chance, each goals line and both teams to "
                     "score each count as one market)")
    if c.intent == "proposal" or c.count is not None:
        lines.append("One selection per match (the highest-ranked one that passes every check)")
    else:
        lines.append("Prediction search: every qualifying prediction, including several markets of the same match")
    return lines


def _range(lo, hi) -> str:
    if lo is not None and hi is not None:
        return f"{lo:.2f} to {hi:.2f}"
    return f"at least {lo:.2f}" if lo is not None else f"at most {hi:.2f}"


def with_defaults_noted(c: Constraints, used: list[str]) -> Constraints:
    return replace(c, defaults_used=tuple(dict.fromkeys(used)))
