"""The operator's structured request: a strict schema, validated before anything is retrieved.

Every value is either typed by the user or a documented default (a 5-day window; from the existing Accumulator Lab, 0.70
minimum leg probability and at most 20 legs; for a request with a number of selections, the Accumulator Builder's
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

API = 5   # interface version; must equal freshness.EXPECTED_API (see freshness.py)
SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)

# the window is the operator's own: it only offers saved predictions, which are made about 36 hours before kick-off, so the
# Accumulator Builder's month would bring it nothing more. The Accumulator Lab's settings (app_pages/accumulator.py):
# minimum leg probability slider 0.50-0.99 (default 0.70), at most 20 legs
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
MAX_LEGS = 20
TIMEZONE = "Africa/Accra"

# the operator reads these pool sports; the mixed slip also takes college basketball (mixed_slip.SPORTS)
SPORTS = ("NBA", "Soccer")
SPORT_LABEL = {"NBA": "NBA", "Soccer": "Football"}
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
# goals markets: traceable only once their estimate is saved (goals_predictions, ~36 h before kick-off); further
# ahead the pool has only the goals screener's live estimates, which are never offered
GOALS_SIDES = frozenset({*GOAL_LINES.values(), "btts"})
# NBA rows in the pool carry only the match-winner sides
NBA_SIDES = frozenset({"home", "away"})


def market_group(sport: str | None, side: str | None) -> str:
    """The market a pool row belongs to, for "different markets" / "at most N per market": NBA match winner,
    football match winner, draw, double chance (1X, 12 and X2 together), each goals line, both teams to score."""
    if sport == "NBA":
        return "NBA match winner"
    if side in ("home", "away"):
        return "football match winner"
    if side == "draw":
        return "draw"
    if str(side).startswith("dc"):
        return "double chance"
    if side == "btts":
        return MARKET_LABEL["btts"]
    return MARKET_LABEL.get(f"goals_{side}", str(side))


def group_sides(key: str) -> tuple[str | None, frozenset]:
    """A per-group count's key ("NBA", "Soccer" or a market key) as (sport or None, sides or empty for every side)."""
    if key in SPORTS:
        return key, frozenset()
    return None, frozenset(MARKETS[key])


def in_group(key: str, sport: str | None, side: str | None) -> bool:
    g_sport, sides = group_sides(key)
    return (g_sport is None or sport == g_sport) and (not sides or side in sides)


def groups_overlap(a: str, b: str) -> bool:
    """Whether one pool row could count towards both groups (they must not, so every row has one group)."""
    sa, xa = group_sides(a)
    sb, xb = group_sides(b)
    if sa and sb:
        return sa == sb
    if sa or sb:                       # a sport and a market: overlap when that sport has one of the market's sides
        sport, sides = (sa, xb) if sa else (sb, xa)
        return bool(sides & NBA_SIDES) if sport == "NBA" else True
    return bool(xa & xb)


def group_label(key: str) -> str:
    return SPORT_LABEL[key] if key in SPORTS else MARKET_LABEL[key]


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

    @property
    def starts_at(self) -> float | None:
        """The minimum odds when they are the default (``START_ODDS``), not the user's own."""
        return self.min_odds if "min_odds" in self.defaults_used else None

    @property
    def free_sides(self) -> frozenset:
        """Goals lines the user named one by one ("over 0.5"): shown whatever they pay, unless the user sets the
        minimum odds too."""
        return frozenset(NAMED_LINES[m] for m in self.markets if m in NAMED_LINES)

    def price_required(self, sport: str) -> bool:
        """Whether a selection without a stored price is left out. Always with a combined-odds target, which multiplies
        stored prices. With odds limits of the user's own: always for the NBA, in an open search, and with a maximum
        alone. Otherwise it counts with what its chance is worth, 1 / chance (``accumulator.worth``): most football
        goals and every double chance are stored without a price."""
        if self.min_combined_odds is not None or self.max_combined_odds is not None:
            return True
        own_min = self.min_odds is not None and self.starts_at is None
        if not own_min and self.max_odds is None:
            return False
        return sport == "NBA" or self.count is None or not own_min

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sports"], d["markets"], d["defaults_used"] = list(self.sports), list(self.markets), list(self.defaults_used)
        d["market_counts"], d["open_sports"] = [list(g) for g in self.market_counts], list(self.open_sports)
        return d


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate(c: Constraints) -> Constraints:
    """``c`` unchanged if every field is valid; otherwise ConstraintError listing every problem."""
    p: list[str] = []
    if c.intent not in INTENTS:
        p.append(f"unknown request type {c.intent!r}")
    if not c.sports or any(s not in SPORTS for s in c.sports) or len(set(c.sports)) != len(c.sports):
        p.append("sports must be NBA and/or football")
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
    for name in ("min_odds", "max_odds", "min_combined_odds", "max_combined_odds"):
        v = getattr(c, name)
        if v is not None and (not _is_num(v) or v <= 1.0):
            p.append(f"{name.replace('_', ' ')} must be a decimal price above 1.00")
    if _is_num(c.min_odds) and _is_num(c.max_odds) and c.min_odds > c.max_odds:
        p.append("the minimum individual odds are above the maximum")
    if _is_num(c.min_combined_odds) and _is_num(c.max_combined_odds) and c.min_combined_odds > c.max_combined_odds:
        p.append("the minimum combined odds are above the maximum")
    if any(m not in MARKETS for m in c.markets):
        p.append("unknown market filter")
    p += _group_problems(c)
    if c.timezone != TIMEZONE:
        p.append(f"the operator works in {TIMEZONE} time")
    if c.intent == "proposal" and c.count is None:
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


def _group_problems(c: Constraints) -> list[str]:
    p: list[str] = []
    if not isinstance(c.market_counts, tuple) or not all(
            isinstance(g, tuple) and len(g) == 2 and isinstance(g[0], str) and isinstance(g[1], int)
            and not isinstance(g[1], bool) for g in c.market_counts):
        return ["the numbers per market must be pairs of a sport or market and a whole number"]
    keys = [k for k, _n in c.market_counts]
    if c.market_counts:
        if any(k not in SPORTS and k not in MARKETS for k, _n in c.market_counts):
            p.append("unknown sport or market in the numbers per market")
        elif len(set(keys)) != len(keys):
            p.append("a sport or market was given two numbers")
        elif any(groups_overlap(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]):
            p.append("the numbers per market overlap (one selection could count for two of them)")
        elif any(k in SPORTS and k not in c.sports for k in keys) or \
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
    for k in ("sports", "markets", "defaults_used", "open_sports"):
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


def describe(c: Constraints) -> list[str]:
    """The interpretation in plain words, one line per constraint, defaults marked."""
    d = set(c.defaults_used)
    tag = lambda k: " (Accumulator Lab default)" if k in d else ""   # noqa: E731
    sports = " and ".join(SPORT_LABEL[s] for s in c.sports)
    lines = [f"Sports: {sports}{' (both supported sports; none named)' if 'sports' in d else ''}"]
    if c.scope == "today":
        lines.append(f"Dates: today in {c.timezone} time only")
    elif c.scope == "tomorrow":
        lines.append(f"Dates: tomorrow in {c.timezone} time only")
    else:
        lines.append(f"Dates: the next {c.days} day{'s' if c.days != 1 else ''} from now"
                     f"{' (default)' if 'days' in d else ''}")
    if c.count is not None:
        lines.append(f"Selections: the first {c.count} that qualify, in the system's own order")
    lines.append(f"Minimum system probability per selection: {c.min_prob:.0%}{tag('min_prob')}")
    if c.min_odds is not None or c.max_odds is not None:
        line = "Individual odds: " + _range(c.min_odds, c.max_odds)
        if c.starts_at is not None:
            line += (f" ({c.starts_at:.2f} is the default minimum, "
                     + ("as in the Accumulator Builder" if c.starts_at == START_ODDS[0] else
                        f"as {START_ODDS[0]:.2f} would leave little room beside your other limits")
                     + ("; the goals lines you named are shown whatever they pay" if c.free_sides else "")
                     + "; say 'any odds' to see every pick)")
        lines.append(line)
        if c.min_odds is not None and any(not c.price_required(s) for s in c.sports):
            lines.append("A selection without a stored bookmaker price counts with what its chance is worth: 80% is 1.25")
    if c.min_combined_odds is not None or c.max_combined_odds is not None:
        lines.append("Combined odds target (reported, never optimised): "
                     + _range(c.min_combined_odds, c.max_combined_odds))
    if c.markets:
        lines.append("Markets: " + ", ".join(MARKET_LABEL[m] for m in c.markets))
    for s in c.open_sports:
        lines.append(f"{SPORT_LABEL[s]}: any market (no {SPORT_LABEL[s]} market was named; the market filter applies "
                     f"to {' and '.join(SPORT_LABEL[x] for x in c.sports if x != s) or 'the other sport'} only)")
    if c.market_counts:
        lines.append("Selections per group: " + ", ".join(f"{n} {group_label(k)}" for k, n in c.market_counts)
                     + " (each group in the system's own order; a group that falls short is never filled from "
                       "another)")
    if c.max_per_market is not None:
        lines.append(f"At most {c.max_per_market} selection{'s' if c.max_per_market != 1 else ''} per market (NBA "
                     "match winner, football match winner, draw, double chance, each goals line and both teams to "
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
