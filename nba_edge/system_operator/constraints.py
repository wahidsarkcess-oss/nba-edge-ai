"""The operator's structured request: a strict schema, validated before anything is retrieved.

Every value is either typed by the user or a documented default from the existing Accumulator Lab (5-day window,
0.70 minimum leg probability, at most 20 legs). Defaults that were used are listed in ``defaults_used`` so the
interpretation shown to the user never hides one. ``from_dict`` is the only way structured input from anywhere other
than ``parser`` (for example a future AI provider) may enter: unknown fields and wrong types are refused, never
guessed.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

API = 3   # interface version; must equal freshness.EXPECTED_API (see freshness.py)
SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)

# the Accumulator Lab's settings (app_pages/accumulator.py): days slider 1-5 (default 5), minimum leg probability
# slider 0.50-0.99 (default 0.70), at most 20 legs
DEFAULT_DAYS = 5
MAX_DAYS = 5
DEFAULT_MIN_PROB = 0.70
MIN_PROB_RANGE = (0.50, 0.99)
MAX_LEGS = 20
TIMEZONE = "Africa/Accra"

# the mixed slip supports exactly these pool sports (mixed_slip.SPORTS)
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
# goals markets: traceable only once their estimate is saved (goals_predictions, ~36 h before kick-off); further
# ahead the pool has only the goals screener's live estimates, which are never offered
GOALS_SIDES = frozenset({*GOAL_LINES.values(), "btts"})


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
    timezone: str = TIMEZONE
    defaults_used: tuple[str, ...] = field(default=())
    saved_query: SavedQuery | None = None    # saved-slip requests only: which saved slip is meant

    @property
    def needs_price(self) -> bool:
        """Any odds filter or target means a leg without a valid stored price cannot be judged, so it is excluded."""
        return any(v is not None for v in (self.min_odds, self.max_odds, self.min_combined_odds,
                                           self.max_combined_odds))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sports"], d["markets"], d["defaults_used"] = list(self.sports), list(self.markets), list(self.defaults_used)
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
        p.append(f"the window must be 1 to {MAX_DAYS} days (the Accumulator Lab's range)")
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


def from_dict(d: dict) -> Constraints:
    """Strict construction from plain data: unknown fields or wrong types are refused, then ``validate`` runs."""
    if not isinstance(d, dict):
        raise ConstraintError(["constraints must be an object"])
    known = {f.name for f in fields(Constraints)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ConstraintError([f"unknown field(s): {', '.join(unknown)}"])
    kw = dict(d)
    for k in ("sports", "markets", "defaults_used"):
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
        lines.append(f"Dates: the next {c.days} day{'s' if c.days != 1 else ''} from now{tag('days')}")
    if c.count is not None:
        lines.append(f"Selections: the first {c.count} that qualify, in the system's own order")
    lines.append(f"Minimum system probability per selection: {c.min_prob:.0%}{tag('min_prob')}")
    if c.min_odds is not None or c.max_odds is not None:
        lines.append("Individual odds: " + _range(c.min_odds, c.max_odds))
    if c.min_combined_odds is not None or c.max_combined_odds is not None:
        lines.append("Combined odds target (reported, never optimised): "
                     + _range(c.min_combined_odds, c.max_combined_odds))
    if c.markets:
        lines.append("Markets: " + ", ".join(MARKET_LABEL[m] for m in c.markets))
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
