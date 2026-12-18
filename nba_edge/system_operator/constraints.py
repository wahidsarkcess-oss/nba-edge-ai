"""The operator's structured request: a strict schema, validated before anything is retrieved.

Every value is either typed by the user or a documented default from the existing Accumulator Lab (5-day window,
0.70 minimum leg probability, at most 20 legs). Defaults that were used are listed in ``defaults_used`` so the
interpretation shown to the user never hides one. ``from_dict`` is the only way structured input from anywhere other
than ``parser`` (for example a future AI provider) may enter: unknown fields and wrong types are refused, never
guessed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace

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
MARKETS = {"win": ("home", "away"), "draw": ("draw",), "double_chance": ("dc1x", "dc12", "dcx2")}
MARKET_LABEL = {"win": "match winner", "draw": "draw", "double_chance": "double chance"}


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
    if c.intent == "proposal":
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
