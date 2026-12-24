"""From picks of the accumulator pool to one booking code, in steps the owner can follow.

  1. ``BookingDesk.prepare``   the picks (keys of ``accumulator.pool``, as they are: nothing is predicted or chosen here)
                               -> the bookmaker's fixtures -> the provider's plan. Makes no code: it uses data lookups.
  2. the page shows the ``Review``: every fixture, market, selection and price as the bookmaker has them.
  3. ``BookingDesk.generate``  only with the owner's ``Confirmation`` of exactly that review: the plan is checked once
                               more, and one request for the code is sent. This spends credits.

Nothing is guessed. A pick is refused unless its market is one of ``MARKETS``, exactly one fixture of the bookmaker has
both teams at that time, and the provider's answer names the same fixture, market, line and selection. One refused pick
stops the whole slip, so a code never holds fewer legs than were picked. Any change of the odds after the review stops
it too.

The provider's field names and values are those of its documentation (https://managebetcodes.app/docs, read
2026-12-24). An answer that looks different is refused, never interpreted.

A paid request is written down in a lasting record (``nba_edge.booking.ledger``) before it leaves the app, under the picks
themselves and not under the review. Without that record nothing is paid. A second tap, a second tab, another process or a
restarted app finds the entry, and a request with an unknown outcome blocks these picks until the provider says what became
of it (``look_up``) or the owner, who carries the risk, ends the block (``clear``). Nothing ends it by itself.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation

import pandas as pd

from nba_edge import accumulator as A
from nba_edge import mixed_slip as M
from nba_edge import sportybet_names as N
from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking.ledger import CREATED, FAILED, SENDING, UNKNOWN

# The bookmakers offered, by the provider's own key. The provider lists 1xBet Ghana for search, resolve and book, but
# that does not show that its codes load in the Ghana app: try the first code there before relying on it.
BOOKMAKERS = {"onexbet_gh": "1xBet Ghana"}
NEEDS = ("supports_book", "supports_search", "supports_resolve")     # flags of GET /bookmakers

# (app's sport, side of the leg) -> (provider's market key, its outcome, line). Keys and outcomes are the provider's
# catalogue (GET /v1/markets). A side that is not here is refused, never replaced by a similar market.
_FT = "football:full:goals:"
_RESULT, _DOUBLE, _GOALS = f"{_FT}result_3way:any", f"{_FT}double_chance:any", f"{_FT}total:any"
_BASKET = "basketball:full_incl_ot:points:"
_WINNER, _POINTS = f"{_BASKET}result_2way:any", f"{_BASKET}total:any"
MARKETS = {
    ("Soccer", "home"): (_RESULT, "home", None), ("Soccer", "draw"): (_RESULT, "draw", None),
    ("Soccer", "away"): (_RESULT, "away", None),
    ("Soccer", "dc1x"): (_DOUBLE, "1X", None), ("Soccer", "dc12"): (_DOUBLE, "12", None),
    ("Soccer", "dcx2"): (_DOUBLE, "X2", None),
    ("Soccer", "o05"): (_GOALS, "over", "0.5"), ("Soccer", "o15"): (_GOALS, "over", "1.5"),
    ("Soccer", "o25"): (_GOALS, "over", "2.5"), ("Soccer", "u35"): (_GOALS, "under", "3.5"),
    ("Soccer", "u45"): (_GOALS, "under", "4.5"), ("Soccer", "u55"): (_GOALS, "under", "5.5"),
    ("Soccer", "btts"): (f"{_FT}btts:any", "yes", None),
    ("Soccer", "h1o05"): ("football:h1:goals:total:any", "over", "0.5"),
    ("NBA", "home"): (_WINNER, "home", None), ("NBA", "away"): (_WINNER, "away", None),
    ("NCAAB", "home"): (_WINNER, "home", None), ("NCAAB", "away"): (_WINNER, "away", None),
}
PROVIDER_SPORT = {"Soccer": "football", "NBA": "basketball", "NCAAB": "basketball"}

MAX_LEGS = 20                                   # as in the Accumulator Builder, and the provider's limit of queries
KICKOFF_TOLERANCE = timedelta(minutes=30)       # the same two teams at another time are another fixture
EXPIRY_MARGIN = timedelta(seconds=60)           # a plan about to expire is not used: the record is written first
SEND_WITHIN = timedelta(seconds=90)             # a claim older than this is not used any more: the process was held up
STUCK_AFTER = timedelta(minutes=4)              # a request "being sent" for longer was interrupted: outcome unknown
CLEAR_AFTER = timedelta(minutes=10)             # no request can still be on its way when the owner may end a block
SEARCH_LIMIT = 10
# a second team, a women's or youth side, or a simulated game under the same two names
_OTHER_SIDE = re.compile(r"\b(women|woman|ladies|femin\w*|frauen|reserves?|youth|u-?\d{2}|under-?\d{2}|srl|simulated|cyber\w*|"
                         r"e-?soccer|e-?football|e-?basketball|esports?|virtual|2k\d*)\b|\((w|r|res)\)", re.IGNORECASE)

REASONS = {      # statuses of mixed_slip.validate -> what to tell the owner
    "malformed_leg": "This pick is incomplete. Remove it and pick it again.",
    "unsupported_sport": "Booking codes cover football, NBA and college basketball only.",
    "unsupported_soccer_pick": "This match has no draw estimate, so its pick can't be used.",
    "unsupported_market": "This market can't be booked from here. It is not replaced by another one.",
    "duplicate_match": "Another pick is from the same match. Keep only one.",
    "kickoff_unknown": "The kick-off time is missing, so the fixture can't be checked.",
    "expired": "This match has started.",
}
PICK_STATUS = {      # the provider's documented pick statuses other than "resolved"
    "ambiguous": "The provider found more than one possible match and did not choose. Remove this pick.",
    "not_found": "The provider can't find this pick at the bookmaker.",
    "market_missing": "The bookmaker has this match, but not this market or line.",
    "odds_changed": "The odds have changed. Check the selections again.",
    "not_bookable": "The bookmaker can't take this pick in a booking code.",
}


@dataclass(frozen=True)
class Leg:
    """One pick of the pool, with the provider's market for it."""
    key: str
    side: str
    match: str                    # for showing: home team first, football names as in the rest of the app
    competition: str
    pick: str
    t: pd.Timestamp
    names: tuple[tuple[str, str], ...]      # (home, away) to search for; other spellings follow the first
    sport: str                    # the provider's
    market_key: str
    outcome: str
    line: str | None
    prob: float | None = None
    reference_price: float | None = None    # the app's stored price: not this bookmaker's


@dataclass(frozen=True)
class Problem:
    key: str
    title: str
    message: str


@dataclass(frozen=True)
class Found:
    """A leg with the one fixture the bookmaker has for it."""
    leg: Leg
    event_id: str | int
    home: str
    away: str
    league: str
    kickoff: str


@dataclass(frozen=True)
class Line:
    """A leg of the review, as the bookmaker has it."""
    leg: Leg
    event_id: str
    home: str
    away: str
    league: str
    kickoff: pd.Timestamp
    market: str
    outcome: str
    line: str | None
    odds: Decimal


@dataclass(frozen=True)
class Review:
    id: str                       # made from the plan's id
    bookmaker: str
    plan_id: str
    lines: tuple[Line, ...]
    found: tuple[Found, ...]
    expires_at: pd.Timestamp
    fingerprint: str

    @property
    def combined_odds(self) -> Decimal:
        """The product of the odds shown, worked out by the app. Rounded down, as a bookmaker does."""
        total = Decimal(1)
        for x in self.lines:
            total *= x.odds
        return total.quantize(Decimal("0.01"), rounding="ROUND_DOWN")


@dataclass(frozen=True)
class Confirmation:
    """The owner's yes to one review. ``accepts_cost``: they were told what it costs and ticked the box."""
    review_id: str
    accepts_cost: bool
    after_attempt: int = 0        # the last paid request for these picks that the owner knew of (0: none)
    another: bool = False         # they want one more code although these picks have one


@dataclass(frozen=True)
class Preparation:
    review: Review | None
    problems: tuple[Problem, ...] = ()


class ConfirmationRequired(ValueError):
    """No code without the owner's explicit yes to this review."""


class ReviewOutdated(ValueError):
    """The review can't be used any more: check the selections again. No code was requested."""


class TooEarly(ValueError):
    """The request may still be on its way."""


# ---------------------------------------------------------------- the picks
def fingerprint(bookmaker: str, picks: Iterable[tuple[str, str]]) -> str:
    """What one booking is, for the lasting record: the same picks at the same bookmaker have the same fingerprint, in any
    order, on any day and in any process. It holds nothing of the check, the plan or the odds. ``picks``: (key, side) pairs, because
    a refreshed prediction can switch the side of an NBA leg under the same key."""
    text = "|".join([bookmaker, *sorted(f"{k}={s}" for k, s in picks)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _market(sport: str, side: str) -> tuple[str, str, str | None] | None:
    if sport == "NCAAB" and (points := A.points_line(side)):
        return _POINTS, points[0], f"{points[1]:g}"
    return MARKETS.get((sport, side))


def _pair(match: str | None) -> tuple[str, str] | None:
    home, sep, away = (match or "").partition(" vs ")
    return (N.plain(home).strip(), N.plain(away).strip()) if sep and home.strip() and away.strip() else None


def legs_from_pool(keys: Iterable[str], pool: pd.DataFrame, now: datetime | None = None) -> tuple[list[Leg], list[Problem]]:
    """The picked rows of ``accumulator.pool`` as legs, and why the others can't be used. The checks are those of the
    mixed slip (``mixed_slip.build`` and ``validate``); the pool is not changed."""
    keys = list(dict.fromkeys(keys))
    slip, missing = M.build(keys, pool)
    problems = [Problem(k, "A pick that is no longer listed", "It has started or is off the app's list. Remove it.")
                for k in missing]
    if len(keys) > MAX_LEGS:
        return [], [*problems, Problem("", "Too many picks", f"A booking code can have {MAX_LEGS} picks at most here.")]
    legs = []
    rows = {r["key"]: r for r in pool.to_dict(orient="records")} if len(slip) else {}
    checked = M.validate(slip, now=now)
    for r in checked.to_dict(orient="records"):
        shown = N.row(rows[r["key"]])
        title = str(shown.get("match") or "An incomplete pick")
        if r["blocking"]:
            problems.append(Problem(r["key"], title, REASONS.get(r["status"], REASONS["malformed_leg"])))
            continue
        market = _market(r["sport"], r["side"])
        pairs = [_pair(M.sportybet_match(r["sport"], r["match"])), _pair(r["sb_match"])]
        names = tuple(dict.fromkeys(p for p in pairs if p))
        if market is None or not names:
            problems.append(Problem(r["key"], title, REASONS["unsupported_market"]))
            continue
        legs.append(Leg(r["key"], r["side"], title, str(shown.get("competition") or ""), str(shown.get("market") or ""),
                        pd.Timestamp(r["t"]), names, PROVIDER_SPORT[r["sport"]], *market, prob=r["model_prob"],
                        reference_price=M._reference(r["reference_price"])))
    return legs, problems


# ---------------------------------------------------------------- the bookmaker's fixtures
def _utc(value) -> pd.Timestamp | None:
    """A time from the provider. One without a time zone is not trusted."""
    try:
        t = pd.Timestamp(value) if isinstance(value, str) and value else None
    except (ValueError, OverflowError):
        return None
    return t.tz_convert("UTC") if t is not None and not pd.isna(t) and t.tzinfo is not None else None


def _words(name) -> set[str]:
    return set(re.findall(r"\w+", N.plain(str(name)).lower()))


def _swapped(names: tuple[tuple[str, str], ...], home, away) -> bool:
    """Whether the two teams stand the other way round there, so that home and away would mean the other team."""
    h, a = _words(home), _words(away)
    straight = max(len(_words(x) & h) + len(_words(y) & a) for x, y in names)
    crossed = max(len(_words(x) & a) + len(_words(y) & h) for x, y in names)
    return crossed > straight


def _recognised(names: tuple[tuple[str, str], ...], home, away) -> bool:
    """At least one of the two teams shares a word with the name the app has for it."""
    return any(_words(x) & _words(home) or _words(y) & _words(away) for x, y in names)


def _another_side(leg: Leg, *texts) -> bool:
    ours = " ".join([*(f"{x} {y}" for x, y in leg.names), leg.competition])
    return bool(_OTHER_SIDE.search(" ".join(map(str, texts)))) and not _OTHER_SIDE.search(ours)


NO_MATCH = "The provider can't find this match at the bookmaker."
LOOSE = "Ambiguous: the provider only found similar names, not both teams. Refused."
OTHER_ORDER = "The bookmaker lists the two teams the other way round, so home and away can't be trusted. Refused."


def match_fixture(leg: Leg, result: dict) -> tuple[Found | None, str]:
    """The one event of a search result that is this leg's fixture, or why there is none. Only an event with both teams
    ("exact"), not started and at the leg's kick-off time counts; a near miss is never taken."""
    events = result.get("events")
    if not isinstance(events, list):
        return None, "The provider's answer can't be read, so this pick is refused."
    if result.get("has_more") is True:
        return None, "Ambiguous: the provider has too many matches for these teams, so none is chosen."
    exact = [e for e in events if isinstance(e, dict) and e.get("confidence") == "exact" and e.get("live") is not True
             and not _another_side(leg, e.get("home"), e.get("away"), e.get("league"))]
    near = {}
    for e in exact:
        t = _utc(e.get("kickoff"))
        if t is not None and abs(t - leg.t) <= KICKOFF_TOLERANCE and isinstance(e.get("event_id"), (str, int)):
            near.setdefault(str(e["event_id"]), e)
    if len(near) > 1:
        return None, f"Ambiguous: the bookmaker lists this match {len(near)} times, so none is chosen."
    if not near:
        if exact:
            return None, "The bookmaker has these teams at another time, so it may be another match. Refused."
        if events:
            return None, LOOSE
        return None, NO_MATCH
    [e] = near.values()
    if e.get("bookable") is not True:
        return None, PICK_STATUS["not_bookable"]
    if _swapped(leg.names, e.get("home"), e.get("away")):
        return None, OTHER_ORDER
    if not _recognised(leg.names, e.get("home"), e.get("away")):
        return None, LOOSE
    return Found(leg, e["event_id"], str(e.get("home")), str(e.get("away")), str(e.get("league") or ""), e["kickoff"]), ""


def _query(leg: Leg, names: tuple[str, str]) -> dict:
    return {"q": f"{names[0]} vs {names[1]}", "from": f"{leg.t - timedelta(days=1):%Y-%m-%d}",
            "to": f"{leg.t + timedelta(days=1):%Y-%m-%d}", "limit": SEARCH_LIMIT}


# ---------------------------------------------------------------- the provider's plan
def _decimal(value) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        x = Decimal(str(value).strip())
    except InvalidOperation:
        return None
    return x if x.is_finite() else None


def _pick(f: Found, odds: Decimal | None = None) -> dict:
    """A pick as the provider's documentation writes one."""
    pick = {"event_id": f.event_id, "home_team": f.home, "away_team": f.away, "league": f.league, "kickoff": f.kickoff,
            "key": f.leg.market_key, "outcome": f.leg.outcome}
    if f.leg.line is not None:
        pick["line"] = f.leg.line
    if odds is not None:
        pick["odds"] = str(odds)
    return pick


def _dict(x) -> dict:
    return x if isinstance(x, dict) else {}


def check_pick(f: Found, item: dict) -> tuple[Line | None, str]:
    """The provider's answer for one pick as a line of the review, if it is exactly the pick that was asked for."""
    leg, status = f.leg, item.get("status")
    if status != "resolved":
        return None, PICK_STATUS.get(str(status), "The provider's answer for this pick can't be read, so it is refused.")
    event, market, outcome = _dict(item.get("event")), _dict(item.get("market")), _dict(item.get("outcome"))
    line, wanted = _decimal(market.get("line")), _decimal(leg.line)
    odds, kickoff = _decimal(outcome.get("odds")), _utc(event.get("kickoff")) or _utc(f.kickoff)
    if item.get("confidence") != "exact" or str(event.get("id")) != str(f.event_id) \
            or _swapped(leg.names, event.get("home"), event.get("away")):
        return None, "Ambiguous: the provider matched this pick to another fixture, or not exactly. Refused."
    if market.get("key") != leg.market_key or line != wanted or outcome.get("canonical") != leg.outcome:
        return None, "The provider matched this pick to another market, line or selection. Refused."
    if item.get("bookable") is not True:
        return None, PICK_STATUS["not_bookable"]
    if odds is None or odds <= 1:
        return None, "The bookmaker shows no usable odds for this pick. Refused."
    return Line(leg, str(f.event_id), str(event.get("home")), str(event.get("away")), str(event.get("league") or f.league),
                kickoff, str(market.get("display") or leg.market_key), leg.outcome, leg.line, odds), ""


def _unreadable() -> C.ApiError:
    return C.ApiError("Manage Bet Codes sent an answer the app can't read. No code was requested.", "bad_response")


# ---------------------------------------------------------------- the steps
def shown_status(record: L.Record, now: datetime) -> str:
    """The status to show: a request that has been "sending" for long was interrupted, so its outcome is unknown."""
    return UNKNOWN if record.status == SENDING and now - record.at > STUCK_AFTER else record.status


class BookingDesk:
    """The steps above. ``guard`` is called before every call to the provider and every use of the record, and must raise
    unless the owner is asking."""

    def __init__(self, client: C.ManageBetCodes, guard: Callable[[], None], ledger: L.Ledger,
                 now: Callable[[], datetime] = lambda: datetime.now(UTC)):
        self.client, self.guard, self.ledger, self.now = client, guard, ledger, now

    def check_bookmaker(self, bookmaker: str) -> None:
        """Raise ``ApiError`` unless the app offers this bookmaker and the provider lists it for search and booking."""
        self.guard()
        if bookmaker not in BOOKMAKERS:
            raise C.ApiError("This bookmaker is not offered here.", "unsupported_bookmaker")
        listed = self.client.bookmakers().get("bookmakers")
        row = next((x for x in listed if isinstance(x, dict) and x.get("key") == bookmaker), None) \
            if isinstance(listed, list) else None
        if row is None or any(row.get(flag) is not True for flag in NEEDS):
            raise C.ApiError(f"The provider does not list {BOOKMAKERS[bookmaker]} for booking codes right now.",
                             "book_unsupported")

    def _fixtures(self, bookmaker: str, legs: list[Leg]) -> tuple[list[Found], list[Problem]]:
        found: dict[str, Found] = {}
        why: dict[str, str] = {}
        for sport in dict.fromkeys(x.sport for x in legs):
            for spelling in range(max(len(x.names) for x in legs)):       # another spelling only where no match had both teams
                ask = [x for x in legs if x.sport == sport and x.key not in found and spelling < len(x.names)
                       and why.get(x.key, NO_MATCH) in (NO_MATCH, LOOSE)]
                if not ask:
                    continue
                self.guard()
                results = self.client.search(bookmaker, sport, [_query(x, x.names[spelling]) for x in ask]).get("results")
                if not isinstance(results, list) or len(results) != len(ask):
                    raise _unreadable()
                for leg, result in zip(ask, results, strict=True):
                    f, reason = match_fixture(leg, _dict(result))
                    if f:
                        found[leg.key] = f
                    elif spelling == 0 or reason != NO_MATCH:
                        why[leg.key] = reason
        return ([found[x.key] for x in legs if x.key in found],
                [Problem(x.key, x.match, why[x.key]) for x in legs if x.key not in found])

    def _plan(self, bookmaker: str, found: list[Found], odds: list[Decimal] | None = None,
              ) -> tuple[Review | None, list[Problem]]:
        self.guard()
        prices = odds or [None] * len(found)
        data = self.client.resolve(bookmaker, [_pick(f, o) for f, o in zip(found, prices, strict=True)])
        items = data.get("picks")
        items = [x for x in items if isinstance(x, dict) and type(x.get("index")) is int] if isinstance(items, list) else []
        by_index = {x["index"]: x for x in items}
        if len(items) != len(found) or set(by_index) != set(range(len(found))):
            raise _unreadable()
        lines, problems = [], []
        for i, f in enumerate(found):
            line, reason = check_pick(f, by_index[i])
            if line:
                lines.append(line)
            else:
                problems.append(Problem(f.leg.key, f.leg.match, reason))
        if problems:
            return None, problems
        plan, expires = data.get("plan_id"), _utc(data.get("expires_at"))
        if data.get("status") != "ready" or not isinstance(plan, str) or not 0 < len(plan) <= 128 or expires is None \
                or _dict(data.get("bookmaker")).get("key") != bookmaker:
            raise _unreadable()
        return Review(hashlib.sha256(plan.encode("utf-8")).hexdigest()[:32], bookmaker, plan, tuple(lines), tuple(found),
                      expires, fingerprint(bookmaker, ((f.leg.key, f.leg.side) for f in found))), []

    def prepare(self, keys: Iterable[str], pool: pd.DataFrame, bookmaker: str) -> Preparation:
        """Find and check every pick at the bookmaker. A review only if all of them pass. Makes no code."""
        self.guard()
        legs, problems = legs_from_pool(keys, pool, self.now())
        if problems or not legs:
            return Preparation(None, tuple(problems))
        self.check_bookmaker(bookmaker)
        found, problems = self._fixtures(bookmaker, legs)
        if problems:
            return Preparation(None, tuple(problems))
        events = [str(f.event_id) for f in found]
        if len(set(events)) != len(events):
            raise _unreadable()
        review, problems = self._plan(bookmaker, found)
        return Preparation(review, tuple(problems))

    def _still_valid(self, review: Review) -> None:
        now = pd.Timestamp(self.now())
        if now + EXPIRY_MARGIN >= review.expires_at:
            raise ReviewOutdated("This check is more than 10 minutes old. Check the selections again.")
        if any(min(x.leg.t, x.kickoff) <= now for x in review.lines):
            raise ReviewOutdated("One of the matches has started. Check the selections again.")

    def _look_again(self, review: Review) -> Review:
        """A fresh plan for the same slip with exactly the reviewed odds and times, or ``ReviewOutdated``. The provider
        allows small moves of the odds ("tolerance"); the owner's yes does not."""
        try:
            fresh, problems = self._plan(review.bookmaker, list(review.found), [x.odds for x in review.lines])
        except C.ApiError as e:
            raise ReviewOutdated(str(e)) from None
        if fresh is None:
            raise ReviewOutdated(f"No code was requested. {problems[0].title}: {problems[0].message}")
        if [(x.event_id, x.odds, x.kickoff) for x in fresh.lines] != [(x.event_id, x.odds, x.kickoff) for x in review.lines]:
            raise ReviewOutdated(C.MESSAGES["odds_changed"])
        self._still_valid(fresh)
        return fresh

    def generate(self, review: Review, confirmation: Confirmation | None, picks: str) -> L.Record:
        """SPENDS CREDITS, once. ``picks``: the fingerprint of the picks on the page now, which must be the reviewed ones.

        Raises, with nothing sent, unless the owner confirmed exactly this review and the lasting record allows and holds
        the request. Otherwise returns what became of it; an unknown outcome is kept as unknown and is never tried again."""
        self.guard()
        if confirmation is None or confirmation.accepts_cost is not True or confirmation.review_id != review.id:
            raise ConfirmationRequired("Tick the box to confirm this slip and its cost first.")
        if picks != review.fingerprint:
            raise ReviewOutdated("Your picks have changed since this check. Check the selections again.")
        self._still_valid(review)
        L.allowed(self.ledger.records(), review.fingerprint, confirmation.after_attempt, confirmation.another)
        fresh = self._look_again(review)
        self.guard()
        # from here on the request counts as sent, whatever happens to this process
        record = self.ledger.claim(review.fingerprint, review.bookmaker, tuple(_words_for(x.leg) for x in review.lines),
                                   str(review.combined_odds), self.now(), confirmation.after_attempt, confirmation.another)
        if self.now() - record.at > SEND_WITHIN:
            return self._settle(record, FAILED, message="Saving the record took too long, so no code was requested.")
        try:
            data = self.client.book(review.bookmaker, fresh.plan_id, record.idempotency_key)
        except C.OutcomeUnknown as e:
            return self._settle(record, UNKNOWN, message=str(e), request_id=e.request_id, operation_id=e.operation_id)
        except C.ApiError as e:
            return self._settle(record, FAILED, message=str(e), request_id=e.request_id)
        except BaseException:
            self._settle(record, UNKNOWN, message=C.UNKNOWN)
            raise
        return self._settle(record, CREATED, **self._created(review, data))

    def _settle(self, record: L.Record, status: str, **found) -> L.Record:
        """Save the outcome. If that fails, it is shown now, and the saved claim goes on blocking these picks."""
        try:
            return self.ledger.finish(record, status, **found)
        except L.LedgerUnavailable:
            found["warnings"] = (*found.get("warnings", ()), "This outcome could not be saved in the booking record. Until you look "
                                 "it up, these picks stay blocked." + (" Copy the code now." if status == CREATED else ""))
            return replace(record, status=status, **found)

    def _created(self, review: Review, data: dict) -> dict:
        """The documented answer of POST /book. Whatever does not fit the review becomes a warning: the code exists."""
        code, total, warnings = data["code"].strip(), _decimal(data.get("total_odds")), []
        verified = data.get("verified") if isinstance(data.get("verified"), bool) else None
        if _dict(data.get("bookmaker")).get("key") != review.bookmaker:
            warnings.append("The provider did not confirm the bookmaker of this code.")
        if data.get("failures"):
            warnings.append("The provider reports picks that are not in the code. Do not use it before you have compared it.")
        if isinstance(data.get("picks"), list) and len(data["picks"]) != len(review.lines):
            warnings.append("The code does not have the same number of picks as your slip. Compare them before you use it.")
        if total is not None and abs(total - review.combined_odds) > Decimal("0.005") * review.combined_odds:
            warnings.append(f"The provider gives combined odds of {total}, not the {review.combined_odds} you confirmed.")
        if not re.fullmatch(r"[A-Za-z0-9]{3,32}", code):
            warnings.append("The code does not look like a usual booking code.")
        return {"code": code, "verified": verified, "total_odds": "" if total is None else str(total),
                "credits": _count(_dict(data.get("billing")).get("price")), "request_id": C._token(data.get("request_id")),
                "warnings": tuple(warnings)}

    # ------------------------------------------------------------ after an unknown outcome
    def look_up(self, record: L.Record) -> tuple[L.Record, str]:
        """Ask the provider what became of a request with an unknown outcome: by its number if there is one, else by its
        Idempotency-Key. Free, and it never makes a code. Returns the record as it is now and what the provider said, in a
        sentence. Only a clear "succeeded" or "failed" for exactly this request ends the block."""
        self.guard()
        now = self.now()
        record = L.latest([r for r in self.ledger.records() if r.attempt == record.attempt], record.booking) or record
        if record.status not in L.BLOCKING:
            return record, ""
        if shown_status(record, now) == SENDING:
            raise TooEarly("This request may still be on its way. Look again in a few minutes.")
        try:
            row = self.client.operation(record.operation_id) if record.operation_id else \
                self._only_row(self.client.operations(record.idempotency_key))
        except C.ApiError as e:
            if e.status is None and e.code != "bad_response" or e.status in (401, 403, 408, 429) or (e.status or 0) >= 500:
                raise                                        # nobody answered the question
            return record, "The provider's answer doesn't settle it."
        if row is None:
            return record, "The provider has no entry for this request. That does not prove that nothing was charged."
        if not self._is_about(row, record):
            return record, "The provider's answer doesn't clearly belong to this request, so it is not used."
        code, number = row.get("destination_code"), C._token(row.get("operation_id"))
        if row.get("status") == "succeeded" and isinstance(code, str) and code.strip():
            return self.ledger.finish(record, CREATED, code=code.strip(), message="", operation_id=number,
                                      credits=_count(row.get("credits")), warnings=(
                "This code was found afterwards, so the provider's check of it is not known. Compare every pick before you use it.",
            )), "The code had been created."
        if row.get("status") == "failed":
            return self.ledger.finish(record, FAILED, message="The provider says that no code was created.",
                                      operation_id=number), "No code had been created."
        if number and number != record.operation_id:
            record = self.ledger.finish(record, UNKNOWN, operation_id=number)
        return record, "The provider doesn't know the outcome yet either."

    @staticmethod
    def _only_row(data: dict) -> dict | None:
        """The one entry of a list answer; None for an empty list. The documentation describes the entries but not the name
        of the list that holds them, so it is the answer's only list. Anything else can't be read."""
        lists = [x for x in data.values() if isinstance(x, list)]
        if len(lists) != 1 or len(lists[0]) > 1 or not all(isinstance(x, dict) for x in lists[0]):
            raise _unreadable()
        return lists[0][0] if lists[0] else None

    @staticmethod
    def _is_about(row: dict, record: L.Record) -> bool:
        """Whether an entry of the provider's ledger is this request: a booking at this bookmaker, under the number the
        app was given or, without one, started when the app sent it."""
        if row.get("action") != "book" or _dict(row.get("target")).get("key", record.bookmaker) != record.bookmaker:
            return False
        if record.operation_id:
            return row.get("operation_id") == record.operation_id
        t = _utc(row.get("created_at"))
        return t is not None and record.at - timedelta(minutes=2) <= t <= record.at + CLEAR_AFTER

    def clear(self, record: L.Record, accepts_risk: bool) -> tuple[L.Record, str]:
        """End a block on the owner's own word. They take the risk that a code exists and was paid for. The provider is
        asked once more first: if it knows the outcome, that counts and nothing is cleared."""
        self.guard()
        if accepts_risk is not True:
            raise ConfirmationRequired("Tick the box first.")
        if self.now() - record.at < CLEAR_AFTER:
            raise TooEarly("A block can be ended 10 minutes after the request at the earliest.")
        now, said = self.look_up(record)
        if now.status not in L.BLOCKING:
            return now, said
        return self.ledger.finish(now, L.CLEARED, message="You ended this block yourself. Its outcome was never known."), said


def _words_for(leg: Leg) -> str:
    return f"{leg.pick} · {leg.match}"


def _count(x) -> int | None:
    return x if type(x) is int else None
