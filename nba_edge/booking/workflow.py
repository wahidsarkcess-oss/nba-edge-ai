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

A fixture is found by what it is: its two teams, competition and kick-off (``nba_edge.booking.matching``). How many results a
search brings and in which order means nothing: an answer can have fewer than were asked for. A pick without a result of its
own is named and refused, and never gets the one of another pick. A long list comes in pages. No match is taken from a list
that was not read to its end, because the right one could be missing or be there twice.

With a ``Memory`` (``nba_edge.booking.memory``) a match that was found a short while ago is not searched for again. That spares the search
and nothing else: the odds step and every check of its answer are the same, and stricter in one point (see ``check_pick``). A match that is
refused there is forgotten, so that the next check looks it up anew.

The provider's field names and values are those of its documentation (https://managebetcodes.app/docs, read
2026-12-24). An answer that looks different is refused, never interpreted, and the error says what was missing.

A paid request is written down in a lasting record (``nba_edge.booking.ledger``) before it leaves the app, under the picks
themselves and not under the review. Without that record nothing is paid. A second tap, a second tab, another process or a
restarted app finds the entry, and a request with an unknown outcome blocks these picks until the provider says what became
of it (``look_up``) or the owner, who carries the risk, ends the block (``clear``). Nothing ends it by itself.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from itertools import islice, product

import pandas as pd

from nba_edge import accumulator as A
from nba_edge import code_markets as B
from nba_edge import mixed_slip as M
from nba_edge import sportybet_names as N
from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import matching as X
from nba_edge.booking import usage as U
from nba_edge.booking.answers import TOO_MUCH, Incomplete
from nba_edge.booking.ledger import CREATED, FAILED, SENDING, UNKNOWN
from nba_edge.booking.memory import Memory

# The bookmakers offered, by the provider's own keys. That the provider lists one for search, resolve and book does not show that its
# codes load in the Ghana app: the page says for which one that has been seen.
SPORTYBET, ONEXBET = "sportybet_gh", "onexbet_gh"
BOOKMAKERS = {SPORTYBET: "SportyBet Ghana", ONEXBET: "1xBet Ghana"}
NEEDS = ("supports_book", "supports_search", "supports_resolve")     # flags of GET /bookmakers
AHEAD = {SPORTYBET: timedelta(days=7)}          # how far its list goes: "window_days" is 7 in the documentation, the app's picks go further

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
    ("Soccer", "dcx2"): (_DOUBLE, "2X", None),                       # draw or away: the catalogue has no "X2"
    ("Soccer", "o05"): (_GOALS, "over", "0.5"), ("Soccer", "o15"): (_GOALS, "over", "1.5"),
    ("Soccer", "o25"): (_GOALS, "over", "2.5"), ("Soccer", "u35"): (_GOALS, "under", "3.5"),
    ("Soccer", "u45"): (_GOALS, "under", "4.5"), ("Soccer", "u55"): (_GOALS, "under", "5.5"),
    ("Soccer", "btts"): (f"{_FT}btts:any", "yes", None),
    ("Soccer", "h1o05"): ("football:h1:goals:total:any", "over", "0.5"),
    ("NBA", "home"): (_WINNER, "home", None), ("NBA", "away"): (_WINNER, "away", None),
    ("NCAAB", "home"): (_WINNER, "home", None), ("NCAAB", "away"): (_WINNER, "away", None),
} | {("Soccer", side): name for side, name in B.NAMES.items()}          # the other football markets that have an exact match there
PROVIDER_SPORT = {"Soccer": "football", "NBA": "basketball", "NCAAB": "basketball"}

MAX_LEGS = 50                                   # as in the Accumulator Builder, and the most that the provider takes for one code
KICKOFF_TOLERANCE = timedelta(minutes=30)       # the same two teams at another time are another fixture
MAX_ODDS = 1_000_000                            # of one pick: far above any real price, so what is higher is an error
LONGEST_NUMBER = 1_000                          # signs. Some builds of Python stop with an error at 4300 digits, others do not
PLAN_LASTS = timedelta(minutes=11)              # the ten minutes that the provider promises, and one for two clocks that differ
EXPIRY_MARGIN = timedelta(seconds=60)           # a plan about to expire is not used: the record is written first
SEND_WITHIN = timedelta(seconds=90)             # a claim older than this is not used any more: the process was held up
STUCK_AFTER = timedelta(minutes=4)              # a request "being sent" for longer was interrupted: outcome unknown
CLEAR_AFTER = timedelta(minutes=10)             # no request can still be on its way when the owner may end a block
SEARCH_LIMIT = 50                               # matches on one page of a list, the most the provider sends for one question
SEARCH_PAGES = 4                                # pages of one list at most: each is one of the owner's data lookups
SEARCH_AT_ONCE = 4                              # questions in one request: it sends 200 matches at most for all of them together
SEARCH_CALLS = 9                                # requests of one check: its smallest plan allows 10 a minute, and one is for the odds
LONG_CALLS = 17                                 # of one for more than C.LONG new matches: Starter allows 20, and the code takes two more
PAGE_REFUSED = (400, 404, 409, 422)             # the provider refuses this page of a list, for example because the list has changed
EVENT = ("event_id", "home", "away", "league", "kickoff", "confidence", "bookable")      # what the app needs of a found event
PICK = ("event", "market", "outcome", "confidence", "bookable")                         # and of a pick in the provider's plan
# a second team, a women's or youth side, a simulated or a small-sided game under the same two names
_OTHER_SIDE = re.compile(r"\b(women|woman|ladies|femin\w*|frauen|reserves?|youth|u-?\d{2}|under-?\d{2}|srl|simulated|cyber\w*|"
                         r"e-?soccer|e-?football|e-?basketball|esports?|virtual|2k\d*|short football|mini-?football|futsal|\d+x\d+)\b"
                         r"|\((w|r|res)\)", re.IGNORECASE)
_HALVED = "a text with a broken character"
# a time without a time zone, or with one that is written twice, as some servers make it: "2026-12-26T15:51:07.123456", "...+00:00Z"
_NO_ZONE = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,9})?)?)(?:\+00:00Z)?")

REASONS = {      # statuses of mixed_slip.validate -> what to tell the owner
    "malformed_leg": "This pick is incomplete. Remove it and pick it again.",
    "unsupported_sport": "Booking codes cover football, NBA and college basketball only.",
    "unsupported_soccer_pick": "This match has no draw estimate, so its pick can't be used.",
    "unsupported_market": "This market can't be booked from here. It is not replaced by another one.",
    "sportybet_only": "The rules of this market were only compared with SportyBet's. Remove it, or choose SportyBet Ghana.",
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
NOTES = {      # what the app itself writes into the record of a request, beside the messages of nba_edge.booking.client; see saved()
    "bookmaker": "The provider did not confirm the bookmaker of this code.",
    "failures": "The provider reports picks that are not in the code. Do not use it before you have compared it.",
    "picks": "The code does not have the same number of picks as your slip. Compare them before you use it.",
    "code": "The code does not look like a usual booking code.",
    "rest": "The app could not read the rest of the provider's answer. Compare every pick before you use the code.",
    "gap": "A text in the provider's answer that looks like the API key was left out, so the app could not compare all of it. "
           "Compare every pick before you use the code.",
    "key": "The provider sent text that looks like your API key. The app left it out, so it is neither shown nor saved.",
    "late": "Saving the record took too long, so no code was requested.",
    "found": "This code was found afterwards, so the provider's check of it is not known. Compare every pick before you use it.",
    "none": "The provider says that no code was created.",
    "ended": "You ended this block yourself. Its outcome was never known.",
}
_OWN = frozenset((*NOTES.values(), *C.MESSAGES.values(), *C.FORMER, C.UNKNOWN, C.UNUSED, *(C.UNREAD.format(x) for x in TOO_MUCH),
                  L.NOT_SAVED))
IN_THE_RECORD = (f"This record holds text that looks like your API key, so it is not shown. It is still in {L.FILE} in your private "
                 "repository.")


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
    """A pick that did not pass. ``facts``: what the provider's answer says, by the names of its fields, for support. ``again``: nothing speaks
    against it. The check had no request left for it, and the next one goes on with it."""
    key: str
    title: str
    message: str
    facts: str = ""
    again: bool = False


@dataclass(frozen=True)
class Found:
    """A leg with the one fixture the bookmaker has for it."""
    leg: Leg
    event_id: str | int
    home: str
    away: str
    league: str
    kickoff: str
    remembered: bool = False      # from an earlier check: this one did not search for it


@dataclass(frozen=True)
class Miss:
    """Why a leg has no fixture, or the provider's plan no line for it. ``facts``: see Problem. ``respell``: another spelling of the teams
    may find it."""
    reason: str
    facts: str = ""
    respell: bool = False


@dataclass(frozen=True)
class Result:
    """One result of a search. ``legs``: the keys of the legs it is about, going by its events and by the question it repeats; empty if
    neither tells."""
    events: tuple[dict, ...]
    more: bool                    # there are more events than it holds
    legs: frozenset[str]
    incomplete: bool = False      # a text in it looked like the API key and was taken out
    asked: str = ""               # the key of the leg whose question it answers, if that is certain
    question: object = None       # the question as it repeats it
    goes_on: int = 0              # where its next page begins, if it says so
    mark: str = ""                # the provider's mark for this list, for asking for the next page
    changed: bool = False         # the provider has another list by now, so the next page is not to be had
    withheld: bool = False        # a part of the API key was in an answer that brought it, so nothing of it is remembered

    def and_then(self, page: Result) -> Result:
        """The list with its next page."""
        return replace(page, events=self.events + page.events, legs=self.legs | page.legs, incomplete=self.incomplete or page.incomplete,
                       withheld=self.withheld or page.withheld)


@dataclass
class _SoFar:
    """What a check has asked for and what is known about the answers."""
    spare: int                    # requests that are left for the further pages of long lists and for other spellings
    left: set[str] = field(default_factory=set)          # the keys of the legs that one of these was missing for
    data: dict = field(default_factory=dict)             # the last answer
    notes: list[str] = field(default_factory=list)
    gaps: dict = field(default_factory=dict)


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
    warnings: tuple[str, ...] = ()       # what the record of a booking made from it has to say as well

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
    details: C.Details = C.Details()        # the provider's answer that did not do, or had a part of the API key in it, if there is one


class ConfirmationRequired(ValueError):
    """No code without the owner's explicit yes to this review."""


class ReviewOutdated(ValueError):
    """The review can't be used any more: check the selections again. No code was requested."""

    def __init__(self, message: str, details: C.Details | None = None, next_step: str = ""):
        super().__init__(message)
        self.details, self.next_step = details or C.Details(), next_step


class TooEarly(ValueError):
    """The request may still be on its way."""


class Said(str):
    """What came of a look-up, in a sentence. ``details``: what is known about an answer that did not settle the request."""
    details = C.Details()

    @classmethod
    def of(cls, text: str, details: C.Details, **more) -> Said:
        said = cls(text)
        said.details = replace(details, **more)
        return said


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
            problems.append(Problem(r["key"], title, B.why_not(r["side"]) or REASONS["unsupported_market"]))
            continue
        legs.append(Leg(r["key"], r["side"], title, str(shown.get("competition") or ""), str(shown.get("market") or ""),
                        pd.Timestamp(r["t"]), names, PROVIDER_SPORT[r["sport"]], *market, prob=r["model_prob"],
                        reference_price=M._reference(r["reference_price"])))
    return legs, problems


def _legs(keys: Iterable[str], pool: pd.DataFrame, bookmaker: str, now: datetime) -> tuple[list[Leg], list[Problem]]:
    """``legs_from_pool`` with the names in the order in which this bookmaker is asked for them."""
    legs, problems = legs_from_pool(keys, pool, now)
    if bookmaker != SPORTYBET and (rules := [x for x in legs if B.checked_at_sportybet_only(x.side)]):
        problems = [*problems, *(Problem(x.key, x.match, REASONS["sportybet_only"]) for x in rules)]
        legs = [x for x in legs if x not in rules]
    if bookmaker == SPORTYBET:                                            # its own names first: the other spelling costs a lookup more
        legs = [replace(x, names=x.names[::-1]) for x in legs]
    return legs, problems


def lookups(keys: Iterable[str], pool: pd.DataFrame, bookmaker: str, memory: Memory | None, now: datetime) -> int:
    """About how many data lookups a check of these picks will use: one for the odds of each, and one for each match that is not remembered.
    More if a list is long or a team has to be looked for under a second name."""
    keys = list(keys)
    legs, _ = _legs(keys, pool[pool["key"].isin(keys)], bookmaker, now)
    return 2 * len(keys) - sum(_recall(memory, bookmaker, x, now) is not None for x in legs)


# ---------------------------------------------------------------- matches that were found before
FORGOTTEN = "This match was remembered from an earlier check. Check again: the app looks it up anew."
FORGOTTEN_ALL = "Some matches were remembered from an earlier check. Check again: the app looks them up anew."
NO_KICKOFF = "The provider's answer has no kick-off the app can read, so this match can't be checked. Refused."


def _match(bookmaker: str, leg: Leg) -> tuple:
    """What a match is in the app, for the memory: if any of this is another one, it is searched for."""
    return bookmaker, leg.sport, _league(leg), leg.competition, leg.names, leg.t.isoformat()


def _recall(memory: Memory | None, bookmaker: str, leg: Leg, now: datetime) -> Found | None:
    """The leg with its fixture from an earlier check, if there is one that has not started."""
    event = memory.find(_match(bookmaker, leg), now) if memory else None
    if event is None or min(leg.t, _utc(event["kickoff"])) <= pd.Timestamp(now):
        return None
    return Found(leg, **event, remembered=True)


# ---------------------------------------------------------------- the bookmaker's fixtures
def _utc(value) -> pd.Timestamp | None:
    """A time from the provider, to the microsecond as the app's own: a finer one of long ago can't be compared with those. One without a
    time zone is not trusted."""
    try:
        t = pd.Timestamp(value) if isinstance(value, str) and value else None
    except (ValueError, OverflowError):
        return None
    return t.tz_convert("UTC").as_unit("us") if t is not None and not pd.isna(t) and t.tzinfo is not None else None


def _as_utc(value) -> pd.Timestamp | None:
    """What a time without a clear time zone is if it is meant in UTC, which is Ghana time. Only a guess: see _within()."""
    found = _NO_ZONE.fullmatch(value) if isinstance(value, str) else None
    return _utc(f"{found[1]}Z") if found else None


def _within(value, first: datetime, last: datetime) -> pd.Timestamp | None:
    """A time from the provider that has to lie between these two, which are less than a quarter of an hour apart. One with a time zone is
    what it says, wherever it lies. One without counts as UTC if it lies there then: every other time zone is a quarter of an hour off at
    least, so it can't be meant in another way. If it lies elsewhere, nobody can tell what it means, and it is not trusted."""
    if (t := _utc(value)) is not None:
        return t
    t = _as_utc(value)
    return t if t is not None and pd.Timestamp(first) <= t <= pd.Timestamp(last) else None


def _told(value, since: datetime, what: str) -> str:
    """A time of the provider for support: how it is written if the app can't read it, and how far it is from another one. Not the time."""
    t, written = _utc(value), ""
    if t is None:
        t, written = _as_utc(value), C.form(value)
    if not _possible(t):
        return written or f"a time in the year {t.year}"
    return f"{written}{', in UTC ' if written else ''}{(t - pd.Timestamp(since)).total_seconds() / 60:+.0f} minutes from {what}"


def _words(name) -> set[str]:
    return set(re.findall(r"\w+", N.plain(str(name)).lower()))


def _swapped(names: tuple[tuple[str, str], ...], home, away) -> bool:
    """Whether the two teams stand the other way round there, so that home and away would mean the other team."""
    h, a = _words(home), _words(away)
    straight = max(len(_words(x) & h) + len(_words(y) & a) for x, y in names)
    crossed = max(len(_words(x) & a) + len(_words(y) & h) for x, y in names)
    return crossed > straight


def _league(leg: Leg) -> str:
    """The app's key for the competition of a leg."""
    return leg.key.partition(":")[0]


def _order(leg: Leg, event: dict) -> int:
    """How an event has the leg's two teams: 1 as the leg does, -1 the other way round, 0 if it doesn't have both."""
    (homes, aways), home, away, league = zip(*leg.names, strict=True), event.get("home"), event.get("away"), _league(leg)
    if X.same_team(homes, home, league) and X.same_team(aways, away, league):
        return -1 if _swapped(leg.names, home, away) else 1
    return -1 if X.same_team(homes, away, league) and X.same_team(aways, home, league) else 0


def _another_side(leg: Leg, *texts) -> bool:
    ours = " ".join([*(f"{x} {y}" for x, y in leg.names), leg.competition])
    return bool(_OTHER_SIDE.search(" ".join(map(str, texts)))) and not _OTHER_SIDE.search(ours)


def _at_its_time(leg: Leg, event: dict) -> bool:
    t = _utc(event.get("kickoff"))
    return t is not None and abs(t - leg.t) <= KICKOFF_TOLERANCE


def _possible(t: pd.Timestamp | None) -> bool:
    """Whether a time of the provider can be the kick-off of a match or the end of a check. Some systems write the start of the year 1 for a
    time they don't know, and in Ghana time that falls before the first year that can be written."""
    return t is not None and 2000 <= t.year < 2100


def _when(t: pd.Timestamp | None) -> str:
    """A kick-off of the provider in Ghana time, for a message; empty without a possible one."""
    return f"{M.kickoff_gh(t)}, Ghana time" if _possible(t) else ""


NO_MATCH = "The provider can't find this match at the bookmaker."
TOO_FAR = " The provider's list for {} may reach only {} days ahead, and this match is later. Check it again closer to the day."
NO_RESULT = "The provider sent no search result for this match, so nothing is known about it. Refused."
TOO_MANY = "Ambiguous: the provider has too many matches for these teams, so none is chosen."
LIST_CHANGED = "The provider's list of matches changed while the app was reading it, so none is chosen. Check again."
UNFINISHED = "This check had no request left to look further for this match. Check again: the app goes on with it."
LOOSE = "Ambiguous: the provider only found similar names, not both teams. Refused."
OTHER_SIDE = "Ambiguous: the bookmaker only has another side or another kind of game under these names: {}. Refused."
OTHER_ORDER = "The bookmaker lists the two teams the other way round, so home and away can't be trusted. Refused."
UNREADABLE = "The provider's answer for this pick can't be read, so it is refused."
LEFT_OUT = "The provider's answer for this pick has text that looks like the API key, so it is refused."


def _asked_for(leg: Leg, question) -> bool:
    """Whether a result repeats the question for this leg. The provider writes it in its own way ("Arsenal Everton")."""
    asked = set(X.words(question)) - {"vs", "v"}
    return any(asked & x and asked & y and asked <= x | y for x, y in ((set(X.words(h)), set(X.words(a))) for h, a in leg.names))


def _list(data: dict, name: str) -> list:
    """The list that an answer must have under this name, or ``ApiError``."""
    value = data.get(name)
    if not isinstance(value, list):
        raise C.unusable(data, f"the answer of Manage Bet Codes has no list of {name}.", **C.gaps([data], [name]),
                         note=f"{name}: {C.kind(value)} instead of a list")
    return value


def _dict(x) -> dict:
    return x if isinstance(x, dict) else {}


def read_results(data: dict, legs: list[Leg], every: list[Leg]) -> list[Result]:
    """The results of a request for these legs, each with those it is about. Their number and order are not taken to mean anything.
    ``every``: the legs of all requests. A match of one of them counts for it in any list."""
    sent = _list(data, "results")
    usable = [x for x in sent if isinstance(_dict(x).get("events"), list)]
    if sent and not usable:
        raise C.unusable(data, "the results in the answer of Manage Bet Codes have no list of matches.",
                         **C.gaps(sent, ["events"], "results[]."), note=f"events: {C.kind(_dict(sent[0]).get('events'))} instead of a list")
    out = []
    for x in usable:
        events = tuple(e for e in x["events"] if isinstance(e, dict))
        own = [leg.key for leg in legs if len(legs) == 1 or _asked_for(leg, x.get("query"))]
        about = {leg.key for leg in every if leg.key in own or any(_order(leg, e) for e in events)}
        if (incomplete := isinstance(x, Incomplete)) and not (about and all(e.get("home") and e.get("away") for e in events)):
            about = {leg.key for leg in every}                            # without the names it can be about any of them
        said, goes_on, mark = x.get("has_more"), x.get("next_offset"), x.get("snapshot") or data.get("snapshot")
        more = said is not False and (said is not None or len(x["events"]) >= SEARCH_LIMIT)      # only a clear no is one
        out.append(Result(events, more, frozenset(about), incomplete, own[0] if len(own) == 1 else "", x.get("query"),
                          goes_on if type(goes_on) is int else 0, mark if isinstance(mark, str) and len(mark) <= 64 else ""))
    return out


def _gaps(data: dict, results: list[Result], start: int) -> dict:
    """The fields that a page of the lists lacks, for support. ``start``: where in the lists it begins."""
    ends = [{**x, "snapshot": start or x.get("snapshot") or data.get("snapshot")} for x in map(_dict, data["results"]) if x.get("has_more")]
    return C.gaps(data["results"], ["events"], "results[].") or C.gaps(ends, ("next_offset", "snapshot"), "results[].") \
        or C.gaps([e for r in results for e in r.events], EVENT, "events[].")


def _about(leg: Leg, results: list[Result]) -> list[Result]:
    """The results that are about a leg, or else those that name no leg at all."""
    return [r for r in results if leg.key in r.legs] or [r for r in results if not r.legs]


def _own(leg: Leg, mine: list[Result]) -> list[Result]:
    """Of the results about a leg those that answer its own question. The provider lists every match of its two teams there. If it is not
    certain which ones do, all of them."""
    return [r for r in mine if r.asked == leg.key] or mine


def _size(leg: Leg, results: list[Result]) -> str:
    """How long the provider's list for a leg is, and what tells the matches of its two teams apart if there are several, for support."""
    def different(lists: list[Result]) -> list[dict]:
        return list({str([e.get(k) for k in EVENT if k != "confidence"]): e for r in lists for e in r.events}.values())

    def told(e: dict) -> str:
        at = _utc(e.get("kickoff"))
        return (f"{C.name(e.get('home'))} vs {C.name(e.get('away'))}, {C.name(e.get('league'))}, "
                f"{M.kickoff_gh(at) if _possible(at) else 'no time'}, {C.word(e.get('event_id'))}")
    mine = _about(leg, results)
    own = _own(leg, mine)
    listed, both = different(own), [e for e in different(mine) if _order(leg, e)]
    if not listed:
        return "The provider's list: empty" if mine else ""
    size = (f"The provider's list: {'more than ' if any(r.more for r in own) else ''}{len(listed)} match{'es' if len(listed) > 1 else ''}, "
            f"{len(both) or 'none'} with both teams")
    if len(both) < 2:
        return size
    return f"{size}: {'; '.join(map(told, both[:3]))}{f'; and {len(both) - 3} more' if len(both) > 3 else ''}"


def _near_miss(leg: Leg, mine: list[Result], named: list[dict], both: list[dict]) -> Miss:
    """Why no event is the leg's, with what the bookmaker has instead. ``named``: the events with the leg's two teams, ``both``: those of
    them that are no other side."""
    def teams(e: dict) -> str:
        return f"{C.name(e.get('home'))} vs {C.name(e.get('away'))}"
    if both:
        return Miss(LOOSE, _wrong([("confidence", both[0].get("confidence"), "exact", False)]), respell=True)
    if named:
        return Miss(OTHER_SIDE.format(f"{teams(named[0])}, {C.name(named[0].get('league'))}"), respell=True)
    alone = [e for r in mine if len(r.legs) == 1 for e in r.events]                    # certain to be about this leg
    like = next((e for e in alone if e.get("confidence") == "exact" and _at_its_time(leg, e)), None)
    return Miss(f"{LOOSE} It has {teams(like)} at that time." if like else LOOSE, respell=True)


def match_fixture(leg: Leg, results: list[Result]) -> Found | Miss:
    """The one event of a search that is this leg's fixture, or why there is none. An event counts by what it is itself, wherever it
    stands: both teams, "exact" for the provider as well, not started, at the leg's kick-off, in its competition and in its order of the
    teams. A near miss is never taken."""
    mine = _about(leg, results)
    if not mine:
        return Miss(NO_RESULT, respell=True)
    if any(r.incomplete for r in mine):
        return Miss(LEFT_OUT)
    if cut_off := [r for r in _own(leg, mine) if r.more]:
        return Miss(LIST_CHANGED if any(r.changed for r in cut_off) else TOO_MANY)
    events = [e for r in mine for e in r.events]
    if not events:
        return Miss(NO_MATCH, respell=True)
    named = [e for e in events if _order(leg, e)]
    both = [e for e in named if not _another_side(leg, e.get("home"), e.get("away"), e.get("league"))]
    exact = [e for e in both if e.get("confidence") in ("exact", "swapped" if _order(leg, e) < 0 else "exact")]
    if not exact:
        return _near_miss(leg, mine, named, both)
    if not (waiting := [e for e in exact if e.get("live") is not True]):
        return Miss("Ambiguous: the bookmaker has this match as already started. Refused.")
    if not (now := [e for e in waiting if _at_its_time(leg, e)]):
        times = {t for e in waiting if _when(t := _utc(e.get("kickoff")))}
        if not times:
            return Miss("The provider has this match without a kick-off the app can read, so it may be at another time. Refused.")
        return Miss(f"The bookmaker has these teams at another time{f' ({_when(times.pop())})' if len(times) == 1 else ''}, so it may be "
                    "another match. Refused.")
    near = {(str(e["event_id"]), e["home"], e["away"], e["kickoff"], e.get("bookable") is True): e for e in now
            if type(e.get("event_id")) in (str, int) and e["event_id"] != ""}
    if len(near) > 1:
        return Miss(f"Ambiguous: the bookmaker lists this match {len(near)} times, so none is chosen.")
    if not near:
        return Miss("The provider sent this match without its number, so it can't be told from one at another time. Refused.")
    [e] = near.values()
    if X.another_competition(_league(leg), e.get("league")):
        return Miss(f"The bookmaker has these teams in another competition ({C.name(e['league'])}), so it may be another match. Refused.")
    if e.get("bookable") is not True:
        return Miss(PICK_STATUS["not_bookable"])
    if _order(leg, e) < 0:
        return Miss(OTHER_ORDER)
    return Found(leg, e["event_id"], e["home"], e["away"], str(e.get("league") or ""), e["kickoff"])


def _wrong(facts: Iterable[tuple]) -> str:
    """What an answer says that was not asked for, from (field, what it says, what was asked for, whether that fits); empty if all fits."""
    def shown(field, x) -> str:
        return C.name(x) if field in ("event.home", "event.away", "event.league") else C.word(x)
    return "; ".join(f"{field}: {shown(field, got)} instead of {shown(field, asked)}" for field, got, asked, fits in facts if not fits)


def _query(leg: Leg, names: tuple[str, str]) -> dict:
    return {"q": f"{names[0]} vs {names[1]}", "from": f"{leg.t - timedelta(days=1):%Y-%m-%d}",
            "to": f"{leg.t + timedelta(days=1):%Y-%m-%d}", "limit": SEARCH_LIMIT}


# ---------------------------------------------------------------- the provider's plan
def _decimal(value) -> Decimal | None:
    """A number of the provider, or None if it is none. A text of thousands of digits is none either, on every build of Python."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)) or len(text := str(value).strip()) > LONGEST_NUMBER:
        return None
    try:
        x = Decimal(text)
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


def check_pick(f: Found, item: dict) -> Line | Miss:
    """The provider's answer for one pick as a line of the review, if it is exactly the pick that was asked for, else why it is none. A
    kick-off that the answer lacks may be that of the search, but not for a remembered match: its search was not a moment ago."""
    leg, status = f.leg, item.get("status")
    if isinstance(item, Incomplete):
        return Miss(LEFT_OUT)
    if status != "resolved":
        return Miss(PICK_STATUS.get(str(status), UNREADABLE),
                    _wrong([("status", status, "resolved", str(status) in PICK_STATUS)]))
    event, market, outcome = _dict(item.get("event")), _dict(item.get("market")), _dict(item.get("outcome"))
    line, wanted = _decimal(market.get("line")), _decimal(leg.line)
    remembered = getattr(f, "remembered", False)                          # a review from before an update of the app doesn't say
    odds, kickoff = _decimal(outcome.get("odds")), _utc(event.get("kickoff")) or (None if remembered else _utc(f.kickoff))
    same_teams = _order(leg, event) == 1
    wrong = _wrong((("confidence", item.get("confidence"), "exact", item.get("confidence") == "exact"),
                    ("event.id", event.get("id"), f.event_id, str(event.get("id")) == str(f.event_id)),
                    ("event.home", event.get("home"), f.home, same_teams or event.get("home") == f.home),
                    ("event.away", event.get("away"), f.away, same_teams or event.get("away") == f.away),
                    ("event.league", event.get("league"), f.league, not X.another_competition(_league(leg), event.get("league")))))
    if wrong:
        return Miss("Ambiguous: the provider matched this pick to another fixture, or not exactly. Refused.", wrong)
    if kickoff is None and remembered:
        return Miss(NO_KICKOFF, f"event.kickoff: {C.form(event.get('kickoff'))}")
    if kickoff is None or abs(kickoff - leg.t) > KICKOFF_TOLERANCE:
        return Miss(f"The provider has this match at another time now{f' ({_when(kickoff)})' if _when(kickoff) else ''}. Refused.")
    if wrong := _wrong((("market.key", market.get("key"), leg.market_key, market.get("key") == leg.market_key),
                        ("market.line", market.get("line"), leg.line, line == wanted and len(str(market.get("line"))) <= LONGEST_NUMBER),
                        ("outcome.canonical", outcome.get("canonical"), leg.outcome, outcome.get("canonical") == leg.outcome))):
        return Miss("The provider matched this pick to another market, line or selection. Refused.", wrong)
    if item.get("bookable") is not True:
        return Miss(PICK_STATUS["not_bookable"])
    if odds is None or not 1 < odds <= MAX_ODDS:
        return Miss("The bookmaker shows no usable odds for this pick. Refused.", f"outcome.odds: {C.word(outcome.get('odds'))}")
    passed = Line(leg, str(f.event_id), event["home"], event["away"], str(event.get("league") or f.league),
                  kickoff, str(market.get("display") or leg.market_key), leg.outcome, leg.line, odds)
    shown = {"event.home": passed.home, "event.away": passed.away, "event.league": passed.league, "market.display": passed.market}
    if halved := [f"{name}: {_HALVED}" for name, text in shown.items() if C.HALF.search(text)]:
        return Miss(UNREADABLE, "; ".join(halved))
    return passed


# ---------------------------------------------------------------- the steps
def saved(desk: BookingDesk) -> list[L.Record]:
    """The booking record for showing it. An earlier version of the app could save a text of the provider with a part of the API key in it:
    here it is left out, and a warning says so. The record itself stays as it is, and every step reads it anew. The app's own sentences
    always stay, although a key could have some letters of one in it by chance."""
    rows = []
    for r in desk.ledger.records():
        said = (r.message, *r.warnings)
        (numbers, code, total, *left), found = C.without_key(desk.client, [
            {"request_id": r.request_id, "operation_id": r.operation_id}, r.code, r.total_odds, *(None if x in _OWN else x for x in said)])
        message, *warnings = (x if x in _OWN else y or "" for x, y in zip(said, left, strict=True))
        warnings = tuple(filter(None, (*warnings, IN_THE_RECORD if found else "")))
        rows.append(replace(r, message=message, code=code or "", total_odds=total or "", warnings=warnings,
                            **{name: x or "" for name, x in numbers.items()}))
    return rows


def _flag(details: C.Details) -> tuple[str, ...]:
    """The lasting warning about a request if a part of the API key was in an answer about it."""
    return (NOTES["key"],) if details.withheld else ()


def _and_before(details: C.Details, held: list[C.Details]) -> C.Details:
    """What a check has to tell, also if a part of the API key was in one of its answers before (``held``)."""
    return details if details.withheld or not held else replace(details, earlier=True) if details.stage else held[0]


def shown_status(record: L.Record, now: datetime) -> str:
    """The status to show: a request that has been "sending" for long was interrupted, so its outcome is unknown."""
    return UNKNOWN if record.status == SENDING and now - record.at > STUCK_AFTER else record.status


class BookingDesk:
    """The steps above. ``guard`` is called before every call to the provider and every use of the record, and must raise
    unless the owner is asking."""

    def __init__(self, client: C.ManageBetCodes, guard: Callable[[], None], ledger: L.Ledger,
                 now: Callable[[], datetime] = lambda: datetime.now(UTC), memory: Memory | None = None):
        self.client, self.guard, self.ledger, self.now, self.memory = client, guard, ledger, now, memory

    def _asked(self, lookups: int, call: Callable[[], dict]) -> dict:
        """``call``, a request to the provider that uses so many data lookups. They are counted if an answer came, and also if nobody knows
        what became of the request, but not if the provider refused it."""
        at, used = self.now(), True
        try:
            return call()
        except C.ApiError as e:
            used = not 400 <= (e.status or 0) < 500
            if self.memory and "search_quota_exhausted" in e.details.code.split(" / "):
                self.memory.refuse(at)
            raise
        finally:
            if self.memory and used:
                self.memory.count(lookups, at)

    def _forget(self, bookmaker: str, found: Iterable[Found]) -> None:
        for f in found if self.memory else ():
            self.memory.forget(_match(bookmaker, f.leg))

    def usage(self) -> U.Left:
        """What is left on the owner's account with the provider, right now. Asking costs no credits, and no step does it by itself."""
        self.guard()
        return U.read(self.client.usage(), self.now())

    def check_bookmaker(self, bookmaker: str) -> C.Details:
        """Raise ``ApiError`` unless the app offers this bookmaker and the provider lists it for search and booking."""
        self.guard()
        if bookmaker not in BOOKMAKERS:
            raise C.ApiError("This bookmaker is not offered here.", "unsupported_bookmaker")
        data = self.client.bookmakers()
        row = next((x for x in _list(data, "bookmakers") if isinstance(x, dict) and x.get("key") == bookmaker), None)
        if lacks := [flag for flag in NEEDS if _dict(row).get(flag) is not True]:
            note = f"{bookmaker} is not in the list" if row is None else f"not offered for {bookmaker}: {', '.join(lacks)}"
            raise C.ApiError(f"The provider does not list {BOOKMAKERS[bookmaker]} for booking codes right now. No code was requested.",
                             "book_unsupported", details=replace(C.about(data), note=note),
                             next_step="Try again later. Your picks are kept.")
        return C.about(data)

    def _lists(self, bookmaker: str, sport: str, ask: list[Leg], spelling: int, so_far: _SoFar, held: list[C.Details],
               results: list[Result]) -> None:
        """Puts into ``results`` what the provider has for these legs by this spelling of their teams, every list read to its end, page by
        page. A list keeps ``more`` if its next page is not to be had, so that nothing is taken from it: the provider doesn't say where it
        goes on or refuses the page, the list is too long, or no request is left."""
        asked, pages, refused = 0, 0, ""
        todo = [(0, x, _query(x, x.names[spelling])) for x in ask]        # (where in its list, for which leg, the question)
        for _ in range(LONG_CALLS):
            if not todo or (todo[0][0] or spelling) and so_far.spare < 1:
                break
            start = todo[0][0]
            now = [x for x in todo if x[0] == start][:SEARCH_AT_ONCE]
            todo = [x for x in todo if x not in now]
            so_far.spare -= 1 if start or spelling else 0
            asked += 0 if start else len(now)
            self.guard()
            try:
                data = self._asked(len(now), lambda now=now, start=start: self.client.search(
                    bookmaker, sport, [question for *_, question in now], start))
            except C.ApiError as e:
                if not start or e.status not in PAGE_REFUSED:
                    raise
                held += [e.details] if e.details.withheld else []
                refused = f", next page refused ({e.code or e.status})"
                if e.code == "page_expired":
                    results[:] = [replace(x, changed=x.changed or x.asked in [leg.key for _, leg, _ in now]) for x in results]
                continue
            pages += 1 if start else 0
            held += [C.about(data)] if C.about(data).withheld else []
            page = [replace(r, withheld=C.about(data).withheld) for r in read_results(data, [leg for _, leg, _ in now], ask)]
            so_far.data, so_far.gaps = data, so_far.gaps or _gaps(data, page, start)
            for r in page:
                here = [i for i, x in enumerate(results)                  # the list of this question whose next page begins here
                        if start and r.asked and (x.asked, x.question, x.goes_on) == (r.asked, r.question, start)]
                if here:
                    r = results[here[0]] = results[here[0]].and_then(r)
                else:
                    results.append(r)
                for _, leg, question in now if r.more and not r.incomplete and start < r.goes_on < SEARCH_LIMIT * SEARCH_PAGES else ():
                    mark = question.get("snapshot") or r.mark             # that of the first page: the others need not repeat it
                    if mark and leg.key == r.asked and leg not in [x for _, x, _ in todo]:
                        todo.append((r.goes_on, leg, {**question, "snapshot": mark}))
        so_far.left |= {leg.key for _, leg, _ in todo}
        more = f", {pages} more page{'s' if pages > 1 else ''}" if pages else ""
        so_far.notes.append(f"{sport}: {asked} asked, {len(results)} answered{more}{refused}")

    def _its_match(self, bookmaker: str, leg: Leg, results: list[Result]) -> Found | Miss:
        """``match_fixture``. What it finds is remembered, unless a part of the API key was in an answer that brought it."""
        match = match_fixture(leg, results)
        if isinstance(match, Found) and self.memory and not any(r.withheld for r in _about(leg, results)):
            self.memory.remember(_match(bookmaker, leg), {k: getattr(match, k) for k in EVENT[:5]}, self.now())
        return match

    def _fixtures(self, bookmaker: str, legs: list[Leg], held: list[C.Details]) -> tuple[list[Found], list[Problem], C.Details]:
        """The bookmaker's fixture for every leg, and for every other leg why it has none. Those that are remembered are not searched for.
        ``held`` gets what is known about each answer with a part of the API key in it."""
        now = self.now()
        found = {x.key: f for x in legs if (f := _recall(self.memory, bookmaker, x, now))}
        new = [x for x in legs if x.key not in found]
        why: dict[str, Miss] = {}
        first = sum(-(-n // SEARCH_AT_ONCE) for n in Counter(x.sport for x in new).values())      # requests for the first pages
        calls, anything = LONG_CALLS if len(new) > C.LONG else SEARCH_CALLS, bool(found)
        so_far = _SoFar(calls - first, notes=[f"{len(found)} remembered"] if found else [])
        for spelling in range(max((len(x.names) for x in new), default=0)):      # another only where no match had both teams
            for sport in dict.fromkeys(x.sport for x in new):
                ask = [x for x in new if x.sport == sport and x.key not in found and spelling < len(x.names)
                       and (spelling == 0 or why[x.key].respell)]
                if not ask or spelling and so_far.spare < 1:
                    so_far.left |= {x.key for x in ask}
                    continue
                results: list[Result] = []
                try:
                    self._lists(bookmaker, sport, ask, spelling, so_far, held, results)
                except C.ApiError:                                        # what the lists before have is as good as if only they were asked for
                    for leg in ask:
                        if any(r.asked == leg.key for r in results):
                            self._its_match(bookmaker, leg, results)
                    raise
                anything = anything or bool(results)
                for leg in ask:
                    match = self._its_match(bookmaker, leg, results)
                    if isinstance(match, Found):
                        found[leg.key] = match
                    elif spelling == 0 or match.reason not in (NO_MATCH, NO_RESULT):
                        why[leg.key] = replace(match, facts=match.facts or _size(leg, results))
        note = "; ".join(so_far.notes)
        if not anything:
            n = len(legs)
            raise C.unusable(so_far.data, f"Manage Bet Codes sent no result for {f'any of your {n} picks' if n > 1 else 'your pick'}.",
                             note=note)
        fewer = any(_recall(self.memory, bookmaker, x, self.now()) for x in new)      # for the next check: so it comes further than this one
        return ([found[x.key] for x in legs if x.key in found],
                [self._without(bookmaker, x, why[x.key], fewer and x.key in so_far.left) for x in legs if x.key not in found],
                replace(C.about(so_far.data), note=note, **so_far.gaps))

    def _without(self, bookmaker: str, leg: Leg, miss: Miss, again: bool) -> Problem:
        """A leg without a fixture, as the owner reads it. If no match has its two teams, it may only be too early for this bookmaker.
        ``again``: the next check can look further for it."""
        ahead = AHEAD.get(bookmaker)
        early = ahead and miss.respell and leg.t - pd.Timestamp(self.now()) > ahead
        if again and not early:
            return Problem(leg.key, leg.match, UNFINISHED, miss.facts, again=True)
        return Problem(leg.key, leg.match, miss.reason + (TOO_FAR.format(BOOKMAKERS[bookmaker], ahead.days) if early else ""), miss.facts)

    def _plan(self, bookmaker: str, found: list[Found], odds: list[Decimal] | None = None) -> Preparation:
        """The provider's plan for these fixtures as a review, or what is wrong with it. Each answer belongs to the pick with its number,
        and counts only if it names that pick's own fixture."""
        self.guard()
        prices = odds or [None] * len(found)
        old = {f.leg.key for f in found if getattr(f, "remembered", False)}
        try:
            data = self._asked(len(found), lambda: self.client.resolve(bookmaker, [
                _pick(f, o) for f, o in zip(found, prices, strict=True)]))
        except C.ApiError as e:
            if e.status not in PAGE_REFUSED:
                raise
            self._forget(bookmaker, found)                                # one of the picks may have a number that is no longer good
            if not old:
                raise
            raise C.ApiError(f"{e} {FORGOTTEN_ALL}", e.code, e.status, e.request_id, e.operation_id, e.details,
                             "Check the selections once more. If it says the same then, " + C._SCREENSHOT) from None
        items = _list(data, "picks")
        numbers = [_dict(x).get("index") for x in items]
        by_index = {n: x for n, x in zip(numbers, items, strict=True) if type(n) is int}
        if not items or len(by_index) != len(items) or not set(by_index) <= set(range(len(found))):
            raise C.unusable(data, "it is not clear which answer belongs to which pick.", **C.gaps(items, ["index"], "picks[]."),
                             note=f"{len(found)} asked, {len(items)} answered; index: {', '.join(map(C.word, numbers[:20])) or 'nothing'}")
        lines, problems, stage = [], [], C.RESOLVE
        for i, f in enumerate(found):
            line = check_pick(f, by_index[i]) if i in by_index else Miss("The provider sent no answer for this pick. Refused.")
            if isinstance(line, Line):
                lines.append(line)
            else:
                self._forget(bookmaker, [f])
                reason = f"{line.reason} {FORGOTTEN}" if f.leg.key in old else line.reason
                problems.append(Problem(f.leg.key, f.leg.match, reason, line.facts))
                stage = C.VALIDATION if i in by_index and by_index[i].get("status") == "resolved" else stage
        if problems:
            done = [x for x in items if x.get("status") == "resolved"]
            gaps = C.gaps(items, ["status"], "picks[].") or C.gaps(done, PICK, "picks[].") \
                or C.gaps([x["event"] for x in done], ("id", "home", "away"), "event.") \
                or C.gaps([x["market"] for x in done], ["key"], "market.") \
                or C.gaps([x["outcome"] for x in done], ("canonical", "odds"), "outcome.")
            return Preparation(None, tuple(problems), replace(C.about(data), stage=stage, note=f"{len(lines)} of {len(found)} picks passed",
                                                              **gaps))
        now, plan, got = self.now(), data.get("plan_id"), _dict(data.get("bookmaker")).get("key")
        expires = _within(data.get("expires_at"), now, now + PLAN_LASTS)
        ready, for_us = data.get("status") == "ready", got == bookmaker
        odd = [*([] if ready else [f"status: {C.word(data.get('status'))} instead of ready"]),           # all of it is told at once
               *([] if for_us else [f"bookmaker.key: {C.word(got)} instead of {bookmaker}"])]
        if not isinstance(plan, str) or not 0 < len(plan) <= 128 or C.HALF.search(plan) or not _possible(expires):
            number = _HALVED if isinstance(plan, str) and C.HALF.search(plan) else C.kind(plan)
            end = "a time" if _possible(expires) else _told(data.get("expires_at"), now, "now")
            raise C.unusable(data, "the answer of Manage Bet Codes has no usable plan for a code.",
                             **C.gaps([data], ("plan_id", "expires_at")),
                             note=", ".join((f"plan_id: {number}", f"expires_at: {end}", *odd)))
        if not ready:
            raise C.unusable(data, "the plan of Manage Bet Codes is not ready for a code.", C.VALIDATION, **C.gaps([data], ["status"]),
                             note=", ".join(odd))
        if not for_us:
            raise C.unusable(data, f"the plan of Manage Bet Codes is not for {BOOKMAKERS[bookmaker]}.", C.VALIDATION,
                             **C.gaps([data], ["bookmaker"]), note=", ".join(odd))
        review = Review(hashlib.sha256(plan.encode("utf-8")).hexdigest()[:32], bookmaker, plan, tuple(lines), tuple(found), expires,
                        fingerprint(bookmaker, ((f.leg.key, f.leg.side) for f in found)))
        try:
            str(review.combined_odds)                                     # as the page shows it next and the record keeps it
        except ArithmeticError:                                           # it has more digits than the calculation holds
            raise C.ApiError("The combined odds of these picks are too large to be worked out. No code was requested.", "odds_too_large",
                             details=replace(C.about(data), stage=C.VALIDATION, note="combined odds: too large"),
                             next_step="Remove a few picks above, then check again.") from None
        return Preparation(review, details=C.about(data) if C.about(data).withheld else C.Details())

    def prepare(self, keys: Iterable[str], pool: pd.DataFrame, bookmaker: str) -> Preparation:
        """Find and check every pick at the bookmaker. A review only if all of them pass. Makes no code."""
        self.guard()
        legs, problems = _legs(keys, pool, bookmaker, self.now())
        if problems or not legs:
            return Preparation(None, tuple(problems))
        held = [x for x in (self.check_bookmaker(bookmaker),) if x.withheld]
        try:
            done = self._prepared(bookmaker, legs, held)
        except C.ApiError as e:
            e.details = _and_before(e.details, held)
            e.next_step += self._goes_on(bookmaker, legs) if C.soon_over(e) else ""
            raise
        details = _and_before(done.details, held)
        return replace(done, details=details, review=done.review and replace(done.review, warnings=_flag(details)))

    def _goes_on(self, bookmaker: str, legs: list[Leg]) -> str:
        """How much of a check that broke off the next one doesn't have to do again, for the owner."""
        known = sum(_recall(self.memory, bookmaker, x, self.now()) is not None for x in legs)
        if known == len(legs):
            return " The app has remembered every match, so the next check only asks for the odds."
        return f" The app has remembered {known} of your {len(legs)} matches, so the next check goes on from there." if known else ""

    def _prepared(self, bookmaker: str, legs: list[Leg], held: list[C.Details]) -> Preparation:
        found, problems, details = self._fixtures(bookmaker, legs, held)
        if problems:
            return Preparation(None, tuple(problems), details)
        for i, f in enumerate(found):
            if twin := next((x for x in found[:i] if str(x.event_id) == str(f.event_id)), None):
                raise C.ApiError(f"Two of your picks are one match at the bookmaker: {twin.leg.match} and {f.leg.match}. Keep only one "
                                 "of them. No code was requested.", "same_match",
                                 details=replace(details, stage=C.VALIDATION, note="one match for two picks"),
                                 next_step="Remove one of the two picks above, then check again.")
        return self._plan(bookmaker, found)

    def _still_valid(self, review: Review, details: C.Details | None = None) -> None:
        now = pd.Timestamp(self.now())
        if now + EXPIRY_MARGIN >= review.expires_at:
            raise ReviewOutdated("This check is more than 10 minutes old. Check the selections again.", details)
        if any(min(x.leg.t, x.kickoff) <= now for x in review.lines):
            raise ReviewOutdated("One of the matches has started. Check the selections again.", details)

    def _look_again(self, review: Review) -> Preparation:
        """A fresh plan for the same slip with exactly the reviewed odds and times, or ``ReviewOutdated``. The provider
        allows small moves of the odds ("tolerance"); the owner's yes does not."""
        try:
            done = self._plan(review.bookmaker, list(review.found), [x.odds for x in review.lines])
        except C.ApiError as e:
            raise ReviewOutdated(str(e), e.details, e.next_step) from None
        if (fresh := done.review) is None:
            first = done.problems[0]
            raise ReviewOutdated(f"No code was requested. {first.title}: {first.message}",
                                 replace(done.details, note=first.facts or done.details.note))
        if moved := [f for f, x, y in zip(review.found, fresh.lines, review.lines, strict=True)
                     if (x.event_id, x.odds, x.kickoff) != (y.event_id, y.odds, y.kickoff)]:
            self._forget(review.bookmaker, moved)
            old = ", ".join(f.leg.match for f in moved if getattr(f, "remembered", False))
            raise ReviewOutdated(C.MESSAGES["odds_changed"] + (f" {old}: {FORGOTTEN}" if old else ""), done.details)
        self._still_valid(fresh, done.details)
        return done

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
        known = L.together(getattr(review, "warnings", ()), _flag(fresh.details))      # a review from before an update has none
        # from here on the request counts as sent, whatever happens to this process
        record = self.ledger.claim(review.fingerprint, review.bookmaker, tuple(_words_for(x.leg) for x in review.lines),
                                   str(review.combined_odds), self.now(), confirmation.after_attempt, confirmation.another, known)
        if self.now() - record.at > SEND_WITHIN:
            return self._settle(record, FAILED, message=NOTES["late"])
        try:
            data = self.client.book(review.bookmaker, fresh.review.plan_id, record.idempotency_key)
        except C.OutcomeUnknown as e:
            return self._settle(record, UNKNOWN, message=str(e), request_id=e.request_id, operation_id=e.operation_id,
                                warnings=(*_flag(e.details), *e.facts))
        except C.ApiError as e:
            return self._settle(record, FAILED, message=str(e), request_id=e.request_id, warnings=_flag(e.details))
        except BaseException:
            self._settle(record, UNKNOWN, message=C.UNKNOWN)
            raise
        try:
            found = self._created(review, data)
        except Exception:  # noqa: BLE001 - the code has been paid for: a surprise in what comes with it must not hide it
            found = {"code": C.booking_code(data["code"]), "warnings": (NOTES["rest"], *_flag(C.about(data)))}
        return self._settle(record, CREATED, **found)

    def _settle(self, record: L.Record, status: str, **found) -> L.Record:
        """Save the outcome. If that fails, for whatever reason, it is shown now: the owner has paid for it. The saved claim goes on
        blocking these picks."""
        try:
            done = self.ledger.finish(record, status, **found)
            late = tuple(x for x in found.get("warnings", ()) if x not in done.warnings)      # somebody else has settled it before
            return self.ledger.finish(done, UNKNOWN, late) if late else done
        except Exception:  # noqa: BLE001 - a mistake of the app must not hide a code either
            found["warnings"] = L.together(record.warnings, found.get("warnings", ()), (
                "This outcome could not be saved in the booking record. Until you look it up, these picks stay blocked."
                + (" Copy the code now." if status == CREATED else ""),))
            return replace(record, status=status, **found)

    def _created(self, review: Review, data: dict) -> dict:
        """The documented answer of POST /book. Whatever does not fit the review becomes a warning: the code exists."""
        code, total, warnings = C.booking_code(data["code"]), _decimal(data.get("total_odds")), []
        verified = data.get("verified") if isinstance(data.get("verified"), bool) else None
        if _dict(data.get("bookmaker")).get("key") != review.bookmaker:
            warnings.append(NOTES["bookmaker"])
        if data.get("failures"):
            warnings.append(NOTES["failures"])
        if isinstance(data.get("picks"), list) and len(data["picks"]) != len(review.lines):
            warnings.append(NOTES["picks"])
        ours, theirs = review.combined_odds, "" if total is None else str(total)
        if len(theirs) > 40:
            theirs = f"{total:.2E}"                           # all of its digits would only fill the record
        if total is not None and not ours * Decimal("0.995") <= total <= ours * Decimal("1.005"):      # a difference could overflow
            warnings.append(f"The provider gives combined odds of {theirs}, not the {ours} you confirmed.")
        if not re.fullmatch(r"[A-Za-z0-9]{3,32}", code):
            warnings.append(NOTES["code"])
        if isinstance(data, Incomplete):
            warnings.append(NOTES["gap"])
        else:                                                 # the provider's numbers are compared with nothing
            warnings += _flag(C.about(data))
        return {"code": code, "verified": verified, "total_odds": theirs, "credits": _count(_dict(data.get("billing")).get("price")),
                "request_id": C._token(data.get("request_id")), "warnings": tuple(warnings)}

    # ------------------------------------------------------------ after an unknown outcome
    def look_up(self, record: L.Record) -> tuple[L.Record, str]:
        """Ask the provider what became of a request with an unknown outcome: by its number if there is one, else by its
        Idempotency-Key. Free, and it never makes a code. Returns the record as it is now and what the provider said, in a
        sentence, with the details if that was not as documented. Only a clear "succeeded" or "failed" for exactly this request ends the
        block. If a part of the API key was in the answer, the record says so from then on, whatever else the answer comes to."""
        self.guard()
        now = self.now()
        record = L.latest([r for r in self.ledger.records() if r.attempt == record.attempt], record.booking) or record
        if record.status not in L.BLOCKING:
            return record, ""
        if shown_status(record, now) == SENDING:
            raise TooEarly("This request may still be on its way. Look again in a few minutes.")
        try:
            data = self.client.operation(record.operation_id) if record.operation_id else self.client.operations(record.idempotency_key)
            row = data if record.operation_id else self._only_row(data)
        except C.ApiError as e:
            if e.status is None and e.code != "bad_response" or e.status in (401, 403, 408, 429) or (e.status or 0) >= 500:
                with suppress(L.LedgerUnavailable):          # the provider's own error comes first
                    self._flagged(record, e.details)
                raise                                        # nobody answered the question
            return self._flagged(record, e.details), Said.of("The provider's answer doesn't settle it.", e.details)
        record = self._flagged(record, C.about(data))
        if row is None:
            return record, "The provider has no entry for this request. That does not prove that nothing was charged."
        if differs := self._differs(row, record):
            return record, Said.of("The provider's answer doesn't clearly belong to this request, so it is not used.", C.about(data),
                                   note=differs, **C.gaps([row], ("action", "operation_id" if record.operation_id else "created_at")))
        status, code, number = row.get("status"), C.booking_code(row.get("destination_code")), C._token(row.get("operation_id"))
        if status == "succeeded" and code:
            return self.ledger.finish(record, CREATED, code=code, message="", operation_id=number,
                                      credits=_count(row.get("credits")), warnings=(NOTES["found"],)), "The code had been created."
        if status == "failed":
            return self.ledger.finish(record, FAILED, message=NOTES["none"], operation_id=number), "No code had been created."
        if number and number != record.operation_id:
            record = self.ledger.finish(record, UNKNOWN, operation_id=number)
        said = "The provider doesn't know the outcome yet either."
        if status in ("outcome_unknown", "pending"):
            return record, said
        return record, Said.of(said, C.about(data), **C.gaps([row], ("status", "destination_code")),
                               note=f"status: {C.word(status)}, destination_code: {C.kind(row.get('destination_code'))}")

    def _flagged(self, record: L.Record, details: C.Details) -> L.Record:
        """The record of a request with an unknown outcome, with the lasting warning if an answer about it needs one."""
        return self.ledger.finish(record, UNKNOWN, _flag(details)) if _flag(details) else record

    @staticmethod
    def _only_row(data: dict) -> dict | None:
        """The one entry of a list answer; None for an empty list. The documentation describes the entries but not the name
        of the list that holds them, so it is the answer's only list. Anything else can't be read."""
        lists = [x for x in data.values() if isinstance(x, list)]
        if len(lists) != 1 or len(lists[0]) > 1 or not all(isinstance(x, dict) for x in lists[0]):
            raise C.unusable(data, "the answer of Manage Bet Codes is not one entry.", C.EARLIER,
                             **({} if lists else C.gaps([data], ["items"])),
                             note=", ".join(f"a list of {len(x)}" for x in lists) or "no list")
        return lists[0][0] if lists[0] else None

    @staticmethod
    def _differs(row: dict, record: L.Record) -> str:
        """What keeps an entry of the provider's ledger from being this request, by the names of its fields; empty if nothing does. It
        has to be a booking at this bookmaker, under the number the app was given or, without one, started when the app sent it."""
        action, target, number = row.get("action"), _dict(row.get("target")).get("key", record.bookmaker), row.get("operation_id")
        differs = _wrong((("action", action, "book", action == "book"),
                          ("target.key", target, record.bookmaker, target == record.bookmaker),
                          ("operation_id", number, record.operation_id, not record.operation_id or number == record.operation_id)))
        first, last = record.at - timedelta(minutes=2), record.at + CLEAR_AFTER
        t = _within(row.get("created_at"), first, last)
        if record.operation_id or _possible(t) and first <= t <= last:
            return differs
        return "; ".join(filter(None, (differs, f"created_at: {_told(row.get('created_at'), record.at, 'the request')}")))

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
        return self.ledger.finish(now, L.CLEARED, message=NOTES["ended"]), said


def _words_for(leg: Leg) -> str:
    return f"{leg.pick} · {leg.match}"


def _count(x) -> int | None:
    return x if type(x) is int else None


# ---------------------------------------------------------------- with a finished code
def usual(code: str) -> bool:
    """Whether this looks like a booking code."""
    return re.fullmatch(r"[A-Za-z0-9]{3,32}", code) is not None


def sound(record: L.Record) -> bool:
    """Nothing speaks against this code: the provider has loaded it back, and the app has no warning about it. Only then the picks of the
    record are surely those of the code, so that it can be sent to somebody, or saved as a slip with these picks."""
    return record.status == CREATED and record.verified is True and not record.warnings and usual(record.code)


def words(pool: pd.DataFrame) -> dict[str, list[tuple[str, str, pd.Timestamp]]]:
    """{what the booking record calls a pick: the key, side and kick-off of every pick in the pool with these words}, for ``again``."""
    out: dict[str, list] = {}
    for r in N.rows(pool.assign(t=pd.to_datetime(pool["t"], utc=True))).to_dict(orient="records"):
        out.setdefault(f"{r['market']} · {r['match']}", []).append((r["key"], r["side"], r["t"]))
    return out


def again(record: L.Record, named: dict[str, list[tuple[str, str, pd.Timestamp]]], now: datetime) -> tuple[tuple[str, str], ...]:
    """The picks of a booking as (key, side) pairs, in its order. The record holds only their words, and its fingerprint proves which picks
    they were: the same teams can meet twice in a month. Nothing if one of them has started, has changed or is not in the pool any more."""
    ahead = [[(k, side) for k, side, t in named.get(x, ()) if t > pd.Timestamp(now)] for x in record.picks]
    for picks in islice(product(*ahead), 1024):              # more would only be possible with ten matches or more that are there twice
        if fingerprint(record.bookmaker, picks) == record.booking:
            return picks
    return ()
