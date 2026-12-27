"""What is left on the owner's Manage Bet Codes account: credits, which pay for codes, and data lookups, which checks use up.

``GET /usage`` tells it and costs no credits. The provider's documentation (read on 2026-12-27) describes one part of the answer,
``regular_credits``: ``remaining`` and ``limit`` are whole numbers, and ``period`` is "lifetime" for the free credits, which are given once,
or "daily" for a plan that has new ones every midnight, Ghana time. Of the lookups (``data_metering``) and of the credits of the Developer
and Scale plans (``api_credits``) it says only that they are in the answer, not how.

That is known from the first real answers, on 2026-12-27, and from the provider's own account page, which shows the same answer. Of a free
account they have the lookups used and all of them (``_free``). Of a plan with daily credits they have only how many are allowed
(``_plan``). How many were used today they never have: the app counts that itself (``nba_edge.booking.memory``). Whatever is told otherwise
is shown as it is, under the names that the provider has for it, and nothing is worked out. ``Left.figures`` has all of it, so that one
picture of the page is enough to learn what is new.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from itertools import islice

from nba_edge.booking import client as C
from nba_edge.mixed_slip import kickoff_gh

ONCE, DAILY = "lifetime", "daily"      # the documented values of "period"
MOST, ALL = 6, 60                      # entries that are shown beside what is left, and in the list of all figures
TOO_LARGE = 10**9                      # a count that nobody can have
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


@dataclass(frozen=True)
class Pot:
    """Credits or lookups. ``left``: how many there are, or None if the answer doesn't say it in the documented way; ``limit``: of how many,
    if it is told; ``period``: ``ONCE``, ``DAILY`` or an empty text; ``others``: what else is there, as (name, value) of the provider. Of
    the regular credits there is nothing else if ``left`` is known: the rest of them says no more than these."""
    left: int | None = None
    limit: int | None = None
    period: str = ""
    others: tuple[tuple[str, str], ...] = ()

    @property
    def told(self) -> bool:
        return self.left is not None or bool(self.others)


@dataclass(frozen=True)
class Terms:
    """How many lookups can be used at most, ``a_day`` and ``a_month``, and when those of a free account are over (``ends``, in Ghana time).
    None if the answer doesn't tell it."""
    a_day: int | None = None
    a_month: int | None = None
    ends: datetime | None = None


@dataclass(frozen=True)
class Left:
    """What the provider said at the time ``at``. ``terms``: what holds for the lookups, if that is told as in the first real answers; for
    a plan there is no number of those that are left. ``api``: the credits of a Developer or Scale plan, empty without any. ``figures``:
    all that the answer has about the plan and its limits, lookups and credits, as (name, value) of the provider. ``details``: for support,
    if something is not told or not as documented, or a text was left out because it looks like the API key."""
    at: datetime
    credits: Pot = Pot()
    lookups: Pot = Pot()
    terms: Terms | None = None
    api: Pot = Pot()
    figures: tuple[tuple[str, str], ...] = ()
    details: C.Details = C.Details()

    @property
    def codes(self) -> int | None:
        """How many codes the credits are enough for; None if that is not known."""
        return None if self.credits.left is None or self.api.told else self.credits.left // C.CREDITS_PER_CODE


def _whole(x) -> int | None:
    return x if type(x) is int and 0 <= x < TOO_LARGE else None


def _entries(part, name: str = "") -> Iterator[tuple[str, object]]:
    """(name, value) of everything in a part of the answer, in its order, however deep it is: at most 50 levels, see ``answers.read``."""
    if isinstance(part, dict):
        for k, x in part.items():
            yield from _entries(x, f"{name} {(C._token(k, C._FIELD) or 'another field').replace('_', ' ')}".strip())
    elif isinstance(part, list):
        for i, x in enumerate(part, 1):
            yield from _entries(x, f"{name} {i}".strip())
    else:
        yield name, part


def _moment(text) -> datetime | None:
    """The day or the time that a text stands for; None if it is neither."""
    try:
        t = datetime.fromisoformat(text) if isinstance(text, str) and _DAY.match(text) else None
    except ValueError:
        return None
    return t if t and 2000 <= t.year < 2100 else None


def _time(text: str) -> str:
    """A day, or a time in Ghana time; an empty text if it is neither. Some times of the provider don't say their time zone."""
    t = _moment(text)
    if t is None:
        return ""
    if len(text) == 10:
        return f"{t:%a %b} {t.day}"
    return kickoff_gh(t) if t.tzinfo else f"{kickoff_gh(t.replace(tzinfo=UTC))} (time zone not told)"


def _value(x) -> str:
    """A number, a yes or no, a day, a time or a word without figures. Of any other text only that it is one: see ``client.form``."""
    if isinstance(x, bool) or x is None:
        return {True: "yes", False: "no", None: "–"}[x]
    if isinstance(x, (int, float)):
        return "a number" if not abs(x) < TOO_LARGE else f"{x:,}" if isinstance(x, int) else f"{x:,.4f}".rstrip("0").rstrip(".")
    return _time(x) or C._token(x, C._FIELD).replace("_", " ") or C.form(x)


def _shown(entries, most: int) -> tuple[tuple[str, str], ...]:
    """The first of these entries as texts, and whether there are more."""
    found = [(name[:60], _value(x)) for name, x in islice(entries, most + 1)]
    return tuple(found if len(found) <= most else [*found[:most], ("and more", "")])


def _pot(part, name: str = "remaining") -> Pot:
    """``name``: the field that says how many are left."""
    fields = part if isinstance(part, dict) else {}
    left, limit = _whole(fields.get(name)), _whole(fields.get("limit"))
    if left is None or limit is not None and limit < left:
        limit = None
    told = {name} if limit is None else {name, "limit"}
    rest = {k: x for k, x in fields.items() if left is None or k not in told} if isinstance(part, dict) else part
    period = fields.get("period")
    return Pot(left, limit, period if period in (ONCE, DAILY) else "", () if rest is None else _shown(_entries(rest), MOST))


def _named(entries: list, name: str):
    """The value with this name; None if there is none, or more than one."""
    found = [x for what, x in entries if what == name]
    return found[0] if len(found) == 1 else None


def _free(entries: list, now: datetime) -> tuple[Pot, Terms] | None:
    """What is left of the lookups of a free account; None if they are not told as in the first real answer. That had the numbers which the
    documentation gives: 300 in 14 days, 100 a day at most. After a check of 3 picks and the request for a code "trial units used" was 9
    higher, which is what these use. After the 14 days what is left can't be used any more, so then nothing is."""
    used, limit = _whole(_named(entries, "trial units used")), _whole(_named(entries, "trial units limit"))
    if used is None or not limit:
        return None
    begun, days = _moment(_named(entries, "trial started at")), _whole(_named(entries, "trial days"))
    known = begun and days and days <= 366
    ends = begun.replace(tzinfo=begun.tzinfo or UTC).astimezone(UTC) + timedelta(days=days) if known else None
    left = 0 if ends and ends <= now else max(limit - used, 0)
    return Pot(left, limit), Terms(_whole(_named(entries, "trial daily cap")) or None, ends=ends)


def _plan(entries: list) -> tuple[Pot, Terms] | None:
    """How many lookups a plan with daily credits allows; None if that is not told as in the first real answer. How many are used is not
    told: the provider's own account page shows only these two for such a plan. "search units used" was 0 there. Should it ever count
    something, it is shown under this name of its own, because nobody knows since when it counts."""
    a_day, a_month, used = (_whole(_named(entries, f"search {name}")) for name in ("daily limit", "monthly limit", "units used"))
    if not a_day or not a_month:
        return None
    return Pot(others=(("search units used", _value(used)),) if used else ()), Terms(a_day, a_month)


def _figures(answer: dict, now: datetime) -> Iterator[tuple[str, object]]:
    """All of the answer that is about the plan and its limits, the lookups and the credits. "daily" has a row for each of the last 30 days,
    with the credits that were spent on it. That of today is enough."""
    days, day = answer.get("daily"), f"{now:%Y-%m-%d}"
    today = [("today", x) for x in days if isinstance(x, dict) and x.get("date") == day] if isinstance(days, list) else []
    parts = [(name.replace("_", " "), answer.get(name)) for name in ("rate_limits", "regular_credits", "api_credits", "tracks", "jobs")]
    for name, part in (("plan", answer.get("plan")), ("", answer.get("data_metering")), *today, *parts):
        if part is not None:
            yield from _entries(part, name)


def _unknown(answer: dict, left: Left) -> dict:
    """What ``Details`` should say of all that is not told, or not as documented. All at once: one picture of the page has to be enough."""
    mine, lookups, notes = answer.get("regular_credits"), answer.get("data_metering"), []
    found = [C.gaps([answer], ("regular_credits", "data_metering"))]
    if mine is not None and left.credits.left is None:
        found.append(C.gaps([mine], ["remaining"], "regular_credits."))
        notes += [] if found[-1] else [f"regular_credits.remaining: {C.kind(mine['remaining'])}"]
    if lookups is not None and not left.lookups.told and not left.terms:
        notes.append("data_metering: empty")
    told = {name: tuple(x for part in found for x in part.get(name, ())) for name in ("missing", "others")} | {"note": ", ".join(notes)}
    return {name: x for name, x in told.items() if x}


def read(answer: dict, now: datetime) -> Left:
    """What an answer to ``client.usage`` says. ``ApiError`` if it has nothing about credits or lookups."""
    mine, lookups, paid = _pot(answer.get("regular_credits")), _pot(answer.get("data_metering")), answer.get("api_credits")
    any_paid = any(type(x) in (int, float) and x > 0 for _, x in _entries(paid))
    entries, found = list(_entries(answer.get("data_metering"))), None
    if lookups.left is None and not any_paid and all(x is False for what, x in entries if what == "grandfathered"):      # else other terms
        found = _free(entries, now) if mine.period == ONCE else _plan(entries) if mine.period == DAILY else None
    left = Left(now, mine if mine.left is None else replace(mine, others=()), *(found or (lookups, None)),
                _pot(paid, "total_remaining") if any_paid else Pot(), _shown(_figures(answer, now), ALL))
    unknown, seen = _unknown(answer, left), C.about(answer)
    if not (left.credits.told or left.lookups.told or left.api.told):
        raise C.unusable(answer, "the answer of Manage Bet Codes has nothing about credits or lookups.", **unknown)
    return replace(left, details=replace(seen, **unknown)) if unknown or seen.withheld else left
