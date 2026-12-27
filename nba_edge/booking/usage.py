"""What is left on the owner's Manage Bet Codes account: credits, which pay for codes, and data lookups, which checks use up.

``GET /usage`` tells it and costs no credits. The provider's documentation (read on 2026-12-27) describes one part of the answer,
``regular_credits``: ``remaining`` and ``limit`` are whole numbers, and ``period`` is "lifetime" for the free credits, which are given once,
or "daily" for a plan that has new ones every midnight, Ghana time. Of the lookups (``data_metering``) and of the credits of the Developer
and Scale plans (``api_credits``) it says only that they are in the answer, not how. So nothing is worked out from what is in there: it is
shown as it is, under the names that the provider has for it. A number is only called "left" if it is told in the documented way.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import islice

from nba_edge.booking import client as C
from nba_edge.mixed_slip import kickoff_gh

ONCE, DAILY = "lifetime", "daily"      # the documented values of "period"
MOST = 12                              # entries of one part that are shown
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
class Left:
    """What the provider said at the time ``at``. ``api``: the credits of a Developer or Scale plan, empty without any. ``details``: for
    support, if something is not told or not as documented, or a text was left out because it looks like the API key."""
    at: datetime
    credits: Pot = Pot()
    lookups: Pot = Pot()
    api: Pot = Pot()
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


def _time(text: str) -> str:
    """A day, or a time in Ghana time; an empty text if it is neither. Some times of the provider don't say their time zone."""
    try:
        t = datetime.fromisoformat(text) if _DAY.match(text) else None
    except ValueError:
        return ""
    if t is None or not 2000 <= t.year < 2100:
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


def _pot(part) -> Pot:
    fields = part if isinstance(part, dict) else {}
    left, limit = _whole(fields.get("remaining")), _whole(fields.get("limit"))
    if left is None or limit is not None and limit < left:
        limit = None
    told = {"remaining"} if limit is None else {"remaining", "limit"}
    rest = {k: x for k, x in fields.items() if left is None or k not in told} if isinstance(part, dict) else part
    others = [(name[:60], _value(x)) for name, x in islice(_entries(rest), MOST + 1)] if rest is not None else []
    if len(others) > MOST:
        others[MOST:] = [("and more", "")]
    period = fields.get("period")
    return Pot(left, limit, period if period in (ONCE, DAILY) else "", tuple(others))


def _unknown(answer: dict, left: Left) -> dict:
    """What ``Details`` should say of all that is not told, or not as documented. All at once: one picture of the page has to be enough."""
    mine, lookups, notes = answer.get("regular_credits"), answer.get("data_metering"), []
    found = [C.gaps([answer], ("regular_credits", "data_metering"))]
    if mine is not None and left.credits.left is None:
        found.append(C.gaps([mine], ["remaining"], "regular_credits."))
        notes += [] if found[-1] else [f"regular_credits.remaining: {C.kind(mine['remaining'])}"]
    if lookups is not None and not left.lookups.told:
        notes.append("data_metering: empty")
    told = {name: tuple(x for part in found for x in part.get(name, ())) for name in ("missing", "others")} | {"note": ", ".join(notes)}
    return {name: x for name, x in told.items() if x}


def read(answer: dict, now: datetime) -> Left:
    """What an answer to ``client.usage`` says. ``ApiError`` if it has nothing about credits or lookups."""
    mine, paid = _pot(answer.get("regular_credits")), answer.get("api_credits")
    any_paid = any(type(x) in (int, float) and x > 0 for _, x in _entries(paid))
    left = Left(now, mine if mine.left is None else replace(mine, others=()), _pot(answer.get("data_metering")),
                _pot(paid) if any_paid else Pot())
    unknown, seen = _unknown(answer, left), C.about(answer)
    if not (left.credits.told or left.lookups.told or left.api.told):
        raise C.unusable(answer, "the answer of Manage Bet Codes has nothing about credits or lookups.", **unknown)
    return replace(left, details=replace(seen, **unknown)) if unknown or seen.withheld else left
