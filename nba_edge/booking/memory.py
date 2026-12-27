"""What the running app remembers so that a check uses fewer of the owner's data lookups: matches that were found, and how many lookups were
used today.

Only in the app's own memory: nothing here is written to a file, a log or the booking record, and all of it is gone when the app restarts
or is updated. ``fresh`` makes what is kept, a dict with a lock and plain values, and the page has one of it for the whole app.
``Memory`` works on it, for any session and thread.

A match is remembered for ``LASTS`` under what it is in the app (``workflow._match``) with what a search said about it: its number, teams,
competition and kick-off. That only takes the place of the search. The odds are asked for every time, with every check of the answer.

The lookups are counted, because the provider doesn't tell for a plan how many are used: see ``workflow.BookingDesk._asked``. A day is one
in UTC, which is Ghana time. What was used before the app started is not known, but for the requests for a code: they are in the booking
record.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta

from nba_edge.booking.ledger import Record

MOST, LASTS = 500, timedelta(hours=3)      # matches that are remembered, and for how long
PER_PICK = 3                               # lookups for a pick from the check to the code: its match, its odds, and its odds before paying


def fresh(now: datetime) -> dict:
    """An empty memory. ``since``: from when on it counts."""
    return {"lock": threading.Lock(), "matches": {}, "since": now, "day": "", "used": 0, "refused": None}


def _day(at: datetime) -> str:
    return f"{at.astimezone(UTC):%Y-%m-%d}"


class Memory:
    def __init__(self, kept: dict):
        self._kept = kept

    # ------------------------------------------------------------ the matches
    def find(self, match: tuple, now: datetime) -> dict | None:
        """What a search has said about this match, if that is not too long ago."""
        with self._kept["lock"]:
            event, at = self._kept["matches"].get(match, (None, now))
        return dict(event) if event and timedelta(0) <= now - at < LASTS else None

    def remember(self, match: tuple, event: dict, now: datetime) -> None:
        with self._kept["lock"]:
            matches = self._kept["matches"]
            matches.pop(match, None)                          # the newest stands last
            matches[match] = dict(event), now
            for old in list(matches)[:-MOST]:
                del matches[old]

    def forget(self, match: tuple) -> None:
        with self._kept["lock"]:
            self._kept["matches"].pop(match, None)

    # ------------------------------------------------------------ the lookups
    def count(self, lookups: int, at: datetime) -> None:
        day = _day(at)
        with self._kept["lock"]:
            if self._kept["day"] < day:
                self._kept.update(day=day, used=0)
            if self._kept["day"] == day:                      # else it was sent before midnight, and today's have begun meanwhile
                self._kept["used"] += lookups

    def used(self, now: datetime, records: Iterable[Record] = ()) -> int:
        """About how many lookups were used today. ``records``: the booking record. Its requests of today from before this memory began are
        those of an app that has been restarted since."""
        with self._kept["lock"]:
            counted, since = self._kept["used"] if self._kept["day"] == _day(now) else 0, self._kept["since"]
        return counted + PER_PICK * sum(len(r.picks) for r in records if r.at < since and _day(r.at) == _day(now))

    def refuse(self, at: datetime) -> None:
        """The provider has said that today's lookups are used up."""
        with self._kept["lock"]:
            self._kept["refused"] = at

    def refused(self, now: datetime) -> datetime | None:
        """When it said so, if that was today."""
        with self._kept["lock"]:
            at = self._kept["refused"]
        return at if at and _day(at) == _day(now) else None
