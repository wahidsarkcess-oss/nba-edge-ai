"""Weekly betting limit: an amount that the user sets, beside the stakes typed in on My Slips this week. It warns and never blocks
anything. It knows only what is typed in there: the app sees no bet at SportyBet.

A week runs from Monday to Sunday in Ghana time, and a stake counts in the week in which its slip was saved. Removed slips don't count.

Storage: ``betting_limit.json`` through ``mixed_slip_store`` (the same safe read -> change -> replace as the saved slips). The file keeps
the last changes, so that a limit that was raised during the week can say so.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from nba_edge import mixed_slip as M
from nba_edge import mixed_slip_store as S

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
NEAR = 0.80                             # from this share of the limit on the page says that it is almost reached
HIGHEST = 1_000_000.0
KEEP = 60                               # changes kept in the file


def _reject(name: str):
    raise ValueError(f"an invalid number ({name})")


def _start(x) -> pd.Timestamp | None:
    t = pd.to_datetime(x, utc=True, errors="coerce") if isinstance(x, str) else pd.NaT
    return None if pd.isna(t) else t


def loads(text: str | None) -> list[dict]:
    """The changes from the file, oldest first; refuses damaged data instead of taking a wrong amount from it."""
    if text is None or not str(text).strip():
        return []
    data = json.loads(text, parse_constant=_reject)
    if not isinstance(data, list):
        raise ValueError("not a list")  # noqa: TRY004 - one error type for bad saved data
    for i, r in enumerate(data, 1):
        amount = r.get("amount", "") if isinstance(r, dict) else ""
        good = amount is None or isinstance(amount, (int, float)) and not isinstance(amount, bool) and 0 < amount <= HIGHEST
        if not good or _start(r.get("set_at")) is None:
            raise ValueError(f"change {i} of the limit is incomplete")
    return data


FILE = S.StoredFile("betting_limit.json", "NBA_EDGE_BETTING_LIMIT_PATH", "weekly betting limit", loads)


def load() -> list[dict]:
    """Every kept change. Raises ``mixed_slip_store.StoreError`` when the file can't be read."""
    return S._read(FILE)[0]


def save(amount: float | None, now: datetime | None = None) -> dict:
    """Set the limit for a week, or turn it off with ``None``."""
    if amount is not None:
        amount = M._number(amount)
        if amount is None or not 0 < round(amount, 2) <= HIGHEST:
            raise ValueError("The limit must be a positive amount.")
        amount = round(amount, 2)
    new = {"amount": amount, "set_at": (now or datetime.now(UTC)).isoformat(timespec="microseconds")}
    S._change(lambda records: [*records, new][-KEEP:], lambda back: new in back, FILE)
    return new


def monday(now: datetime) -> date:
    day = pd.Timestamp(now).tz_convert(M.GH).date()
    return day - timedelta(days=day.weekday())


@dataclass(frozen=True)
class Week:
    start: date                         # its Monday
    limit: float | None
    staked: float = 0.0
    slips: int = 0                      # with a stake
    without: int = 0                    # slips saved this week that have none (yet)
    before: float | None = None         # the limit that this week began with, if it was raised since

    @property
    def left(self) -> float:
        return max(0.0, (self.limit or 0) - self.staked)

    @property
    def level(self) -> str:
        """"over", "reached", "near" or "" (there is room, or no limit)."""
        if self.limit is None:
            return ""
        have, limit = round(self.staked, 2), round(self.limit, 2)
        return "over" if have > limit else "reached" if have == limit else "near" if have >= NEAR * limit else ""

    def counts(self, slip: dict) -> bool:
        """Whether the stake of this saved slip is one of this week's."""
        t = _start(slip.get("created_at"))
        return t is not None and not slip.get("removed_at") and monday(t) == self.start

    def over_with(self, amount: float | None, slip: dict | None = None) -> float | None:
        """By how much this stake would go over the limit, for a new slip or in place of the stake that ``slip`` has; None if it doesn't."""
        amount = M._number(amount)
        if self.limit is None or not amount or slip is not None and not self.counts(slip):
            return None
        new = self.staked - (M._number((slip or {}).get("stake")) or 0) + amount
        return round(new - self.limit, 2) if round(new, 2) > round(self.limit, 2) else None


def week(changes: Iterable[dict], slips: Iterable[dict], now: datetime) -> Week:
    """This week's stakes beside the limit that counts now. ``changes`` from ``load``, ``slips`` from ``mixed_slip_store.load``."""
    start = monday(now)
    said = [(_start(r["set_at"]), M._number(r["amount"])) for r in changes]
    said.sort(key=lambda x: x[0])
    limit = said[-1][1] if said else None
    old = [x for t, x in said if monday(t) < start]
    before = next((x for x in (*old[-1:], *(x for _, x in said[len(old):])) if x), None)
    this = Week(start, limit)
    mine = [M._number(r.get("stake")) for r in slips if this.counts(r)]
    return Week(start, limit, round(sum(x for x in mine if x), 2), sum(bool(x) for x in mine), sum(not x for x in mine),
                before if before and limit and limit > before else None)
