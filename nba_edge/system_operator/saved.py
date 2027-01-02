"""Saved accumulators and saved mixed slips, read back only.

Uses the existing readers and graders unchanged: ``accumulator.load_slips`` + ``accumulator.grade`` and
``mixed_slip_store.load`` + ``mixed_slip.settle``. Nothing here saves, removes or edits a slip, and a storage error is
reported, never hidden or worked around.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge import accumulator as A
from nba_edge import mixed_slip as M
from nba_edge import sportybet_names as N
from nba_edge.system_operator import constraints as C

API = 7   # interface version; must equal freshness.EXPECTED_API (see freshness.py)
SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)


def load(db_path: Path | None = None, load_accumulators=None, load_mixed=None) -> dict:
    out = {"accumulators": [], "mixed": [], "errors": {}}
    try:
        out["accumulators"] = A.grade((load_accumulators or A.load_slips)(), db_path)
    except Exception as exc:  # noqa: BLE001 - storage not configured or unreachable
        out["errors"]["accumulators"] = f"{type(exc).__name__}: {exc}"
    try:
        if load_mixed is None:
            from nba_edge import mixed_slip_store as S
            load_mixed = S.load
        out["mixed"] = M.settle(load_mixed(), db_path)
    except Exception as exc:  # noqa: BLE001
        out["errors"]["mixed"] = f"{type(exc).__name__}: {exc}"
    return out


def latest(saved: dict) -> tuple[str, dict] | None:
    """('accumulator' | 'mixed slip', record) for the most recently saved slip of either kind."""
    items = [("accumulator", s) for s in saved.get("accumulators", [])] + \
            [("mixed slip", s) for s in saved.get("mixed", [])]
    if not items:
        return None
    return max(items, key=lambda x: str(x[1].get("created_at") or ""))


@dataclass
class Selection:
    """Which saved slip a request means, decided only from the slips already read by ``load``.

    status: ``latest`` (no details given: the newest slip), ``match`` (exactly one slip fits every detail, or the newest
    fitting one when the request said "latest"), ``none`` (no slip fits), ``ambiguous`` (several fit), ``empty`` (no
    saved slips at all). A specific request is never answered with a slip that does not fit it."""
    status: str
    item: tuple[str, dict] | None = None
    candidates: list[tuple[str, dict]] = field(default_factory=list)
    criteria: str = ""
    unread: list[str] = field(default_factory=list)
    unreadable_times: int = 0
    latest_of_kind: bool = False    # only a slip type was named ("my mixed slip"): the newest slip of that type
    kind: str | None = None          # the slip type named, if any


def _items(saved: dict) -> list[tuple[str, dict]]:
    return [("accumulator", s) for s in saved.get("accumulators", [])] + \
        [("mixed slip", s) for s in saved.get("mixed", [])]


def _saved_at(slip: dict, tz: ZoneInfo):
    try:
        ts = pd.Timestamp(slip.get("created_at"))
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
    return ts.tz_convert(tz)


def _fits(kind: str, slip: dict, q: C.SavedQuery, today, tz) -> bool | None:
    """True / False, or None when the slip's save time cannot be read and the request depends on it."""
    if q.kind is not None and kind != q.kind:
        return False
    if q.legs is not None and len(slip.get("legs") or []) != q.legs:
        return False
    if q.ref is not None and q.ref.upper() not in {str(slip.get(k) or "").upper() for k in ("id", "booking_code")}:
        return False
    if q.month is None and q.relative_day is None and q.time is None:
        return True
    at = _saved_at(slip, tz)
    if at is None:
        return None
    if q.relative_day is not None and at.date() != today + timedelta(days=q.relative_day):
        return False
    if q.month is not None and (at.month, at.day) != (q.month, q.day):
        return False
    if q.year is not None and at.year != q.year:
        return False
    return q.time is None or at.strftime("%H:%M" if len(q.time) == 5 else "%H") == q.time


def _newest(items: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    return sorted(items, key=lambda x: str(x[1].get("created_at") or ""), reverse=True)


def select(saved: dict, query: C.SavedQuery | None, now=None, tz: str = C.TIMEZONE) -> Selection:
    """The saved slip a request means, from the slips ``load`` already read (nothing else is read or written)."""
    zone = ZoneInfo(tz)
    unread = [("mixed slips" if what == "mixed" else "accumulators") for what in saved.get("errors", {})]
    q = query or C.SavedQuery()
    items = _items(saved)
    if not q.specific:
        last = latest(saved)
        return Selection("latest" if last else "empty", last, [], q.describe(), unread)
    if q.kind is not None and not any(getattr(q, k) is not None for k in ("year", "month", "day", "relative_day",
                                                                         "time", "legs", "ref")):
        of_kind = _newest([(k, x) for k, x in items if k == q.kind])
        unread_kind = [u for u in unread if u == q.kind + "s"]
        return Selection("latest" if of_kind else "empty", of_kind[0] if of_kind else None, of_kind, q.describe(),
                         unread_kind, latest_of_kind=True, kind=q.kind)
    today = (pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC"))
    today = (today.tz_localize("UTC") if today.tzinfo is None else today).tz_convert(zone).date()
    fits, unknown = [], 0
    for kind, slip in items:
        f = _fits(kind, slip, q, today, zone)
        if f is None:
            unknown += 1
        elif f:
            fits.append((kind, slip))
    fits = _newest(fits)
    sel = Selection("none", None, [], q.describe(), unread, unknown)
    if len(fits) == 1 or (fits and q.latest):
        sel.status, sel.item = "match", fits[0]
        sel.candidates = fits if len(fits) > 1 else []
    elif len(fits) > 1:
        sel.status, sel.candidates = "ambiguous", fits
    elif items:
        sel.candidates = _closest(items, q, today, zone)
    else:
        sel.status = "empty"
    return sel


def _closest(items, q: C.SavedQuery, today, zone) -> list[tuple[str, dict]]:
    """Slips that share the requested date or the requested number of legs, newest first (at most 5)."""
    near = []
    for kind, slip in items:
        same_day = (q.month is not None or q.relative_day is not None) and _fits(
            kind, slip, C.SavedQuery(year=q.year, month=q.month, day=q.day, relative_day=q.relative_day), today, zone)
        same_legs = q.legs is not None and len(slip.get("legs") or []) == q.legs
        if same_day or same_legs:
            near.append((kind, slip))
    return _newest(near)[:5]


def describe_slip(kind: str, slip: dict) -> str:
    name = slip.get("name") or slip.get("booking_code") or slip.get("id") or "unnamed"
    return (f"{kind} {name} (ID {slip.get('id', '?')}), saved {str(slip.get('created_at', ''))[:16].replace('T', ' ')} "
            f"UTC, {len(slip.get('legs') or [])} legs, {slip.get('status', 'pending')}")


def walkthrough(kind: str, slip: dict) -> list[str]:
    """One line per leg, as saved: match, selection, kick-off (Ghana time), probability and price at saving, and the
    app's provisional result."""
    lines = []
    for i, leg in enumerate(map(N.row, slip.get("legs", [])), 1):          # football names as on SportyBet
        prob = leg.get("prob", leg.get("model_prob"))
        price = leg.get("price", leg.get("reference_price"))
        sb = leg.get("sportybet_odds")
        bits = [f"{i}. {leg.get('match')} - {leg.get('slip_outcome') or leg.get('market')}",
                f"kick-off {M.kickoff_gh(leg.get('t'))} (Ghana time)"]
        if prob is not None:
            bits.append(f"system probability when saved {float(prob):.1%}")
        if price is not None:
            bits.append(f"stored reference price {float(price):,.2f}")
        if sb is not None:
            bits.append(f"SportyBet odds {'when the code was made' if slip.get('made_by') else 'you entered'} {float(sb):,.2f}")
        bits.append(f"result: {leg.get('status', 'pending')} (provisional, from the app's stored scores)")
        lines.append(" · ".join(bits))
    return lines
