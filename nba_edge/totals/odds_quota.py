"""Credit budget and durable usage ledger for The Odds API (Phase E5b). Makes no provider calls.

Credit rule (The Odds API v4 guide, read 2026-11-16 - an ESTIMATE until a genuine response's headers confirm it):
    cost = number of markets x number of regions, where an explicit bookmaker list counts as one region per
    started group of 10 bookmakers. Requests naming both regions and bookmakers are refused (rule not verified).

Budget (environment, explicit; defaults are conservative):
    NBA_EDGE_ODDS_API_DAILY_CREDIT_CEILING   credits allowed per UTC day (default 20)
    NBA_EDGE_ODDS_API_RESERVED_CREDITS       provider credits that must remain untouched (default 50)
A request is refused if today's usage + its projected cost would exceed the ceiling, or if the provider's last
reported remaining credits minus the projected cost would fall below the reserve.

Ledger: one JSON file OUTSIDE the NBA database (default <project>/data/odds_quota/the_odds_api_ledger.json, override
NBA_EDGE_ODDS_QUOTA_LEDGER). Entries are append-only: a "reserve" entry (estimated cost) is written BEFORE a request is
sent, a "settle" entry afterwards (the provider's x-requests-last if supplied, otherwise the estimate stays). Usage
therefore survives restarts and crashes (an unsettled reservation keeps counting its estimate). Writes are atomic
(temporary file + replace) under an exclusive lock file; the file carries a sha256 checksum of its entries. A
missing ledger starts empty; an unreadable, tampered or inconsistent ledger raises LedgerCorrupt and blocks requests -
it is never reset automatically. There is no top-up, subscription or payment mechanism.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.config import PROJECT_ROOT

SCHEMA = "nba_edge.odds_quota_ledger"
VERSION = 1
PROVIDER = "the_odds_api"
QUOTA_HEADERS = ("x-requests-remaining", "x-requests-used", "x-requests-last")
_SAFE_ERROR = re.compile(r"^[a-z_]{3,40}(:[A-Za-z_][A-Za-z0-9_]{0,59})?$")    # classified codes only, no free text


class QuotaError(RuntimeError):
    pass


class QuotaRefused(QuotaError):
    def __init__(self, message: str, audit: dict):
        super().__init__(message)
        self.audit = audit


class LedgerCorrupt(QuotaError):
    pass


class LedgerLocked(QuotaError):
    pass


@dataclass(frozen=True)
class CreditRule:
    credits_per_market_per_region: int = 1
    bookmakers_per_region: int = 10
    source: str = "The Odds API v4 guide (read 2026-11-16): cost = markets x regions; 10 bookmakers = 1 region"


@dataclass(frozen=True)
class Budget:
    daily_ceiling: int = 20
    reserve: int = 50

    def __post_init__(self):
        if not (isinstance(self.daily_ceiling, int) and self.daily_ceiling > 0):
            raise ValueError("daily credit ceiling must be a positive integer")
        if not (isinstance(self.reserve, int) and self.reserve >= 0):
            raise ValueError("reserved credits must be a non-negative integer")

    @classmethod
    def from_env(cls) -> Budget:
        def _int(name, default):
            raw = os.environ.get(name, str(default))
            try:
                return int(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer (got {raw!r})") from exc
        return cls(_int("NBA_EDGE_ODDS_API_DAILY_CREDIT_CEILING", 20), _int("NBA_EDGE_ODDS_API_RESERVED_CREDITS", 50))


def _split(v) -> list[str]:
    return [x.strip() for x in str(v or "").split(",") if x.strip()]


def estimate_credits(request: dict, rule: CreditRule = CreditRule()) -> dict:
    markets, regions, books = _split(request.get("markets")), _split(request.get("regions")), \
        _split(request.get("bookmakers"))
    if not markets:
        raise ValueError("request names no markets")
    if regions and books:
        raise ValueError("request names both regions and bookmakers; the credit rule for that is not verified")
    if not regions and not books:
        raise ValueError("request names neither regions nor bookmakers")
    units = len(regions) if regions else math.ceil(len(books) / rule.bookmakers_per_region)
    return {"credits": len(markets) * units * rule.credits_per_market_per_region, "markets": len(markets),
            "region_units": units, "basis": "estimate", "confirmed": False, "rule": rule.source}


def parse_quota_headers(headers) -> dict:
    """The three documented quota headers (case-insensitive) as integers; anything else is ignored."""
    low = {str(k).lower(): v for k, v in dict(headers or {}).items()}
    out, invalid = {}, []
    for h in QUOTA_HEADERS:
        if h in low:
            try:
                out[h] = int(str(low[h]).strip())
            except ValueError:
                invalid.append(h)
    return {"values": out, "invalid": invalid}


def ledger_path() -> Path:
    override = os.environ.get("NBA_EDGE_ODDS_QUOTA_LEDGER")
    return Path(override) if override else PROJECT_ROOT / "data" / "odds_quota" / "the_odds_api_ledger.json"


def _iso(t) -> str:
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _now(now=None) -> pd.Timestamp:
    t = pd.Timestamp(now or datetime.now(UTC))
    if t.tzinfo is None:
        raise ValueError("time must be timezone-aware")
    return t.tz_convert("UTC")


def _checksum(entries: list) -> str:
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Ledger:
    def __init__(self, path: Path | None = None, lock_timeout: float = 10.0):
        self.path = Path(path or ledger_path())
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.lock_timeout = lock_timeout

    # ---------------------------------------------------------------- storage

    @contextmanager
    def _lock(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.lock_timeout
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except (FileExistsError, PermissionError):   # Windows: a lock file being deleted reports PermissionError
                if time.monotonic() > deadline:
                    raise LedgerLocked(f"quota ledger is locked ({self.lock_path}); if no capture is running, "
                                       f"inspect and remove the lock file manually") from None
                time.sleep(0.02)
        try:
            os.write(fd, f"{os.getpid()} {_iso(_now())}".encode())
            yield
        finally:
            os.close(fd)
            os.unlink(self.lock_path)

    def _load(self) -> list:
        if not self.path.exists():
            return []
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LedgerCorrupt(f"quota ledger unreadable: {exc}") from exc
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("version") != VERSION \
                or doc.get("provider") != PROVIDER or not isinstance(doc.get("entries"), list):
            raise LedgerCorrupt("quota ledger has an unexpected format")
        if doc.get("checksum") != _checksum(doc["entries"]):
            raise LedgerCorrupt("quota ledger checksum mismatch (edited or damaged); refusing to continue")
        ids = set()
        for e in doc["entries"]:
            if not isinstance(e, dict) or e.get("kind") not in ("reserve", "settle") or not e.get("id"):
                raise LedgerCorrupt("quota ledger contains a malformed entry")
            if e["kind"] == "reserve":
                if not (isinstance(e.get("credits"), int) and e["credits"] >= 0) or e["id"] in ids:
                    raise LedgerCorrupt("quota ledger contains an invalid reservation")
                ids.add(e["id"])
            elif e.get("ref") not in ids:
                raise LedgerCorrupt("quota ledger settles an unknown reservation")
        return doc["entries"]

    def _save(self, entries: list) -> None:
        doc = {"schema": SCHEMA, "version": VERSION, "provider": PROVIDER, "entries": entries,
               "checksum": _checksum(entries)}
        tmp = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(doc, indent=1, sort_keys=True))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    # ---------------------------------------------------------------- accounting

    @staticmethod
    def _summary(entries: list, day: str) -> dict:
        settles = {e["ref"]: e for e in entries if e["kind"] == "settle"}
        used, pending, remaining, remaining_at = 0, 0, None, None
        for e in entries:
            if e["kind"] != "reserve" or e["date_utc"] != day:
                continue
            s = settles.get(e["id"])
            used += s["credits"] if (s and isinstance(s.get("credits"), int)) else e["credits"]
            pending += 0 if s else 1
        for e in entries:
            if e["kind"] == "settle" and isinstance(e.get("remaining"), int):
                if remaining_at is None or e["at_utc"] >= remaining_at:
                    remaining, remaining_at = e["remaining"], e["at_utc"]
        return {"date_utc": day, "used_today": used, "unsettled_reservations": pending,
                "last_remaining": remaining, "last_remaining_at_utc": remaining_at}

    def status(self, budget: Budget, now=None) -> dict:
        t = _now(now)
        s = self._summary(self._load(), t.strftime("%Y-%m-%d"))
        return {**s, "daily_ceiling": budget.daily_ceiling, "reserve": budget.reserve,
                "available_today": max(budget.daily_ceiling - s["used_today"], 0), "ledger": str(self.path)}

    def reserve(self, estimate: dict, budget: Budget, now=None, note: str | None = None) -> str:
        """Check the budget and append a reservation atomically (refuses with an audit record)."""
        cost = int(estimate["credits"])
        t = _now(now)
        with self._lock():
            entries = self._load()
            s = self._summary(entries, t.strftime("%Y-%m-%d"))
            audit = {**s, "projected_cost": cost, "cost_basis": estimate.get("basis", "estimate"),
                     "cost_confirmed": bool(estimate.get("confirmed")), "daily_ceiling": budget.daily_ceiling,
                     "reserve": budget.reserve, "at_utc": _iso(t)}
            if s["used_today"] + cost > budget.daily_ceiling:
                raise QuotaRefused(f"daily credit ceiling: used {s['used_today']} + projected {cost} > "
                                   f"{budget.daily_ceiling}", audit)
            if s["last_remaining"] is not None and s["last_remaining"] - cost < budget.reserve:
                raise QuotaRefused(f"provider credits: last reported remaining {s['last_remaining']} - projected "
                                   f"{cost} < reserve {budget.reserve}", audit)
            rid = uuid.uuid4().hex
            entries.append({"id": rid, "kind": "reserve", "at_utc": _iso(t), "date_utc": t.strftime("%Y-%m-%d"),
                            "credits": cost, "basis": estimate.get("basis", "estimate"), "note": note})
            self._save(entries)
            return rid

    def settle(self, reservation_id: str, headers=None, capture_id: str | None = None, now=None,
               error: str | None = None) -> dict:
        """Record the outcome. Without an x-requests-last header the reserved estimate keeps counting."""
        q = parse_quota_headers(headers)
        t = _now(now)
        with self._lock():
            entries = self._load()
            if not any(e["kind"] == "reserve" and e["id"] == reservation_id for e in entries):
                raise QuotaError("unknown reservation")
            if any(e["kind"] == "settle" and e["ref"] == reservation_id for e in entries):
                raise QuotaError("reservation already settled")
            if error is not None and not (isinstance(error, str) and _SAFE_ERROR.match(error)):
                error = "unclassified_error"       # free text is never stored (it could carry a credential)
            last = q["values"].get("x-requests-last")
            entry = {"id": uuid.uuid4().hex, "kind": "settle", "ref": reservation_id, "at_utc": _iso(t),
                     "credits": last, "basis": "header" if last is not None else "estimate",
                     "remaining": q["values"].get("x-requests-remaining"), "used": q["values"].get("x-requests-used"),
                     "invalid_headers": q["invalid"], "capture_id": capture_id, "error": error}
            entries.append(entry)
            self._save(entries)
            return entry
