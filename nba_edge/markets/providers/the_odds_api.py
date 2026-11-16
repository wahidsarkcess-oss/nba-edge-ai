"""The Odds API (v4) - NBA full-game TOTALS only. OFFLINE adapter (Phase E5a).

This module parses a response that was already saved to disk/memory. It contains no HTTP code, makes no network
requests and never sees an API key; fetching (with quota handling) is a later, separately approved stage.

Documented response (https://the-odds-api.com/liveapi/guides/v4/, read 2026-11-16) - one list of events:
    event      id, sport_key, sport_title, commence_time, home_team, away_team, bookmakers[]
    bookmaker  key, title, markets[]   (bookmaker-level last_update is documented as deprecated)
    market     key, last_update ("the last time our system saw odds for that market from the bookmaker"), outcomes[]
    outcome    name, price, point

What one ``ProviderEvent`` (event x bookmaker) carries:
    bookmaker         the provider's bookmaker key, verbatim (e.g. "unibet_uk"); identity is derived from it on read
                      (market_config.bookmaker_identity -> provider + region from a documented key suffix + brand)
    captured_at_utc   OUR retrieval time (when our process received the response) - supplied by the caller
    raw_payload       the event fields, bookmaker key/title/region, the totals market verbatim (incl. its
                      ``last_update`` = provider last-seen time, NOT the bookmaker's quote time), names of any ignored
                      markets, and provenance (source file, response sha256, request parameters without credentials)
    quotes            exactly one Over and one Under, decimal prices, the shared line (``point``)

Only full-game totals are parsed; any other market in a response (h2h, spreads, props) is ignored and only its NAME
is kept for audit - no moneyline or spread quote can enter the database through this adapter. Every rejected
(event, bookmaker) is recorded in ``rejected`` / ``row_errors`` with its reason; nothing is repaired or guessed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime

import pandas as pd

from nba_edge.markets.providers.base import OddsProvider, ProviderError, ProviderEvent, ProviderInfo, RawQuote
from nba_edge.markets.providers.nba_teams import resolve_team
from nba_edge.totals import market_config as mc

PROVIDER = "the_odds_api"
SPORT_KEY = "basketball_nba"
MARKET_KEY = "totals"
SOURCE = "The Odds API v4 GET /v4/sports/basketball_nba/odds (markets=totals, oddsFormat=decimal)"
DOCS = "https://the-odds-api.com/liveapi/guides/v4/"
MAX_BOOKMAKERS_PER_REQUEST = 10            # "every group of 10 bookmakers is the equivalent of 1 region" (1 credit)
_KEY = re.compile(r"^[a-z0-9_]+$")

# Assumptions about the NBA totals response that the documentation does not show verbatim (its examples are player
# props). Each must be confirmed against a genuine response in E5c before any real import.
ASSUMPTIONS = {
    "totals_outcomes": "full-game totals have exactly two outcomes named 'Over' and 'Under', without 'description'",
    "totals_point": "'point' is the total line and is identical on both outcomes",
    "decimal_prices": "with oddsFormat=decimal, 'price' is a JSON number in decimal odds",
    "market_last_update": "each market carries 'last_update' as an ISO-8601 UTC timestamp (dateFormat=iso)",
    "team_names": "team names are official full names; the Clippers may appear as 'Los Angeles Clippers'",
    "event_id": "event 'id' is stable for the same game across requests",
}


class InvalidRetrievalTime(ValueError):
    pass


def request_params(bookmakers) -> dict:
    """Query parameters for a later fetch (E5b): full-game totals only, decimal odds, explicit bookmaker list.
    Credentials are deliberately NOT part of this dict."""
    books = [str(b).strip() for b in bookmakers]
    if not books or len(books) > MAX_BOOKMAKERS_PER_REQUEST or len(set(books)) != len(books) \
            or not all(_KEY.match(b) for b in books):
        raise ValueError(f"need 1-{MAX_BOOKMAKERS_PER_REQUEST} distinct bookmaker keys (lowercase letters, digits, _)")
    return {"markets": MARKET_KEY, "oddsFormat": "decimal", "dateFormat": "iso", "bookmakers": ",".join(books)}


def _utc(value) -> pd.Timestamp:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"timestamp missing or not text ({value!r})")
    try:
        t = pd.Timestamp(value.strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(f"unparseable timestamp {value!r}") from exc
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError(f"timestamp {value!r} has no timezone")
    return t.tz_convert("UTC")


def _iso(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _number(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        return None
    return float(v)


def _price(v) -> float | None:
    """Decimal odds as float; None unless a finite JSON number > 1 (American values such as -110 fail here)."""
    x = _number(v)
    return x if x is not None and x > 1.0 else None


class TheOddsApiProvider(OddsProvider):
    info = ProviderInfo(name=PROVIDER, description="The Odds API v4 - NBA full-game totals (offline parser of a "
                                                   "saved response)",
                        requires_credentials=True, supported_markets=("total",), documentation=DOCS)

    def __init__(self, response, retrieved_at_utc, *, source_file: str | None = None, request: dict | None = None,
                 capture: dict | None = None):
        if isinstance(response, (bytes, bytearray)):
            self._raw = bytes(response)
        elif isinstance(response, str):
            self._raw = response.encode("utf-8")
        else:
            self._raw = json.dumps(response, sort_keys=True).encode("utf-8")
        self.response_sha256 = hashlib.sha256(self._raw).hexdigest()
        if isinstance(retrieved_at_utc, datetime):
            retrieved_at_utc = retrieved_at_utc.isoformat()
        try:
            self.retrieved = _utc(retrieved_at_utc)
        except ValueError as exc:
            raise InvalidRetrievalTime(f"retrieval time: {exc}") from exc
        self.source_file = source_file
        self.request = dict(request or {})
        self.capture = dict(capture) if capture else None    # capture provenance (E5b); credentials never included
        self.rejected: list[dict] = []
        self.row_errors: list[str] = []

    # ---------------------------------------------------------------- parsing

    def _reject(self, event_id, bookmaker, reason: str) -> None:
        self.rejected.append({"event_id": event_id, "bookmaker": bookmaker, "reason": reason})
        self.row_errors.append(f"event {event_id or '?'} / {bookmaker or '*'}: {reason}")

    def _check_request(self) -> dict:
        if any(str(k).lower() in ("apikey", "api_key", "key") for k in self.request):
            raise ProviderError("request metadata must not contain credentials")
        fmt = self.request.get("oddsFormat", "decimal")
        if fmt != "decimal":
            raise ProviderError(f"oddsFormat must be 'decimal' (got {fmt!r})")
        markets = self.request.get("markets", MARKET_KEY)
        if markets != MARKET_KEY:
            raise ProviderError(f"only markets=totals is supported (got {markets!r})")
        return dict(sorted(self.request.items()))

    def fetch(self) -> list[ProviderEvent]:
        self.rejected, self.row_errors = [], []
        request = self._check_request()
        try:
            data = json.loads(self._raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(f"response is not valid JSON: {exc}") from exc
        if not isinstance(data, list):
            raise ProviderError("response is not a list of events")
        ids = [e.get("id") for e in data if isinstance(e, dict)]
        duplicated = {i for i in ids if i is not None and ids.count(i) > 1}
        out: list[ProviderEvent] = []
        for ev in data:
            if not isinstance(ev, dict):
                self._reject(None, None, "event is not an object")
                continue
            eid = ev.get("id")
            if eid in duplicated:
                self._reject(eid, None, "duplicate event id in response")
                continue
            out.extend(self._event(ev, request))
        return out

    def _event(self, ev: dict, request: dict) -> list[ProviderEvent]:
        eid = ev.get("id")
        if not isinstance(eid, str) or not eid.strip():
            self._reject(eid, None, "event id missing")
            return []
        if ev.get("sport_key") != SPORT_KEY:
            self._reject(eid, None, f"not an NBA event (sport_key {ev.get('sport_key')!r})")
            return []
        try:
            commence = _utc(ev.get("commence_time"))
        except ValueError as exc:
            self._reject(eid, None, f"invalid timestamp: commence_time: {exc}")
            return []
        home, away = resolve_team(PROVIDER, ev.get("home_team")), resolve_team(PROVIDER, ev.get("away_team"))
        for side, value, res in (("home", ev.get("home_team"), home), ("away", ev.get("away_team"), away)):
            if res is None:
                self._reject(eid, None, f"unknown {side} team {value!r}")
                return []
        if home[0] == away[0]:
            self._reject(eid, None, "home and away team are the same")
            return []
        books = ev.get("bookmakers")
        if not isinstance(books, list):
            self._reject(eid, None, "bookmakers list missing")
            return []
        keys = [b.get("key") for b in books if isinstance(b, dict)]
        event_fields = {k: ev.get(k) for k in ("id", "sport_key", "sport_title", "commence_time", "home_team",
                                                "away_team")}
        out = []
        for b in books:
            key = b.get("key") if isinstance(b, dict) else None
            if not isinstance(key, str) or not _KEY.match(key):
                self._reject(eid, key, "bookmaker key missing or malformed")
                continue
            if keys.count(key) > 1:
                self._reject(eid, key, "duplicate bookmaker in event")
                continue
            ident = mc.bookmaker_identity(PROVIDER, key)
            if ident is None:
                self._reject(eid, key, "bookmaker not on the allowlist (review before adding)")
                continue
            parsed = self._totals(eid, b)
            if parsed is None:
                continue
            market, quotes, ignored = parsed
            out.append(ProviderEvent(
                provider=PROVIDER, external_event_id=eid, bookmaker=key, captured_at_utc=_iso(self.retrieved),
                raw_payload={"source": SOURCE, "source_file": self.source_file,
                             "response_sha256": self.response_sha256, "request": request, "event": event_fields,
                             "bookmaker": {"key": key, "title": b.get("title"), "region": ident["region"],
                                           "last_update": b.get("last_update")},
                             "market": market, "ignored_markets": ignored,
                             **({"capture": self.capture} if self.capture else {})},
                game_id=None, home_team=home[0], away_team=away[0], home_team_id=home[1], away_team_id=away[1],
                commence_time_utc=_iso(commence), quotes=quotes))
        return out

    def _totals(self, eid: str, b: dict):
        key = b["key"]
        markets = b.get("markets")
        if not isinstance(markets, list):
            self._reject(eid, key, "markets list missing")
            return None
        totals = [m for m in markets if isinstance(m, dict) and m.get("key") == MARKET_KEY]
        ignored = sorted({str(m.get("key")) for m in markets if isinstance(m, dict) and m.get("key") != MARKET_KEY})
        if not totals:
            self._reject(eid, key, "no full-game totals market")
            return None
        if len(totals) > 1:
            self._reject(eid, key, "ambiguous: several totals markets")
            return None
        m = totals[0]
        try:
            last = _utc(m.get("last_update"))
        except ValueError as exc:
            self._reject(eid, key, f"invalid timestamp: market last_update: {exc}")
            return None
        if last > self.retrieved + pd.Timedelta(minutes=mc.CLOCK_SKEW_MINUTES):
            self._reject(eid, key, "invalid timestamp: market last_update is after our retrieval time")
            return None
        outcomes = m.get("outcomes")
        if not isinstance(outcomes, list) or not all(isinstance(o, dict) for o in outcomes):
            self._reject(eid, key, "outcomes missing or malformed")
            return None
        if any(o.get("description") not in (None, "") for o in outcomes):
            self._reject(eid, key, "outcome has a participant description (not a full-game total)")
            return None
        names = [str(o.get("name", "")).strip().lower() for o in outcomes]
        if any(n not in ("over", "under") for n in names):
            self._reject(eid, key, f"unexpected outcome name(s) {sorted(set(names) - {'over', 'under'})}")
            return None
        for side in ("over", "under"):
            if names.count(side) == 0:
                self._reject(eid, key, f"incomplete over/under pair: missing {side.capitalize()}")
                return None
            if names.count(side) > 1:
                self._reject(eid, key, f"ambiguous: several {side.capitalize()} outcomes")
                return None
        by = {n: o for n, o in zip(names, outcomes)}
        prices = {s: _price(by[s].get("price")) for s in ("over", "under")}
        points = {s: _number(by[s].get("point")) for s in ("over", "under")}
        bad = [s for s in ("over", "under") if prices[s] is None]
        if bad:
            self._reject(eid, key, f"invalid price for {', '.join(bad)} (need a decimal number > 1)")
            return None
        if points["over"] is None or points["under"] is None:
            self._reject(eid, key, "line missing")
            return None
        if points["over"] != points["under"]:
            self._reject(eid, key, "mismatched lines")
            return None
        quotes = [RawQuote(market_key="total", market_name=MARKET_KEY, selection=s,
                           provider_selection=str(by[s].get("name")), decimal_odds=prices[s], line=points[s])
                  for s in ("over", "under")]
        market = {"key": MARKET_KEY, "last_update": m.get("last_update"), "outcomes": outcomes}
        return market, quotes, ignored
