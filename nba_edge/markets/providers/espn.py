"""ESPN public scoreboard odds (site.api.espn.com; free, no credentials) - adds game totals (over/under).

Verified from an actual response (2026-11-19):
* ``events[].competitions[0].odds[]``: one entry per sportsbook shown by ESPN (DraftKings at the time of checking),
  each with ``moneyline``, ``pointSpread`` and ``total`` blocks; every side has ``open`` and ``close`` values,
  where ``close`` is the CURRENT price until tipoff;
* prices are American odds strings ("-115", "+200", "EVEN"); lines are strings ("o225.5", "u225.5", "-6.5");
* teams are ESPN abbreviations (GS, NY, SA, NO, UTAH, WSH differ from NBA tricodes) and there is no NBA game id,
  so events are matched to fixtures by teams + tipoff time;
* games further ahead may carry no odds yet (empty ``odds`` list).

The NBA CDN feed carries only moneyline and spread, so this provider is the source of game totals.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from nba_edge.markets import config
from nba_edge.markets.providers.base import OddsProvider, ProviderError, ProviderEvent, ProviderInfo, RawQuote

SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_TO_NBA = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"}
ET = ZoneInfo("America/New_York")


def american_to_decimal(value) -> float | None:
    """'-115' -> 1.8696, '+200' -> 3.0, 'EVEN' -> 2.0; anything else -> None (reported as invalid later)."""
    s = str(value or "").strip().upper()
    if s in ("EVEN", "EV"):
        return 2.0
    try:
        a = float(s)
    except ValueError:
        return None
    if a >= 100:
        return round(1 + a / 100, 4)
    if a <= -100:
        return round(1 + 100 / -a, 4)
    return None


def _line(value) -> float | None:
    s = str(value or "").strip().lower().lstrip("ou")
    try:
        return float(s)
    except ValueError:
        return None


def _strip_links(x):
    """Drop sportsbook deep links (tracking parameters change between requests and would defeat de-duplication)."""
    if isinstance(x, dict):
        return {k: _strip_links(v) for k, v in x.items() if k not in ("link", "links", "logos")}
    if isinstance(x, list):
        return [_strip_links(v) for v in x]
    return x


def _current(side: dict | None) -> dict:
    side = side or {}
    return side.get("close") or side.get("current") or {}


class EspnOddsProvider(OddsProvider):
    info = ProviderInfo(
        name="espn",
        description="ESPN scoreboard odds (moneyline, spread and game total)",
        requires_credentials=False,
        supported_markets=("moneyline", "spread", "total"),
        documentation=f"{SCOREBOARD_URL} - response verified against the live feed",
    )

    def __init__(self, timeout: int | None = None, payloads: list[dict] | None = None, days_ahead: int = 1):
        self.timeout = timeout or config.request_timeout()
        self.days_ahead = days_ahead
        self._payloads = payloads  # injected responses (tests)

    def _get(self) -> list[dict]:
        if self._payloads is not None:
            return self._payloads
        today = datetime.now(ET).date()
        out = []
        try:
            for d in range(self.days_ahead + 1):
                r = requests.get(SCOREBOARD_URL, params={"dates": (today + timedelta(days=d)).strftime("%Y%m%d")},
                                 timeout=self.timeout, headers={"User-Agent": "nba-edge-ai/0.3"})
                r.raise_for_status()
                out.append(r.json())
        except Exception as exc:
            raise ProviderError(f"ESPN odds request failed: {type(exc).__name__}: {exc}") from exc
        return out

    def fetch(self) -> list[ProviderEvent]:
        payloads = self._get()
        if not all(isinstance(p, dict) and isinstance(p.get("events"), list) for p in payloads):
            raise ProviderError("ESPN scoreboard response has no 'events' list")
        captured = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        events: list[ProviderEvent] = []
        for p in payloads:
            for e in p["events"]:
                comp = (e.get("competitions") or [{}])[0]
                teams = {c.get("homeAway"): (c.get("team") or {}) for c in comp.get("competitors") or []}
                home, away = teams.get("home", {}), teams.get("away", {})
                home_tri = ESPN_TO_NBA.get(home.get("abbreviation"), home.get("abbreviation"))
                away_tri = ESPN_TO_NBA.get(away.get("abbreviation"), away.get("abbreviation"))
                try:
                    tip = datetime.fromisoformat(str(e.get("date")).replace("Z", "+00:00"))
                    commence = tip.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                except ValueError:
                    commence = None
                for o in comp.get("odds") or []:
                    book = (o.get("provider") or {}).get("name") or "unknown"
                    quotes = []

                    def add(mkey, mname, sel, side, line=None):
                        cur = _current(side)
                        if not cur.get("odds"):
                            return
                        quotes.append(RawQuote(market_key=mkey, market_name=mname, selection=sel,
                                               provider_selection=f"{sel} {cur.get('line', '')}".strip(),
                                               decimal_odds=american_to_decimal(cur.get("odds")) or cur.get("odds"),
                                               line=line))

                    ml = o.get("moneyline") or {}
                    add("moneyline", "moneyline", "home", ml.get("home"))
                    add("moneyline", "moneyline", "away", ml.get("away"))
                    ps = o.get("pointSpread") or {}
                    for sel in ("home", "away"):
                        add("spread", "pointSpread", sel, ps.get(sel), _line(_current(ps.get(sel)).get("line")))
                    tot = o.get("total") or {}
                    for sel in ("over", "under"):
                        add("total", "total", sel, tot.get(sel), _line(_current(tot.get(sel)).get("line")))
                    if not quotes:
                        continue
                    events.append(ProviderEvent(
                        provider=self.info.name, external_event_id=str(e.get("id")),
                        bookmaker=f"{book} (ESPN)", captured_at_utc=captured,
                        raw_payload={"event_id": e.get("id"), "name": e.get("shortName"), "date": e.get("date"),
                                     "status": ((e.get("status") or {}).get("type") or {}).get("name"),
                                     "home": home.get("abbreviation"), "away": away.get("abbreviation"),
                                     "book": book, "moneyline": _strip_links(ml),
                                     "pointSpread": _strip_links(ps), "total": _strip_links(tot),
                                     "overUnder": o.get("overUnder"), "spread": o.get("spread")},
                        home_team=home_tri, away_team=away_tri, commence_time_utc=commence, quotes=quotes))
        return events
