"""NBA.com CDN odds feed (via nba_api ``live.nba.endpoints.odds``; free, no credentials).

Verified from an actual response (2026-11-14):
* top level {"games": [...]}, each game has the official NBA ``gameId``, ``homeTeamId``, ``awayTeamId``
  and a Sportradar id (``sr_id``);
* markets returned: ``2way`` (game winner, home/away) and ``spread`` (home/away with ``spread`` line);
  no totals and no first-half markets;
* odds are decimal strings; each book carries ``name`` and ``countryCode`` (the same brand can appear
  for several countries with different prices, so the bookmaker key is "Name (CC)");
* no tipoff time is included (commence time comes from the matched NBA fixture);
* the feed can still list games that have already started or finished.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from nba_edge.markets import config
from nba_edge.markets.providers.base import OddsProvider, ProviderError, ProviderEvent, ProviderInfo, RawQuote

MARKET_MAP = {"2way": "moneyline", "spread": "spread"}
SELECTION_MAP = {"home": "home", "away": "away"}


class NbaCdnOddsProvider(OddsProvider):
    info = ProviderInfo(
        name="nba_cdn",
        description="NBA.com CDN odds feed (odds_todaysGames.json via nba_api)",
        requires_credentials=False,
        supported_markets=("moneyline", "spread"),
        documentation="nba_api.live.nba.endpoints.odds.Odds - response verified against the live feed",
    )

    def __init__(self, timeout: int | None = None, payload: dict | None = None):
        self.timeout = timeout or config.request_timeout()
        self._payload = payload  # injected response (tests)

    def _get(self) -> dict:
        if self._payload is not None:
            return self._payload
        try:
            from nba_api.live.nba.endpoints import odds
            return odds.Odds(timeout=self.timeout).get_dict()
        except Exception as exc:
            raise ProviderError(f"NBA CDN odds request failed: {type(exc).__name__}: {exc}") from exc

    def fetch(self) -> list[ProviderEvent]:
        data = self._get()
        if not isinstance(data, dict) or not isinstance(data.get("games"), list):
            raise ProviderError("NBA CDN odds response has no 'games' list")
        captured = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        events: list[ProviderEvent] = []
        for g in data["games"]:
            gid = str(g.get("gameId") or "").strip()
            try:
                home_id, away_id = int(g.get("homeTeamId")), int(g.get("awayTeamId"))
            except (TypeError, ValueError):
                home_id = away_id = None
            books: dict[str, dict] = {}
            for m in g.get("markets") or []:
                mkey = MARKET_MAP.get(m.get("name"))
                for b in m.get("books") or []:
                    bname = f"{b.get('name')} ({b.get('countryCode')})" if b.get("countryCode") else str(b.get("name"))
                    entry = books.setdefault(bname, {"book_id": b.get("id"), "markets": [], "quotes": []})
                    entry["markets"].append({"name": m.get("name"), "odds_type_id": m.get("odds_type_id"),
                                             "outcomes": b.get("outcomes")})
                    if mkey is None:
                        continue  # unknown market: kept in raw payload, not normalised
                    for o in b.get("outcomes") or []:
                        sel = SELECTION_MAP.get(str(o.get("type")))
                        if sel is None:
                            continue
                        line = o.get("spread")
                        entry["quotes"].append(RawQuote(
                            market_key=mkey, market_name=str(m.get("name")), selection=sel,
                            provider_selection=str(o.get("type")), decimal_odds=o.get("odds"),
                            line=float(line) if (mkey == "spread" and line not in (None, "")) else None))
            ext = gid or str(g.get("sr_id") or hashlib.sha1(repr(g).encode()).hexdigest()[:12])
            for bname, entry in books.items():
                events.append(ProviderEvent(
                    provider=self.info.name, external_event_id=ext, bookmaker=bname, captured_at_utc=captured,
                    raw_payload={"gameId": gid, "sr_id": g.get("sr_id"), "homeTeamId": g.get("homeTeamId"),
                                 "awayTeamId": g.get("awayTeamId"), "book": bname, "book_id": entry["book_id"],
                                 "markets": entry["markets"]},
                    game_id=gid or None, home_team_id=home_id, away_team_id=away_id,
                    home_team=str(home_id) if home_id else None, away_team=str(away_id) if away_id else None,
                    quotes=entry["quotes"]))
        return events
