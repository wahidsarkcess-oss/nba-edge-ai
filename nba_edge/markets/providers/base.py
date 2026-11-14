"""Common odds-provider interface.

A provider returns ``ProviderEvent`` objects: one per (event, bookmaker) with normalised quotes and
the raw payload it came from. Providers never write to the database; ingestion does.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class ProviderError(RuntimeError):
    """The provider could not be reached or returned an unusable response."""


@dataclass
class RawQuote:
    market_key: str            # normalised key from markets.MARKETS
    market_name: str           # provider's original market name
    selection: str             # home | away | over | under
    provider_selection: str    # provider's original selection label
    decimal_odds: object       # validated later; kept raw so invalid values can be reported
    line: float | None = None


@dataclass
class ProviderEvent:
    provider: str
    external_event_id: str
    bookmaker: str
    captured_at_utc: str
    raw_payload: dict
    game_id: str | None = None             # official NBA game id if the provider supplies one
    home_team: str | None = None           # team identity as supplied (id, tricode or name)
    away_team: str | None = None
    home_team_id: int | None = None
    away_team_id: int | None = None
    commence_time_utc: str | None = None
    quotes: list[RawQuote] = field(default_factory=list)


@dataclass
class ProviderInfo:
    name: str
    description: str
    requires_credentials: bool
    supported_markets: tuple[str, ...]     # markets this provider has been verified to return
    documentation: str


class OddsProvider(ABC):
    info: ProviderInfo

    @abstractmethod
    def fetch(self) -> list[ProviderEvent]:
        """Retrieve current odds. Raise ProviderError on any failure."""

    def health(self) -> dict:
        """Lightweight connectivity / response-shape check."""
        try:
            events = self.fetch()
        except ProviderError as exc:
            return {"provider": self.info.name, "ok": False, "detail": str(exc)}
        return {"provider": self.info.name, "ok": True,
                "detail": f"{len(events)} event-bookmaker rows returned"}
