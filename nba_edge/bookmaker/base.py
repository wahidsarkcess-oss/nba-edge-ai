"""Bookmaker booking-slip providers: what the app may ask a bookmaker for when building a mixed slip.

A provider says, up front, what it can verify (events, markets, odds) and whether it can create a booking code.
The app never creates or simulates a booking code itself: a code comes either from an authorized provider or from
the user, who books the slip on the bookmaker's own site and pastes the code back.

No provider places bets, moves money or stores bookmaker credentials.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class BookingUnsupported(RuntimeError):
    """The provider cannot create booking codes (no verified, authorized interface)."""


@dataclass(frozen=True)
class Capabilities:
    validates_events: bool        # can confirm the event exists at the bookmaker (event id)
    validates_markets: bool       # can confirm market and outcome ids
    reads_live_odds: bool         # can read the bookmaker's current odds
    creates_booking_codes: bool   # can request a genuine booking / share code


class BookingProvider(ABC):
    name: str
    country: str

    @property
    @abstractmethod
    def capabilities(self) -> Capabilities: ...

    @property
    @abstractmethod
    def limitation(self) -> str:
        """One plain sentence on what the provider cannot do (shown to the user)."""

    def request_booking_code(self, legs) -> str:
        """A genuine booking code for ``legs``. Providers without an authorized interface raise BookingUnsupported."""
        raise BookingUnsupported(self.limitation)
