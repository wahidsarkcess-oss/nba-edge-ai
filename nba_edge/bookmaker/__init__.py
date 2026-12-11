"""Bookmaker booking-slip providers (no bet placement, no credentials, no network calls in manual mode)."""

from nba_edge.bookmaker.base import BookingProvider, BookingUnsupported, Capabilities
from nba_edge.bookmaker.sportybet_gh import SportyBetGhanaManual

__all__ = ["BookingProvider", "BookingUnsupported", "Capabilities", "SportyBetGhanaManual"]
