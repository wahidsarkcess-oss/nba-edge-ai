"""SportyBet Ghana, manual mode.

Audit of 2026-12-11: no official SportyBet developer API, documented integration or authorized partner was found
for Ghana (or any other country). SportyBet's public Code Hub loads codes that players create from their own
betslips. So this provider makes no network requests and verifies nothing at SportyBet: the user adds the legs on
SportyBet, books the slip there, and pastes the booking code and SportyBet's odds back into the app.

If SportyBet Ghana ever grants official access, an authorized provider can replace this one behind the same
interface (nba_edge/bookmaker/base.py).
"""

from __future__ import annotations

from nba_edge.bookmaker.base import BookingProvider, Capabilities


class SportyBetGhanaManual(BookingProvider):
    name = "SportyBet Ghana"
    country = "GH"

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(validates_events=False, validates_markets=False, reads_live_odds=False,
                            creates_booking_codes=False)

    @property
    def limitation(self) -> str:
        return ("SportyBet Ghana booking-code generation is unsupported: there is no verified, authorized interface. "
                "Add the legs on SportyBet, book the slip there and paste the booking code here.")
