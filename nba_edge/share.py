"""A slip as a message for WhatsApp.

The app sends nothing. ``whatsapp`` makes the address that WhatsApp documents for a message that is ready to be sent
(https://faq.whatsapp.com/5913398998672934, read 2026-12-27). It opens on the user's own phone, after a tap, and there the user chooses
the chat and sends it, or not. The message holds what the user would copy by hand: the code, SportyBet's address for it, the picks and
the odds. No stake, name, key or number of a request goes into it.
"""

from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import quote

WHATSAPP = "https://wa.me/"
COMPARE = "Compare every pick and price before you use it."
WITH_TIMES = 20        # picks in a message that has their kick-offs, too. With more of them the address would become very long


def whatsapp(text: str) -> str:
    """The address that opens WhatsApp with this text. It names no receiver, so WhatsApp asks for the chat."""
    return f"{WHATSAPP}?text={quote(text, safe='', errors='replace')}"      # a broken sign in a name becomes "?"


def _numbered(picks: Iterable[str]) -> str:
    return "\n".join(f"{i}. {pick}" for i, pick in enumerate(picks, 1))


def code(bookmaker: str, code: str, picks: Iterable[str], odds: str = "", link: str = "") -> str:
    """The message for a booking code. ``link``: the bookmaker's own address for the code, if one is known."""
    first = f"{bookmaker} booking code: {code}" + (f"\n{link}" if link else "")
    return f"{first}\n\n{_numbered(picks)}\n\n" + (f"Combined odds {odds} when it was made. " if odds else "") + COMPARE


def picks(rows: Iterable[tuple[str, str]], chance: float | str) -> str:
    """The message for picks without a code. ``rows``: each pick with its kick-off, ``chance``: that all of them win, or the words for it."""
    rows = list(rows)
    times = len(rows) <= WITH_TIMES
    lines = [f"{pick}\n   {start}" if times else pick for pick, start in rows]
    first, wins = ("My pick", "it wins") if len(lines) == 1 else (f"My {len(lines)} picks", "all of them win")
    said = chance if isinstance(chance, str) else f"{chance:.1%}"
    return (f"{first}\n\n{_numbered(lines)}\n\n{'Kick-offs in Ghana time. ' if times else ''}Chance that {wins}: {said}, by the app's own "
            "estimate. Informational only, not betting advice.")
