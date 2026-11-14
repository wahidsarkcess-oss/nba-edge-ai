"""Normalised market dictionary.

Each provider maps its own market / selection names onto these keys; the original names are kept
on every quote. A market is only offered for a provider if that provider's feed actually returns it.
"""

from __future__ import annotations

MARKETS: dict[str, dict] = {
    "moneyline":    {"label": "Moneyline (game winner incl. OT)", "selections": ("home", "away"), "has_line": False,
                     "line_rule": None, "period": "game", "comparable_to_model": "home_win_prob"},
    "spread":       {"label": "Point spread", "selections": ("home", "away"), "has_line": True,
                     "line_rule": "opposite", "period": "game", "comparable_to_model": None},
    "total":        {"label": "Game total", "selections": ("over", "under"), "has_line": True,
                     "line_rule": "same", "period": "game", "comparable_to_model": None},
    "h1_moneyline": {"label": "1st-half moneyline", "selections": ("home", "away"), "has_line": False,
                     "line_rule": None, "period": "1h", "comparable_to_model": None},
    "h1_spread":    {"label": "1st-half spread", "selections": ("home", "away"), "has_line": True,
                     "line_rule": "opposite", "period": "1h", "comparable_to_model": None},
    "h1_total":     {"label": "1st-half total", "selections": ("over", "under"), "has_line": True,
                     "line_rule": "same", "period": "1h", "comparable_to_model": None},
}

# The only model output with an equivalent market: P(home team wins the game, incl. overtime) <-> moneyline.
MODEL_COMPARABLE = {"home_win_prob": "moneyline"}


def label(market_key: str) -> str:
    return MARKETS.get(market_key, {}).get("label", market_key)
