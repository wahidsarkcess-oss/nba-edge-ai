"""Which markets the layer understands, and where (if anywhere) a FREE price for each one comes from.

A market listed here always gets a model probability and fair odds when the model can produce them. It only gets a
bookmaker price, a market probability and a value check when a free feed actually returns that market. Nothing is
invented for a market without a price: it is shown as "no free price".
"""

from __future__ import annotations

MARKETS: dict[tuple[str, str], dict] = {
    ("nba", "moneyline"): {"label": "Moneyline (overtime included)", "selections": ("home", "away"), "line": False,
                           "price_source": "nba.com odds feed (FanDuel, Caliente, Mozzartbet, bwin) and ESPN "
                                           "(DraftKings); Pinnacle closing prices via OddsPapi's free plan"},
    ("nba", "spread"): {"label": "Point spread", "selections": ("home", "away"), "line": True,
                        "price_source": "nba.com odds feed and ESPN (DraftKings); Pinnacle closes via OddsPapi"},
    ("nba", "total"): {"label": "Game total", "selections": ("over", "under"), "line": True,
                       "price_source": "ESPN (DraftKings); Pinnacle closes via OddsPapi"},
    ("nba", "team_total_home"): {"label": "Home team total", "selections": ("over", "under"), "line": True,
                                 "price_source": None},
    ("nba", "team_total_away"): {"label": "Away team total", "selections": ("over", "under"), "line": True,
                                 "price_source": None},
    ("nba", "player_points"): {"label": "Player points", "selections": ("over", "under"), "line": True,
                               "price_source": None, "model": False},
    ("football", "h2h3"): {"label": "1X2 (90 minutes)", "selections": ("home", "draw", "away"), "line": False,
                           "price_source": "ESPN (one bookmaker per league)"},
    ("football", "double_chance"): {"label": "Double chance", "selections": ("1X", "X2", "12"), "line": False,
                                    "price_source": None, "derived_fair": True},
    ("football", "dnb"): {"label": "Draw no bet", "selections": ("home", "away"), "line": False,
                          "price_source": None, "derived_fair": True},
    ("football", "goals_total"): {"label": "Over/under goals", "selections": ("over", "under"), "line": True,
                                  "price_source": "ESPN (main line only, one bookmaker)"},
    ("football", "btts"): {"label": "Both teams to score", "selections": ("yes", "no"), "line": False,
                           "price_source": None},
    ("football", "asian_handicap"): {"label": "Asian handicap", "selections": ("home", "away"), "line": True,
                                     "price_source": None},
}

UNAVAILABLE_NOTE = {
    ("nba", "team_total_home"): "No free feed in the app returns team totals. The model's chance and fair odds are "
                                "shown; a price can be added by CSV import (market team_total_home).",
    ("nba", "team_total_away"): "No free feed in the app returns team totals. The model's chance and fair odds are "
                                "shown; a price can be added by CSV import (market team_total_away).",
    ("nba", "player_points"): "No free and reliable source of player prices was found, and the app has no player "
                              "points model with tested calibration, so player markets are not assessed.",
    ("football", "double_chance"): "ESPN does not return double chance prices. Fair odds come from the bookmaker's "
                                   "own 1X2 (margin removed) and from the model; no value check without a price.",
    ("football", "dnb"): "ESPN does not return draw-no-bet prices. Fair odds come from the bookmaker's own 1X2 "
                         "(margin removed) and from the model; no value check without a price.",
    ("football", "btts"): "No free feed in the app returns both-teams-to-score prices. Model chance only.",
    ("football", "asian_handicap"): "ESPN returns no Asian handicap line or price for football. Model fair odds "
                                    "only.",
}


def label(sport: str, market: str) -> str:
    return MARKETS.get((sport, market), {}).get("label", market)


def availability() -> list[dict]:
    """One row per market: whether a free price exists and from where."""
    out = []
    for (sport, market), spec in MARKETS.items():
        src = spec.get("price_source")
        out.append({"sport": "NBA" if sport == "nba" else "Football", "market": spec["label"],
                    "free_price": "yes" if src else "no", "source": src or "-",
                    "model_probability": "no" if spec.get("model") is False else "yes",
                    "note": UNAVAILABLE_NOTE.get((sport, market), "")})
    return out
