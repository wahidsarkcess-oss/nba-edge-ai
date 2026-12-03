"""Other leagues on a light, league-agnostic engine: ESPN scoreboard data + team-rating model.

Kept apart from the NBA pipeline (own tables, own model); see nba_edge/leagues/README in the module docstrings.
"""

LEAGUES = {
    "ncaab": {
        "label": "College basketball",
        "short": "NCAAB",
        "espn_path": "basketball/mens-college-basketball",
        "espn_params": {"groups": "50", "limit": "500"},   # 50 = all Division I
        # season label = calendar year the season ends in; a season runs Nov - early Apr
        "season_start_month": 11,
    },
    "nhl": {
        "label": "NHL hockey",
        "short": "NHL",
        "espn_path": "hockey/nhl",
        "espn_params": {"limit": "100"},
        "season_start_month": 10,   # season runs Oct - June
        "min_history": 800,         # ~1,300 regular-season games a year
        "decimals": 1,              # goals: show one decimal
        "model": "hockey",          # shots + goalies expected goals (nba_edge/leagues/hockey.py)
    },
    "nfl": {
        "label": "NFL football",
        "short": "NFL",
        "espn_path": "football/nfl",
        "espn_params": {"limit": "100"},
        "season_start_month": 8,    # season label = year it ends (Sep - Feb); preseason (Aug) is filtered out
        "season_types": (2, 3),     # ESPN season type: 2 regular season, 3 postseason (1 = preseason, skipped)
        "min_history": 500,         # ~285 games a season
        "backfill_seasons": 2,      # first run loads the two previous seasons + the current one (>= 500 games)
    },
    # soccer: three-way (home / draw / away) on 90 minutes; goals rated with a Poisson model (dist "soccer")
    "epl": {
        "label": "Premier League",
        "short": "EPL",
        "espn_path": "soccer/eng.1",
        "espn_params": {"limit": "100"},
        "season_start_month": 7,    # season label = year it ends (Aug - May)
        "month_queries": True,      # ESPN soccer accepts YYYYMM: backfills take one request per month
        "min_history": 600,         # 380 games a season
        "backfill_seasons": 2,
        "decimals": 1,
        "three_way": True,
    },
    "laliga": {
        "label": "La Liga",
        "short": "LaLiga",
        "espn_path": "soccer/esp.1",
        "espn_params": {"limit": "100"},
        "season_start_month": 7,
        "month_queries": True,
        "min_history": 600,
        "backfill_seasons": 2,
        "decimals": 1,
        "three_way": True,
    },
    "ucl": {
        "label": "Champions League",
        "short": "UCL",
        "espn_path": "soccer/uefa.champions",
        "espn_params": {"limit": "100"},
        "season_start_month": 7,    # qualifying from July, final in May / June
        "month_queries": True,
        "min_history": 300,
        "backfill_seasons": 2,
        "decimals": 1,
        "three_way": True,
    },
}
