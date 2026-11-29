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
}
