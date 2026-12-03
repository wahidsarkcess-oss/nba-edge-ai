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
        "min_history": 570,         # 380 games a season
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
        "min_history": 560,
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
        "min_history": 185,
        "backfill_seasons": 2,
        "decimals": 1,
        "three_way": True,
    },
}

for _k in ("epl", "laliga"):
    LEAGUES[_k]["kind"] = "league"
LEAGUES["ucl"]["kind"] = "cup"

# More soccer competitions for the goals screener (ESPN coverage checked 2026-12-03: results and odds available).
# (key, label, short, ESPN code, season start month, kind, min_history = ~75% of the smallest two-season total in
#  ESPN's data, so the first-run backfill is never repeated)
#   season start month 1 = calendar-year season (Feb - Dec); kind "cup" = cups and international competitions,
#   screened separately (rotation and knockout formats change scoring patterns).
_SOCCER = [
    ("championship", "Championship", "ENG2", "eng.2", 7, "league", 600),
    ("league_one", "League One", "ENG3", "eng.3", 7, "league", 620),
    ("bundesliga", "Bundesliga", "BUN", "ger.1", 7, "league", 360),
    ("bundesliga2", "2. Bundesliga", "BUN2", "ger.2", 7, "league", 200),
    ("serie_a", "Serie A", "SA", "ita.1", 7, "league", 460),
    ("serie_b", "Serie B", "SB", "ita.2", 7, "league", 440),
    ("ligue1", "Ligue 1", "L1", "fra.1", 7, "league", 390),
    ("ligue2", "Ligue 2", "L2", "fra.2", 7, "league", 440),
    ("laliga2", "LaLiga 2", "LL2", "esp.2", 7, "league", 520),
    ("eredivisie", "Eredivisie", "ERE", "ned.1", 7, "league", 370),
    ("primeira", "Primeira Liga", "POR", "por.1", 7, "league", 360),
    ("scot_prem", "Scottish Premiership", "SPL", "sco.1", 7, "league", 125),
    ("belgium", "Belgian Pro League", "BEL", "bel.1", 7, "league", 360),
    ("super_lig", "Super Lig", "TUR", "tur.1", 7, "league", 430),
    ("ghana", "Ghana Premier League", "GHA", "gha.1", 8, "league", 390),
    ("psl", "South Africa PSL", "PSL", "rsa.1", 7, "league", 280),
    ("saudi", "Saudi Pro League", "KSA", "ksa.1", 7, "league", 345),
    ("j1", "J1 League", "J1", "jpn.1", 1, "league", 510),
    ("mls", "MLS", "MLS", "usa.1", 1, "league", 770),
    ("brasileirao", "Brasileirao", "BRA", "bra.1", 1, "league", 570),
    ("argentina", "Argentina Primera", "ARG", "arg.1", 1, "league", 560),
    ("liga_mx", "Liga MX", "MEX", "mex.1", 7, "league", 380),
    ("europa", "Europa League", "UEL", "uefa.europa", 7, "cup", 130),
    ("conference", "Conference League", "UECL", "uefa.europa.conf", 7, "cup", 130),
    ("nations", "UEFA Nations League", "UNL", "uefa.nations", 1, "cup", 120),
]
for _key, _label, _short, _code, _month, _kind, _min in _SOCCER:
    LEAGUES[_key] = {"label": _label, "short": _short, "espn_path": f"soccer/{_code}", "espn_params": {"limit": "100"},
                     "season_start_month": _month, "month_queries": True, "min_history": _min, "backfill_seasons": 2,
                     "decimals": 1, "three_way": True, "kind": _kind}
for _c in LEAGUES.values():
    if _c.get("three_way"):
        _c.setdefault("refresh_minutes", 360)   # soccer: full refresh every 6 h keeps Actions minutes in budget

SOCCER = [k for k, c in LEAGUES.items() if c.get("three_way")]

# UEFA club cups: ratings fitted on European league and cup games together (teams keep one ESPN id everywhere).
# Backtest 2025-27 (pooled vs cup-only, same games): Champions League log loss 0.883 vs 0.898 (64.1% vs 61.6% right),
# Europa League 0.969 vs 1.059 (57.3% vs 53.6%), Conference League 1.010 vs 1.076 (53.4% vs 46.6%).
EUROPE_POOL = ["epl", "championship", "league_one", "laliga", "laliga2", "bundesliga", "bundesliga2", "serie_a",
               "serie_b", "ligue1", "ligue2", "eredivisie", "primeira", "scot_prem", "belgium", "super_lig",
               "ucl", "europa", "conference"]
for _k in ("ucl", "europa", "conference"):
    LEAGUES[_k]["pooled"] = True
