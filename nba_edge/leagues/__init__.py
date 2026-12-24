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
    # Added 2026-12-20 after a walk-forward check on ESPN's own results (scripts/football_league_backtest.py):
    # the untuned football settings (model.SOCCER_DEFAULT) predicted each of the last two seasons, every day from
    # earlier games only, and beat both base-rate yardsticks (last seasons' and the same season's home / draw /
    # away rates, three-way log loss) in both seasons, on at least 250 games. Three-way log loss, model vs
    # same-season base rate, older season then newer:
    #   Denmark 1.049/1.072, 1.009/1.067 · Norway 0.951/1.032, 0.951/1.033 · Sweden 1.012/1.068, 1.038/1.075
    #   Greece 0.958/1.085, 0.874/1.039 · Russia 0.951/1.067, 1.051/1.095 · National League 0.991/1.068,
    #   1.018/1.036 · Scottish Championship 1.080/1.088, 0.994/1.048 · China 0.944/1.060, 1.042/1.069
    #   USL Championship 1.049/1.070, 1.030/1.071 · Colombia 1.020/1.064, 1.007/1.057 · Chile 1.001/1.028,
    #   1.041/1.046 · Peru 0.985/1.048, 1.002/1.029 · Ecuador 1.079/1.083, 1.039/1.066 · Paraguay 1.071/1.097,
    #   1.038/1.079 · Bolivia 0.910/0.989, 0.966/1.045 · Venezuela 1.008/1.062, 1.014/1.090
    # Checked and left out: Austria, Ireland, League Two, A-League, Uruguay, Nigeria, Copa Libertadores,
    # Copa Sudamericana and Concacaf Champions Cup (lost to a base rate in a season); Cyprus, India, CAF and AFC
    # Champions League (too few games to judge); Kenya and Uganda (no ESPN games since mid-2026).
    # They are not added to EUROPE_POOL, so the UEFA cup ratings stay exactly as they are.
    ("denmark", "Danish Superliga", "DEN", "den.1", 7, "league", 290),
    ("norway", "Eliteserien", "NOR", "nor.1", 1, "league", 360),
    ("sweden", "Allsvenskan", "SWE", "swe.1", 1, "league", 360),
    ("greece", "Greek Super League", "GRE", "gre.1", 7, "league", 355),
    ("russia", "Russian Premier League", "RUS", "rus.1", 7, "league", 360),
    ("national_league", "National League", "ENG5", "eng.5", 7, "league", 830),
    ("scot_champ", "Scottish Championship", "SCO2", "sco.2", 7, "league", 270),
    ("china", "Chinese Super League", "CHN", "chn.1", 1, "league", 360),
    ("usl", "USL Championship", "USL", "usa.usl.1", 1, "league", 565),
    ("colombia", "Colombia Primera A", "COL", "col.1", 1, "league", 650),
    ("chile", "Chile Primera", "CHI", "chi.1", 1, "league", 360),
    ("peru", "Peru Liga 1", "PER", "per.1", 1, "league", 480),
    ("ecuador", "LigaPro Ecuador", "ECU", "ecu.1", 1, "league", 360),
    ("paraguay", "Paraguay Primera", "PAR", "par.1", 1, "league", 395),
    ("bolivia", "Bolivia Primera", "BOL", "bol.1", 1, "league", 360),
    ("venezuela", "Venezuela Primera", "VEN", "ven.1", 1, "league", 350),
]
for _key, _label, _short, _code, _month, _kind, _min in _SOCCER:
    LEAGUES[_key] = {"label": _label, "short": _short, "espn_path": f"soccer/{_code}", "espn_params": {"limit": "100"},
                     "season_start_month": _month, "month_queries": True, "min_history": _min, "backfill_seasons": 2,
                     "decimals": 1, "three_way": True, "kind": _kind}
for _c in LEAGUES.values():
    if _c.get("three_way"):
        _c.setdefault("refresh_minutes", 360)   # soccer: full refresh every 6 h keeps Actions minutes in budget

SOCCER = [k for k, c in LEAGUES.items() if c.get("three_way")]

# Tennis: one rating per player and surface instead of team ratings (nba_edge/leagues/tennis.py). Last in the list, so
# that the pipeline has refreshed the other leagues before it asks for tennis.
TENNIS = ["atp", "wta"]
for _key, _who in zip(TENNIS, ("men", "women")):
    LEAGUES[_key] = {"label": f"Tennis, {_who} ({_key.upper()})", "short": f"Tennis {_who}", "sport": "Tennis",
                     "espn_path": f"tennis/{_key}", "espn_params": {}, "season_start_month": 1, "model": "tennis",
                     "overdue_hours": 84}   # a first round can take three days under one stand-in date, and rain adds one

# UEFA club cups: ratings fitted on European league and cup games together (teams keep one ESPN id everywhere).
# Backtest 2025-27 (pooled vs cup-only, same games): Champions League log loss 0.883 vs 0.898 (64.1% vs 61.6% right),
# Europa League 0.969 vs 1.059 (57.3% vs 53.6%), Conference League 1.010 vs 1.076 (53.4% vs 46.6%).
EUROPE_POOL = ["epl", "championship", "league_one", "laliga", "laliga2", "bundesliga", "bundesliga2", "serie_a",
               "serie_b", "ligue1", "ligue2", "eredivisie", "primeira", "scot_prem", "belgium", "super_lig",
               "ucl", "europa", "conference"]
for _k in ("ucl", "europa", "conference"):
    LEAGUES[_k]["pooled"] = True
