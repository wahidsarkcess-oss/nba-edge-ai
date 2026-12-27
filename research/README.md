# NBA market research (isolated)

Read-only research on NBA betting markets since 2013-14. Nothing in the app imports it, and it imports nothing from the app.
It places no bets, asks no bookmaker or provider for anything, and holds no third-party rows: only code.

| Module | What it does |
|---|---|
| `dataset.py` | one row per game from local copies of the sources: quarter scores, final scores, lines, prices |
| `settle.py`, `rules.py` | settlement of every market, and the blind rules each market is tested with, from both sides |
| `stats.py`, `run.py` | win rate, return, drawdown, runs, ranges; by season, phase, price, line, conditions, team and last games |
| `validate.py` | opening lines, walk-forward choice, probability of overfitting, calibration, search through conditions |
| `factors.py` | team numbers known before the game against the result and against the miss of the line |
| `players.py` | player markets, results only |
| `sportybet.py` | the only real SportyBet prices: 28 games of 16-18 Dec 2026 in a copy of the app's database |
| `catalogue.py`, `rankings.py`, `app_pool.py` | market catalogue, rankings, and a prototype label for the app's existing picks |

Run order: `dataset`, `run`, `validate`, `factors`, `players`, `sportybet`, `app_pool`, `rankings`, each as `python -m research.nba_market_research.<name>`
with the paths of the local copies (`--help` lists them). Tests: `python -m pytest tests/test_research_nba_markets.py`.

Sources: [sportsdataverse/hoopR-nba-data](https://github.com/sportsdataverse/hoopR-nba-data) (CC BY 4.0),
[flancast90/sportsbookreview-scraper](https://github.com/flancast90/sportsbookreview-scraper) (MIT),
[davidbrodkey/nba_betting](https://github.com/davidbrodkey/nba_betting) and
[kyleskom/NBA-Machine-Learning-Sports-Betting](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting) (no licence stated: read locally, not copied here).
