# NBA EDGE AI

Historical NBA data platform and prediction system: SQLite storage, validated CSV import with
duplicate detection, leak-free feature engineering, and a dark Streamlit
dashboard. Phase 1 shows **no predictions**; every number on screen is
computed from data you import.

## Launch (PowerShell)

```powershell
cd C:\Users\delln\nba-edge-ai
.\.venv\Scripts\Activate.ps1
streamlit run streamlit_app.py
```

Open http://localhost:8501. Run tests with `python -m pytest`.

## Getting data

In **Data Center**, either:

* **Download from NBA Stats**: pick a season and click *Download and import* (needs internet), or
* **Import CSV files**: upload team game-log CSVs, or drop them in `data/raw/` and click *Import data/raw folder*.

Expected CSV layout: one row per team per game (NBA Stats / `nba_api`
LeagueGameFinder format). Required columns: `GAME_ID, TEAM_ID,
TEAM_ABBREVIATION, GAME_DATE, PTS`. Optional: `SEASON_ID, TEAM_NAME, MATCHUP,
WL, MIN, FGM, FGA, FG_PCT, FG3M, FG3A, FG3_PCT, FTM, FTA, FT_PCT, OREB, DREB,
REB, AST, STL, BLK, TOV, PF, PLUS_MINUS`. Headers are case-insensitive.

## Project layout

```
streamlit_app.py          entry point (navigation, theme via .streamlit/config.toml)
app_pages/                dashboard.py · data_center.py · feature_lab.py
nba_edge/
  config.py               paths; NBA_EDGE_DB_PATH env var overrides DB location
  db/                     schema.py (DDL) · connection.py (init/reset/summary)
  ingestion/              schema_map.py · csv_importer.py · nba_api_fetcher.py
  validation/             validator.py (row + game-level rules)
  features/               engineering.py (pre-game rolling features)
  analytics.py            standings, league trends, feature/outcome correlation
  models/                 Phase 2 (empty)
  ui/                     cached Streamlit loaders
data/raw · data/processed · data/db/nba_edge.db
tests/                    pytest + Streamlit AppTest (fixtures are synthetic teams)
```

## Validation & duplicates

* **Errors (row rejected):** missing ids/date/points, negative stats, made > attempted, FG3M > FGM, invalid WL, >2 teams per game, conflicting duplicate in file.
* **Warnings (row kept, logged):** PTS ≠ 2·FGM+FG3M+FTM, REB ≠ OREB+DREB, % mismatch, future date, bad MATCHUP, single-sided game, WL/score/plus-minus inconsistencies.
* **Duplicates:** identical file re-upload is skipped (toggle *force* to re-scan); repeated `(GAME_ID, TEAM_ID)` rows inside a file are dropped; rows already stored are skipped; rows that differ from stored data are **never overwritten** and are logged as conflicts. One exception: a stored score that differs from the official final is corrected from a fresh NBA box score that matches it (`ingestion/result_repair.py`), and the old and new scores are logged.

All issues are viewable per import in Data Center and downloadable as CSV.

## Features

`pre_*` columns use only games before the current one (same team, same
season): games played, season win % and net rating, rest days, back-to-back,
and 5/10-game rolling averages of points, points allowed, point diff, win
rate, offensive/defensive/net rating, pace, FG%, 3P%, eFG%, turnover rate.
A test verifies that truncating future games leaves earlier features unchanged.

## Phase 2 — Statistical Intelligence & ML engine (`nba_edge/ml/`)

```powershell
python -m nba_edge.ml.cli audit              # data-quality report; exit code 1 if training is blocked
python -m nba_edge.ml.cli train              # train + evaluate + save a new model version (~80 s)
python -m nba_edge.ml.cli backtest --folds 4 # rolling-origin backtest (~1 min per fold)
```

Everything is also available from the **Intelligence** pages in the app.

| Module | File | What it does |
|---|---|---|
| Audit | `audit.py` | Reads the real DB every time: seasons, complete vs in-progress, exactly-two-records check, missing stats, Phase 1 feature status. Blocks training when < 3 complete seasons, > 2% malformed games, or > 5% missing in a model column. |
| Elo | `elo.py` | Sequential pre-game Elo, fixed a-priori parameters (K=20, HCA=100, 25% season regression). Baseline and feature. |
| Pre-game features | `pregame.py` | 79 per-team features: form over last 3/5/10/15 games, offense/defense efficiency (ORtg, DRtg, eFG%, TS%, 3P%, FT%, AST/TOV, OREB%, DREB%, STL, BLK, opponent eFG%, TOV rate, rebound margin) over last 5/10 and season to date, venue split, rest, back-to-back, games in last 7 days, previous-game OT, Elo. Windows are shifted one game. |
| Matchups | `matchups.py` | One row per game: home features, away features, 16 matchup differentials, targets (home win, home pts, away pts). 164 model features. |
| Splits | `splits.py` | Season-based chronological split; rolling-origin folds. In-progress seasons are never used for training or evaluation. |
| Models | `models.py` | Logistic Regression, Random Forest, Extra Trees, XGBoost (classification) and Ridge, RF, ET, XGBoost (home and away points). Imputation/scaling live inside pipelines. Platt calibration is fitted on the chronological last 20% of *training* rows and kept only if it lowers the Brier score on that holdout. |
| Ensemble | `ensemble.py` | Convex weights that minimise validation log loss (scores: validation MSE). Reports agreement, spread and uncertainty. |
| Evaluation | `evaluation.py` | Accuracy, precision, recall, F1, ROC-AUC, log loss, Brier, ECE, reliability tables, MAE/RMSE/R², total/margin error; baselines: home win rate, Elo, historical average score, last-season average score. |
| Training | `training.py` | Phase A: fit on train → validation (metrics, weights). Phase B: refit on train+validation → test, scored once. |
| Registry | `registry.py` | `artifacts/models/vNNN_timestamp/` (models.joblib, metadata.json, test_predictions.csv). New directory per run; `registry.json` points to the active version; rollback = re-point. |
| Backtest | `backtest.py` | Re-runs the full protocol per fold; results in `artifacts/backtests/`. |
| Predict | `predict.py` | Appends a placeholder game and runs the same feature code to build inputs for a requested matchup. |

`NBA_EDGE_MIN_GAMES_PER_SEASON` (default 500), `NBA_EDGE_MODELS_DIR` and
`NBA_EDGE_BACKTESTS_DIR` override thresholds and locations (used by tests).

## Phase 3 — Production training, player intelligence, fixtures, tracking

```powershell
python -m nba_edge.ml.cli tune --iter 12 --lineup                 # validation-only tuning (~15 min)
python -m nba_edge.ml.cli train --lineup --tuned                  # research model (held-out test)
python -m nba_edge.ml.cli train --production --lineup --tuned     # production model (all completed seasons)
python -m nba_edge.ml.cli players --season 2026-27                # refresh player game logs
python -m nba_edge.ml.cli fixtures                                # refresh schedule + live scoreboard
python -m nba_edge.ml.cli predict-day --date 2026-11-14           # predict + record scheduled games
python -m nba_edge.ml.cli settle                                  # fill outcomes of finished games
python -m nba_edge.ml.cli live-report --period weekly            # live performance per market and model version
```

| Area | Files | Notes |
|---|---|---|
| Model kinds | `ml/training.py`, `ml/registry.py` | **research** (train < validation < test, scored once on test), **validation** (tuning trials, never deployed, `artifacts/tuning/`), **production** (fitted on every completed season; an out-of-sample pass on the latest season provides weights and score residuals; the research model's test results are stored as the reference). Separate active pointers per kind; rollback = re-point. |
| Tuning | `ml/tuning.py` | Seeded random search per model on train → validation. Trial 0 = current defaults. Adopted only if validation log loss improves by ≥ 0.0005. Every trial is recorded. |
| Player data | `players/ingest.py`, `players/stats.py` | NBA Stats player game logs → `player_games`. Season and 5/10-game form, FG%, 3P%, usage rate (Basketball-Reference formula), Game Score. |
| Availability | `players/availability.py` | Append-only `player_status` (available / questionable / doubtful / out / unknown). Manual entry or ESPN's public injury feed (raw text kept; unmatched names stored unlinked). No status = unknown, never available. |
| Lineups | `ml/lineup.py` | Pre-game expected minutes × Game Score per minute per rostered player; historical "missing value" = expected value of rotation players who did not play. Effects are learned by the models; no hand-set penalties. |
| Fixtures | `fixtures.py` | NBA schedule + live scoreboard, upserted by game_id. Only scheduled games with a future tipoff can be predicted. |
| Predictions | `ml/predict.py`, `daily.py` | Calibrated probabilities, model disagreement, confidence (probability-based, downgraded for disagreement or incomplete lineups), home/away/total/margin with 80% intervals from out-of-sample residuals, lineup scenarios and model-estimated absence effect. |
| Tracker | `tracker.py` | `predictions` table; SQLite triggers block updates of prediction fields and deletes. `settle()` fills outcomes only. Kept when the database is reset. |
| Monitoring | `monitoring.py` | Overall / rolling 30 & 100 accuracy, log loss, Brier, calibration, score MAE, by confidence group, season and team, vs Elo and versions. Live and historical out-of-sample records are kept separate. |

## Daily operating procedure

Run from `C:\Users\delln\nba-edge-ai` after `.\.venv\Scripts\Activate.ps1`. Order matters: predictions are built
from the imported results and the latest injury report, so refresh first.

1. **Refresh everything** (results → player box scores → schedule → live scores → injury report → settle):
   `python -m nba_edge.ml.cli refresh`
   Each step is reported OK/FAILED and a failure does not stop the others. It ends by printing how many
   finished games are still missing from the results and how old the injury report is.
2. **Review availability** (optional but recommended): Player Intelligence → Availability. Rotation players
   without a status are *unknown*; confirm them manually if you have a reliable source.
3. **Generate predictions** for the day's scheduled games (only games that have not tipped off; one
   prediction per fixture and model version; all saved to the tracker):
   `python -m nba_edge.ml.cli predict-day --date YYYY-MM-DD`
   (or Daily Games → "Predict … scheduled game(s)").
4. **Next day: settle and review.** `python -m nba_edge.ml.cli refresh` (includes settle), then open
   Prediction Tracker and Performance Monitoring.
5. **Retrain production only when there is a reason** — typically once a season completes (after 1 July),
   or after importing new seasons. Never retrain mid-day between refresh and prediction.
   `python -m nba_edge.ml.cli train --production --lineup --tuned`
   The new version becomes the active production model; the previous one stays in `artifacts/models/`
   and can be re-activated in Model Training Center. A new research model
   (`python -m nba_edge.ml.cli train --lineup --tuned`) is needed only to re-measure held-out performance.

No retraining or prediction runs automatically; nothing is scheduled.

Warnings shown in the app: "finished game(s) … not imported yet" (run refresh), "Injury report … STALE"
(older than 24 h), "lineup incomplete" (rotation players without confirmed status), "TIPOFF PASSED"
(stored status not refreshed since tipoff; refresh live scores).

## Markets (read-only betting-market intelligence)

NBA EDGE AI **never places bets** and has no betting-account access. Odds are stored as immutable,
timestamped (UTC) snapshots that can be traced to their source.

```powershell
python -m nba_edge.ml.cli odds refresh            # pull the NBA.com CDN odds feed (free, no key; min 60 s between refreshes)
python -m nba_edge.ml.cli odds status             # last success / failure, capture age, open mapping issues
python -m nba_edge.ml.cli odds compare            # saved model P(home) vs moneyline (informational only)
python -m nba_edge.ml.cli odds import --csv my_odds.csv   # manual import, template: docs/odds_import_template.csv
```

| Item | Detail |
|---|---|
| Provider `nba_cdn` | NBA.com CDN `odds_todaysGames.json` (via `nba_api`). Verified response: official NBA game ids, home/away team ids, decimal odds, markets `2way` (moneyline) and `spread` only, bookmakers keyed "Name (country)". No tipoff time in the feed (taken from the matched fixture); the feed can still list started/finished games. |
| Manual CSV | Any market in the dictionary (moneyline, spread, total, 1st-half moneyline/spread/total). Timestamps must carry a timezone; naive times are rejected. |
| Tables | `odds_refresh_log`, `odds_snapshots` (immutable, unique per payload), `market_quotes` (immutable, odds > 1), `market_mapping_issues`, `market_event_mappings`. Kept when the database is reset. |
| Mapping | Official game id (teams and orientation must agree), else teams + orientation + tipoff within 3 h. Ambiguous, reversed or unknown events are stored unattached and listed in Mapping Review; manual mappings require confirming home, away, fixture and date. |
| Maths | implied = 1/odds; overround = sum of implied; no-vig = implied / overround - only for complete, consistent two-way markets. |
| Model vs Market | Moneyline only (equivalent to the model's game-winner probability), latest **pre-tipoff** snapshot per bookmaker, saved predictions read but never changed. Odds captured after the prediction are flagged. |
| Freshness | Stale after `NBA_EDGE_ODDS_STALE_MINUTES` (default 60). A failed refresh is logged and shown; earlier snapshots stay but are not presented as live. |

### Market intelligence (time-aligned model vs market)

`python -m nba_edge.ml.cli odds assess` runs the engine and the market backtest. Pages: Market Intelligence,
Expected Value Explorer, Market Movement, Model vs Market, Market Backtesting (all informational; no bets).

| Concept | Rule |
|---|---|
| Decision-time odds | Latest pre-tipoff snapshot captured **at or before** the prediction's `created_at` and no older than `NBA_EDGE_DECISION_MAX_AGE_MINUTES` (default 60) at that moment. Missing → "Decision-time odds unavailable." (never substituted). |
| Closing odds | Latest pre-tipoff snapshot, only after tipoff and only if captured within `NBA_EDGE_CLOSING_MAX_GAP_MINUTES` (default 60) of tipoff. |
| Post-prediction odds | Latest snapshot after the prediction and before tipoff (the model did not see it). |
| Expected value | `EV = p_model × decimal_odds − 1` per unit, moneyline only (the only market equivalent to the model). Arithmetic, not a profit forecast. |
| No-vig | implied / overround, only for complete two-way markets; an approximation of the bookmaker's pricing. |
| Disagreement | |model − no-vig| in pp: small < 3 ≤ moderate < 5 ≤ large < 8 ≤ very large (`NBA_EDGE_DISAGREEMENT_PP`). Not an edge. |
| Movement | Per bookmaker: earliest **captured** price (not the true open), provider-reported opening (when the feed supplies it), latest pregame, decision-time, closing; blank when fewer than two snapshots. |
| Audit trail | `market_assessments`: immutable, keyed by a hash of prediction id, model version, snapshot id, selection, comparison type, odds and method version — identical inputs return the identical stored row. |
| Market backtest | Only settled predictions with decision-time odds; model vs median decision-time no-vig market (accuracy, log loss, Brier, calibration), closing-line movement, closing benchmark. Flagged as anecdotal below `NBA_EDGE_MIN_MARKET_SAMPLE` (200). |

To build a genuinely time-aligned record, run `odds refresh` **before** `predict-day`, and again shortly before
tipoff (so closing prices are captured).

## Daily intelligence pipeline (orchestrator)

The key rule: **odds are captured before predictions are created**, so every new prediction has
decision-time odds. A fixture is only predicted when it is scheduled, has not been predicted by the
active model version, has fresh complete moneyline odds (confirmed within `NBA_EDGE_DECISION_MAX_AGE_MINUTES`,
default 60) and both teams' results are up to date.

```powershell
python -m nba_edge.ml.cli daily status     # source health, evidence coverage, fixture readiness (no API calls)
python -m nba_edge.ml.cli daily prepare    # A: fixtures, results, players, injuries, odds, odds validation
python -m nba_edge.ml.cli daily predict    # B+C: predict eligible fixtures, then decision-time assessments
python -m nba_edge.ml.cli daily run        # A -> B -> C -> F (results, settlement, monitoring) in one job
python -m nba_edge.ml.cli daily monitor    # D/E: pregame / closing odds refresh, only when due (--force to refresh now)
python -m nba_edge.ml.cli daily postgame   # F: live scores, results, settlement, assessments (--gate: only when due)
python -m nba_edge.ml.cli daily report     # report for today (US ET); --date YYYY-MM-DD; saved to logs/reports/
```

Exit codes: 0 success/skipped, 3 failed, 4 partial (some operations failed), 6 refused because another job
is running (jobs never overlap: database lock + Task Scheduler `IgnoreNew`). Every operation is recorded in
`pipeline_operations` (UTC start/end, status, attempts, records received/processed/rejected, error) and shown
on **Data Collection Monitor**. Network operations retry `NBA_EDGE_PIPELINE_RETRIES` (2) times.

Unchanged bookmaker prices are not stored twice, but every refresh appends an `odds_observations` row, so a
price re-confirmed by a later refresh counts as current at that later time.

| Setting | Default | Meaning |
|---|---|---|
| `NBA_EDGE_PREDICTION_HORIZON_HOURS` | 24 | predict fixtures tipping off within this window |
| `NBA_EDGE_PREGAME_HORIZON_HOURS` | 18 | monitor odds for fixtures within this window |
| `NBA_EDGE_PREGAME_REFRESH_MINUTES` | 60 | minimum gap between routine pregame refreshes |
| `NBA_EDGE_CLOSING_CAPTURE_MINUTES` | 45 | refresh odds when a tipoff is this close (capped by the 60-min closing window) |
| `NBA_EDGE_CLOSING_MIN_INTERVAL_MINUTES` | 10 | minimum gap between closing-window refreshes |
| `NBA_EDGE_RESULTS_DELAY_HOURS` | 2.5 | postgame job only fetches results this long after tipoff |
| `NBA_EDGE_REQUIRE_ODDS_FOR_PREDICTION` | 1 | refuse to predict without fresh decision-time odds |

### Windows automation (optional)

```powershell
# preview, then install (times are LOCAL; pick a daily run time before the first tipoff, ~19:00 US Eastern)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\install_tasks.ps1 -DryRun
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\install_tasks.ps1 -DailyRunTime 16:00
# remove
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\uninstall_tasks.ps1
# manual fallback (same entry point, same log)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\run_daily_job.ps1 -Job run
```

Tasks (folder `\NBA EDGE AI\`, current user, only while logged on) start `.venv\Scripts\pythonw.exe -m
nba_edge.scheduler_job <job>` directly - no console window and no PowerShell at run time (on this machine,
Windows PowerShell launched by Task Scheduler hangs). Schedule: daily `run` at the chosen time, `monitor`
every 15 min and `postgame` every 3 h (both self-gating, no API call when nothing is due), `status` hourly
(local only), `report` daily. Logs: `logs\scheduler\<UTC date>.log`. No credentials are used or logged.
The scheduler only collects data and predictions; it never places bets.

## Market Evidence Dashboard (Markets -> Market Evidence)

Read-only page that shows whether predictions are building genuine, time-aligned evidence against bookmaker
markets. It never writes to the database and never calls an API; it re-reads the database when predictions,
settlements, odds observations or pipeline runs change (or on **Refresh**).

**Eligible comparison** (the unit of the 200-comparison research target, one per game):

1. prediction settled from a verified final score (existing settlement engine, unchanged);
2. a bookmaker with a complete two-sided moneyline confirmed at or before the prediction time (decision window);
3. the same bookmaker with a complete two-sided closing moneyline (last price before tipoff, within the closing gap);
4. game not postponed / cancelled and no result data warning.

Prices first seen after the prediction are never decision-time odds, and closing odds never replace missing
decision-time odds. Model and bookmaker metrics (accuracy, log loss, Brier, calibration error) are always computed
on the identical eligible games; the bookmaker probability is the median decision-time no-vig probability. No
claim about model versus market is made below the target. Logic: `nba_edge/markets/evidence.py`. The Data
Collection Monitor, the daily report and the orchestrator's monitoring step use the same definition.

Note: the Market Backtesting page still counts "valid comparisons" as settled + decision-time odds (closing not
required), so its count can be higher than the evidence count.

## ROI & CLV (Markets -> ROI & CLV)

`nba_edge/markets/bankroll.py` replays saved predictions as moneyline bets at the **decision-time** price (the
same time-aligned selection as Market Evidence; closing prices are never used in place of missing decision prices).
One simulated bet per game (earliest prediction), postponed / cancelled games and result warnings excluded.

* **Selection:** *Model pick* (the side the model favours) or *Positive EV only* (EV = p x odds - 1 >= minimum).
* **Price:** best decision-time price across bookmakers, or one bookmaker.
* **Closing-line value:** `decision_odds / closing_odds - 1` and the change in the market's no-vig probability for
  the selected side (positive = the market moved toward the model). Known once the game has started.
* **Staking:** flat 1 unit, or fractional Kelly `bankroll x fraction x (p x o - 1) / (o - 1)` capped at a % of the
  bankroll; bets on the same date are sized from that date's opening bankroll. Kelly stakes 0 without a model edge.
* **Output:** record, profit, ROI, max drawdown, bankroll curve and a per-game table (CSV download).

The daily results notification adds the all-time flat-stake record and CLV. Simulation only - not betting advice.

## Evidence quality control (Phase 5)

`python -m nba_edge.ml.cli daily quality` runs one local quality-control pass (no API calls). It also runs
automatically as the last step of `daily run` and `daily postgame`, and inside the hourly **Health status**
scheduled task (`daily status --trigger scheduler`). Logic: `nba_edge/evidence_monitor.py`.

* **Audit history** (`evidence_audit`, append-only, immutable): one row per prediction whenever its evidence record
  changes - game ID, prediction time, model version, decision-time bookmaker and both prices, both closing prices and
  closing time, verified result, status, exclusion reason, evaluation time and a record hash. Eligible records are
  re-verified on every pass against the evidence engine and the stored quotes. `counts_toward_target` marks exactly
  one prediction per game.
* **Alerts** (`evidence_alerts`): critical (integrity, conflicting results, corrupted/duplicated evidence,
  inconsistent timestamps, lost eligibility), warning (missing decision-time/closing odds, incomplete prices, stale
  feeds, missing results, postponed/cancelled, scheduler faults), info (new eligible comparison, settlement,
  completed run). One active row per issue: open issues are refreshed while they persist and resolved when they
  disappear; permanent facts are recorded once. Nothing is repaired automatically.
* **Scheduler monitoring** reads `logs/scheduler/*.log` and Windows Task Scheduler (via `schtasks.exe`; PowerShell
  hangs under Task Scheduler on this machine): missed executions, failure exit codes, repeated lock conflicts
  (2 consecutive or 3 in 24 h), long-running jobs and missing logs. Schedules are never changed.
* The daily report gains an `evidence_intelligence` section; the Market Evidence page gains an **Evidence health** tab.

## Engine v2: three markets, calibration, selection filter, performance ledger (2026-12)

Background, findings and results: `docs/audit/01_SYSTEM_AUDIT.md` (audit) and `docs/audit/02_RESULTS.md`
(implementation, walk-forward backtest, live evaluation, limitations).

```powershell
python -m nba_edge.ml.cli markets walkforward     # legacy vs v2 on identical unseen seasons (~30 min)
python -m nba_edge.ml.cli markets train           # fit v2 on every completed season; saved, NOT promoted
python -m nba_edge.ml.cli markets gate            # predefined out-of-sample acceptance criteria (exit 1 = fail)
python -m nba_edge.ml.cli markets promote         # only succeeds if the gate passes; previous champion kept
python -m nba_edge.ml.cli markets rollback        # re-point to the previous champion
python -m nba_edge.ml.cli markets gate --market total     # totals-only gate (MAE, O/U calibration, live artifact)
python -m nba_edge.ml.cli markets promote --market total  # moves ONLY the totals pointer; moneyline/spread unchanged
python -m nba_edge.ml.cli markets rollback --market total # undo the totals pointer
python -m nba_edge.ml.cli markets performance --period weekly   # ledger: record, units, ROI, CLV per market
```

### Live performance monitoring

After games finish, the pipeline's settlement step (postgame, `op_settle`) settles the winner as before and then
writes one immutable outcome per prediction and market to `market_settlements` (`nba_edge/market_settlement.py`):
moneyline, spread and total, for legacy predictions and market-champion predictions alike, each with the model
version that made it. Settlement is idempotent (a second run writes nothing), voids only cancelled games
(a game played on a different date is settled, as in the tracker and the ledger, and flagged by the integrity
check), and leaves postponed, unfinished, conflicting or incomplete results pending with a reason. Spread and total rows
without a decision-time line count for forecast error only; units, ROI and CLV use only selections staked at a
verified decision-time price. The *Live Performance* page and `live-report` show every metric per market and
model version (`nba_edge/live_performance.py`): accuracy, Brier, log loss, calibration buckets (50–55% … 80%+,
with sample sizes), margin/total MAE, RMSE and bias, and betting results.

```bash
python -m nba_edge.ml.cli markets predict --date YYYY-MM-DD     # three-market predictions (needs a champion)
```

### Personal workspace and NBA EDGE Pro (Phase 3A)

One application and one database serve two experiences (`nba_edge/access.py`):

| | Personal workspace | NBA EDGE Pro |
|---|---|---|
| Sign-in | `NBA_EDGE_APP_PASSWORD` (existing secret) | `NBA_EDGE_PRO_PASSWORD` (optional, shared) |
| Pages | every page, plus Performance Intelligence, Team Intelligence, Match Centre, Performance Record, Workspace (system health, private research notes) | Match Centre, Performance Record, Team Insights |

* Enforcement is server side: a role's navigation registers only the pages it may open (Streamlit serves nothing
  else), the entry point re-checks the page before running it, and personal-only pages check their feature.
  With no password configured (local run) the session is personal. The owner can switch on *Preview as Pro*.
* **Not production user isolation:** Pro is one shared password - no individual accounts, subscriptions,
  per-viewer revocation or audit trail, and no payments. A subscription product needs an identity provider behind a
  new `AuthAdapter`; the page and feature rules stay the same.
* All analytics are read-only (`nba_edge/intelligence.py`, `nba_edge/match_centre.py`): settled records from
  `market_settlements`, pre-game context from `predictions` and the schedule, prices only from captured quotes.
  Every statistic shows its sample size; missing data is shown as "–", never 0. Research notes are stored outside
  the database (`research_notes.json` on the private data store, or `data/` locally).

### AI System Operator

A page that lists the app's own stored picks on request, typed or with a button (`app_pages/ai_operator.py`,
`nba_edge/system_operator/`): "5 football legs today", "10 odds", "5 legs without Belgium". The list can then be changed in
words: "replace number 3", "2 more", "undo". Fixed rules read the text, no AI service. The operator makes no pick of its
own, saves no slip and books nothing. Details: `docs/CLOUD_DEPLOYMENT.md`.

| Area | File | What it does |
|---|---|---|
| Input gate | `daily.input_readiness` | Refuses to predict (manual and scheduled paths) when a finished game is not imported or either team still has an earlier unplayed game. |
| Ratings | `ml/ratings.py` | Sequential opponent-adjusted offence/defence ratings, drifting league scoring level and a home advantage learned from past games. Parameters chosen on training seasons only. |
| Market models | `ml/market_models.py` | Moneyline: blend of logistic, XGBoost and the margin model's normal probability, calibrated (none / Platt / isotonic chosen by cross-fitting on validation). Spread: predicted margin ± out-of-sample SD, cover/push probabilities for any line. Totals: predicted total ± SD, over/under/push. |
| Calibration | `ml/calibration.py` | Platt / isotonic / none selection, reliability tables, ECE, calibration by confidence bucket. |
| Walk-forward | `ml/walkforward.py` | Expanding-window folds; legacy and v2 scored on identical games; paired bootstrap; PIT / interval coverage; proxy-line calibration for spread and totals. |
| Selection filter | `selection.py` | HIGH / MODERATE / LOW / NO BET per market from model probability, decision-time no-vig price, EV, uncertainty, data completeness and the market's live track record. HIGH requires ≥ 150 settled tracked selections with non-negative mean CLV. |
| Live v2 | `market_predict.py` | Champion model → three markets → filter → immutable `market_predictions` rows (NO BET rows included). Runs inside `daily predict` when a champion exists. |
| Ledger | `performance.py`, page *Performance Ledger* | One table behind every statistic: flat 1 unit at the decision-time price, verified finals, CLV vs the same bookmaker's close; daily / weekly / monthly / all-time. |
| Model governance | `ml/promotion.py` | Market-model registry, retrain rule (≥ 400 new games or a completed season), champion/challenger acceptance gate, live degradation check (report only), rollback. |

There are no bookmaker prices before 2026-11-14 in the database, so ROI and CLV can only be measured on live
games; historical backtests measure probability quality.
