# NBA EDGE AI — System audit (2026-12-06)

Scope: NBA prediction engine on `main` (commit 85f18ad), the production database snapshot pulled from the
`data-store` release (updated 2026-12-06 03:47 UTC) and the model artifacts in `artifacts/models/`.
Every number below was computed from that data; scripts are referenced at the end.

## 1. What exists

| Area | Implementation | Assessment |
|---|---|---|
| Data | 29,534 team-game rows (2014-15 → 2026-27, 14,767 games), 314k player box-score rows, 6,160 injury-status rows (since Nov 2026), fixtures, 12,156 odds quotes (moneyline + spread from NBA CDN, a few totals; **only since 2026-11-14**) | Clean and validated. No historical odds before Nov 2026. |
| Features | `ml/pregame.py`: 79 per-team features (form 3/5/10/15, efficiency 5/10/season, venue split, rest, B2B, games in 7 d, OT, Elo); `ml/matchups.py`: 16 differentials → 164 features; optional 12 lineup features | Leak-free by construction (shift-1 windows; truncation test exists). Heavily redundant (many collinear windows of the same quantity). |
| Elo | K=20, HCA=100, 25 % season regression, MOV multiplier | Parameters fixed a priori and **never checked against data** (see 3.2). |
| Models | LR / RF / ET / XGB classifiers with optional Platt; Ridge / RF / ET / XGB regressors for home and away points; convex ensemble weights fitted on the validation season | Sound protocol. One probability output only. |
| Evaluation | Season-based chronological split, rolling-origin backtest, Brier, log loss, ECE, reliability tables, Elo/home-rate baselines | Good. Evaluates the moneyline only. |
| Tracker | Immutable `predictions` table (SQLite triggers), settlement from imported results or official final fixtures, conflict detection | Settlement logic verified correct (§4). Records winner correctness only. |
| Markets | Immutable snapshots, no-vig maths for complete two-way markets, decision-time / closing odds, EV for moneyline, evidence monitor | Correct arithmetic. Moneyline only; no ROI/units/CLV ledger. |

## 2. Live record (production model v004, 2026-11-13 → 2026-12-05)

151 settled predictions (all fixtures, one per game):

| | Accuracy | Brier | Log loss |
|---|---|---|---|
| Model (stored live probability) | 60.9 % | 0.2400 | 0.6790 |
| Market (median no-vig, last pre-tipoff price; 142 games) | 62.7 % | 0.2312 | 0.6559 |
| Model on the same 142 games | 61.3 % | 0.2406 | 0.6817 |
| Elo baseline (same 142) | 60.6 % | 0.2539 | 0.7164 |
| Held-out test season 2025-26 (research reference) | 69.1 % | 0.2000 | 0.5843 |

Calibration live (stated confidence vs hit rate): 0.50–0.60 → 45 % (n=31), 0.60–0.70 → 64 % (n=42),
0.70–0.80 → **58 %** (n=45, stated 75 %), 0.80–1.00 → 76 % (n=33, stated 86 %). Mean stated confidence 70.8 %
against 60.9 % realised: **the live model is overconfident**.

The market itself scored Brier 0.231 in this window (≈0.20–0.21 is typical for NBA closing lines), so the period
was unusually upset-heavy; but the model was still **0.009 Brier worse than the market** on identical games.

### Why "win % looks strong but ROI is negative"
Flat 1 unit on every model pick at the best available last pre-tipoff price: 142 bets, 61.3 % winners,
average decimal odds **1.51 (break-even 66.2 %)** → **−14.9 units, ROI −10.5 %**. The model picked the market
favourite 94 % of the time. A winner rate is meaningless without the price: picking favourites produces a high
hit rate and a negative return. Restricting to model EV > 0 still returned −6.9 % (86 bets).
Spread: model ATS 45.1 % on 142 games (break-even 52.4 % at −110). Totals: O/U hit 47.6 % (103 games).
Margin MAE model 10.62 vs market spread 10.06; total MAE model 15.72 vs market line 15.10.

No code path in this repository computes ROI. Any ROI figure seen elsewhere must come from a different
code base (the database also contains `league_*`, `goals_flags` and `totals_*` tables written by code that is
not on any branch of this repository — see §5.6).

## 3. Problems found

### 3.1 Stale inputs in live predictions (data quality, **high**)
Rebuilding the leak-free pregame features for every live prediction and comparing with the inputs stored at
prediction time: **45 of 152 predictions used inputs that differ** — Elo off by up to 33 points, L10 net rating
by up to 7.4, rest days by up to 6 (back-to-backs recorded as 3-day rests). Cause: the team's most recent game
was not yet imported, or the prediction was made before the team's previous game had been played (34 of the 45
came from one batch on 2026-11-19 predicting games up to two days ahead).
* `daily.predict_fixture` (used by `cli predict-day` and the Daily Games page) **records predictions despite
  stale results** — it only attaches a warning. The orchestrator has a gate, the manual paths do not.
* Neither path checks whether a team still has an **unplayed earlier fixture** before the game being predicted.

### 3.2 Incorrect assumptions
* **Elo home advantage 100 points** ⇒ mean Elo home probability 0.62 every season, while home teams won
  54.3–55.4 % in five of the last six completed seasons (57–59 % before 2019). Test-season Elo ECE = 0.066.
  Elo is fed to every model as a feature and used as the baseline.
* **Stationary scoring level.** League scoring rose from 200 (2014-15) to 231 (2025-26) and fell to 225 in
  2026-27. The score regressors are fitted on all seasons with no level term: test-season total bias +2.1 to
  +2.6 points (ridge/ensemble), live bias **+3.3 points**. A systematic bias of this size makes any totals
  over/under call worthless.
* **One confidence for all markets.** `confidence = max(p, 1−p)` of the winner model is the only confidence.
  Spread and total outputs carry no probability at all, so "confidence" says nothing about a spread or total.

### 3.3 Train/serve mismatch in lineup features (medium)
Historical lineup features count as "missing" every rostered player who did not appear in the box score
(perfect hindsight, including late scratches and coach's decisions). Live, only players listed "out" in the
injury feed are counted; 122 of 151 live predictions had incomplete lineup information. Measured effect on the
151 live games is small (Brier 0.2381 with hindsight features vs 0.2400 stored; a previous-game proxy scores
0.2356), but research test metrics with lineup features (Brier 0.2000 vs 0.2045 without) are optimistic
because they assume a perfect injury report.

### 3.4 Weak / redundant variables
164–176 features for ~12k training games, most of them overlapping windows of the same quantity
(win %, points, margin and ratings over 3/5/10/15/season). Logistic regression with strong regularisation
gets ≥ 49 % of the ensemble weight; random forest weight varies 0–22 % between runs. No opponent-strength
adjustment: a team's L10 net rating is not corrected for whom it played. No feature-value test.

### 3.5 Probability calibration
* Platt scaling is fitted per base model on the last 20 % of training rows; the **ensemble average is not
  re-calibrated** and isotonic is never considered.
* Calibration is reported only for the winner probability; there is no calibration for any spread or total
  probability (none exist).
* Live calibration is poor (see §2) — not detected by any monitor because monitoring uses only overall metrics.

### 3.6 Overfitting / leakage checks
* No look-ahead leakage found in team features (shift-1, truncation test) or in splits (`assert_chronological`).
* Settlement and tracker are immutable and correct.
* Tuning (`ml/tuning.py`) uses the validation season only; sound.
* Ensemble validation metrics are in-sample for the weights (documented).

### 3.7 Selection and value
* Every scheduled game gets a prediction and a confidence label; there is no "no bet" outcome, no use of the
  market price in classification and no requirement that the model beats the price.
* EV is computed for moneyline only, from the raw (Platt-per-model) probability.
* No closing-line-value measure per selection, no units / ROI / drawdown ledger.

### 3.8 Settlement and reporting consistency
* `predictions.correct` = winner pick correct; no spread/total settlement exists.
* 9 settled predictions have `settlement_source` NULL (settled before the column existed; scores present).
* Monitoring mixes nothing incorrectly, but cannot answer "units / ROI / CLV by market" at all.

### 3.9 Model improvement process
Retraining is manual. A new production version becomes active immediately after training — there is **no
champion/challenger comparison and no acceptance criterion**. Rollback exists (registry re-point).

## 4. Verified correct
* Settlement: only verified finals, both teams must match the prediction's team ids, results table and official
  fixture must agree, postponed/cancelled never settled.
* No-vig maths only for complete two-way markets; decision-time odds never substituted by later prices.
* Chronological splits; out-of-sample residual intervals.

## 5. Data limitations (cannot be fixed in code)
1. **No historical odds before 2026-11-14.** ROI, CLV and market comparisons can only be measured on the ~150
   live games. Every historical backtest measures probability quality, not profitability.
2. **No historical injury reports.** Pregame-known absences can only be approximated (previous-game absences).
3. Starting lineups and minutes projections are not available from any source the system uses.
4. Totals odds exist for only ~100 games; spreads ~140.
5. 150 live games cannot distinguish a 0.005 Brier difference from noise (standard error ≈ 0.01).
6. The production database is also written by code that is not in this repository (multi-league
   `league_*` tables, `totals_*` tables). It was left untouched.

## 6. Plan (implemented incrementally, each step tested)
1. Refuse predictions on stale inputs or with an unplayed earlier fixture (3.1).
2. Data-driven, leak-free team ratings: opponent-adjusted margin and offence/defence ratings with a
   drifting league scoring level and a home-advantage estimated from past games only (3.2, 3.4).
3. Separate market models: moneyline probability, margin distribution (spread), total distribution (totals);
   calibration method chosen on validation (none / Platt / isotonic) (3.5).
4. Walk-forward backtest of legacy vs new on identical unseen seasons; calibration, Brier, log loss, MAE, bias,
   threshold calibration for spread/total distributions (§7 of the brief).
5. Selection filter (HIGH / MODERATE / LOW / NO BET) that requires a priced market and positive EV after vig,
   by market (3.7).
6. One performance ledger used by every statistic: flat 1-unit stakes at decision-time odds, settled per market,
   CLV vs the same bookmaker's closing price; daily / weekly / monthly / all-time (3.8).
7. Champion/challenger promotion gate with predefined out-of-sample criteria and minimum new-data rules (3.9).

Diagnostic scripts used: live-vs-market comparison and stale-input rebuild (re-runnable; summarised in
`docs/audit/02_RESULTS.md` once the implementation is complete).
