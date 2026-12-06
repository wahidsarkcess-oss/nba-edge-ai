# NBA EDGE AI — Results of the 2026-12 optimisation

Companion to `01_SYSTEM_AUDIT.md`. Data: production database snapshot of 2026-12-06 03:47 UTC (read-only
copy), 14,767 games 2014-15 → 2026-27. All results below are out-of-sample. Nothing was promoted, pushed,
deployed or committed.

## 1. Summary

| Question | Answer |
|---|---|
| Is the new engine (v2) better at picking winners? | **Not demonstrably.** On 4,920 unseen games it is level with the production model as actually served (log loss −0.0012, 95 % CI −0.0038 to +0.0016). |
| Is it better at totals? | **Yes.** Total MAE −0.19 points (CI −0.27 to −0.11) and the systematic over-prediction is gone (bias −0.17 vs +0.99). |
| Spread (margin)? | Level (MAE −0.04, CI −0.09 to +0.01). |
| Calibrated? | Yes, both engines, within ~2 pp per confidence bucket historically (ECE 0.016 v2, 0.014 production). |
| Profitable? | **No evidence for either engine.** Every market has negative closing-line value on live games; samples are 66–98 priced games. |
| Promote v2? | **No.** It fails the predefined acceptance gate against the production model (P(better) 0.80 < 0.90). The production model stays champion. |

## 2. What changed (code)

| Area | Files | Change |
|---|---|---|
| Data integrity | `nba_edge/daily.py`, `nba_edge/daily_orchestrator.py`, `nba_edge/market_predict.py` | `input_readiness`: refuse to predict when a finished game of either team is not imported, or either team has an earlier unplayed fixture. Applied to every path: CLI `predict-day`, Daily Games page, scheduled `daily predict`, v2 market predictions. (45 of 152 live predictions had stale inputs.) |
| Ratings | `nba_edge/ml/ratings.py`, `nba_edge/ml/elo.py` | Sequential opponent-adjusted offence/defence ratings, drifting league scoring level and a home advantage learned from past games; parameters fitted on training seasons only. `elo.game_table` vectorised (same output; the loop is kept as reference). |
| Market models | `nba_edge/ml/market_models.py` | Separate outputs: P(home win) (logistic + XGBoost + margin-normal blend, calibrated); predicted margin ± out-of-sample SD with cover/push probabilities for any line; predicted total ± SD with over/under/push. Recency weighting; previous-game absence feature. |
| Calibration | `nba_edge/ml/calibration.py` | none / Platt / isotonic chosen by chronological cross-fitting on validation; reliability tables, ECE, calibration by confidence bucket. |
| Pre-game lineup | `nba_edge/ml/lineup.py` | `previous_game_lineup`: replaces same-game (hindsight) lineup features by the previous game's values, for fair backtests. |
| Walk-forward | `nba_edge/ml/walkforward.py` | Expanding-window folds, identical test games for every model, paired bootstrap, PIT/interval coverage, proxy-line calibration, `served_frame` (deployment emulation), `legacy_predictions`. |
| Selection filter | `nba_edge/selection.py` | HIGH / MODERATE / LOW / NO BET from price, no-vig edge, EV, uncertainty, data completeness and the market's live track record. HIGH needs ≥ 150 settled tracked selections with mean CLV ≥ 0. |
| Ledger | `nba_edge/performance.py`, `app_pages/performance_ledger.py`, `streamlit_app.py` | One ledger behind every statistic: flat 1 unit at the decision-time price, verified finals, CLV vs the same bookmaker's close, daily/weekly/monthly/all-time. |
| Storage | `nba_edge/db/schema.py`, `nba_edge/db/connection.py` | Immutable `market_predictions` table (UPDATE/DELETE blocked by triggers), kept on database reset. |
| Governance | `nba_edge/ml/promotion.py`, `nba_edge/ml/cli.py` | Market-model registry, retrain rule (≥ 400 new games or a completed season), champion/challenger gate, degradation check (report only), rollback, `markets …` CLI. Promotion is refused when the version's configuration differs from the configuration the evidence tested. |
| Tests | `tests/test_market_models.py`, `test_market_predict.py`, `test_promotion.py`, `test_selection_performance.py`, `test_predict_tracker_monitoring.py` | Leakage (rating truncation/own-result invariance, train-only parameter fitting, previous-game lineup, served frame, chronological splits), market probability maths, calibration, selection tiers, ledger settlement/units/CLV/drawdown, gate, stale-input refusal. |

## 3. Methodology

**Folds.** Test seasons 2022-23, 2023-24, 2024-25, 2025-26. For test season T: train = every season before
T−1, validation = T−1, test = T. Every model is scored on the same 4,920 games. Rating parameters, blend
weights, residual SDs and the calibrator are fitted on train/validation only.

**Models compared.**

| Name | Description | Pre-game only? |
|---|---|---|
| `legacy_served` | Production configuration (v004: 4-model ensemble + 12 lineup features, tuned). Trained exactly as production (hindsight lineup features in training and validation); in the test season it receives only pre-game lineup information (previous game). **This is the production model as it can actually be used, and the champion for the gate.** | yes |
| `legacy_pregame` | Same configuration retrained and tested on previous-game lineup features. | yes |
| `legacy_lineup` | Production configuration with same-game hindsight lineup features in the test season. Reported because earlier research numbers used it; **not achievable live**. | **no** |
| `legacy_nolineup` | Production configuration without lineup features. | yes |
| `v2` | Market engine, full feature set + ratings + previous-game absence proxy, recency half-life 6 seasons. | yes |
| Elo | Fixed-parameter Elo baseline. | yes |

**No test-period tuning.** v2's feature set and the variants in §5 were compared only on selection folds
with test seasons 2020-21 and 2021-22.

**Market baseline.** No bookmaker prices exist before 2026-11-14, so the market can only be compared on live
2026-27 games (§6). Historical backtests measure probability quality, not profitability.

## 4. Walk-forward results (4,920 unseen games, 2022-23 → 2025-26)

### Moneyline

| Model | Accuracy | Brier | Log loss | ECE | Mean confidence |
|---|---|---|---|---|---|
| **v2** | 66.5 % | 0.2123 | 0.6128 | 0.016 | 65.2 % |
| legacy_served (champion) | 65.9 % | 0.2129 | 0.6140 | 0.014 | 66.5 % |
| legacy_pregame | 66.2 % | 0.2131 | 0.6144 | 0.013 | 65.2 % |
| legacy_nolineup | 65.4 % | 0.2141 | 0.6167 | 0.018 | 65.1 % |
| Elo baseline | 65.1 % | 0.2184 | 0.6273 | 0.066 | 68.8 % |
| *legacy_lineup (hindsight, not achievable)* | *66.8 %* | *0.2095* | *0.6057* | *0.011* | *66.6 %* |

Paired bootstrap, v2 minus comparator (negative = v2 better; 2,000 resamples, 95 % CI):

| Comparator | Brier diff [CI] | Log-loss diff [CI] | P(v2 better) |
|---|---|---|---|
| legacy_served | −0.0006 [−0.0018, +0.0006] | −0.0012 [−0.0038, +0.0016] | 0.80 |
| legacy_pregame | −0.0008 [−0.0017, 0.0000] | −0.0016 [−0.0035, +0.0003] | 0.95 |
| legacy_nolineup | −0.0018 [−0.0030, −0.0006] | −0.0039 [−0.0066, −0.0011] | 0.998 |
| legacy_lineup (hindsight) | +0.0028 [+0.0013, +0.0044] | +0.0071 [+0.0037, +0.0107] | 0.00 |

Log loss by season:

| Season | v2 | legacy_served | legacy_pregame | legacy_nolineup | legacy_lineup (hindsight) |
|---|---|---|---|---|---|
| 2022-23 | 0.6477 | 0.6526 | 0.6506 | 0.6504 | 0.6392 |
| 2023-24 | 0.6139 | 0.6129 | 0.6130 | 0.6157 | 0.6054 |
| 2024-25 | 0.5981 | 0.6012 | 0.6018 | 0.6039 | 0.5941 |
| 2025-26 | 0.5915 | 0.5892 | 0.5922 | 0.5967 | 0.5839 |

**Reading.** The previously reported research advantage of the lineup model (Brier 0.2000 on 2025-26) relies on
knowing who actually played. Restricted to pre-game information, the production configuration falls from
0.2095 to 0.2129 Brier and v2 is level with it (slightly ahead in three of four seasons, not significantly).
Retraining the production configuration on pre-game lineup features does not help it (legacy_pregame vs
legacy_served: +0.0004 log loss, CI −0.0022 to +0.0031).

### Spread and totals (point predictions)

| Model | Margin MAE | Total MAE | Total bias |
|---|---|---|---|
| **v2** | 10.82 | **14.71** | **−0.17** |
| legacy_served | 10.86 | 14.89 | +0.99 |
| legacy_pregame | 10.84 | 14.89 | +0.86 |
| legacy_nolineup | 10.89 | 14.90 | +0.92 |
| *legacy_lineup (hindsight)* | *10.68* | *14.85* | *+0.99* |

v2 minus legacy_served: margin MAE −0.04 [−0.09, +0.01]; total MAE **−0.19 [−0.27, −0.11]**.
Total bias by season, v2 vs legacy_served: 2022-23 −1.05 / +0.61; 2023-24 −0.14 / +0.98;
2024-25 −0.07 / +0.23; 2025-26 +0.57 / +2.15.

### Calibration (v2, picked side)

| Stated confidence | Games | Stated | Realised |
|---|---|---|---|
| 0.50–0.55 | 914 | 52.5 % | 53.5 % |
| 0.55–0.60 | 937 | 57.5 % | 57.8 % |
| 0.60–0.65 | 790 | 62.5 % | 64.7 % |
| 0.65–0.70 | 694 | 67.5 % | 67.1 % |
| 0.70–0.75 | 635 | 72.4 % | 76.4 % |
| 0.75–0.80 | 473 | 77.2 % | 79.1 % |
| 0.80–1.00 | 477 | 84.6 % | 84.7 % |

v2 is, if anything, slightly under-confident at 70–80 % (calibration never inflated confidence). Calibration
method chosen per fold on validation: "none" in every fold (Platt/isotonic did not clear the pre-set gain).

Spread/total distributions: residual SD margin 12.9–14.1, total 18.2–18.7; 80 % intervals covered 77–85 %
(margin) and 78–82 % (total) of outcomes. At a market-like proxy line (rating expectation to .5): spread
cover Brier 0.2471, total over Brier 0.2498 vs 0.2500 base rate, ECE 0.012 / 0.020 — calibrated but with
essentially no skill against a line, which is what an efficient market implies.

## 5. Can further training improve moneyline? (selection folds 2020-21, 2021-22 only)

| v2 variant | Log loss | Brier | Total MAE | Total bias |
|---|---|---|---|---|
| base (previous-game missing value) | 0.6369 | 0.2232 | 14.76 | −1.18 |
| + all five previous-game lineup features | 0.6375 | 0.2234 | 14.76 | −1.18 |
| + lineup features, no recency weighting | 0.6364 | 0.2230 | 14.74 | −1.19 |
| + lineup features, compact feature set | 0.6371 | 0.2230 | 14.78 | −1.42 |

All within 0.001 log loss — noise at ~2,300 games. More pre-game lineup detail adds nothing beyond the
absence proxy; by the pre-set rule (prefer the simpler option unless clearly better) the base configuration
stays. Giving v2 the same *hindsight* lineup features as legacy closes the gap to legacy_lineup (log loss
−0.0011, CI −0.0031 to +0.0010), confirming that the remaining difference was hindsight information, not the
model. The data needed for a genuine moneyline gain — historical injury reports and projected minutes — is not
in the database (§7).

## 6. Live 2026-27 evaluation (unseen games)

v2 production fit `m001_20261206-083520` (trained on completed seasons ≤ 2025-26, **not promoted**) scored on
the 151 settled games the production model predicted live:

| | Accuracy | Brier | Log loss | ECE | Mean confidence |
|---|---|---|---|---|---|
| v2 | 64.2 % | 0.2341 | 0.6650 | 0.059 | 68.9 % |
| Production model (stored live predictions) | 60.9 % | 0.2400 | 0.6790 | 0.100 | 70.8 % |

v2 − production: Brier −0.0058 [−0.0141, +0.0019], log loss −0.0140 [−0.0348, +0.0055], P(better) 0.92 —
suggestive, not significant. Margin MAE 10.46 vs 10.68; total MAE 15.01 vs 15.29; total bias +2.44 vs +3.32
(2026-27 scoring fell ~6 points from 2025-26; the level rating adapts but not instantly).

Against the market on the 98 games with a decision-time moneyline (median no-vig):

| | Brier | Log loss |
|---|---|---|
| Market | 0.2297 | 0.6500 |
| v2 | 0.2356 | 0.6661 |
| Production model | 0.2401 | 0.6780 |

v2 − market Brier +0.0059 [−0.0101, +0.0223]; production − market +0.0104 [−0.0047, +0.0268]. Neither model
beats the market.

### Profitability (performance ledger; flat 1 unit at the decision-time price, verified finals)

Production model, every game (what the old system effectively showed):

| Market | Priced | Win % | Avg odds | Units | ROI | Mean CLV (n) | Max drawdown |
|---|---|---|---|---|---|---|---|
| Moneyline | 98 | 60.2 % | 1.49 | −13.6 | −13.8 % | −4.1 % (27) | 20.3 |
| Spread | 98 | 46.9 % | 1.90 | −10.5 | −10.8 % | −4.3 % (20) | 20.5 |
| Totals | 66 | 53.0 % | 1.91 | +0.9 | +1.3 % | −4.3 % (7) | 5.6 |

v2 on the same games and prices (best-EV side each game, retrospective — v2 did not exist live):

| Market | Priced | Win % | Avg odds | Units | ROI | Mean CLV (n) |
|---|---|---|---|---|---|---|
| Moneyline | 98 | 53.1 % | 2.36 | +2.6 | +2.7 % | −3.5 % (28) |
| Spread | 98 | 52.0 % | 1.90 | −1.1 | −1.2 % | −4.4 % (19) |
| Totals | 66 | 54.5 % | 1.91 | +2.7 | +4.1 % | −4.4 % (7) |

Selection tiers on those games: moneyline 41 MODERATE / 27 LOW / 30 NO BET; spread 46 / 18 / 34; totals
33 / 14 / 19; **no HIGH** (no market has a live track record yet). MODERATE results: moneyline +20.1 % (41),
spread −8.9 % (46), totals −13.2 % (33). These are ±15–30 % noise bands at this sample size and CLV is
negative everywhere: **there is no evidence of profitability**, and none is claimed. The "61 % winners,
−14 % ROI" pattern of the old system is explained by price: it backed favourites (average odds 1.49, break-even
≈ 67 %).

All ledger rows (262 settled) were re-derived independently from raw scores and stored quotes: 0 mismatches.
CLV is "EV at the closing fair price", so it includes the margin paid at decision time; beating the close
requires the line to move by more than the vig.

## 7. Promotion decision

Gate (`ml/promotion.py`, fixed before results): ≥ 2,000 games; log loss lower with paired-bootstrap
P(better) ≥ 0.90; no season worse by > 0.010; ECE ≤ max(champion + 0.005, 0.030); margin and total MAE not
worse by > 0.10.

| Champion | Result | Failing check |
|---|---|---|
| legacy_served (production as served) | **FAIL** | log loss: −0.0012, P(better) 0.80 |
| legacy_lineup (hindsight reference) | FAIL | log loss +0.0071; margin MAE +0.14 |
| legacy_pregame (hypothetical retrain) | pass | — |

Verified through the CLI: `python -m nba_edge.ml.cli markets gate --predictions
artifacts/backtests/walkforward_20261206-081407_fair_predictions.csv --champion legacy_served` → `FAIL`, exit 1.

**Decision: v2 is not promoted. The production model remains champion.** v2's totals improvement is real and
significant, but the gate is a moneyline gate and v2 has not shown a moneyline improvement over the model as
served. Revisit when (a) more live games accumulate (the live comparison is at P(better) 0.92 on 151 games), or
(b) a totals-specific gate is adopted — a decision for the owner, not something to change after seeing results.

## 8. Limitations

1. **No historical odds** before 2026-11-14: ROI, CLV and market comparisons rest on 66–98 priced live games;
   a ±15 % ROI swing is within noise.
2. **No historical injury reports or minutes projections.** The previous-game proxy misses new injuries and
   counts players who have returned; real pre-game information sits between it and hindsight.
3. The live evaluation covers ~6 weeks of an unusually upset-heavy stretch (market Brier 0.230 vs ~0.21
   typical).
4. Spread and total probabilities are validated against proxy lines and realised outcomes, not real historical
   lines.
5. 2026-27 scoring dropped ~6 points; v2's live total bias (+2.4) shows the level rating lags abrupt shifts.
6. The production database is also written by code outside this repository (`league_*`, `totals_*` tables);
   untouched.

## 9. Reproduce

```bash
python -m nba_edge.ml.cli markets walkforward          # v2 + legacy configs, ~30-40 min on 2 cores
python -m nba_edge.ml.cli markets gate --champion legacy_served --predictions <..._fair_predictions.csv>
python -m nba_edge.ml.cli markets performance --period weekly
```

Artifacts: `artifacts/backtests/walkforward_20261206-081407.json` (v2 / legacy_lineup / legacy_nolineup
diagnostics), `walkforward_20261206-081407_fair_predictions.csv` (all models, 4,920 games, incl.
legacy_served and legacy_pregame), `walkforward_20261206-081407_with_v2lineup_predictions.csv` (v2 with
hindsight lineup), `artifacts/market_models/m001_20261206-083520/` (unpromoted v2 production fit). The fair
legacy runs used `walkforward.served_frame` / `legacy_predictions` with the v004 configuration.

## 10. Follow-up: totals-only promotion

The separate totals evaluation and gate are in `docs/audit/03_TOTALS_PROMOTION.md`. Result: the totals-only gate
passes. No promotion was made; it awaits authorization. v004 remains the overall champion.
