# NBA EDGE AI — Totals-only promotion report (m001 vs production v004)

Date: 2026-12-06 · Status: **gate PASSES · NOT promoted (awaiting explicit authorization)**

The overall champion stays production v004. This report asks one narrow question: should the totals market
alone be served by market model `m001_20261206-083520`, while v004 keeps moneyline and spread? Nothing was
promoted, committed, pushed or deployed. No production data was modified. `artifacts/market_models/registry.json`
is unchanged (`champion: null`, no per-market pointers).

## 1. Verdict

| | Result |
|---|---|
| Totals-only gate (`markets gate --market total`) | **PASS**: 9 of 9 checks, config check clean |
| Overall gate (moneyline log loss) | still **FAIL** (unchanged; v004 stays overall champion) |
| Walk-forward total MAE, 4,920 identical unseen games | 14.89 → **14.71** (−0.185, 95 % CI [−0.266, −0.110], P(better) = 1.00) |
| Live 2026-27, the saved m001 artifact vs v004's recorded predictions | 15.27 → **14.98** (−0.29, 95 % CI [−0.69, +0.10], P(worse) = 0.07), 152 games |
| Real bookmaker totals (66 priced live games) | Too few games for any profit claim. The market line itself (MAE 13.85) beats both models. |

**Recommendation:** m001 is *eligible* for a totals-only promotion. It predicts game totals measurably better
than v004 as v004 is actually served: lower error, much less bias, better-calibrated Over/Under probabilities.
There is **no** demonstrated betting edge. On real lines the sample is far too small, and the bookmaker line is
still more accurate than either model. Promotion would improve the totals *forecast*. It should not be read as
"totals are now profitable".

## 2. What "the current production totals model" is

- On `main` the production total is **v004's `pred_total`**: the sum of its home-points and away-points
  ensembles (`nba_edge/ml/predict.py`). v004 produces no Over/Under probability. The performance ledger picks
  *over* when `pred_total > line` (`performance.legacy_rows`).
- A separate totals research model (`t002`, ridge + elastic net) exists only on the **unmerged** branch
  `origin/cloud-access-check`. The database copy holds 8 `totals_predictions` rows from it, all dated
  2026-11-16, made on another machine, none with a market line and none settled. It is not part of production
  on `main`, so it was not the champion here. With zero settled games it could not be evaluated anyway.

## 3. Evidence and leakage controls

Three evidence sets were used. Each answers a different question.

| Set | Games | What it tests |
|---|---|---|
| A. Walk-forward | 4,920 (2022-23 → 2025-26) | the m001 *configuration* vs v004's configuration as served, identical games |
| B. Live artifact | 152 settled 2026-27 games | the *saved m001 artifact* vs the totals v004 actually recorded before tip-off |
| C. Market | 66 of those games with a complete decision-time bookmaker total | Over/Under probabilities, ROI and CLV at real prices |

### Chronology (verified)
- **Walk-forward:** an expanding window. Each test season T trains on seasons ≤ T−2 and validates on T−1:
  2022-23 trains on 2014-15 → 2020-21, and so on up to 2025-26, which trains on → 2023-24. Rating parameters
  are refit inside each fold from training seasons only (`diagnostics[].rating_params`).
  `assert_chronological` runs on every split.
- **Champion as served (`legacy_served`):** the v004 configuration is refit per fold. Training and validation
  rows keep the hindsight lineup values v004 was trained with. Test rows get only pre-game information
  (previous-game absences), via `walkforward.served_frame`. That is how v004 is actually used before tip-off.
  The hindsight version (`legacy_lineup`) is reported as a stricter-than-real benchmark.
- **m001:** trained on 2014-15 → 2025-26, data through 2026-04-12. All 152 live games fall between 2026-11-13
  and 2026-12-05, season 2026-27. `live_totals_frame` drops any trained season and any date on or before
  `data_through`. The evaluation script asserts this.
- **v004 live records:** all 153 `predictions` rows were created **before** their tip-off. Only the first
  pre-tip-off record per game is used.
- **Features:** pre-game only. Sequential ratings and rolling stats come from earlier games, and absences
  from the team's *previous* game. Existing tests cover truncation invariance and own-result invariance
  (`tests/test_market_models.py`). New tests cover chronology of the live frame and the prior-season sigma.
- **Over/Under sigma (set A):** the same rule for both models: the SD of the model's own residuals in the
  *previous* test season. The first season (2022-23) has no predecessor, so the O/U metrics use 3,690 games.
- **Configuration identity:** m001's config matches the walk-forward evidence. An apparent difference
  (`lineup_features`) was traced to that option being added at 08:15:01, after the evidence file was written
  at 08:14:07. The default reproduces the earlier behaviour, and m001's 181 features contain no same-game
  lineup columns, only the previous-game absence proxy. `promotion.config_mismatch` now accepts a missing key
  only for options on an explicit, documented list (`_BACKFILLED_DEFAULTS`). Every other key must match
  exactly, and a `True` value still blocks.

## 4. Results

### A. Walk-forward, 4,920 identical unseen games

| Model | MAE | RMSE | Bias (pred − actual) |
|---|---|---|---|
| **m001 config (v2)** | **14.709** | **18.535** | **−0.17** |
| v004 as served (`legacy_served`) | 14.894 | 18.718 | +0.99 |
| v004 with hindsight lineup (`legacy_lineup`, not achievable live) | 14.849 | 18.651 | +0.99 |

- **MAE difference vs served v004:** −0.185 points, CI [−0.266, −0.110], P(better) = 1.00.
- **MSE difference:** −6.82, CI [−9.86, −3.79].
- **Vs the hindsight benchmark:** m001 is still better, at −0.139 MAE, CI [−0.221, −0.058].

**Per season** (MAE difference vs served v004, negative = m001 better):

| Season | Δ MAE | 95 % CI | v2 bias | v004 bias |
|---|---|---|---|---|
| 2022-23 | +0.020 | [−0.147, +0.197] | −1.05 | +0.61 |
| 2023-24 | −0.311 | [−0.491, −0.153] | −0.14 | +0.98 |
| 2024-25 | −0.069 | [−0.212, +0.068] | −0.07 | +0.23 |
| 2025-26 | −0.380 | [−0.542, −0.229] | +0.57 | +2.15 |

m001 is clearly better in two seasons, roughly tied in one and essentially tied in 2022-23. Most of the gain
comes from v004's systematic over-prediction (+2.15 points in 2025-26), which m001's sequential ratings
largely remove.

**Over/Under probabilities at the proxy line** (3,690 games). The proxy line is the rating expectation
rounded to .5. It is **not** a bookmaker line, because no historical closing totals exist in the database.

| | m001 config | v004 as served |
|---|---|---|
| Brier | **0.2494** | 0.2542 |
| Log loss | **0.6920** (Δ −0.0103, CI [−0.0147, −0.0060]) | 0.7023 |
| ECE (10 bins) | **0.016** | 0.061 |
| Side accuracy | 53.1 % | 51.6 % |
| 80 % interval coverage | 79.6 % | 79.4 % |

v004's O/U probabilities (normal around its point forecast) are poorly calibrated (ECE 0.061) because of its
bias. m001's are close to calibrated. With m001's own built-in sigma on all 4,920 games the figures are
Brier 0.2498, log loss 0.6928, ECE 0.020 and coverage 79.7 %.

### B. Live 2026-27, the saved artifact (152 games)

| | MAE | RMSE | Bias |
|---|---|---|---|
| **m001** (pseudo-live, pre-game features) | **14.98** | **18.74** | +2.35 |
| v004 (recorded before tip-off) | 15.27 | 19.07 | +3.22 |

The MAE difference is −0.29, CI [−0.69, +0.10], P(m001 worse) = 0.07. It points the same way as set A, but
on its own it is not significant. **Both models over-predict early-2026-27 totals by 2–3 points**, so this
should be watched.

### C. Real bookmaker totals (66 games)

Totals odds have been stored only since 2026-11-19. Of the 152 live games, 66 have a complete DraftKings
total captured **at or before** v004's prediction time. Each game is scored at the same decision-time quote:
the median price at the modal line, never the best price.

**Over/Under probability**, scored on 66 decided games with no pushes:

| | Brier | Log loss | Side accuracy |
|---|---|---|---|
| Market no-vig | 0.2506 | 0.6943 | 48.5 % |
| m001 | 0.2481 | 0.6891 | 56.1 % |
| v004 (normal, σ = 19.3 from its stored residual quantiles) | 0.2502 | 0.6936 | 53.0 % |

**Point accuracy on the same 66 games (MAE):** market line 13.85, m001 14.02, v004 14.08. The market is
better than both models.

**Flat 1-unit ledger.** Both models use the same side rule (over if predicted total > line) at the same
prices. They picked the same side in 79 % of games.

| | Record | Units | ROI (95 % CI) | Price CLV (n) | Mean line move (n) | Beat the close |
|---|---|---|---|---|---|---|
| m001 | 37–29 | +4.56 | +6.9 % [−16 %, +30 %] | −4.4 % (7) | +0.15 pts (13) | 23 % |
| v004 | 35–31 | +0.88 | +1.3 % [−22 %, +24 %] | −4.3 % (7) | +0.15 pts (13) | 23 % |

These figures are **not evidence of profitability**. Every ROI interval includes zero. Only 13 games have a
stored closing total and only 7 have a price-comparable close, and CLV is negative for both models. m001's
live predictions were generated after the fact from pre-game data; they were not issued before tip-off.
That is why ROI and CLV are reported but are not part of the gate.

## 5. Totals-only acceptance gate

`promotion.TotalsAcceptanceCriteria` and `evaluate_totals_challenger` follow the existing overall gate's
structure: 2,000 games, P ≥ 0.90 by paired bootstrap, per-season and calibration guards. Total-point error is
the primary metric. The gate reads only total columns and never inspects moneyline or spread.

| Check | Threshold | Value | Result |
|---|---|---|---|
| enough_games | ≥ 2,000 identical games | 4,920 | ✅ |
| total_mae_better | ΔMAE < 0 and P(better) ≥ 0.90 | −0.185, P = 1.00 | ✅ |
| no_season_regression | no season worse by > 0.10 pts | worst +0.020 (2022-23) | ✅ |
| rmse_not_worse | RMSE ≤ champion | 18.54 vs 18.72 | ✅ |
| bias_ok | \|bias\| ≤ champion + 0.25 | 0.17 vs 0.99 | ✅ |
| ou_log_loss_ok | O/U log loss ≤ champion + 0.002 | 0.6920 vs 0.7023 | ✅ |
| ou_calibration_ok | ECE ≤ max(champion + 0.005, 0.03) | 0.016 | ✅ |
| interval_coverage_ok | \|80 % coverage − 0.80\| ≤ 0.03 | 79.6 % | ✅ |
| live_not_worse | saved artifact, ≥ 100 live games, P(worse) < 0.90 | 152 games, P(worse) = 0.07 | ✅ |
| config check (CLI) | artifact config = evidence config | no differences | ✅ |

**Disclosure.** These thresholds were written in this phase, after the headline MAE result (−0.185) was
already known from the earlier report. The secondary metrics (RMSE, O/U, calibration, coverage, live
artifact) were computed afterwards. To check that the PASS does not depend on how the thresholds were drawn,
the gate was rerun under stricter variants:

| Variant | Result |
|---|---|
| P(better) ≥ 0.99 | PASS |
| O/U log loss must strictly improve | PASS |
| Live must be *better* at P ≥ 0.90 (P(worse) ≤ 0.10) | PASS (0.07) |
| Coverage tolerance ±0.01 | PASS |
| Season regression ≤ 0.05 | PASS |
| **No season may be worse at all** | **FAIL** (2022-23: +0.020, CI [−0.147, +0.197]) |

## 6. Isolation: promoting totals cannot change moneyline or spread

- **Registry:** a per-market pointer, `market_champions: {"total": <version>}`, sits next to the overall
  `champion`.
  - `set_market_champion("total", v)` moves only that pointer and writes a `market`-tagged history entry.
  - `rollback_market("total")` restores the previous totals pointer, or none.
  - The overall `rollback()` ignores market-tagged history.
- **Serving** (`market_predict.predict_markets`): each market uses its own champion, else the overall
  champion. A market with neither is not produced by this engine at all. With only a totals champion, the
  only rows written are `market='total'` rows in `market_predictions`, tagged with m001's version.
- **Legacy path untouched:** v004's daily predictions, its `predictions` table and its moneyline/spread
  ledger rows come from a separate code path that the market registry never reads or writes. Tests assert
  that the `predictions` row count is unchanged.
- **Tests** (`tests/test_totals_promotion.py`, 13 tests):
  - With an overall champion A, promoting B for totals leaves A's moneyline and spread outputs bit-identical,
    changes the total, and is fully undone by rollback.
  - Recorded rows carry the version that produced each market.

**Operational note.** After a totals promotion, two totals will exist: m001's in `market_predictions`, used
by the engine-v2 selection filter and its ledger, and v004's in `predictions`, shown by pages that read the
legacy table and by the legacy ledger. Nothing on the legacy side changes. If you want a single displayed
total, that is a separate UI change, which has not been made.

## 7. Limitations

1. **No historical bookmaker totals.** O/U calibration over 2022-26 uses a rating-derived proxy line, not a
   market line. Real-line evidence is only 66 games, with 13 closing lines.
2. **Live m001 is pseudo-live.** It was produced now from pre-game features, not recorded before tip-off. It
   is leakage-safe by construction and by test, but it is not an immutable live record.
3. **The walk-forward evaluates the configuration, not the exact artifact.** The artifact itself is
   evaluated only on 152 live games, where it is directionally better but not significantly so.
4. **The 2022-23 season shows no gain** (+0.02). The improvement is concentrated in 2023-24 and 2025-26,
   driven largely by removing v004's upward bias.
5. **Both models over-predict early 2026-27 totals** by 2–3 points.
6. **v004's O/U probabilities are a construction** (normal, σ from its stored residual quantiles). v004 does
   not produce them in production.
7. **The bookmaker line is more accurate than either model** on the priced sample. No betting edge is shown.

## 8. Decision and next step

- **Totals-only gate:** PASS. **Promotion:** not performed. It needs your explicit authorization.
- **v004** remains the overall champion and keeps moneyline and spread. A totals promotion cannot change
  those markets (§6).

If authorized:

```bash
python -m nba_edge.ml.cli markets gate    --market total --version m001_20261206-083520   # read-only re-check
python -m nba_edge.ml.cli markets promote --market total --version m001_20261206-083520   # moves only the totals pointer
python -m nba_edge.ml.cli markets rollback --market total                                 # undo at any time
```

`promote --market total` re-runs the gate and the config check, and refuses if either fails. After
promotion, monitor live total bias and the real-line ledger. Reassess once there are at least 300 games with
decision-time and closing totals.

Reproduce the analysis with `PYTHONPATH=. python docs/audit/scripts/totals_eval.py`. It uses
`promotion.evaluate_totals_challenger`, `totals_eval.live_totals_frame` and
`totals_eval.market_totals_comparison` on `artifacts/backtests/walkforward_20261206-081407_fair_predictions.csv`
and the database copy. Outputs: `artifacts/backtests/totals_promotion_totals_eval.json` (all figures above),
`..._totals_live.csv` (152 live games), `..._totals_market_games.csv` and `..._totals_market_bets.csv` (66 priced
games and the ledger).
