# NBA EDGE AI — Totals-only promotion readiness review (m001_20261206-083520)

Date: 2026-12-06 · Companion to `03_TOTALS_PROMOTION.md` · **Nothing promoted, committed, pushed or deployed.**

## Recommendation: CONDITIONAL GO

Promoting m001 for **totals only** is supported by the evidence and is mechanically safe.

- **Safe for the other markets:** moneyline and spread cannot change (§5).
- **Reversible:** one rollback command undoes it (§6).
- **Two conditions:**
  1. Accept that the evidence shows a better totals *forecast*, not a betting edge (§8).
  2. Understand that, as the code stands, promotion is visible only in the engine-v2 totals rows and ledger,
     and only where the market registry exists. The deployed cloud job does not sync it (§7). The main pages
     keep showing v004's total until the minimal UI change in §7 is made.

## 1. Test suite (verified)

| Run | Result |
|---|---|
| Full suite, before this review's fixes | 434 collected: **433 passed, 1 skipped, 0 failed** (exit 0) |
| Full suite, after the rollback fix (§6) | **436 collected: 435 passed, 1 skipped, 0 failed, 0 errors** (exit 0, JUnit, 498 s) |

- **The skipped test:** `tests/test_daily_orchestrator.py`, which needs Windows PowerShell (not available on
  this Linux host).
- **New regression tests:** 15 in total. There are 14 in `tests/test_totals_promotion.py`, one of which
  (previous-champion rollback) was added in this review. The 15th is
  `test_repeated_rollback_walks_back_instead_of_ping_ponging` in `tests/test_promotion.py`.
- **Earlier figures:** "416" and "429" were earlier counts; neither matches what was collected now. The
  figures above are the verified ones.

## 2. Independent reproduction (matches exactly)

A separate script computes everything with its own code: raw SQLite reads in read-only mode, its own joins,
metrics and a different bootstrap seed. It does not use `promotion` or `totals_eval`.

**Inputs:**
- `walkforward_20261206-081407_fair_predictions.csv`
- the raw `predictions`, `fixtures` and `team_games` tables
- the m001 `bundle.joblib`, loaded directly

**Checks and results:**

| Check | Result |
|---|---|
| Walk-forward actual totals vs raw `team_games` | 4,920 / 4,920 equal |
| Walk-forward MAE vs served v004 | 14.709 vs 14.894, −0.185, CI [−0.264, −0.107] (report: [−0.266, −0.110]; only the seed differs) |
| Walk-forward RMSE / bias | 18.535 vs 18.718 / −0.17 vs +0.99 |
| Walk-forward Over/Under at proxy line (3,690 games) | Brier 0.2494 vs 0.2542 · log loss 0.6920 vs 0.7023 · ECE 0.016 vs 0.061 |
| Raw v004 live records | 153, all `v004_20261113-233844`, **all created before tip-off** |
| Live MAE (152 games, 2026-11-13 → 2026-12-05) | 14.980 vs 15.274, −0.294, CI [−0.680, +0.101], P(worse) = 0.074 |
| Saved live evidence vs recomputed | max abs difference **0.0** for m001 and for v004 |
| m001 training seasons vs live seasons | no overlap (asserted) |

Script: `docs/audit/scripts/totals_repro_independent.py`.

## 3. Thresholds were set after the headline result was known

The totals acceptance thresholds (`TotalsAcceptanceCriteria`) are **not preregistered**. They were written
after the walk-forward headline was known (total MAE −0.185, CI [−0.27, −0.11], reported in
`02_RESULTS.md`). They copy the structure of the existing overall gate: 2,000 games, P ≥ 0.90, per-season and
calibration guards. The secondary metrics (RMSE, Over/Under, calibration, coverage, live artifact) were
computed after the thresholds were written. Treat the PASS as "consistent with a reasonable gate", not as a
blind test.

## 4. Sensitivity to stricter thresholds, and the 2022-23 exception

| Variant | Result |
|---|---|
| As defined | PASS |
| P(better) ≥ 0.99 | PASS (P = 1.00) |
| Over/Under log loss must strictly improve | PASS |
| Live must be *better* at P ≥ 0.90 | PASS (P(worse) = 0.07) |
| Coverage tolerance ±0.01 | PASS (79.6 %) |
| Season regression ≤ 0.05 points | PASS |
| **No season may be worse at all** | **FAIL** |

**The 2022-23 exception.** In 2022-23 m001's configuration is *not* better: MAE +0.020 points, CI
[−0.147, +0.197], P(better) ≈ 0.4. Per season the results are:

| Season | Δ MAE | Verdict |
|---|---|---|
| 2022-23 | +0.020 | tie |
| 2023-24 | −0.311 | better, significant |
| 2024-25 | −0.069 | tie, leaning better |
| 2025-26 | −0.380 | better, significant |

The gain is concentrated in two seasons. It comes mostly from removing v004's upward bias, which reached
+2.15 points in 2025-26.

## 5. Moneyline and spread cannot be modified

**End-to-end dry run** on throwaway copies of the database and the market registry. Overrides:
`NBA_EDGE_DB_PATH` and `NBA_EDGE_MARKET_MODELS_DIR`. Steps: the real
`markets promote --market total --version m001_20261206-083520` (exit 0), then a real fixture served through
the engine, then `markets rollback --market total` (exit 0).

| Fingerprint | Before → after promotion |
|---|---|
| Legacy registry `artifacts/models/registry.json` (v004 champion) | identical |
| `predictions` table (all v004 records, hashed) | identical |
| Legacy ledger rows, all markets | identical |
| Legacy ledger moneyline and spread rows | identical |
| v004 moneyline probability and margin for the next 3 fixtures | identical, to 1e-9 |
| Overall market champion | `null` → `null` |
| Market serving | moneyline → none (legacy), spread → none (legacy), **total → m001** |
| Rows written when serving a fixture | exactly one: `total`, `m001_20261206-083520` (NO BET, no price yet) |

Script: `docs/audit/scripts/totals_dry_run.py <folder with copies>`.

**Unit tests** (`tests/test_totals_promotion.py`):
- With a different overall champion in place, a totals promotion leaves moneyline and spread outputs
  bit-identical and changes only the total.
- Recorded rows carry the version per market.
- The `predictions` row count is unchanged.

## 6. Totals rollback restores the previous totals champion

- **Bug found and fixed in this review.** A second consecutive rollback ping-ponged back to the newer model.
  The lookup matched its own earlier rollback entry. The overall `rollback()` had the same flaw.
- **Fix:** both now replay their history as a stack. A promotion pushes and a rollback pops (entries are
  tagged `rollback: true`).
- **Verified:**
  - Tests: A → B → rollback gives A → rollback gives none, and the overall a → b → c → rollback gives b →
    rollback gives a.
  - Dry run: promote then rollback leaves `market_champions: {}` and the serving map empty, with both entries
    kept in history.
  - The real registry has empty history, so the bug never affected stored data.

## 7. Where game totals are displayed

| Surface | Total shown | Source |
|---|---|---|
| Daily Games (`app_pages/daily_games.py:154`) | v004 total and 80 % interval, labelled with the model version | `predictions` table |
| Prediction Tracker (`app_pages/prediction_tracker.py`) | v004 `pred_total`, `total_lo` / `total_hi` | `predictions` |
| Ensemble Predictions (`app_pages/ensemble_predictions.py:69-86`) | v004 projected total, computed on demand | `ml/predict.predict_matchup` (legacy registry) |
| Model Comparison (`app_pages/model_comparison.py`) | legacy versions' total MAE, bias and residual bands | legacy registry / test predictions |
| Performance Monitoring (`app_pages/performance_monitoring.py:42`) | v004 live total MAE | `predictions` |
| Backtesting Lab (`app_pages/backtesting_lab.py:96`) | historical total MAE by fold | legacy backtests |
| **Performance Ledger** (`app_pages/performance_ledger.py`) | "Legacy" engine: v004 total sides. **"v2" engine: m001 total selections.** | `performance.build_ledger` |
| CLI `predict-day` / `markets performance` / `markets predict` | v004 score; ledger; v2 tiers | as above |
| Daily pipeline run log (`daily_orchestrator`, `details.markets_v2`) | v2 tiers per market | `market_predictions` |
| Cloud sync (`nba_edge/cloud/storage.py`) | syncs `artifacts/models` and the database only, **not `artifacts/market_models`** | – |
| Notifications | none on `main` write totals | – |

**Where v004 and m001 could appear together:**
1. **Performance Ledger and `markets performance`:** the same game's total can appear with opposite sides
   (21 % of priced games disagreed), once per engine. They are separated by the Engine selector, but the "v2"
   label suggests three markets while only totals would be served.
2. **Mixed displays:** Daily Games, Tracker and Ensemble would keep showing v004's total while the v2 total
   selection for the same game comes from m001. There is no page that says which model is the totals
   champion.
3. **Cloud:** the deployed scheduler and app would not see the promotion at all, because the market registry
   isn't synced. Local and cloud would then disagree about which totals model is active.

### Minimal UI recommendation (not implemented)

1. **One resolver.** Add `active_total(game_id) -> {value, sigma, lo, hi, version, source}` (about 20
   lines, e.g. in `nba_edge/market_predict.py`). If `market_champion("total")` is set and a
   `market_predictions` row exists for that game and version, return it. Otherwise return v004's
   `predictions` total. The rule is the same as the serving rule, so display and decisions cannot diverge.
2. **Use it on the three game pages.** Daily Games, Prediction Tracker and Ensemble Predictions show
   `Total X (lo–hi) · m001 (totals champion)` or `· v004`. Moneyline and margin stay on v004 unchanged.
   Historical rows keep the version that made them; nothing is rewritten.
3. **Label the ledger by market.** Rename the engine options to "Legacy v004" and "Market champions", and add
   a caption built from `market_assignments()` (e.g. "total: m001 · moneyline / spread: legacy v004").
4. **Leave the history pages alone.** Model Comparison and Backtesting Lab stay as they are; they describe
   model versions, not the active champion.
5. **Cloud.** Before relying on it in the deployed app, add `artifacts/market_models` to the storage sync.
   This is separate from the UI change and needs deployment authorization.

## 8. Remaining risks

1. Thresholds were set after the headline result was known (§3). One stricter variant fails, because of
   2022-23 (§4).
2. On its own, the live artifact evidence is not significant (CI includes 0), and it is pseudo-live
   (generated after the fact from pre-game data).
3. Both models over-predict early-2026-27 totals (m001 +2.35, v004 +3.22 points).
4. No historical bookmaker totals exist. Real-line evidence is 66 games with 13 closing lines. The bookmaker
   line is more accurate than both models, and no ROI or CLV edge is shown.
5. Display inconsistency until §7 is implemented. Cloud does not see the promotion until the market registry
   is synced.
6. After promotion, any local daily run writes immutable `total` rows to `market_predictions` in whichever
   database it targets. In this workspace that is the local copy.

## 9. Production data

- **Local database:** `data/db/nba_edge.db` is a downloaded snapshot (`.storage_state.json`: db snapshot of
  2026-12-06T03:47Z). Its SHA-256 is `c5ecab41…a04a7d` and its mtime is 07:08:18. Both are unchanged since
  download, and the WAL is empty. All dry-run writes went to scratchpad copies.
- **Production database:** the cloud release asset. It was never uploaded to; nothing was pushed or deployed.
- **Registries:** `artifacts/market_models/registry.json` (SHA-256 `c711c290…`; `champion: null`, no per-market
  pointers) and `artifacts/models/registry.json` (`916051da…`, v004) are unchanged.

## 10. Commands (do not run without authorization)

```bash
# read-only re-check (exit 0 = PASS)
PYTHONPATH=. python -m nba_edge.ml.cli markets gate     --market total --version m001_20261206-083520
# promote: reruns the gate and the config check, refuses on failure, moves ONLY the totals pointer
PYTHONPATH=. python -m nba_edge.ml.cli markets promote  --market total --version m001_20261206-083520
# verify
PYTHONPATH=. python -m nba_edge.ml.cli markets status
# rollback: restores the previous totals champion (here: none, so totals return to legacy v004)
PYTHONPATH=. python -m nba_edge.ml.cli markets rollback --market total
```
