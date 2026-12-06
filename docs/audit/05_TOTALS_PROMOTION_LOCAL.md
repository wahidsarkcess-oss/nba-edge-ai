# NBA EDGE AI — Local totals-only promotion and UI consistency (2026-12-06)

**Status: m001_20261206-083520 is the LOCAL totals champion.** Moneyline and spread remain with v004.
Nothing was committed, pushed, uploaded or deployed. The cloud deployment is unchanged (§6).

## 1. Promotion (Phase 1)

| Step | Result |
|---|---|
| Read-only gate `markets gate --market total --version m001_20261206-083520` | exit 0, **PASS 9/9** |
| Tested configuration vs model configuration | `config_mismatch: []` |
| Database and registries unchanged by the gate | sha256 check OK |
| `markets promote --market total --version m001_20261206-083520` | exit 0 at 2026-12-06T09:39:21Z |
| `markets status` | `champion: null`, `market_champions: {"total": "m001_20261206-083520"}`, 1 history entry |
| Rollback | verified on a copy of the real post-promotion registry: totals return to the legacy model. **Not executed on the real registry.** |

### Active champion per market

| Market | Active model | Registry |
|---|---|---|
| TOTALS | **m001_20261206-083520** | market registry, per-market pointer |
| MONEYLINE | **v004_20261113-233844** | legacy registry `active_production` (unchanged; sha256 `916051da…`) |
| SPREAD | **v004_20261113-233844** | legacy registry `active_production` (unchanged) |

The overall market champion is still `null`.

## 2. UI consistency (Phase 2)

New module: `nba_edge/active_models.py`. It is the only place that decides which total is displayed, and it
uses the live predictor's rule (`promotion.market_champion`): per-market champion, else overall market
champion, else legacy deployment.

| Function | Purpose |
|---|---|
| `active_champions()` / `champion_banner()` | `TOTALS: m001 · MONEYLINE: v004 · SPREAD: v004` |
| `active_total(game_id)` | the totals champion's recorded `market_predictions` total for the game, with an 80 % normal interval |
| `active_totals(rows)` | vectorised `active_total` for tables |
| `active_total_for_matchup(...)` | ad-hoc matchups, computed with the predictor's own `build_features` / `model_outputs`; nothing recorded |
| `annotate_ledger()` / `conflicting_totals()` | display-only `model` and `active_for_market` columns, and the games where the two models' totals sides conflict |

- **Fallback:** if the champion has no prediction for a game, `active_total` returns the legacy record,
  labelled with its version, and the note "totals champion m001 has no prediction for this game".
- **Read-only:** it never creates tables or writes (tested byte-for-byte).

### Pages and outputs

| Surface | Change |
|---|---|
| Daily Games | Header banner. Total shown via `active_total` with its model. Score and margin labelled with v004. A note appears when m001 has no prediction for the game. The predict button also records totals-champion predictions for games that lack one, and says so. |
| Prediction Tracker | Banner. "Total (row's model)" plus *Active total*, *Active lo/hi*, *Active total model* and *Active total note* columns. |
| Ensemble Predictions | The "Projected total" metric is the active totals model's number, with the model in its help text, plus a caption ("Projected total: TOTALS: m001 · score, margin and win probability: v004"). The v004 interval table is labelled as reference. |
| Performance Ledger | Banner. The engine options are renamed "Legacy model" and "Market champions". The By-market table is grouped by `market` and `model`. The selection detail has *model* and *Active* columns. Conflicting-totals games are noted. |
| `markets performance` | Prints the banner, groups by source, model, tier and market, and notes conflicting totals. |

**Real-data render** (local snapshot, real promoted registry): every total carried its model. For example,
Daily Games 2026-12-05 shows "Total **214** (188–238) (v004)" with the note that m001 has no prediction for
that game. Those games were predicted before the promotion, and no m001 total rows exist yet. No page shows
two totals for one game without naming each one's model.

## 3. Tests (Phase 3)

- **Full suite:** **446 collected: 445 passed, 1 skipped, 0 failed, 0 errors** (exit 0, JUnit, 665 s). The skipped test needs Windows PowerShell.
- **New in this phase:** `tests/test_active_models.py`, 10 tests:
  - market-specific champion selection equals the predictor's `market_assignments` in three registry states;
    the banner text
  - `active_total` in every state (no champion, champion without a row, champion row, another model's row
    ignored, rollback) and agreement with the vectorised `active_totals`
  - the resolver is read-only on a database without `market_predictions` (bytes identical, no table created)
  - ledger annotation and conflict detection, with the input frame untouched
  - **historical ledger records unchanged:** `build_ledger` is identical before and after a totals
    promotion; legacy rows cover all three markets with the legacy version, and v2 rows are totals with m001
    only
  - Daily Games, Prediction Tracker, Ensemble Predictions (the on-demand total equals the live predictor's
    recorded total to 1e-6), Performance Ledger and `markets performance` render the active model
  - a static guard that the four pages use the resolver
- **Already present:** totals gate, isolation and rollback tests (`tests/test_totals_promotion.py`, 14) and
  the repeated-rollback test (`tests/test_promotion.py`).

## 4. Database integrity

- **Production database** (cloud release asset): never contacted, uploaded or modified.
- **Local snapshot** `data/db/nba_edge.db` (downloaded 07:08; db snapshot 2026-12-06T03:47Z): **no data row
  was added, changed or removed.** All 32 pre-existing tables have identical row counts. Two schema-level
  writes happened through existing code paths:
  1. `init_db`, run by `build_ledger` during `markets performance`, created the empty `market_predictions`
     table with its 2 indexes and 2 immutability triggers.
  2. `init_db` re-writes `schema_meta.schema_version = '1'` on every call (`INSERT OR REPLACE`). The value is
     the same, but the row id is new, so the file hash changes each time a page builds the ledger. A byte
     diff across a page render showed exactly 2 bytes changed, both in that `schema_meta` row.

  This is pre-existing behaviour of the app (the cloud app does the same on its own database). The sha256
  moved `c5ecab41…` → `783cb2ff…` → `a2601f8b…` for these reasons only.
- **Dry runs** (promotion, prediction writes) used scratchpad copies only.

## 5. Files

**Modified in this phase:**
- `app_pages/daily_games.py`, `app_pages/prediction_tracker.py`, `app_pages/ensemble_predictions.py`,
  `app_pages/performance_ledger.py`
- `nba_edge/ml/cli.py` (`markets performance`)

**New in this phase:**
- `nba_edge/active_models.py`
- `tests/test_active_models.py`
- this report

**Artifact changed by the authorized promotion:** `artifacts/market_models/registry.json`. The pre-promotion
copy is kept in the session scratchpad and can be reproduced with `markets rollback --market total`.

**Earlier phases, still uncommitted:**
- `nba_edge/ml/promotion.py`, `nba_edge/market_predict.py`, `nba_edge/daily_orchestrator.py`,
  `nba_edge/ml/totals_eval.py`
- `tests/test_totals_promotion.py`, `tests/test_promotion.py`
- `README.md`, `docs/audit/03_*`, `docs/audit/04_*`, `docs/audit/scripts/*`
- `artifacts/backtests/totals_promotion_*`
- plus all earlier uncommitted work, preserved

## 6. Remaining deployment requirements (need explicit authorization)

1. **Sync the market registry to cloud.** `nba_edge/cloud/storage.py` syncs only `artifacts/models` and the
   database. Without adding `artifacts/market_models` (registry plus m001 bundle, about 1.4 MB), the
   deployed scheduler and app keep serving totals with v004 and show "TOTALS: v004".
2. **Commit and push the code** (engine v2, per-market routing, resolver, pages, tests). Nothing has been
   committed.
3. **Production database:** the first cloud run after deployment will create `market_predictions` through
   `init_db` and start recording immutable m001 total rows. This is expected and permanent.
4. **Monitoring after deployment:** live total bias (both models were +2–3 points early in 2026-27), the
   real-line totals ledger and CLV. Reassess at 300 or more games with decision-time and closing totals.
5. **Rollback** (local now, cloud after sync): `PYTHONPATH=. python -m nba_edge.ml.cli markets rollback --market total`.
