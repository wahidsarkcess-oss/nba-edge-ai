# NBA EDGE AI — Controlled cloud deployment of the totals champion (2026-12-06)

**Status: code and market registry deployed; production run NOT yet confirmed.** No pipeline run has used the
new commit yet, so the production database has no m001 rows and the live app has not been observed (§7).

| Market | Cloud champion (verified from the release) |
|---|---|
| TOTALS | m001_20261206-083520 (market registry, per-market pointer) |
| MONEYLINE | v004_20261113-233844 (legacy `models.tar.gz`, unchanged) |
| SPREAD | v004_20261113-233844 (legacy `models.tar.gz`, unchanged) |
| Overall market champion | `null` (unchanged) |

## 1. Pre-deployment safety

- **Remote had moved:** `origin/main` was 75 commits ahead of the local base. Eight files overlapped. Four had
  conflicts, all resolved: Daily Games, Ensemble Predictions, `db/schema.py` and `streamlit_app.py`.
- **Order of work:** the local work was first committed on its own base (`14973be`), then `origin/main` was
  merged in (`ad78bd7`).
- **Backups:**
  - all uncommitted work, before committing
  - the cloud state: production DB, legacy models bundle, logs and accumulators, in
    `backups/predeploy_totals_m001_20261206T102338Z/` (gitignored), with a manifest of fingerprints
  - the DB backup passes its integrity check: 32 tables, 153 predictions, no `market_predictions`
- **Not committed:** no secrets, databases, model files, `artifacts/` or `backups/`, all excluded by
  `.gitignore` and checked in the staged list.

## 2. Cloud storage

`nba_edge/cloud/storage.py` has a new optional bundle, `market_models.tar.gz`. It holds:
- the market registry
- metadata for every version
- the model file only for the versions the registry serves

How it is used:
- **Push:** by hand only (`push market_models`). The push refuses a registry whose served model file is missing.
- **Pull:** scheduled jobs and the app pull it. If it is missing, every market falls back to the legacy model.
- **Existing bundles:** `models.tar.gz` and the DB bundle behave exactly as before, and were not re-uploaded.

## 3. Database

- **New table:** `market_predictions`, created by `init_db` as a `CREATE TABLE IF NOT EXISTS`. It has a unique
  `(game_id, market, model_version)` index and triggers that block UPDATE and DELETE. No existing table is
  altered.
- **Dry run on a copy of the production backup:**
  - 6 upcoming games each got exactly one `total` / m001 row.
  - A second run wrote nothing ("already predicted").
  - UPDATE and DELETE were blocked.
  - No pre-existing table changed.

## 4. Commit and push

- **Commits:**
  - `14973be`: engine v2, per-market champions, totals promotion, resolver, pages
  - `ad78bd7`: merge of `origin/main`, model labels on the newer total displays (Home spotlight, phone
    messages, pregame re-check, Totals & Spreads), market registry sync, tests
- **Pushed:** branch `totals-m001-deploy`, and `main` fast-forwarded `91c6ba6 → ad78bd7`.

## 5. Tests

- **Merged tree:** 569 collected, **568 passed, 1 skipped** (Windows PowerShell), 0 failed.
  - The full run showed one failure, `tests/test_ui_theme.py::test_prediction_and_bet_cards`. It also fails on
    unmodified `origin/main`: a stale assertion of "ATL" after upstream switched to full team names. The
    assertion was updated and the file re-run green.

## 6. Rollback

- **Tested on a copy of the registry pulled from the cloud:** totals returned to v004, the banner showed
  "TOTALS: v004 · MONEYLINE: v004 · SPREAD: v004", and the legacy registry fingerprint was unchanged.
- **Not executed on the real registry.**
- **Procedure (in `docs/CLOUD_DEPLOYMENT.md`):**
  1. `python -m nba_edge.cloud.storage pull market_models`
  2. `python -m nba_edge.ml.cli markets rollback --market total`
  3. `python -m nba_edge.cloud.storage push market_models`
- **Full restore:** code `git revert ad78bd7 14973be`; database: the pre-deployment backup, or
  `storage restore-backup <day>`.

## 7. Not yet verified (needs a pipeline run / app check)

- **No run on the new commit yet:** the last run was 07:15Z on `91c6ba6`. GitHub scheduled runs have not
  fired since, and this workspace's token cannot dispatch a workflow (403).
- **The first run on `ad78bd7` should show:**
  - `market_models` in the "pull:" log line
  - `market_predictions` created in the production DB
  - on the daily run, one `total` / m001 row per predicted game, in `details.markets_v2`
- **Streamlit app:** not observed from here (password gate). It should show
  "TOTALS: m001 · MONEYLINE: v004 · SPREAD: v004" once its sync has pulled `market_models.tar.gz`.
