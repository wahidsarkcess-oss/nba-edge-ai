# NBA Totals Research Guide

This guide covers the NBA totals research module: projected game totals, stored bookmaker totals evidence, the read-only
comparison and confidence pages, and the safeguards around them.

**This is a research tool.** Nothing in it is a betting recommendation. The module does not claim that any model is
profitable, beats the market or works reliably in production. Every figure it shows describes stored evidence about
past or recorded predictions. None of it is a forecast of future results.

Status labels used below:

- **Complete**: implemented and covered by automated tests on synthetic or temporary databases.
- **Needs validation**: implemented, but it has no meaningful real-world evidence yet. Do not rely on it until enough
  settled predictions and genuine market data exist.

---

## 1. Architecture

| Layer | Module | Writes? | Status |
|---|---|---|---|
| Model training and evaluation | `nba_edge/totals/` (`train-baseline`, `compare`, `holdout`) | Model artifacts only | Complete |
| Prediction recording and settlement | `nba_edge/totals/tracking.py` | Yes: `totals_predictions` (needs approval) | Complete; real record is very small |
| Results freshness guard | `nba_edge/totals/freshness.py` | No | Complete |
| Market snapshot reader (E1) | `nba_edge/totals/markets.py` | No | Complete |
| Odds capture and import (E2/E5) | `odds_import`, `odds_api_capture.py`, `odds_quota.py`, `markets/providers/` | Yes: odds tables (needs approval) | Complete; one genuine capture archived, not imported to live |
| Immutable market comparisons (E4) | `nba_edge/totals/market_comparison.py` | Yes: `totals_market_comparisons` (needs approval) | Complete; no real rows yet |
| Totals Explorer | `nba_edge/totals/explorer.py`, `app_pages/totals_explorer.py` | No | Complete |
| Model vs Market Totals | `nba_edge/totals/model_market.py`, `app_pages/model_vs_market_totals.py` | No | Complete; no real comparisons yet |
| Prediction confidence | `nba_edge/totals/confidence.py`, `nba_edge/ui/confidence_panel.py`, `app_pages/prediction_confidence.py` | No | Complete; HIGH cannot be reached with today's data |

The dashboard pages sit under **Markets** in `streamlit_app.py`: NBA Totals Explorer, Model vs Market Totals and
Prediction Confidence. All three are read-only. They have no buttons that run predictions, imports, settlements or
API calls.

---

## 2. The research model t002 and its limitations

Version `t002_20261116-111426`, which is frozen and must not be retrained or modified:

- Ridge regression for the game total (alpha 300) and Elastic Net for the margin (alpha 0.03), using 209 pre-game
  features.
- Fitted on seasons 2014-15 to 2024-25. Season 2025-26 was scored once as a hold-out.
- Hold-out results: MAE 15.21 points, RMSE 19.09 points, bias +1.10 points. The week-clustered standard error of the
  bias is 0.73, so the bias is not statistically significant.
- The 80% interval method was tested one season ahead: 2024-25 residuals applied to 2025-26 gave 78.9% coverage. The
  intervals stored with predictions use 2025-26 residuals and have no out-of-sample coverage of their own yet.

Limitations:

- An MAE of about 15 points means individual projections are often far from the actual total. The interval is wide
  and model-level: every prediction of a version gets the same width.
- One hold-out season is a single sample. Performance in 2026-27 may differ because of rule, pace or roster changes.
- The model has never been evaluated against bookmaker lines. That would need genuine decision-time market evidence
  stored with predictions, and none exists yet.
- Integrity is checked by SHA256 of `model.joblib`, `holdout_predictions.csv` and `metadata.json`. If any of these
  changes, confidence falls to INSUFFICIENT DATA.

---

## 3. Prediction recording workflow

Recording writes to the database, so each live run needs separate, explicit approval.

1. Back up the target database first, using the SQLite backup API.
2. Dry run: `python -m nba_edge.totals.cli predict-day --date YYYY-MM-DD --dry-run`. This writes nothing.
3. After approval, run the same command without `--dry-run`. This records one row per scheduled fixture with the
   model version, projected total, interval, `data_through`, the freshness summary and any decision-time market
   evidence (`details_json`).
4. Check the inserted rows against the dry run.

Recorded predictions are immutable research records and must never be edited. Eight live t002 predictions were
recorded on 2026-11-16 (game IDs 0022600245 to 0022600252) with no market evidence. They must stay unchanged.

**Freshness protection** (complete): before the model loads, `require_fresh_results` checks that every regular-season
fixture dated before the prediction date has two complete `team_games` rows. Postponed and cancelled games are
excluded. The check fails closed. If results are stale or the check itself fails, nothing is recorded and the CLI
exits with code 3. The summary is stored in `details_json['results_freshness']`.

---

## 4. Market evidence

### Provenance

- A bookmaker identity is `provider:region:Name`, for example `the_odds_api:eu:SportyBet`. Evidence from different
  identities is never merged.
- A bookmaker name is a claim, not proof. Unverified bookmakers are excluded from best-price comparisons.
- Model projections, archived files and manual estimates are never treated as market evidence.

### Decision-time and closing rules (complete)

- **Decision time**: the latest valid snapshot observed at or before the prediction, and no more than 60 minutes old.
- **Stored-before cutoff**: snapshots stored after the prediction was made are ignored, even if their observation
  time is earlier. Model vs Market reports how many such snapshots were left out.
- **Closing**: the latest snapshot observed before tip-off and within 60 minutes of it.

### Capture and import safeguards (complete)

- `odds-api-capture-once` makes exactly one HTTPS request, and only with `--approve-one-request`. The key goes in a
  header and is never logged. There are no redirects or retries. The run checks the quota ledger before the request,
  archives the raw response with SHA256 metadata, and needs an explicit capture folder and ledger.
- `odds-api-validate` and `odds-validate` are read-only. They write only a validation report file.
- `odds-api-import` and `odds-import` write. They need the validation report and the first 12 hex characters of the
  file's SHA256, so only the exact validated file can be imported.
- Archived captures must never be edited or deleted.
- One genuine capture exists. It was imported only into a scratch database for testing. Importing it into live was
  assessed and not recommended: its snapshots postdate the recorded predictions, so they cannot serve as decision-time
  evidence.

See `docs/odds_api_capture.md` for the capture procedure.

---

## 5. Dashboard pages

### NBA Totals Explorer (complete)

Stored Over/Under markets by game, bookmaker and exact line. It pairs Over and Under prices per line, shows best
prices per line, line movement and snapshot freshness. Quarter totals are listed as not available rather than
mixed with full-game lines. If no totals markets are stored, it says so.

### Model vs Market Totals (needs validation)

For each stored projection and each bookmaker's decision-time line: difference = model total − bookmaker line,
labelled above, below or aligned. "Aligned" means |difference| ≤ 2.0 points by default
(`NBA_EDGE_TOTALS_ALIGNMENT_POINTS`). The page also shows best prices per exact line, projections that could not be
compared (with reasons) and historical accuracy on settled games.

A difference only describes disagreement. It says nothing about which number will be closer to the result. There are
currently no real comparisons, because no stored prediction has decision-time market evidence.

### Prediction Confidence (complete; evidence currently limited)

This page appears on its own and also as a section of Model vs Market Totals. For details see section 6.

---

## 6. Confidence methodology

Confidence describes **how much measured evidence supports a projection**. It is not a probability of any outcome, and
not a prediction of future accuracy.

Inputs:

1. **Exact-version evaluation**. Hold-out evidence for the exact model version is located from its metadata and
   verified by SHA256. The page shows MAE, RMSE and bias with week-clustered (CR1) standard errors. An
   intersection–union test requires the model to beat **every** simple baseline in `SIMPLE_BASELINES` with clustered
   95% intervals. Fitted models (`NOT_SIMPLE`) are not part of the comparison, so no claim of superiority over all
   models is made.
2. **Derived thresholds**. Minimum sample sizes come from each model's own error spread and configurable precision
   targets. For t002 they are 884 evaluation games, 221 prospective games and a coverage tolerance of ±0.022.
   Settings: `NBA_EDGE_CONF_Z`, `NBA_EDGE_CONF_EVAL_PRECISION`, `NBA_EDGE_CONF_PROSPECTIVE_PRECISION`,
   `NBA_EDGE_CONF_MIN_CHECK`, `NBA_EDGE_CONF_CLUSTER`.
3. **Data freshness**: the freshness result recorded with the prediction.
4. **Prospective record**: settled predictions of the same version whose settlement happened *before* this prediction
   was created. It never uses tip-off time or the prediction's own game.
5. **Market evidence**: only decision-time evidence stored with the prediction. Odds imported later never count.

Classes, checked in this order:

- **INSUFFICIENT DATA**: no exact-version evaluation, too small a sample, changed evidence files or no recorded
  freshness.
- **LOW**: any measured weakness, for example failing a baseline, significant bias, coverage outside tolerance,
  degradation in the prospective record or stale data.
- **HIGH**: no weakness *and* stored market evidence *and* an adequate, consistent prospective record. This means no
  large degradation has been detected. It does not guarantee future performance.
- **MEDIUM**: everything else. The evidence basis says what is missing, for example "historical evidence only".

Missing evidence never raises confidence.

Current state: the eight live t002 predictions are MEDIUM ("historical evidence only"). Older winner-engine rows are
INSUFFICIENT DATA. HIGH cannot be reached until there are at least 221 settled prospective predictions and stored
decision-time market evidence.

### Statistical limitations

- One hold-out season. Clustering by week reduces, but does not remove, the effect of correlated games.
- Thresholds depend on precision targets, which are a judgement call. They are configurable, and the derived values
  are shown on the page.
- The prospective record is empty today. Its tests become meaningful only after hundreds of settled predictions.
- Interval coverage is the coverage of the method, tested one season ahead. It is not a per-game probability.

---

## 7. Prospective evaluation (needs validation)

The real test of the module is prospective: predictions recorded before games, settled afterwards, and compared with
the hold-out. Until a few hundred settled t002 predictions exist, treat every accuracy and confidence figure as
provisional. Compare like with like, meaning the same version and settled games only. When market evidence exists,
compare against decision-time lines.

---

## 8. Settlement (needs separate approval)

`python -m nba_edge.totals.cli settle` writes actual totals and errors for recorded predictions from verified final
scores. It is a database write:

1. Back up first.
2. Get explicit approval for each run.
3. Settle only games with verified finals.
4. Verify afterwards with the read-only `report` command.

Settlement never changes the prediction itself.

---

## 9. Environment separation

| Environment | Location | Use |
|---|---|---|
| Production (live) | main worktree `<main-worktree>` (branch `main`), `data/db/nba_edge.db`, Windows scheduler | Scheduled jobs. Writes only with explicit approval and a backup. |
| Development | worktree `<dev-worktree>` (branch `feature/totals-maintenance`), `data/db/nba_edge_devcopy.db` | Code changes and the dev dashboard (port 8502). Never point it at the live database. |
| Scratch | `<dev-worktree>/scratch/totals_explorer_test/scratch_totals.db` (untracked) | Scratch import of the genuine capture, used for Explorer validation (port 8503). Do not delete. |
| Tests | temporary databases via `tests/conftest.py` | All automated tests. They never touch real databases. |

`<main-worktree>` and `<dev-worktree>` stand for the local checkout folders. The commands below assume the dev
worktree sits next to the main one (folder `nba-edge-ai`) and uses its virtual environment. Select the database with
the session-only environment variable `NBA_EDGE_DB_PATH`.

The replica test in `tests/test_totals_confidence.py` reads the t002 hold-out file from `NBA_EDGE_T002_HOLDOUT`
(default: `artifacts/` in the current checkout). It is skipped when the file is absent.

---

## 10. Safe commands

Read-only commands (PowerShell, from the dev worktree, against a dev or scratch database):

```powershell
$env:NBA_EDGE_DB_PATH = "<dev-worktree>\data\db\nba_edge_devcopy.db"
..\nba-edge-ai\.venv\Scripts\python.exe -m nba_edge.totals.cli show t002_20261116-111426
..\nba-edge-ai\.venv\Scripts\python.exe -m nba_edge.totals.cli report
..\nba-edge-ai\.venv\Scripts\python.exe -m nba_edge.totals.cli market-report
..\nba-edge-ai\.venv\Scripts\python.exe -m nba_edge.totals.cli odds-api-quota
..\nba-edge-ai\.venv\Scripts\python.exe -m nba_edge.totals.cli market-compare          # dry run (no --apply)
..\nba-edge-ai\.venv\Scripts\python.exe -m nba_edge.totals.cli migrate                 # dry run (no --apply)
```

Dev dashboard, pointed at the dev copy and never at the live database:

```powershell
Set-Location <dev-worktree>
$env:NBA_EDGE_DB_PATH = "<dev-worktree>\data\db\nba_edge_devcopy.db"
..\nba-edge-ai\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.port 8502
```

Tests:

```powershell
..\nba-edge-ai\.venv\Scripts\python.exe -m pytest -q tests/test_totals_confidence.py tests/test_totals_model_market.py tests/test_totals_explorer.py tests/test_totals_freshness.py
..\nba-edge-ai\.venv\Scripts\python.exe -m pytest -q
```

**Commands that write or use quota.** Each needs separate approval and a backup, and none should be run casually:
`predict-day` (without `--dry-run`), `settle`, `odds-import`, `odds-api-import`, `odds-api-capture-once`,
`market-compare --apply`, `migrate --apply`, `train-baseline`, `compare`, `holdout`. Dashboard pages that offer
refresh or import actions elsewhere in the app (for example Market Dashboard) are outside this module. Do not use them
against the live database during research.
