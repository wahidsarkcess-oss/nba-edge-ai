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
- Integrity is checked by SHA256:
  - At recording time, `model.joblib`, `holdout_predictions.csv` and `metadata.json` must be unchanged since the
    model was loaded.
  - The confidence engine checks the hold-out file against the hash recorded with each prediction.
  - Locked model versions are pinned by exact version name in version control (`integrity.TRUSTED_VERSIONS`), with
    the SHA256 of all three files: hold-out CSV, `metadata.json` and `model.joblib`. t002 is pinned with hashes
    taken read-only from its files and cross-checked against the earlier baseline and the hashes stored with the
    eight live rows. For a pinned version:
    - `TotalsPredictor` refuses to load, and so to predict or record, if any of the three files differs. It checks
      before the model is deserialised, and `verify()` checks all three again before every recorded row.
    - Confidence requires the hashes recorded with a prediction (hold-out, metadata when present, model artifact)
      and the files on disk to match all three pins. A recorded hash never overrides a pin.
    - Because the pin is keyed by version name, editing several files together (for example the hold-out CSV and
      the metadata) cannot turn a pinned version into an unpinned one.
    - Windows aliases are closed. `TotalsPredictor` accepts a version only if it exactly matches an existing model
      folder name, so case variants and trailing dots or spaces are refused and never silently corrected. Pin
      lookups compare a canonical key (case-folded, trailing spaces and dots removed): a name that is an alias of a
      pinned version (such as `T002_20261116-111426` or `t002_20261116-111426.`) is refused everywhere, with
      INSUFFICIENT DATA in confidence and exit code 7 in `predict-day`, and is never treated as unpinned. Two
      registry entries that collide under this key make the registry ambiguous, and it is refused.
    - Legacy t002 rows recorded before `metadata_sha256` existed are checked against the pin.
  - No environment variable or database field can change a pin.
  - Versions that aren't listed are unpinned. They are checked against the hold-out and metadata hashes recorded
    with each prediction; their `model.joblib` is verified at recording time only.
  - A changed or unverifiable file drops confidence to INSUFFICIENT DATA, so edited metadata can never change a
    result.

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
  The totals limit is independent of the shared market settings:
  - `NBA_EDGE_TOTALS_DECISION_MAX_AGE_MINUTES` defaults to 60 when unset. It accepts ASCII digits only (surrounding
    spaces allowed) for whole minutes from 1 to 60. Anything else is refused by totals code only (totals pages show
    an error; totals CLI commands exit with code 6 and write nothing), including:
    - 0, 61, signs, 30.5 and other decimals, and exponents;
    - empty or whitespace-only values;
    - non-ASCII digits (superscript, Arabic-Indic, full-width).
  - The effective limit is the minimum of that setting and the shared decision setting
    (`NBA_EDGE_DECISION_MAX_AGE_MINUTES`, else `NBA_EDGE_ODDS_STALE_MINUTES`), when the shared value is a positive
    whole number. So a stricter shared limit such as 30 or 45 still applies.
  - A shared value longer than the totals limit, or an invalid one, is ignored for totals and never disables them.
    Moneyline, spread and other market features keep using the shared values unchanged.
  - Totals use their own selector (`markets.select_for_totals`), with the same rules as the shared selector but the
    effective totals limit. A line older than that limit is marked stale even when the shared setting would allow
    it.
  - Recorded evidence stores the effective limit and where it came from (`decision_limit_source`). The pages show a
    note whenever a stricter shared limit applies, a shared setting is ignored, or the totals setting isn't the
    default.
- **Stored-before cutoff**: snapshots stored in the database after the prediction time are ignored, even if their
  capture or observation time is earlier. This applies at recording, in `market-readiness`, in re-derived
  comparisons and in the stored-evidence check. Recorded evidence lists such snapshots in `stored_after_prediction`.
- **Closing**: the latest snapshot observed before tip-off and within 60 minutes of it. Closing odds are never used
  as a substitute for decision-time evidence.

### Why the recorded predictions have no market comparison

The eight live t002 predictions recorded their market evidence correctly: the recorder looked for decision-time
totals lines and found none, so it stored an empty evidence block. The scheduled pipeline's odds source (`nba_cdn`)
supplies moneyline and spread markets only, never totals. Genuine totals lines can come only from an approved Odds API
capture or a validated manual CSV import, and nothing had been imported within 60 minutes before those predictions.
The one genuine capture was taken almost four hours before them, so it would have been stale even if it had been
imported.

### Attaching evidence to future predictions (complete; needs a live run to validate)

- At recording time, `record_totals_prediction` selects each bookmaker's decision-time line and stores it in
  `details_json['market']`. A bookmaker's line is kept only when it is allowlisted, pairs one Over and one Under on
  the identical line with valid prices, belongs to the same fixture, was captured before tip-off, was observed no
  more than 60 minutes before the prediction, and was already stored in the database at the prediction time. The
  stored entry keeps the bookmaker identity, region, provider,
  snapshot ID, external event ID, capture and observation timestamps, and provenance. Rejected snapshots and
  unavailable bookmakers are stored with their reasons.
- `market-readiness --date YYYY-MM-DD` is a read-only check. For each predictable fixture it shows which bookmakers
  would supply a valid line if a prediction were made now, and until when each line stays usable.
- `predict-day --require-market` is all or nothing:
  - It refuses the run (exit code 5) unless every fixture has a valid decision-time line at one fixed prediction
    time, which all rows of the run then share.
  - It then builds every row and re-validates each fixture and its market evidence before writing anything.
  - It inserts all rows in one database transaction. If any fixture fails validation, or any insertion fails, the
    whole transaction is rolled back and the run ends with exit code 5. The message says that nothing was recorded
    and names the fixture that failed. Unexpected errors while building rows, such as a model artifact changing on
    disk, are refused the same way, with nothing written.
  - Fixtures the model itself cannot predict (a team without history, or a team that already has a stored game on
    or after that date) are skipped and listed. They are not refused, so a run can record fewer rows than there
    are fixtures.
  - Ordinary `predict-day` runs without the flag still record each row on its own, as before.
- The stored timestamp is the readiness time, not the moment of insertion, which is later by however long the
  model takes to run.
- Evidence is never attached later. Predictions recorded without usable lines, including the eight live t002
  predictions, keep their empty evidence permanently.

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
(`NBA_EDGE_TOTALS_ALIGNMENT_POINTS`).

Which evidence is used:

- **Totals predictions recorded with stored evidence** are compared only with that stored evidence. Each entry is
  re-checked independently by `markets.validate_stored_evidence`: verified identity, explicit UTC timestamps,
  captured ≤ observed ≤ prediction, before tip-off, and one exact line with valid prices. The age limit is the
  strictest of the effective totals limit (at most 60 minutes) and the limit recorded with the evidence. Each bookmaker
  and each snapshot counts once, and the evidence's recorded time must match the prediction. Every referenced
  snapshot must:
  - still exist;
  - belong to the prediction's own fixture, resolved as the reader does (the snapshot's game ID, or a confirmed
    event mapping);
  - have been stored no later than the prediction;
  - match the entry exactly: bookmaker identity, capture time, line, and Over and Under prices (one pair only);
  - account for the entry's observation time: it must equal the capture time, or an observation of that snapshot
    recorded by a refresh that began no later than the prediction. A falsified or later-recorded observation is
    rejected.

  Anything else is rejected with its reason, and Confidence applies the same check. These database checks are
  part of the validator's contract: calling it without the prediction's `game_id` raises an error unless
  `database_checks=False` is passed explicitly, which only field-level unit tests do.
- **Rows without stored evidence** (winner-engine predictions and totals rows recorded before E3) are re-derived from
  odds that were already stored when the prediction was made. The table labels these rows.

The page shows how many projections have valid market evidence and how many do not, the number of valid bookmaker
comparisons, the rejected snapshots and the stale bookmaker lines. Rejected snapshots are counted once per snapshot
ID, and stale lines once per game and bookmaker, however many predictions share them. Each comparison row shows the
bookmaker, exact line, Over and Under prices, observation time, age at prediction, freshness and model projection.
A per-projection table explains why each projection without a comparison has none. The page also shows best prices
per exact line and historical accuracy on settled games.

Predictions are always identified by source and ID together, because the totals and winner-engine tables number
their rows independently. Filters, best prices and game detail therefore never mix two predictions that share an ID.

A difference only describes disagreement. It says nothing about which number will be closer to the result. There are
currently no real comparisons, because no stored prediction has decision-time market evidence.

### Prediction Confidence (complete; evidence currently limited)

This page appears on its own and also as a section of Model vs Market Totals. For each prediction it shows the
classification, explanation, historical evidence, prospective evidence, market evidence and data freshness. For
details see section 6.

---

## 6. Confidence methodology

Confidence describes **how much measured evidence supports a projection**. It is not a probability of any outcome, and
not a prediction of future accuracy.

Inputs:

1. **Exact-version evaluation**. Hold-out evidence for the exact model version is located from its metadata and
   verified by SHA256. The page shows MAE, RMSE and bias with week-clustered (CR1) standard errors. An
   intersection–union test requires the model to beat **every** simple baseline in `SIMPLE_BASELINES`, with clustered
   95% intervals and Student-t critical values (G − 1 degrees of freedom for G weekly clusters). Fitted models
   (`NOT_SIMPLE`) are not part of the comparison, so no claim of superiority over all models is made.
2. **Cluster-aware thresholds**. Games in the same week share the scoring environment, so their errors are correlated.
   The design effect, deff = max(1, n·SE²_clustered / sd²), measures how much that correlation inflates the variance
   of the MAE on the model's own evaluation season. Every minimum is the independent-games requirement multiplied by
   deff, and an evaluation also needs at least 20 weekly clusters.
   - For t002: 25 weeks and deff 1.22, so 1,081 evaluation games are needed against 1,230 available.
   - The coverage tolerance is ±0.028, widened by the clustering of interval hits.
   - The prospective minimum is 1,193 games across at least 20 weeks.

   Settings can only be made stricter. Anything weaker, or invalid, is refused (ValueError), and the page shows an
   error instead of any classification:

   | Setting | Default | Allowed |
   |---|---|---|
   | `NBA_EDGE_CONF_Z` | 1.96 | ≥ 1.96 |
   | `NBA_EDGE_CONF_EVAL_PRECISION` | 0.05 | ≤ 0.05 |
   | `NBA_EDGE_CONF_PROSPECTIVE_PRECISION` (non-inferiority margin) | 0.10 | ≤ 0.10 |
   | `NBA_EDGE_CONF_MIN_CHECK` | 30 | ≥ 30 |
   | `NBA_EDGE_CONF_MIN_CLUSTERS` | 20 | ≥ 20 |
   | `NBA_EDGE_CONF_POWER` | 0.80 | 0.80 to below 1 |
   | `NBA_EDGE_CONF_CLUSTER` | `week` | `week` only |

   Valid stricter settings are listed in a visible warning. Weaker values exist only in code, for offline analysis
   and synthetic tests (`ConfidenceConfig(relaxed=True)`); the environment can never enable them, and every result
   computed with them is marked as relaxed.
3. **Data freshness**: the freshness result recorded with the prediction.
4. **Prospective record**: settled predictions of the same version whose settlement happened *before* this prediction
   was created. It never uses tip-off time or the prediction's own game. The test compares prospective MAE with
   historical MAE. The difference d gets a standard error combining cluster-robust errors from both samples, and the
   critical value uses min(G_prospective, G_historical) − 1 degrees of freedom. The test runs once at least 30
   prospective games exist:
   - **Degraded (LOW)**: the whole 95% interval for d is above zero.
   - **Non-inferior (needed for HIGH)**: the upper bound is below the margin, 10% of the historical MAE (1.5 points
     for t002). This also needs the cluster-adjusted minimum number of games and at least 20 weeks.
   - **Inconclusive**: anything else. The smallest degradation detectable with 80% power, (t + z₀.₈)·SE, is reported.

   The prospective minimum is the sample size at which non-inferiority can be shown with 80% power if performance is
   unchanged. It allows for the historical MAE's own uncertainty.
5. **Prospective interval coverage**: only settled predictions with a valid stored interval count. Missing intervals
   are reported separately and are never counted as misses. Coverage is tested once at least 30 valid intervals
   exist, using the larger of the clustered and binomial standard errors.
6. **Market evidence**: only decision-time evidence stored with the prediction, re-checked independently with the
   same rules as Model vs Market. Odds imported later never count. Stale, inconsistent or malformed entries are
   rejected, and the reason is shown.

Classes, checked in this order:

- **INSUFFICIENT DATA**: no exact-version evaluation, too small a sample after the cluster adjustment, too few
  weeks, changed evidence files or no recorded freshness.
- **LOW**: any measured weakness, and the explanation names it: failing a baseline, interval miscalibration,
  significant prospective degradation or miscoverage. Significant bias appears as a warning.
- **HIGH**: no weakness *and* valid stored market evidence *and* prospective non-inferiority on an adequate sample
  *and* assessed, consistent prospective interval coverage. This means no large degradation has been detected. It
  does not guarantee future performance.
- **MEDIUM**: everything else. The explanation lists the evidence available and the evidence missing.

Missing evidence never raises confidence.

Current state: the eight live t002 predictions are MEDIUM ("historical evidence only"). Older winner-engine rows are
INSUFFICIENT DATA. HIGH cannot be reached until there are about 1,200 settled prospective t002 predictions spread
over at least 20 weeks, plus valid stored decision-time market evidence. That is roughly one regular season of
recording.

### Statistical limitations

- **One hold-out season.** The design effect is estimated from one season and assumed to hold in future seasons.
  Weeks are treated as independent of each other.
- **The design-effect estimate is noisy, and t002's adequacy depends on it.** With about 25 weekly clusters the
  estimate varies a lot. Using t002's own week sizes:
  - on independent data (true value 1.0) the estimate ranges from 1.00 to 1.53 (5th to 95th percentile);
  - at a true value of 1.22 it ranges from 1.00 to 1.86, and it falls below the true value about half the time.

  t002's point estimate of 1.22 gives a minimum of 1,081 evaluation games against 1,230 available. An approximate 95%
  upper bound of 2.12 would require about 1,872, and t002 would then be INSUFFICIENT DATA. The requirement uses the
  point estimate, so adequate means adequate at the estimated design effect, not at a conservative bound.
- **Flooring at 1 is only partly conservative.** It stops a noisy estimate below 1 from lowering a sample-size
  requirement. It does not protect against underestimating the true design effect.
- **Coverage tolerances lean lenient.** The method-coverage tolerance is widened by the design effect of interval
  hits, floored at 1. The prospective coverage tolerance uses the larger of the clustered and binomial standard
  errors. Both choices widen the band, so miscalibration is harder to flag: a coverage result inside tolerance means
  no significant miscalibration was found, not that calibration was shown. The method-coverage design effect is
  estimated from hold-out residual-interval hits, which approximates the clustering of the one-season-ahead method.
- **The evaluation-precision check uses z, not t.** It uses z = 1.96 rather than a Student-t value, which makes that
  requirement about 10% smaller than a t-based version.
- **Some gaps are not guarded.** Significant historical bias is a warning and does not block HIGH, and prospective
  bias is not tested separately. Settings themselves are bounded (see section 6), so the environment can only make
  them stricter.
- **Few clusters.** CR1 standard errors are unreliable with few clusters. Student-t critical values and the 20-week
  minimum reduce, but do not remove, that risk.
- **Judgement calls.** Precision targets, the 10% non-inferiority margin and 80% power are choices, not facts. They
  are configurable, and the derived values are shown on the page.
- **Low early power.** The prospective record is empty today. Early prospective tests can only detect large
  degradation.
- **Coverage is of the method.** Interval coverage describes the method, tested one season ahead. It is not a
  per-game probability.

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
..\nba-edge-ai\.venv\Scripts\python.exe -m nba_edge.totals.cli market-readiness --date YYYY-MM-DD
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
`predict-day` (without `--dry-run`, with or without `--require-market`), `settle`, `odds-import`, `odds-api-import`, `odds-api-capture-once`,
`market-compare --apply`, `migrate --apply`, `train-baseline`, `compare`, `holdout`. Dashboard pages that offer
refresh or import actions elsewhere in the app (for example Market Dashboard) are outside this module. Do not use them
against the live database during research.

**Exit codes of the guarded totals commands:**

| Code | Meaning |
|---|---|
| 3 | refused: stale results, pipeline lock, or a missing prerequisite table |
| 5 | `predict-day --require-market` refused or rolled back; nothing recorded |
| 6 | invalid totals configuration (for example `NBA_EDGE_TOTALS_DECISION_MAX_AGE_MINUTES`); nothing written. Applies to `predict-day`, `market-readiness`, `market-compare` and `market-report`. |
| 7 | model version not accepted (`predict-day`, `show`): not an exact model folder name, an alias of a pinned version, or pinned files that do not match. Nothing predicted, recorded or read. |
