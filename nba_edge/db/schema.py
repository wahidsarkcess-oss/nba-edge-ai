"""SQLite DDL for NBA EDGE AI.

Tables
------
imports            One row per import attempt (audit trail).
team_games         Canonical team game logs; one row per (game_id, team_id).
validation_issues  Errors/warnings raised while validating an import.
team_game_features Engineered, leak-free features per (game_id, team_id).
"""

SCHEMA_VERSION = 1

# Numeric box-score columns stored on team_games (order matters for inserts).
STAT_COLUMNS: tuple[str, ...] = (
    "min", "pts", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct",
    "ftm", "fta", "ft_pct", "oreb", "dreb", "reb", "ast", "stl", "blk",
    "tov", "pf", "plus_minus",
)

TEAM_GAME_COLUMNS: tuple[str, ...] = (
    "game_id", "team_id", "season_id", "season", "team_abbreviation", "team_name",
    "game_date", "matchup", "is_home", "opponent_abbreviation", "wl",
    *STAT_COLUMNS,
    "row_hash", "import_id",
)

DDL = f"""
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS imports (
    import_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    source_name         TEXT NOT NULL,
    file_hash           TEXT NOT NULL,
    imported_at         TEXT NOT NULL,
    status              TEXT NOT NULL,      -- success | partial | rejected | skipped
    rows_total          INTEGER NOT NULL DEFAULT 0,
    rows_inserted       INTEGER NOT NULL DEFAULT 0,
    rows_invalid        INTEGER NOT NULL DEFAULT 0,
    rows_duplicate_file INTEGER NOT NULL DEFAULT 0,
    rows_duplicate_db   INTEGER NOT NULL DEFAULT 0,
    rows_conflict       INTEGER NOT NULL DEFAULT 0,
    warnings            INTEGER NOT NULL DEFAULT 0,
    message             TEXT
);
CREATE INDEX IF NOT EXISTS ix_imports_hash ON imports(file_hash);

CREATE TABLE IF NOT EXISTS team_games (
    game_id               TEXT    NOT NULL,
    team_id               INTEGER NOT NULL,
    season_id             TEXT,               -- raw NBA SEASON_ID if supplied
    season                TEXT    NOT NULL,   -- label derived from date, e.g. 2023-24
    team_abbreviation     TEXT    NOT NULL,
    team_name             TEXT,
    game_date             TEXT    NOT NULL,   -- ISO yyyy-mm-dd
    matchup               TEXT,
    is_home               INTEGER,            -- 1 home, 0 away, NULL unknown
    opponent_abbreviation TEXT,
    wl                    TEXT,
    {", ".join(f"{c} REAL" for c in STAT_COLUMNS)},
    row_hash              TEXT    NOT NULL,
    import_id             INTEGER REFERENCES imports(import_id) ON DELETE SET NULL,
    PRIMARY KEY (game_id, team_id)
);
CREATE INDEX IF NOT EXISTS ix_team_games_team_date ON team_games(team_id, game_date);
CREATE INDEX IF NOT EXISTS ix_team_games_season ON team_games(season);

CREATE TABLE IF NOT EXISTS validation_issues (
    issue_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    import_id   INTEGER NOT NULL REFERENCES imports(import_id) ON DELETE CASCADE,
    row_number  INTEGER,                      -- 1-based data row in source file
    game_id     TEXT,
    severity    TEXT NOT NULL,                -- error | warning
    rule        TEXT NOT NULL,
    message     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_issues_import ON validation_issues(import_id);

CREATE TABLE IF NOT EXISTS player_games (
    game_id           TEXT    NOT NULL,
    player_id         INTEGER NOT NULL,
    player_name       TEXT    NOT NULL,
    team_id           INTEGER NOT NULL,
    team_abbreviation TEXT,
    season            TEXT    NOT NULL,
    game_date         TEXT    NOT NULL,
    min REAL, pts REAL, fgm REAL, fga REAL, fg3m REAL, fg3a REAL, ftm REAL, fta REAL,
    oreb REAL, dreb REAL, reb REAL, ast REAL, stl REAL, blk REAL, tov REAL, pf REAL, plus_minus REAL,
    source            TEXT,
    PRIMARY KEY (game_id, player_id)
);
CREATE INDEX IF NOT EXISTS ix_player_games_player ON player_games(player_id, game_date);
CREATE INDEX IF NOT EXISTS ix_player_games_team ON player_games(team_id, game_date);
CREATE INDEX IF NOT EXISTS ix_player_games_game_team ON player_games(game_id, team_id);

-- append-only availability history; the latest row per player is the current status
CREATE TABLE IF NOT EXISTS player_status (
    status_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id         INTEGER,              -- NULL when a source name could not be matched
    player_name       TEXT    NOT NULL,
    team_id           INTEGER,
    status            TEXT    NOT NULL CHECK (status IN ('available','questionable','doubtful','out','unknown')),
    raw_status        TEXT,
    reason            TEXT,
    source            TEXT    NOT NULL,     -- manual | espn
    source_updated_at TEXT,
    effective_date    TEXT,                 -- game date the status applies to (NULL = until changed)
    recorded_at       TEXT    NOT NULL,
    note              TEXT
);
CREATE INDEX IF NOT EXISTS ix_player_status_player ON player_status(player_id, recorded_at);

CREATE TABLE IF NOT EXISTS fixtures (
    game_id        TEXT PRIMARY KEY,
    season         TEXT,
    game_date      TEXT NOT NULL,           -- US Eastern calendar date
    tipoff_utc     TEXT,
    home_team_id   INTEGER NOT NULL,
    away_team_id   INTEGER NOT NULL,
    home_team      TEXT,
    away_team      TEXT,
    status         TEXT NOT NULL CHECK (status IN ('scheduled','live','final','postponed','cancelled')),
    status_text    TEXT,
    home_score     INTEGER,
    away_score     INTEGER,
    arena          TEXT,
    is_neutral     INTEGER,
    game_type      TEXT,                    -- regular | preseason | playoffs | cup | other
    source         TEXT,
    updated_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_fixtures_date ON fixtures(game_date);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id          TEXT,
    created_at       TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    model_kind       TEXT NOT NULL,
    game_date        TEXT NOT NULL,
    tipoff_utc       TEXT,
    home_team_id     INTEGER NOT NULL,
    away_team_id     INTEGER NOT NULL,
    home_team        TEXT NOT NULL,
    away_team        TEXT NOT NULL,
    home_win_prob    REAL NOT NULL,
    away_win_prob    REAL NOT NULL,
    pred_home_pts    REAL,
    pred_away_pts    REAL,
    pred_total       REAL,
    pred_margin      REAL,
    home_pts_lo REAL, home_pts_hi REAL, away_pts_lo REAL, away_pts_hi REAL,
    total_lo REAL, total_hi REAL, margin_lo REAL, margin_hi REAL,
    interval_level   REAL,
    elo_home_prob    REAL,
    confidence       REAL,
    uncertainty      TEXT,
    lineup_complete  INTEGER,
    lineup_notes     TEXT,
    source           TEXT,                  -- fixture | manual
    details_json     TEXT,
    actual_home_pts  REAL,
    actual_away_pts  REAL,
    actual_winner    TEXT,
    correct          INTEGER,
    settled_at       TEXT,
    settlement_source TEXT                  -- 'results table' | 'official final fixture'
);
CREATE INDEX IF NOT EXISTS ix_predictions_game ON predictions(game_id);
-- one prediction per fixture and model version (manual predictions without a game_id are exempt)
CREATE UNIQUE INDEX IF NOT EXISTS ux_predictions_fixture_version ON predictions(game_id, model_version)
    WHERE game_id IS NOT NULL;

-- predictions are immutable: only the outcome columns may be filled in later
CREATE TRIGGER IF NOT EXISTS trg_predictions_immutable
BEFORE UPDATE OF game_id, created_at, model_version, model_kind, game_date, home_team_id, away_team_id,
                 home_team, away_team, home_win_prob, away_win_prob, pred_home_pts, pred_away_pts,
                 pred_total, pred_margin, confidence, uncertainty, lineup_complete, details_json
ON predictions
BEGIN
    SELECT RAISE(ABORT, 'predictions are immutable; record a new prediction instead');
END;
-- an outcome is written once; a settled prediction can never be re-settled or altered
CREATE TRIGGER IF NOT EXISTS trg_predictions_settle_once
BEFORE UPDATE OF actual_home_pts, actual_away_pts, actual_winner, correct, settled_at, settlement_source ON predictions
WHEN OLD.settled_at IS NOT NULL
BEGIN
    SELECT RAISE(ABORT, 'prediction already settled; outcomes are immutable');
END;
CREATE TRIGGER IF NOT EXISTS trg_predictions_no_delete
BEFORE DELETE ON predictions
BEGIN
    SELECT RAISE(ABORT, 'prediction history cannot be deleted');
END;

-- ================= betting-market intelligence (read-only; no bet execution) =================
-- one row per provider refresh attempt (success or failure); used for freshness / reliability
CREATE TABLE IF NOT EXISTS odds_refresh_log (
    refresh_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    provider            TEXT NOT NULL,
    started_at_utc      TEXT NOT NULL,
    finished_at_utc     TEXT,
    status              TEXT NOT NULL CHECK (status IN ('running','success','failed')),
    events_received     INTEGER NOT NULL DEFAULT 0,
    events_mapped       INTEGER NOT NULL DEFAULT 0,
    events_unmapped     INTEGER NOT NULL DEFAULT 0,
    snapshots_inserted  INTEGER NOT NULL DEFAULT 0,
    duplicates_skipped  INTEGER NOT NULL DEFAULT 0,
    quotes_inserted     INTEGER NOT NULL DEFAULT 0,
    quotes_rejected     INTEGER NOT NULL DEFAULT 0,
    error               TEXT
);

-- immutable: one row per (provider, bookmaker, event) per distinct payload
CREATE TABLE IF NOT EXISTS odds_snapshots (
    snapshot_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    refresh_id          INTEGER REFERENCES odds_refresh_log(refresh_id),
    provider            TEXT NOT NULL,
    bookmaker           TEXT NOT NULL,
    external_event_id   TEXT NOT NULL,
    game_id             TEXT REFERENCES fixtures(game_id),   -- NULL when not (yet) mapped automatically
    captured_at_utc     TEXT NOT NULL,
    commence_time_utc   TEXT,
    pre_tipoff          INTEGER,                              -- 1 captured before tipoff, 0 after, NULL unknown
    raw_payload         TEXT NOT NULL,
    payload_hash        TEXT NOT NULL,
    import_status       TEXT NOT NULL CHECK (import_status IN ('mapped','unmapped','partial','rejected')),
    created_at_utc      TEXT NOT NULL,
    UNIQUE (provider, bookmaker, external_event_id, payload_hash)
);
CREATE INDEX IF NOT EXISTS ix_odds_snapshots_game ON odds_snapshots(game_id, captured_at_utc);
CREATE INDEX IF NOT EXISTS ix_odds_snapshots_event ON odds_snapshots(provider, external_event_id);

CREATE TABLE IF NOT EXISTS market_quotes (
    quote_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id         INTEGER NOT NULL REFERENCES odds_snapshots(snapshot_id),
    game_id             TEXT,
    bookmaker           TEXT NOT NULL,
    market_key          TEXT NOT NULL,            -- normalised: moneyline, spread, total, h1_moneyline, ...
    market_name         TEXT NOT NULL,            -- provider's original market name
    selection           TEXT NOT NULL CHECK (selection IN ('home','away','over','under')),
    provider_selection  TEXT,                     -- provider's original selection label
    line                REAL,
    decimal_odds        REAL NOT NULL CHECK (decimal_odds > 1),
    implied_probability REAL NOT NULL CHECK (implied_probability > 0 AND implied_probability < 1),
    captured_at_utc     TEXT NOT NULL,
    source_event_id     TEXT NOT NULL,
    UNIQUE (snapshot_id, market_key, selection, line)
);
CREATE INDEX IF NOT EXISTS ix_market_quotes_game ON market_quotes(game_id, market_key, captured_at_utc);
CREATE INDEX IF NOT EXISTS ix_market_quotes_snapshot ON market_quotes(snapshot_id);

CREATE TABLE IF NOT EXISTS market_mapping_issues (
    issue_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    provider            TEXT NOT NULL,
    external_event_id   TEXT NOT NULL,
    home_team           TEXT,
    away_team           TEXT,
    commence_time_utc   TEXT,
    issue_type          TEXT NOT NULL,
    issue_details       TEXT,
    created_at_utc      TEXT NOT NULL,
    resolved_at_utc     TEXT,
    resolution          TEXT,
    resolved_game_id    TEXT
);
-- at most one open issue of a given type per event (repeat imports do not pile up duplicates)
CREATE UNIQUE INDEX IF NOT EXISTS ux_mapping_issue_open
    ON market_mapping_issues(provider, external_event_id, issue_type) WHERE resolved_at_utc IS NULL;

-- manual mapping decisions confirmed by a user in Mapping Review (applied at read time; snapshots stay immutable)
CREATE TABLE IF NOT EXISTS market_event_mappings (
    provider            TEXT NOT NULL,
    external_event_id   TEXT NOT NULL,
    game_id             TEXT NOT NULL REFERENCES fixtures(game_id),
    confirmed_home_team TEXT NOT NULL,
    confirmed_away_team TEXT NOT NULL,
    confirmed_game_date TEXT NOT NULL,
    confirmed_at_utc    TEXT NOT NULL,
    note                TEXT,
    PRIMARY KEY (provider, external_event_id)
);

-- reproducible, append-only model-vs-market calculations (one row per distinct set of inputs)
CREATE TABLE IF NOT EXISTS market_assessments (
    assessment_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    calc_key                TEXT NOT NULL UNIQUE,      -- sha256 of every input + method version
    method_version          TEXT NOT NULL,
    prediction_id           INTEGER NOT NULL REFERENCES predictions(prediction_id),
    model_version           TEXT NOT NULL,
    game_id                 TEXT NOT NULL,
    snapshot_id             INTEGER NOT NULL REFERENCES odds_snapshots(snapshot_id),
    provider                TEXT NOT NULL,
    bookmaker               TEXT NOT NULL,
    market_key              TEXT NOT NULL,
    selection               TEXT NOT NULL CHECK (selection IN ('home','away')),
    comparison_type         TEXT NOT NULL CHECK (comparison_type IN ('decision','closing','post_prediction')),
    model_probability       REAL NOT NULL,
    decimal_odds            REAL NOT NULL CHECK (decimal_odds > 1),
    implied_probability     REAL NOT NULL,
    no_vig_probability      REAL,                      -- NULL when the two-way market is incomplete
    overround               REAL,
    prob_diff_pp            REAL,                      -- model - no-vig, percentage points
    expected_value          REAL NOT NULL,             -- model_probability * decimal_odds - 1
    disagreement_class      TEXT,
    market_status           TEXT NOT NULL,
    odds_captured_at_utc    TEXT NOT NULL,
    prediction_created_at_utc TEXT NOT NULL,
    tipoff_utc              TEXT,
    calculated_at_utc       TEXT NOT NULL,
    inputs_json             TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_market_assessments_pred ON market_assessments(prediction_id, comparison_type);
CREATE TRIGGER IF NOT EXISTS trg_market_assessments_immutable BEFORE UPDATE ON market_assessments
BEGIN SELECT RAISE(ABORT, 'market assessments are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_market_assessments_no_delete BEFORE DELETE ON market_assessments
BEGIN SELECT RAISE(ABORT, 'market assessments cannot be deleted'); END;

-- every time a refresh SEES a snapshot's payload (new or unchanged) an observation is appended, so an
-- unchanged price re-confirmed by a later refresh is known to be current at that later time
CREATE TABLE IF NOT EXISTS odds_observations (
    observation_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id         INTEGER NOT NULL REFERENCES odds_snapshots(snapshot_id),
    refresh_id          INTEGER REFERENCES odds_refresh_log(refresh_id),
    observed_at_utc     TEXT NOT NULL,
    kind                TEXT NOT NULL CHECK (kind IN ('first_capture','reconfirmed')),
    UNIQUE (snapshot_id, refresh_id)
);
CREATE INDEX IF NOT EXISTS ix_odds_observations_snapshot ON odds_observations(snapshot_id, observed_at_utc);
CREATE TRIGGER IF NOT EXISTS trg_odds_observations_immutable BEFORE UPDATE ON odds_observations
BEGIN SELECT RAISE(ABORT, 'odds observations are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_odds_observations_no_delete BEFORE DELETE ON odds_observations
BEGIN SELECT RAISE(ABORT, 'odds observations cannot be deleted'); END;

CREATE TRIGGER IF NOT EXISTS trg_odds_snapshots_immutable BEFORE UPDATE ON odds_snapshots
BEGIN SELECT RAISE(ABORT, 'odds snapshots are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_odds_snapshots_no_delete BEFORE DELETE ON odds_snapshots
BEGIN SELECT RAISE(ABORT, 'odds snapshots cannot be deleted'); END;
CREATE TRIGGER IF NOT EXISTS trg_market_quotes_immutable BEFORE UPDATE ON market_quotes
BEGIN SELECT RAISE(ABORT, 'market quotes are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_market_quotes_no_delete BEFORE DELETE ON market_quotes
BEGIN SELECT RAISE(ABORT, 'market quotes cannot be deleted'); END;

-- ================= daily pipeline (orchestrator) =================
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    job               TEXT NOT NULL,              -- prepare | predict | run | monitor | postgame | status
    trigger           TEXT NOT NULL,              -- cli | ui | scheduler | test
    started_at_utc    TEXT NOT NULL,
    completed_at_utc  TEXT,
    status            TEXT NOT NULL CHECK (status IN ('running','success','partial','failed','skipped')),
    summary_json      TEXT
);
CREATE TABLE IF NOT EXISTS pipeline_operations (
    op_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            INTEGER NOT NULL REFERENCES pipeline_runs(run_id),
    seq               INTEGER NOT NULL,           -- execution order within the run
    operation         TEXT NOT NULL,
    source            TEXT NOT NULL,              -- fixtures | live_scores | results | players | injuries | odds | database | prediction | settlement | monitoring
    started_at_utc    TEXT NOT NULL,
    completed_at_utc  TEXT,
    duration_ms       INTEGER,
    status            TEXT NOT NULL CHECK (status IN ('running','success','failed','skipped')),
    attempts          INTEGER NOT NULL DEFAULT 1,
    records_received  INTEGER,
    records_processed INTEGER,
    records_rejected  INTEGER,
    error             TEXT,
    details_json      TEXT
);
CREATE INDEX IF NOT EXISTS ix_pipeline_ops_source ON pipeline_operations(source, started_at_utc);
-- single-row lock per job group: prevents overlapping pipeline jobs (expired locks can be taken over)
CREATE TABLE IF NOT EXISTS pipeline_locks (
    name              TEXT PRIMARY KEY,
    holder            TEXT NOT NULL,
    job               TEXT NOT NULL,
    acquired_at_utc   TEXT NOT NULL,
    expires_at_utc    TEXT NOT NULL
);

-- ================= evidence quality control (Phase 5) =================
-- append-only history of eligibility decisions: a row is added only when a prediction's evidence record
-- changes (chained by previous_audit_id, so a concurrent duplicate insert is rejected)
CREATE TABLE IF NOT EXISTS evidence_audit (
    audit_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    previous_audit_id      INTEGER,                 -- latest earlier row for this prediction (NULL = first)
    evaluated_at_utc       TEXT NOT NULL,
    method_version         TEXT NOT NULL,
    prediction_id          INTEGER NOT NULL REFERENCES predictions(prediction_id),
    game_id                TEXT NOT NULL,
    prediction_created_utc TEXT NOT NULL,
    model_version          TEXT NOT NULL,
    model_home_prob        REAL NOT NULL,
    decision_bookmaker     TEXT,
    decision_snapshot_id   INTEGER,
    decision_observed_utc  TEXT,
    decision_home_odds     REAL,
    decision_away_odds     REAL,
    closing_snapshot_id    INTEGER,
    closing_observed_utc   TEXT,
    closing_home_odds      REAL,
    closing_away_odds      REAL,
    market_home_prob       REAL,                    -- median decision-time no-vig home prob (eligible books)
    eligible_bookmakers    INTEGER NOT NULL DEFAULT 0,
    pairs_json             TEXT,                    -- every eligible bookmaker pair (snapshot ids + prices)
    result_home_pts        REAL,
    result_away_pts        REAL,
    evidence_status        TEXT NOT NULL,
    category               TEXT NOT NULL,
    exclusion_reason       TEXT,
    counts_toward_target   INTEGER NOT NULL DEFAULT 0,   -- 1 for exactly one prediction per eligible game
    record_hash            TEXT NOT NULL,
    UNIQUE (prediction_id, previous_audit_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_evidence_audit_first ON evidence_audit(prediction_id) WHERE previous_audit_id IS NULL;
CREATE INDEX IF NOT EXISTS ix_evidence_audit_game ON evidence_audit(game_id, audit_id);
CREATE TRIGGER IF NOT EXISTS trg_evidence_audit_immutable BEFORE UPDATE ON evidence_audit
BEGIN SELECT RAISE(ABORT, 'evidence audit records are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_evidence_audit_no_delete BEFORE DELETE ON evidence_audit
BEGIN SELECT RAISE(ABORT, 'evidence audit records cannot be deleted'); END;

-- quality alerts: one open (or recorded) row per issue fingerprint; repeats only bump last_seen/occurrences
CREATE TABLE IF NOT EXISTS evidence_alerts (
    alert_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint       TEXT NOT NULL,
    severity          TEXT NOT NULL CHECK (severity IN ('critical','warning','info')),
    category          TEXT NOT NULL,
    subject           TEXT,
    message           TEXT NOT NULL,
    details_json      TEXT,
    status            TEXT NOT NULL CHECK (status IN ('open','resolved','recorded')),
    first_seen_utc    TEXT NOT NULL,
    last_seen_utc     TEXT NOT NULL,
    occurrences       INTEGER NOT NULL DEFAULT 1,
    resolved_at_utc   TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_evidence_alerts_active ON evidence_alerts(fingerprint)
    WHERE status IN ('open','recorded');
CREATE INDEX IF NOT EXISTS ix_evidence_alerts_seen ON evidence_alerts(last_seen_utc);
CREATE TRIGGER IF NOT EXISTS trg_evidence_alerts_no_delete BEFORE DELETE ON evidence_alerts
BEGIN SELECT RAISE(ABORT, 'alerts cannot be deleted'); END;
CREATE TRIGGER IF NOT EXISTS trg_evidence_alerts_fixed_fields BEFORE UPDATE ON evidence_alerts
WHEN NEW.fingerprint IS NOT OLD.fingerprint OR NEW.severity IS NOT OLD.severity OR NEW.category IS NOT OLD.category
  OR NEW.message IS NOT OLD.message OR NEW.first_seen_utc IS NOT OLD.first_seen_utc
  OR NEW.subject IS NOT OLD.subject OR OLD.status IN ('resolved','recorded')
BEGIN SELECT RAISE(ABORT, 'alert identity is immutable; resolved/recorded alerts are final'); END;

-- three-market (v2) predictions: one row per fixture x market x model version, fully immutable.
-- Outcomes are never written back; the performance ledger settles them from verified final scores.
CREATE TABLE IF NOT EXISTS market_predictions (
    mp_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id          TEXT    NOT NULL,
    created_at       TEXT    NOT NULL,
    tipoff_utc       TEXT,
    game_date        TEXT    NOT NULL,
    home_team_id     INTEGER NOT NULL,
    away_team_id     INTEGER NOT NULL,
    home_team        TEXT,
    away_team        TEXT,
    model_version    TEXT    NOT NULL,
    method_version   TEXT    NOT NULL,
    market           TEXT    NOT NULL CHECK (market IN ('moneyline','spread','total')),
    pred_value       REAL,            -- P(home) / predicted margin / predicted total
    sigma            REAL,            -- predictive SD (spread, total)
    selection        TEXT    CHECK (selection IN ('home','away','over','under')),
    line             REAL,            -- home spread line or total line at decision time
    model_prob       REAL,            -- P(selection wins), push excluded
    push_prob        REAL,
    bookmaker        TEXT,
    snapshot_id      INTEGER,
    decision_observed_utc TEXT,
    decimal_odds     REAL,
    other_odds       REAL,
    fair_prob        REAL,            -- no-vig probability of the selection
    expected_value   REAL,
    tier             TEXT    NOT NULL CHECK (tier IN ('HIGH','MODERATE','LOW','NO BET')),
    reasons_json     TEXT,
    details_json     TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_market_predictions ON market_predictions(game_id, market, model_version);
CREATE INDEX IF NOT EXISTS ix_market_predictions_date ON market_predictions(game_date);
CREATE TRIGGER IF NOT EXISTS trg_market_predictions_immutable BEFORE UPDATE ON market_predictions
BEGIN SELECT RAISE(ABORT, 'market predictions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_market_predictions_no_delete BEFORE DELETE ON market_predictions
BEGIN SELECT RAISE(ABORT, 'market predictions cannot be deleted'); END;

-- live performance monitoring: one settlement per prediction x market, written once after a verified final
-- (or a void). Append-only: predictions are never rewritten; a settlement is never changed or deleted.
-- prediction_ref: 'P<prediction_id>' (legacy predictions) or 'M<mp_id>' (market_predictions).
CREATE TABLE IF NOT EXISTS market_settlements (
    settlement_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_ref   TEXT    NOT NULL,
    source           TEXT    NOT NULL CHECK (source IN ('legacy','v2')),
    game_id          TEXT    NOT NULL,
    game_date        TEXT,
    market           TEXT    NOT NULL CHECK (market IN ('moneyline','spread','total')),
    model_version    TEXT    NOT NULL,
    tier             TEXT,
    prediction_created_at TEXT,
    status           TEXT    NOT NULL CHECK (status IN ('settled','void')),
    void_reason      TEXT,
    predicted_value  REAL,            -- P(home) / predicted margin (home - away) / predicted total
    actual_value     REAL,            -- home won (1/0) / actual margin / actual total
    selection        TEXT    CHECK (selection IN ('home','away','over','under')),
    line             REAL,            -- home spread line or total line at decision time (NULL: no line)
    model_prob       REAL,            -- P(selection wins), push excluded
    result           TEXT    CHECK (result IN ('win','loss','push')),
    decimal_odds     REAL,            -- verified decision-time price (NULL: not priced / not staked)
    closing_odds     REAL,
    units            REAL,
    clv              REAL,
    home_pts         REAL,
    away_pts         REAL,
    result_source    TEXT,
    settled_at       TEXT    NOT NULL,
    method_version   TEXT    NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_market_settlements ON market_settlements(prediction_ref, market);
CREATE INDEX IF NOT EXISTS ix_market_settlements_game ON market_settlements(game_id);
CREATE TRIGGER IF NOT EXISTS trg_market_settlements_immutable BEFORE UPDATE ON market_settlements
BEGIN SELECT RAISE(ABORT, 'settlements are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_market_settlements_no_delete BEFORE DELETE ON market_settlements
BEGIN SELECT RAISE(ABORT, 'settlements cannot be deleted'); END;

-- pregame re-checks: each saved fixture prediction is re-run once shortly before tipoff with fresh injury
-- reports. Kept apart from predictions so the original (scored) prediction is never replaced. Append-only.
CREATE TABLE IF NOT EXISTS pregame_updates (
    update_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id    INTEGER NOT NULL UNIQUE REFERENCES predictions(prediction_id),
    game_id          TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    tipoff_utc       TEXT,
    home_win_prob    REAL NOT NULL,
    pred_home_pts    REAL,
    pred_away_pts    REAL,
    pred_total       REAL,
    pred_margin      REAL,
    lineup_complete  INTEGER,
    out_json         TEXT,
    details_json     TEXT
);
CREATE TRIGGER IF NOT EXISTS trg_pregame_updates_immutable BEFORE UPDATE ON pregame_updates
BEGIN SELECT RAISE(ABORT, 'pregame updates are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_pregame_updates_no_delete BEFORE DELETE ON pregame_updates
BEGIN SELECT RAISE(ABORT, 'pregame updates cannot be deleted'); END;

-- side-by-side monitoring (nba_edge.shadow): a challenger model predicts the same fixtures as the live model at
-- the same moment, without being shown or used. Lets the two be compared on identical games. Append-only.
CREATE TABLE IF NOT EXISTS shadow_predictions (
    game_id          TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    champion_version TEXT,
    champion_prediction_id INTEGER,
    created_at       TEXT NOT NULL,
    game_date        TEXT NOT NULL,
    home_team_id     INTEGER, away_team_id INTEGER,
    home_win_prob    REAL NOT NULL,              -- as it would have been shown (live adjustment applied, if any)
    raw_home_win_prob REAL,
    pred_home_pts    REAL, pred_away_pts REAL,
    PRIMARY KEY (game_id, model_version)
);
CREATE TRIGGER IF NOT EXISTS trg_shadow_predictions_immutable BEFORE UPDATE ON shadow_predictions
BEGIN SELECT RAISE(ABORT, 'shadow predictions are immutable'); END;

-- champion/challenger decisions (nba_edge.ml.champion_gate): every review of a challenger against the live model
-- on identical settled games, with the reasons it passed or failed. A promotion is only ever done by hand and
-- refers to a passed decision (or records why it was forced). Append-only.
CREATE TABLE IF NOT EXISTS model_decisions (
    decision_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    decided_at     TEXT NOT NULL,
    sport          TEXT NOT NULL,
    market         TEXT NOT NULL,
    champion       TEXT,
    challenger     TEXT NOT NULL,
    games          INTEGER NOT NULL,
    decision       TEXT NOT NULL,              -- passed / rejected / too_few_games / promoted / promotion_refused
    reasons_json   TEXT NOT NULL,
    metrics_json   TEXT,
    code_version   TEXT,
    refers_to      INTEGER                     -- the review a promotion relied on
);
CREATE TRIGGER IF NOT EXISTS trg_model_decisions_immutable BEFORE UPDATE ON model_decisions
BEGIN SELECT RAISE(ABORT, 'model decisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_model_decisions_no_delete BEFORE DELETE ON model_decisions
BEGIN SELECT RAISE(ABORT, 'model decisions cannot be deleted'); END;

-- other leagues (nba_edge/leagues): ESPN scoreboard games; odds are the latest captured before tipoff
CREATE TABLE IF NOT EXISTS league_games (
    league        TEXT NOT NULL,
    game_id       TEXT NOT NULL,
    season        INTEGER NOT NULL,
    game_date     TEXT NOT NULL,                 -- ESPN scoreboard date (US Eastern)
    tipoff_utc    TEXT,
    home_id       TEXT NOT NULL, home_name TEXT, home_abbr TEXT,
    away_id       TEXT NOT NULL, away_name TEXT, away_abbr TEXT,
    neutral       INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL,
    home_score    REAL, away_score REAL,
    spread_home   REAL, total_line REAL, ml_home REAL, ml_away REAL, odds_provider TEXT,
    ml_draw       REAL,                          -- soccer three-way moneyline
    total_over    REAL, total_under REAL,        -- prices at total_line (last pregame = closing)
    updated_at    TEXT NOT NULL,
    PRIMARY KEY (league, game_id)
);
CREATE INDEX IF NOT EXISTS ix_league_games_date ON league_games(league, game_date);

-- other leagues: per-game detail from ESPN game summaries (hockey: shots, shootout goals, main goalie)
-- and pregame probable starters from the scoreboard
CREATE TABLE IF NOT EXISTS league_game_stats (
    league TEXT NOT NULL, game_id TEXT NOT NULL,
    home_shots INTEGER, away_shots INTEGER, home_so INTEGER, away_so INTEGER,
    home_goalie_id TEXT, home_goalie TEXT, home_goalie_sa INTEGER, home_goalie_ga INTEGER,
    away_goalie_id TEXT, away_goalie TEXT, away_goalie_sa INTEGER, away_goalie_ga INTEGER,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (league, game_id)
);
CREATE TABLE IF NOT EXISTS league_probables (
    league TEXT NOT NULL, game_id TEXT NOT NULL,
    home_goalie_id TEXT, home_goalie TEXT, away_goalie_id TEXT, away_goalie TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (league, game_id)
);

-- tennis (nba_edge/leagues/tennis.py): what a match needs beside its row in league_games
CREATE TABLE IF NOT EXISTS tennis_matches (
    league TEXT NOT NULL, game_id TEXT NOT NULL,
    event_id TEXT NOT NULL, event TEXT, round TEXT, place TEXT,
    surface TEXT NOT NULL, best_of INTEGER NOT NULL,
    winner TEXT,                                 -- home / away, also after a retirement; NULL: no result
    home_games INTEGER, away_games INTEGER,      -- games won
    time_known INTEGER NOT NULL,                 -- 0: only the day is known, the time is a stand-in
    updated_at TEXT NOT NULL,
    PRIMARY KEY (league, game_id)
);

-- other leagues' predictions: one per game and model version, immutable except the outcome columns
CREATE TABLE IF NOT EXISTS league_predictions (
    prediction_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    league         TEXT NOT NULL,
    game_id        TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    model_version  TEXT NOT NULL,
    game_date      TEXT NOT NULL,
    tipoff_utc     TEXT,
    home_id TEXT NOT NULL, home_name TEXT, home_abbr TEXT,
    away_id TEXT NOT NULL, away_name TEXT, away_abbr TEXT,
    neutral        INTEGER NOT NULL DEFAULT 0,
    home_win_prob  REAL NOT NULL,
    pred_home_pts  REAL, pred_away_pts REAL, pred_margin REAL, pred_total REAL,
    home_games     INTEGER, away_games INTEGER,      -- games each team had played this season
    spread_home    REAL, total_line REAL, ml_home REAL, ml_away REAL, odds_provider TEXT,  -- at prediction time
    home_score     REAL, away_score REAL, correct INTEGER, settled_at TEXT,
    draw_prob      REAL, ml_draw REAL                -- soccer: P(draw) and draw price (NULL for two-way leagues)
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_league_predictions ON league_predictions(league, game_id, model_version);
CREATE TRIGGER IF NOT EXISTS trg_league_predictions_immutable
BEFORE UPDATE OF league, game_id, created_at, model_version, home_id, away_id, home_win_prob, pred_margin,
                 pred_total, spread_home, total_line, ml_home, ml_away, draw_prob, ml_draw ON league_predictions
BEGIN SELECT RAISE(ABORT, 'league predictions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_league_predictions_settle_once
BEFORE UPDATE OF home_score, away_score, correct, settled_at ON league_predictions WHEN OLD.settled_at IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'league prediction already settled'); END;
CREATE TRIGGER IF NOT EXISTS trg_league_predictions_no_delete BEFORE DELETE ON league_predictions
BEGIN SELECT RAISE(ABORT, 'league predictions cannot be deleted'); END;

-- soccer half-time scores (from ESPN game summaries) for first-half goal markets
CREATE TABLE IF NOT EXISTS league_halftime (
    league     TEXT NOT NULL,
    game_id    TEXT NOT NULL,
    home_ht    REAL, away_ht REAL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (league, game_id)
);

-- what happened in a finished soccer match besides its score (corners, cards, shots, goal minutes, players): nba_edge/match_facts.py,
-- as zlib-compressed JSON. It comes from the same ESPN summary as the half-time score
CREATE TABLE IF NOT EXISTS match_facts (
    league     TEXT NOT NULL,
    game_id    TEXT NOT NULL,
    facts      BLOB NOT NULL,
    counts     TEXT NOT NULL,                    -- corners, cards and so on of both teams, null where not known (JSON)
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (league, game_id)
);

-- the numbers behind the corners, cards, shots, goal time and player markets of an upcoming soccer match, as JSON: saved once,
-- together with its result prediction, and never changed or deleted (nba_edge/leagues/match_stats.py)
CREATE TABLE IF NOT EXISTS match_stats_predictions (
    league        TEXT NOT NULL,
    game_id       TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    model_version TEXT NOT NULL,
    numbers       TEXT NOT NULL,
    PRIMARY KEY (league, game_id)
);
CREATE TRIGGER IF NOT EXISTS trg_match_stats_predictions_immutable BEFORE UPDATE ON match_stats_predictions
BEGIN SELECT RAISE(ABORT, 'match stats predictions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_match_stats_predictions_no_delete BEFORE DELETE ON match_stats_predictions
BEGIN SELECT RAISE(ABORT, 'match stats predictions cannot be deleted'); END;

-- soccer goals value flags: first time a fixture's estimate beat the no-vig total price (append-only)
CREATE TABLE IF NOT EXISTS goals_flags (
    league     TEXT NOT NULL,
    game_id    TEXT NOT NULL,
    flagged_at TEXT NOT NULL,
    line       REAL NOT NULL,
    side       TEXT NOT NULL,                    -- over | under (of line)
    estimate   REAL NOT NULL,
    novig      REAL NOT NULL,
    price      REAL NOT NULL,
    PRIMARY KEY (league, game_id)
);
CREATE TRIGGER IF NOT EXISTS trg_goals_flags_immutable BEFORE UPDATE ON goals_flags
BEGIN SELECT RAISE(ABORT, 'goals flags are immutable'); END;

-- soccer goals predictions: the goals screener's estimate for each goals market, saved once per fixture, market and
-- method version about 36 hours before kick-off (like league_predictions), then settled once from the final score.
-- Immutable except the outcome columns; never deleted.
CREATE TABLE IF NOT EXISTS goals_predictions (
    goals_prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    league         TEXT NOT NULL,
    game_id        TEXT NOT NULL,
    market         TEXT NOT NULL,                -- goals screener code: o05 o15 o25 u35 u45 u55 btts h1o05
    created_at     TEXT NOT NULL,
    model_version  TEXT NOT NULL,
    game_date      TEXT,
    tipoff_utc     TEXT,
    home_id TEXT, home_name TEXT, away_id TEXT, away_name TEXT,
    prob           REAL NOT NULL,                -- the screener's estimate at that moment
    passes         INTEGER,                      -- screens passed (0-6; NULL with too little form)
    form_games     INTEGER,
    league_goals   REAL,                         -- competition goals per game behind the estimate
    total_line     REAL, price REAL, odds_provider TEXT,  -- price at prediction time (Over 2.5 / Under 3.5 at the line)
    home_score     REAL, away_score REAL, home_ht REAL, away_ht REAL, hit INTEGER, settled_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_goals_predictions ON goals_predictions(league, game_id, market, model_version);
CREATE TRIGGER IF NOT EXISTS trg_goals_predictions_immutable
BEFORE UPDATE OF league, game_id, market, created_at, model_version, game_date, tipoff_utc, home_id, home_name,
                 away_id, away_name, prob, passes, form_games, league_goals, total_line, price, odds_provider
ON goals_predictions
BEGIN SELECT RAISE(ABORT, 'goals predictions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_goals_predictions_settle_once
BEFORE UPDATE OF home_score, away_score, home_ht, away_ht, hit, settled_at ON goals_predictions
WHEN OLD.settled_at IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'goals prediction already settled'); END;
CREATE TRIGGER IF NOT EXISTS trg_goals_predictions_no_delete BEFORE DELETE ON goals_predictions
BEGIN SELECT RAISE(ABORT, 'goals predictions cannot be deleted'); END;

-- football odds history (part 4): ESPN's opening price once, then each change of the current pre-kickoff price.
-- kind: open (the feed's own opening price, recorded the first time we see the game) | current (as captured)
CREATE TABLE IF NOT EXISTS football_odds_history (
    league       TEXT NOT NULL,
    game_id      TEXT NOT NULL,
    kind         TEXT NOT NULL CHECK (kind IN ('open','current')),
    recorded_at  TEXT NOT NULL,
    provider     TEXT,
    ml_home      REAL, ml_draw REAL, ml_away REAL,
    total_line   REAL, total_over REAL, total_under REAL,
    PRIMARY KEY (league, game_id, kind, recorded_at)
);

-- phone notifications already sent (e.g. one line-move alert per prediction and direction)
CREATE TABLE IF NOT EXISTS notification_log (
    key         TEXT PRIMARY KEY,
    sent_at_utc TEXT NOT NULL
);

-- sharp closing lines (Pinnacle via OddsPapi's free historical endpoint): the benchmark for closing-line value.
-- first_odds / second_odds follow the ledger's side order: home/away (moneyline, spread), over/under (total).
-- line: HOME spread line or total line; NULL for moneyline (line_key '' then). One row per line Pinnacle offered.
CREATE TABLE IF NOT EXISTS sharp_closes (
    game_id             TEXT NOT NULL,
    source              TEXT NOT NULL,              -- oddspapi
    bookmaker           TEXT NOT NULL,              -- pinnacle / pinnacle+30
    market              TEXT NOT NULL CHECK (market IN ('moneyline','spread','total')),
    line                REAL,
    line_key            TEXT NOT NULL,
    first_odds          REAL NOT NULL,
    second_odds         REAL NOT NULL,
    closing_at_utc      TEXT,                       -- time of the last pre-game price used
    cutoff_utc          TEXT NOT NULL,              -- game start used as the cut-off
    external_fixture_id TEXT,
    fetched_at_utc      TEXT NOT NULL,
    PRIMARY KEY (game_id, source, bookmaker, market, line_key)
);
CREATE TABLE IF NOT EXISTS sharp_quotes (
    game_id             TEXT NOT NULL,
    bookmaker           TEXT NOT NULL,       -- book family: pinnacle, sportybet, betway ...
    market              TEXT NOT NULL CHECK (market IN ('moneyline','spread','total')),
    line                REAL,                -- home spread line / total line; NULL for moneyline
    line_key            TEXT NOT NULL,
    first_odds          REAL NOT NULL,       -- home (moneyline, spread) or over (total)
    second_odds         REAL NOT NULL,       -- away or under
    quoted_at_utc       TEXT,
    tipoff_utc          TEXT,
    external_fixture_id TEXT,
    fetched_at_utc      TEXT NOT NULL,
    PRIMARY KEY (game_id, bookmaker, market, line_key)
);
CREATE TABLE IF NOT EXISTS sharp_fetch_log (
    external_fixture_id TEXT PRIMARY KEY,
    game_id             TEXT,
    status              TEXT NOT NULL,              -- ok | no_prices | unmatched | error
    detail              TEXT,
    fetched_at_utc      TEXT NOT NULL
);

-- the NBA's official injury report (PDFs published through the day): what was known BEFORE each game
CREATE TABLE IF NOT EXISTS injury_report_files (
    report_ts_et   TEXT PRIMARY KEY,                -- 'YYYY-MM-DD HH:MM' US Eastern, as published
    url            TEXT NOT NULL,
    entries        INTEGER NOT NULL,
    fetched_at_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS injury_report_entries (
    report_ts_et TEXT NOT NULL,
    game_date    TEXT NOT NULL,                     -- YYYY-MM-DD (US Eastern)
    game_time_et TEXT,
    matchup      TEXT,                              -- AWAY@HOME tricodes
    team         TEXT NOT NULL,                     -- tricode
    player_name  TEXT NOT NULL,                     -- 'Last, First'; '' for a team that had not submitted
    status       TEXT NOT NULL CHECK (status IN ('out','doubtful','questionable','probable','available','not_submitted')),
    reason       TEXT,
    PRIMARY KEY (report_ts_et, game_date, team, player_name)
);
CREATE INDEX IF NOT EXISTS ix_injury_entries_game ON injury_report_entries(game_date, team);

-- research log: one row per experiment (hypothesis, data window, baseline vs challenger, result). Recording only:
-- nothing here changes a champion model; promotion keeps its own gates.
CREATE TABLE IF NOT EXISTS research_experiments (
    experiment_id      TEXT PRIMARY KEY,                 -- EXP-YYYYMMDD-NNN
    created_at_utc     TEXT NOT NULL,
    sport              TEXT NOT NULL,                    -- nba, football, ...
    market             TEXT NOT NULL,                    -- moneyline, 1x2_home, btts, ...
    hypothesis         TEXT NOT NULL,
    baseline           TEXT NOT NULL,                    -- name of the model compared against
    challenger         TEXT NOT NULL,
    data_start         TEXT,                             -- first test date (YYYY-MM-DD)
    data_end           TEXT,
    status             TEXT NOT NULL CHECK (status IN ('planned','done','failed')),
    n_test             INTEGER,
    baseline_json      TEXT,                             -- metrics on the identical test rows
    challenger_json    TEXT,
    comparison_json    TEXT,                             -- paired bootstrap of the Brier / log-loss differences
    verdict            TEXT CHECK (verdict IN ('better','worse','no_clear_difference','too_few_games')),
    code_version       TEXT,
    notes              TEXT,
    completed_at_utc   TEXT
);

CREATE TABLE IF NOT EXISTS team_game_features (
    game_id     TEXT    NOT NULL,
    team_id     INTEGER NOT NULL,
    season      TEXT    NOT NULL,
    game_date   TEXT    NOT NULL,
    feature_json TEXT   NOT NULL,
    computed_at TEXT    NOT NULL,
    PRIMARY KEY (game_id, team_id)
);

-- part 3: lineups and availability. Snapshots of announced lineups (nba.com daily lineups, ESPN football line-ups),
-- each with its source, the source's own time and when it was retrieved. Append-only: a new announcement is a new row.
CREATE TABLE IF NOT EXISTS lineup_snapshots (
    snapshot_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    sport          TEXT NOT NULL,                    -- nba | football
    league         TEXT NOT NULL,
    game_id        TEXT NOT NULL,
    team           TEXT NOT NULL,                    -- tricode (NBA) or team name (football)
    side           TEXT CHECK (side IN ('home','away')),
    player_id      TEXT,
    player_name    TEXT NOT NULL,
    position       TEXT,
    starter        INTEGER NOT NULL DEFAULT 0,
    lineup_status  TEXT NOT NULL CHECK (lineup_status IN ('confirmed','expected')),
    roster_status  TEXT,                             -- active | inactive | substitute | NULL when not given
    formation      TEXT,
    source         TEXT NOT NULL,
    source_ts      TEXT,                             -- the source's own time stamp, when it gives one
    fetched_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_lineup_snapshots_game ON lineup_snapshots(sport, game_id, team, fetched_at);
CREATE TRIGGER IF NOT EXISTS trg_lineup_snapshots_immutable BEFORE UPDATE ON lineup_snapshots
BEGIN SELECT RAISE(ABORT, 'lineup snapshots are immutable'); END;

-- football injuries and suspensions as a free source states them (ESPN match summary). Never inferred.
CREATE TABLE IF NOT EXISTS availability_records (
    record_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    sport          TEXT NOT NULL,
    league         TEXT NOT NULL,
    game_id        TEXT,
    team           TEXT NOT NULL,
    player_name    TEXT NOT NULL,
    position       TEXT,
    status         TEXT NOT NULL CHECK (status IN ('available','out','suspended','doubtful','questionable','probable','unknown')),
    reason         TEXT,
    source         TEXT NOT NULL,
    source_ts      TEXT,
    fetched_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_availability_records_game ON availability_records(sport, game_id, team);
CREATE TRIGGER IF NOT EXISTS trg_availability_records_immutable BEFORE UPDATE ON availability_records
BEGIN SELECT RAISE(ABORT, 'availability records are immutable'); END;

-- prediction revisions: a re-calculation after the original pre-match prediction (confirmed lineup, a change in
-- player availability, a scheduled re-check). The original prediction is never changed; each revision is a new
-- row here, so the history can be audited. Append-only.
CREATE TABLE IF NOT EXISTS prediction_revisions (
    revision_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    sport            TEXT NOT NULL,
    league           TEXT NOT NULL,
    prediction_id    INTEGER NOT NULL,               -- the original prediction (predictions / league_predictions)
    game_id          TEXT NOT NULL,
    revision_no      INTEGER NOT NULL,
    created_at       TEXT NOT NULL,
    trigger          TEXT NOT NULL CHECK (trigger IN ('confirmed_lineup','availability_change','scheduled_recheck','confirmed_xi')),
    model_version    TEXT,
    home_win_prob    REAL,
    draw_prob        REAL,
    away_win_prob    REAL,
    pred_home_pts    REAL,
    pred_away_pts    REAL,
    lineup_complete  INTEGER,
    confidence_level TEXT,
    fingerprint      TEXT NOT NULL,
    details_json     TEXT,
    UNIQUE (sport, prediction_id, revision_no)
);
CREATE INDEX IF NOT EXISTS ix_prediction_revisions_game ON prediction_revisions(sport, game_id);
CREATE TRIGGER IF NOT EXISTS trg_prediction_revisions_immutable BEFORE UPDATE ON prediction_revisions
BEGIN SELECT RAISE(ABORT, 'prediction revisions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS trg_prediction_revisions_no_delete BEFORE DELETE ON prediction_revisions
BEGIN SELECT RAISE(ABORT, 'prediction revisions cannot be deleted'); END;
"""
