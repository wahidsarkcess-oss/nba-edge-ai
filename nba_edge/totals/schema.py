"""Totals tracking schema (additive; applied ONLY by the explicit migration ``nba_edge.totals.cli migrate``).

It is deliberately NOT part of ``nba_edge.db.schema.DDL``: that DDL runs on every ``init_db()`` (app start and every
scheduler job), so adding the tables there would migrate the live database implicitly on deploy.

totals_predictions   one immutable row per prediction. Repeated predictions of the same game (same or another
                     model version) are new rows; earlier rows are never replaced. No UPDATE, no DELETE.
totals_settlements   at most one immutable outcome per prediction: 'final' (verified final score) or 'cancelled'
                     (official cancellation -> void). Pending situations (not started, in progress, postponed,
                     awaiting results, unverified) are evaluated at read time and never stored as outcomes.
totals_prediction_status  view: prediction + status (open / settled / void) + errors.

Over / under / push probabilities are stored only against a GENUINE recorded bookmaker total line (market_*
columns, linked to an odds snapshot). Without one they are NULL; the residual distribution is stored instead so a
probability for any line can be reproduced later.
"""

from __future__ import annotations

import sqlite3

SCHEMA_KEY = "totals_schema_v1"
TABLES = ("totals_predictions", "totals_settlements")
VIEWS = ("totals_prediction_status",)
INDEXES = ("ix_totals_predictions_game", "ix_totals_predictions_date")
TRIGGERS = ("trg_totals_predictions_immutable", "trg_totals_predictions_no_delete",
            "trg_totals_settlements_immutable", "trg_totals_settlements_no_delete")

DDL_STATEMENTS = (
    """CREATE TABLE IF NOT EXISTS totals_predictions (
    prediction_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id                TEXT    NOT NULL,
    game_date              TEXT    NOT NULL,                 -- US Eastern calendar date of the fixture
    tipoff_utc             TEXT    NOT NULL,                 -- scheduled tipoff at prediction time
    home_team_id           INTEGER NOT NULL,
    away_team_id           INTEGER NOT NULL,
    home_team              TEXT    NOT NULL,
    away_team              TEXT    NOT NULL,
    created_at_utc         TEXT    NOT NULL,
    model_name             TEXT    NOT NULL,
    model_version          TEXT    NOT NULL,
    model_artifact         TEXT    NOT NULL,                 -- path of model.joblib relative to the project root
    model_artifact_sha256  TEXT    NOT NULL,
    feature_version        TEXT,
    data_through           TEXT,                             -- latest game date in the history used for features
    pred_home_pts          REAL    NOT NULL,
    pred_away_pts          REAL    NOT NULL,
    pred_total             REAL    NOT NULL,
    pred_margin            REAL    NOT NULL,
    interval_level         REAL    NOT NULL CHECK (interval_level > 0 AND interval_level < 1),
    total_lo REAL NOT NULL, total_hi REAL NOT NULL, margin_lo REAL NOT NULL, margin_hi REAL NOT NULL,
    home_lo REAL NOT NULL, home_hi REAL NOT NULL, away_lo REAL NOT NULL, away_hi REAL NOT NULL,
    residual_sd            REAL    NOT NULL CHECK (residual_sd > 0),
    distribution_method    TEXT    NOT NULL CHECK (distribution_method IN ('empirical','normal')),
    distribution_json      TEXT    NOT NULL,                 -- residual source + sha256, n, mean, sd, quantiles
    market_line            REAL,                             -- genuine bookmaker total line, else NULL
    market_bookmaker       TEXT,
    market_snapshot_id     INTEGER,
    market_over_odds       REAL CHECK (market_over_odds IS NULL OR market_over_odds > 1),
    market_under_odds      REAL CHECK (market_under_odds IS NULL OR market_under_odds > 1),
    market_captured_at_utc TEXT,
    prob_over              REAL,
    prob_under             REAL,
    prob_push              REAL,
    source                 TEXT    NOT NULL DEFAULT 'research',
    details_json           TEXT,
    CHECK (abs(pred_home_pts + pred_away_pts - pred_total) < 1e-6),
    CHECK (abs(pred_home_pts - pred_away_pts - pred_margin) < 1e-6),
    CHECK (total_lo <= pred_total AND pred_total <= total_hi),
    CHECK ((market_line IS NULL AND market_snapshot_id IS NULL AND market_bookmaker IS NULL
            AND market_over_odds IS NULL AND market_under_odds IS NULL AND market_captured_at_utc IS NULL)
        OR (market_line IS NOT NULL AND market_snapshot_id IS NOT NULL AND market_bookmaker IS NOT NULL
            AND market_captured_at_utc IS NOT NULL)),
    CHECK ((prob_over IS NULL AND prob_under IS NULL AND prob_push IS NULL AND market_line IS NULL)
        OR (market_line IS NOT NULL AND prob_over BETWEEN 0 AND 1 AND prob_under BETWEEN 0 AND 1
            AND prob_push BETWEEN 0 AND 1 AND abs(prob_over + prob_under + prob_push - 1) < 1e-6)),
    UNIQUE (game_id, model_version, created_at_utc)
)""",
    "CREATE INDEX IF NOT EXISTS ix_totals_predictions_game ON totals_predictions(game_id, model_version)",
    "CREATE INDEX IF NOT EXISTS ix_totals_predictions_date ON totals_predictions(game_date)",
    """CREATE TABLE IF NOT EXISTS totals_settlements (
    settlement_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id      INTEGER NOT NULL UNIQUE REFERENCES totals_predictions(prediction_id),
    settled_at_utc     TEXT    NOT NULL,
    outcome            TEXT    NOT NULL CHECK (outcome IN ('final','cancelled')),
    result_source      TEXT,                 -- results table | official final fixture | both (agreeing)
    final_game_date    TEXT,
    game_date_changed  INTEGER NOT NULL DEFAULT 0,   -- played on a different date than predicted (rescheduled)
    actual_home_pts    REAL, actual_away_pts REAL, actual_total REAL, actual_margin REAL,
    err_home           REAL, err_away REAL, err_total REAL, err_margin REAL,    -- predicted - actual
    total_in_interval  INTEGER, margin_in_interval INTEGER,
    pit_total          REAL,                 -- F(actual - projected) under the stored distribution
    market_result      TEXT CHECK (market_result IN ('over','under','push')),  -- vs the recorded genuine line
    model_lean         TEXT CHECK (model_lean IN ('over','under')),           -- higher model probability
    lean_result        TEXT CHECK (lean_result IN ('win','loss','push')),      -- only with line AND both prices
    details_json       TEXT,
    CHECK ((outcome = 'final' AND actual_home_pts IS NOT NULL AND actual_away_pts IS NOT NULL
            AND actual_total = actual_home_pts + actual_away_pts AND actual_margin = actual_home_pts - actual_away_pts)
        OR (outcome = 'cancelled' AND actual_home_pts IS NULL AND actual_away_pts IS NULL AND market_result IS NULL
            AND lean_result IS NULL))
)""",
    """CREATE TRIGGER IF NOT EXISTS trg_totals_predictions_immutable BEFORE UPDATE ON totals_predictions
BEGIN SELECT RAISE(ABORT, 'totals predictions are immutable; record a new prediction instead'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_totals_predictions_no_delete BEFORE DELETE ON totals_predictions
BEGIN SELECT RAISE(ABORT, 'totals prediction history cannot be deleted'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_totals_settlements_immutable BEFORE UPDATE ON totals_settlements
BEGIN SELECT RAISE(ABORT, 'totals settlements are immutable'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_totals_settlements_no_delete BEFORE DELETE ON totals_settlements
BEGIN SELECT RAISE(ABORT, 'totals settlements cannot be deleted'); END""",
    """CREATE VIEW IF NOT EXISTS totals_prediction_status AS
SELECT p.*, CASE WHEN s.outcome = 'final' THEN 'settled' WHEN s.outcome = 'cancelled' THEN 'void' ELSE 'open' END
       AS status,
       s.settled_at_utc, s.result_source, s.actual_home_pts, s.actual_away_pts, s.actual_total, s.actual_margin,
       s.err_home, s.err_away, s.err_total, s.err_margin, s.total_in_interval, s.margin_in_interval, s.pit_total,
       s.market_result, s.model_lean, s.lean_result, s.game_date_changed
FROM totals_predictions p LEFT JOIN totals_settlements s ON s.prediction_id = p.prediction_id""",
)


def is_applied(conn: sqlite3.Connection) -> bool:
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    return set(TABLES) | set(VIEWS) | set(TRIGGERS) <= names


def apply(conn: sqlite3.Connection, now_utc: str) -> None:
    """Create the totals objects inside the caller's transaction (all IF NOT EXISTS) and record the migration."""
    for stmt in DDL_STATEMENTS:
        conn.execute(stmt)
    conn.execute("INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)", (SCHEMA_KEY, now_utc))


class TotalsSchemaMissing(RuntimeError):
    def __init__(self):
        super().__init__("totals tables are not installed; run `python -m nba_edge.totals.cli migrate` (approved "
                         "migration) first")


def require(conn: sqlite3.Connection) -> None:
    if not is_applied(conn):
        raise TotalsSchemaMissing()
