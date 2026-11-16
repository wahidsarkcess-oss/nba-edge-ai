"""Totals market-comparison schema (Phase E4; additive; applied ONLY by the explicit migration
``python -m nba_edge.totals.cli migrate --unit comparisons``). Requires the Phase D totals schema.

totals_market_comparisons   one immutable row per (totals prediction, bookmaker): the decision-time evidence the
                            prediction actually used (E3) and that bookmaker's closing evidence, each linked to the
                            exact odds snapshot and observation. Never UPDATEd or DELETEd; a re-run that finds
                            different evidence reports a conflict instead of overwriting.

Lines and prices of different bookmakers are never combined: every row is one bookmaker. Model probabilities
(``model_prob_*``) and bookmaker no-vig probabilities (``*_no_vig_*``) are separate columns. Nothing here computes
profit, ROI or an edge.

Temporal rules are enforced by CHECK constraints as well as by the generator:
    decision  observed at or before the prediction time, captured at or before that observation, before tipoff
    closing   captured at or before its observation, observed strictly before tipoff and no more than
              closing_max_gap_minutes before it
"""

from __future__ import annotations

import sqlite3

from nba_edge.totals import schema as prediction_schema

SCHEMA_KEY = "totals_market_comparisons_v1"
BACKUP_LABEL = "totals_comparisons_migration"
REQUIRES = (prediction_schema,)
TABLES = ("totals_market_comparisons",)
VIEWS: tuple[str, ...] = ()
TRIGGERS = ("trg_totals_market_comparisons_immutable", "trg_totals_market_comparisons_no_delete")
INDEXES = ("ix_totals_market_comparisons_prediction", "ix_totals_market_comparisons_game")

_SIDE_COLUMNS = ("snapshot_id", "payload_hash", "line", "over_odds", "under_odds", "captured_at_utc",
                 "observed_at_utc", "implied_over", "implied_under", "overround", "no_vig_over", "no_vig_under")


def _all_or_none(side: str, extra: tuple[str, ...] = ()) -> str:
    cols = [f"{side}_{c}" for c in _SIDE_COLUMNS] + list(extra)
    return (f"(({' AND '.join(c + ' IS NULL' for c in cols)}) OR "
            f"({' AND '.join(c + ' IS NOT NULL' for c in cols)}))")


_DECISION_MODEL = ("model_prob_over_at_decision", "model_prob_under_at_decision", "model_prob_push_at_decision")
_CLOSING_MODEL = ("model_prob_over_at_closing", "model_prob_under_at_closing", "model_prob_push_at_closing")


def _side_columns(side: str) -> str:
    return f"""
    {side}_snapshot_id      INTEGER REFERENCES odds_snapshots(snapshot_id),
    {side}_payload_hash     TEXT,
    {side}_line             REAL,
    {side}_over_odds        REAL CHECK ({side}_over_odds IS NULL OR {side}_over_odds > 1),
    {side}_under_odds       REAL CHECK ({side}_under_odds IS NULL OR {side}_under_odds > 1),
    {side}_captured_at_utc  TEXT,
    {side}_observed_at_utc  TEXT,
    {side}_implied_over     REAL,
    {side}_implied_under    REAL,
    {side}_overround        REAL,
    {side}_no_vig_over      REAL,
    {side}_no_vig_under     REAL,"""


def _probs_ok(cols: tuple[str, ...]) -> str:
    o, u, p = cols
    return (f"(({o} IS NULL AND {u} IS NULL AND {p} IS NULL) OR ({o} BETWEEN 0 AND 1 AND {u} BETWEEN 0 AND 1 AND "
            f"{p} BETWEEN 0 AND 1 AND abs({o} + {u} + {p} - 1) < 1e-6))")


DDL_STATEMENTS = (
    f"""CREATE TABLE IF NOT EXISTS totals_market_comparisons (
    comparison_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id              INTEGER NOT NULL REFERENCES totals_predictions(prediction_id),
    game_id                    TEXT    NOT NULL,
    bookmaker                  TEXT    NOT NULL,                 -- canonical allowlisted name; one bookmaker per row
    created_at_utc             TEXT    NOT NULL,
    evidence_version           TEXT    NOT NULL,
    evidence_sha256            TEXT    NOT NULL,                 -- canonical hash of every evidence column
    status                     TEXT    NOT NULL CHECK (status IN ('complete','decision_only','closing_only')),
    prediction_created_at_utc  TEXT    NOT NULL,
    tipoff_utc                 TEXT    NOT NULL,
    decision_max_age_minutes   INTEGER NOT NULL CHECK (decision_max_age_minutes > 0),
    closing_max_gap_minutes    INTEGER NOT NULL CHECK (closing_max_gap_minutes > 0),
    pred_total                 REAL    NOT NULL,                 -- the prediction's projection (never a line)
    {_side_columns("decision")}
    model_prob_over_at_decision  REAL, model_prob_under_at_decision REAL, model_prob_push_at_decision REAL,
    {_side_columns("closing")}
    model_prob_over_at_closing   REAL, model_prob_under_at_closing  REAL, model_prob_push_at_closing  REAL,
    line_move                  REAL,                             -- closing_line - decision_line
    over_odds_move             REAL,                             -- closing - decision decimal odds
    under_odds_move            REAL,
    no_vig_over_move           REAL,                             -- closing - decision no-vig P(over)
    same_snapshot              INTEGER CHECK (same_snapshot IS NULL OR same_snapshot IN (0, 1)),
    provenance_json            TEXT    NOT NULL,                 -- per side: provider, refresh, source, file, URLs
    details_json               TEXT,
    UNIQUE (prediction_id, bookmaker),
    CHECK (prediction_created_at_utc < tipoff_utc),
    CHECK ({_all_or_none("decision", _DECISION_MODEL)}),
    CHECK ({_all_or_none("closing")}),
    CHECK ({_probs_ok(_DECISION_MODEL)}),
    CHECK ({_probs_ok(_CLOSING_MODEL)}),
    CHECK (closing_line IS NOT NULL OR model_prob_over_at_closing IS NULL),
    CHECK ((status = 'complete' AND decision_snapshot_id IS NOT NULL AND closing_snapshot_id IS NOT NULL)
        OR (status = 'decision_only' AND decision_snapshot_id IS NOT NULL AND closing_snapshot_id IS NULL)
        OR (status = 'closing_only' AND decision_snapshot_id IS NULL AND closing_snapshot_id IS NOT NULL)),
    CHECK (decision_snapshot_id IS NULL OR (decision_captured_at_utc <= decision_observed_at_utc
        AND decision_observed_at_utc <= prediction_created_at_utc AND decision_observed_at_utc < tipoff_utc)),
    CHECK (closing_snapshot_id IS NULL OR (closing_captured_at_utc <= closing_observed_at_utc
        AND closing_observed_at_utc < tipoff_utc
        AND (julianday(tipoff_utc) - julianday(closing_observed_at_utc)) * 1440 <= closing_max_gap_minutes + 1e-6)),
    CHECK (decision_snapshot_id IS NULL OR abs(decision_no_vig_over + decision_no_vig_under - 1) < 1e-6),
    CHECK (closing_snapshot_id IS NULL OR abs(closing_no_vig_over + closing_no_vig_under - 1) < 1e-6),
    CHECK ((status = 'complete' AND line_move IS NOT NULL AND over_odds_move IS NOT NULL
            AND under_odds_move IS NOT NULL AND no_vig_over_move IS NOT NULL AND same_snapshot IS NOT NULL
            AND abs(line_move - (closing_line - decision_line)) < 1e-9
            AND abs(over_odds_move - (closing_over_odds - decision_over_odds)) < 1e-9
            AND abs(under_odds_move - (closing_under_odds - decision_under_odds)) < 1e-9
            AND abs(no_vig_over_move - (closing_no_vig_over - decision_no_vig_over)) < 1e-9
            AND same_snapshot = (decision_snapshot_id = closing_snapshot_id))
        OR (status <> 'complete' AND line_move IS NULL AND over_odds_move IS NULL AND under_odds_move IS NULL
            AND no_vig_over_move IS NULL AND same_snapshot IS NULL))
)""",
    "CREATE INDEX IF NOT EXISTS ix_totals_market_comparisons_prediction ON totals_market_comparisons(prediction_id)",
    "CREATE INDEX IF NOT EXISTS ix_totals_market_comparisons_game ON totals_market_comparisons(game_id)",
    """CREATE TRIGGER IF NOT EXISTS trg_totals_market_comparisons_immutable BEFORE UPDATE ON totals_market_comparisons
BEGIN SELECT RAISE(ABORT, 'totals market comparisons are immutable'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_totals_market_comparisons_no_delete BEFORE DELETE ON totals_market_comparisons
BEGIN SELECT RAISE(ABORT, 'totals market comparisons cannot be deleted'); END""",
)


def is_applied(conn: sqlite3.Connection) -> bool:
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    return set(TABLES) | set(VIEWS) | set(TRIGGERS) <= names


def apply(conn: sqlite3.Connection, now_utc: str) -> None:
    """Create the comparison objects inside the caller's transaction (all IF NOT EXISTS) and record the marker."""
    if not prediction_schema.is_applied(conn):
        raise prediction_schema.TotalsSchemaMissing()
    for stmt in DDL_STATEMENTS:
        conn.execute(stmt)
    conn.execute("INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)", (SCHEMA_KEY, now_utc))


class ComparisonSchemaMissing(RuntimeError):
    def __init__(self):
        super().__init__("totals market-comparison table is not installed; run `python -m nba_edge.totals.cli "
                         "migrate --unit comparisons` (approved migration) first")


def require(conn: sqlite3.Connection) -> None:
    prediction_schema.require(conn)
    if not is_applied(conn):
        raise ComparisonSchemaMissing()
