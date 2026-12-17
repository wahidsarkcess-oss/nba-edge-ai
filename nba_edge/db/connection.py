"""SQLite connection helpers.

Connections are short-lived (opened per operation) because Streamlit runs
each session in its own thread and sqlite3 connections are not shareable
across threads.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from nba_edge.config import get_db_path
from nba_edge.db.schema import DDL, SCHEMA_VERSION


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def get_connection(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a connection that commits on success and rolls back on error."""
    conn = _connect(path or get_db_path())
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path: Path | None = None) -> Path:
    """Create all tables if missing. Safe to call repeatedly."""
    db_path = path or get_db_path()
    with get_connection(db_path) as conn:
        conn.executescript(DDL)
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        from nba_edge.db.migrations import run_migrations
        run_migrations(conn)
    return db_path


def read_sql(query: str, params: tuple | dict = (), path: Path | None = None) -> pd.DataFrame:
    with get_connection(path) as conn:
        return pd.read_sql_query(query, conn, params=params)


PRESERVED_ON_RESET = ("predictions", "odds_refresh_log", "odds_snapshots", "market_quotes", "market_mapping_issues",
                      "market_event_mappings", "market_assessments", "pipeline_runs", "pipeline_operations",
                      "odds_observations", "evidence_audit", "evidence_alerts", "market_predictions",
                      "market_settlements", "research_experiments", "prediction_revisions",
                      "lineup_snapshots", "availability_records")  # permanent records: predictions, odds, research


def reset_db(path: Path | None = None) -> None:
    """Drop every data table (except the permanent prediction history) and recreate an empty schema."""
    db_path = path or get_db_path()
    with get_connection(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        for t in tables:
            if t in PRESERVED_ON_RESET:
                continue
            conn.execute(f'DROP TABLE IF EXISTS "{t}"')
    init_db(db_path)


def db_summary(path: Path | None = None) -> dict:
    """Headline counts for dashboards."""
    with get_connection(path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*)                       AS team_rows,
                   COUNT(DISTINCT game_id)        AS games,
                   COUNT(DISTINCT team_id)        AS teams,
                   COUNT(DISTINCT season)         AS seasons,
                   MIN(game_date)                 AS first_date,
                   MAX(game_date)                 AS last_date
            FROM team_games
            """
        ).fetchone()
        imports = conn.execute("SELECT COUNT(*) FROM imports").fetchone()[0]
        features = conn.execute("SELECT COUNT(*) FROM team_game_features").fetchone()[0]
    out = dict(row)
    out["imports"] = imports
    out["feature_rows"] = features
    return out
