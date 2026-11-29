"""Storage for other leagues' games (table ``league_games``)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql

COLS = ["league", "game_id", "season", "game_date", "tipoff_utc", "home_id", "home_name", "home_abbr", "away_id",
        "away_name", "away_abbr", "neutral", "status", "home_score", "away_score", "spread_home", "total_line",
        "ml_home", "ml_away", "odds_provider"]
KEEP_IF_MISSING = ("spread_home", "total_line", "ml_home", "ml_away", "odds_provider", "home_score", "away_score")


def upsert_games(rows: list[dict], db_path: Path | None = None) -> int:
    """Insert or update games. Odds and scores already stored are kept when a newer payload lacks them
    (ESPN drops odds once a game is over)."""
    if not rows:
        return 0
    init_db(db_path)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    sets = ", ".join(f"{c}=COALESCE(excluded.{c}, league_games.{c})" if c in KEEP_IF_MISSING else f"{c}=excluded.{c}"
                     for c in COLS if c not in ("league", "game_id")) + ", updated_at=excluded.updated_at"
    sql = (f"INSERT INTO league_games({','.join(COLS)}, updated_at) VALUES ({','.join('?' * (len(COLS) + 1))}) "
           f"ON CONFLICT(league, game_id) DO UPDATE SET {sets}")
    with get_connection(db_path) as conn:
        conn.executemany(sql, [tuple(r.get(c) for c in COLS) + (now,) for r in rows])
    return len(rows)


def load_games(league: str, db_path: Path | None = None, finals_only: bool = False) -> pd.DataFrame:
    init_db(db_path)
    q = "SELECT * FROM league_games WHERE league = ?" + (" AND status = 'final'" if finals_only else "")
    return read_sql(q + " ORDER BY game_date, tipoff_utc, game_id", (league,), path=db_path)
