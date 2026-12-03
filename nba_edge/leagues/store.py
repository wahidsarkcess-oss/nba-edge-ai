"""Storage for other leagues' games (table ``league_games``)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql

COLS = ["league", "game_id", "season", "game_date", "tipoff_utc", "home_id", "home_name", "home_abbr", "away_id",
        "away_name", "away_abbr", "neutral", "status", "home_score", "away_score", "spread_home", "total_line",
        "ml_home", "ml_away", "odds_provider", "ml_draw", "total_over", "total_under"]
ODDS = ("spread_home", "total_line", "ml_home", "ml_away", "odds_provider", "ml_draw", "total_over", "total_under")
KEEP_IF_MISSING = ODDS + ("home_score", "away_score")


def _set(c: str) -> str:
    if c in ODDS:   # odds only move before tipoff: the last pregame price is the closing price
        return (f"{c}=CASE WHEN excluded.status = 'scheduled' THEN COALESCE(excluded.{c}, league_games.{c}) "
                f"ELSE COALESCE(league_games.{c}, excluded.{c}) END")
    if c in KEEP_IF_MISSING:
        return f"{c}=COALESCE(excluded.{c}, league_games.{c})"
    return f"{c}=excluded.{c}"


def upsert_games(rows: list[dict], db_path: Path | None = None) -> int:
    """Insert or update games. Odds and scores already stored are kept when a newer payload lacks them
    (ESPN drops odds once a game is over)."""
    if not rows:
        return 0
    init_db(db_path)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    sets = ", ".join(_set(c) for c in COLS if c not in ("league", "game_id")) + ", updated_at=excluded.updated_at"
    sql = (f"INSERT INTO league_games({','.join(COLS)}, updated_at) VALUES ({','.join('?' * (len(COLS) + 1))}) "
           f"ON CONFLICT(league, game_id) DO UPDATE SET {sets}")
    with get_connection(db_path) as conn:
        conn.executemany(sql, [tuple(r.get(c) for c in COLS) + (now,) for r in rows])
    return len(rows)


def load_games(league: str, db_path: Path | None = None, finals_only: bool = False) -> pd.DataFrame:
    init_db(db_path)
    q = "SELECT * FROM league_games WHERE league = ?" + (" AND status = 'final'" if finals_only else "")
    return read_sql(q + " ORDER BY game_date, tipoff_utc, game_id", (league,), path=db_path)


STAT_COLS = ["home_shots", "away_shots", "home_so", "away_so", "home_goalie_id", "home_goalie", "home_goalie_sa",
             "home_goalie_ga", "away_goalie_id", "away_goalie", "away_goalie_sa", "away_goalie_ga"]


def upsert_stats(league: str, rows: list[dict], db_path: Path | None = None) -> int:
    if not rows:
        return 0
    init_db(db_path)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    cols = ["league", "game_id", *STAT_COLS, "fetched_at"]
    with get_connection(db_path) as conn:
        conn.executemany(f"INSERT OR REPLACE INTO league_game_stats({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                         [(league, r["game_id"], *[r.get(c) for c in STAT_COLS], now) for r in rows])
    return len(rows)


def upsert_probables(league: str, rows: list[dict], db_path: Path | None = None) -> int:
    """Latest probable starters per game; an empty payload never erases a known starter."""
    rows = [r for r in rows if r.get("home_goalie_id") or r.get("away_goalie_id")]
    if not rows:
        return 0
    init_db(db_path)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        conn.executemany(
            """INSERT INTO league_probables(league, game_id, home_goalie_id, home_goalie, away_goalie_id, away_goalie,
                   updated_at) VALUES (?,?,?,?,?,?,?)
               ON CONFLICT(league, game_id) DO UPDATE SET
                   home_goalie_id=COALESCE(excluded.home_goalie_id, home_goalie_id),
                   home_goalie=COALESCE(excluded.home_goalie, home_goalie),
                   away_goalie_id=COALESCE(excluded.away_goalie_id, away_goalie_id),
                   away_goalie=COALESCE(excluded.away_goalie, away_goalie), updated_at=excluded.updated_at""",
            [(league, r["game_id"], r.get("home_goalie_id"), r.get("home_goalie"), r.get("away_goalie_id"),
              r.get("away_goalie"), now) for r in rows])
    return len(rows)


def missing_stats(league: str, db_path: Path | None = None, limit: int | None = None) -> list[str]:
    """Final games without a summary row, newest first (recent games matter most while a backfill catches up)."""
    init_db(db_path)
    q = ("SELECT g.game_id FROM league_games g LEFT JOIN league_game_stats s ON s.league = g.league "
         "AND s.game_id = g.game_id WHERE g.league = ? AND g.status = 'final' AND s.game_id IS NULL "
         "ORDER BY g.game_date DESC, g.game_id DESC" + (f" LIMIT {int(limit)}" if limit else ""))
    return read_sql(q, (league,), path=db_path)["game_id"].tolist()


def load_stats(league: str, db_path: Path | None = None) -> pd.DataFrame:
    init_db(db_path)
    return read_sql("SELECT * FROM league_game_stats WHERE league = ?", (league,), path=db_path)
