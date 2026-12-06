"""One-time data migrations for rows already stored.

derived_fields_v2
    Re-derives ``season`` from SEASON_ID (fixes Aug-2020 bubble games that a
    date-only rule filed under 2020-21) and resolves the designated home team
    for neutral-site games whose MATCHUP reads "AAA @ BBB" on both rows.
    Row hashes are recomputed so duplicate detection keeps working.
"""

from __future__ import annotations

import sqlite3

import pandas as pd

MIGRATION_KEY = "migration_derived_fields_v2"


def _fixtures_allow_cancelled(conn: sqlite3.Connection) -> None:
    """fixtures_v2: older fixtures tables lack the 'cancelled' status in their CHECK constraint."""
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='fixtures'").fetchone()
    if not row or "'cancelled'" in row[0]:
        return
    new_sql = row[0].replace("'postponed')", "'postponed','cancelled')").replace(
        "CREATE TABLE fixtures", "CREATE TABLE fixtures_v2", 1)
    conn.execute(new_sql)
    conn.execute("INSERT INTO fixtures_v2 SELECT * FROM fixtures")
    conn.execute("DROP TABLE fixtures")
    conn.execute("ALTER TABLE fixtures_v2 RENAME TO fixtures")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_fixtures_date ON fixtures(game_date)")


def _predictions_settlement_source(conn: sqlite3.Connection) -> None:
    """predictions_v2: add settlement_source (existing rows keep NULL) and protect it with the settle-once trigger."""
    cols = [r[1] for r in conn.execute("PRAGMA table_info(predictions)")]
    if not cols or "settlement_source" in cols:
        return
    conn.execute("ALTER TABLE predictions ADD COLUMN settlement_source TEXT")
    conn.execute("DROP TRIGGER IF EXISTS trg_predictions_settle_once")
    conn.execute("""CREATE TRIGGER trg_predictions_settle_once
        BEFORE UPDATE OF actual_home_pts, actual_away_pts, actual_winner, correct, settled_at, settlement_source
        ON predictions WHEN OLD.settled_at IS NOT NULL
        BEGIN SELECT RAISE(ABORT, 'prediction already settled; outcomes are immutable'); END""")


def _odds_observations_backfill(conn: sqlite3.Connection) -> None:
    """odds_observations_v1: give every pre-existing snapshot its certain first-capture observation.
    Re-confirmations by earlier refreshes were not recorded and are NOT guessed."""
    if conn.execute("SELECT 1 FROM schema_meta WHERE key='migration_odds_observations_v1'").fetchone():
        return
    conn.execute("""INSERT OR IGNORE INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind)
                    SELECT snapshot_id, refresh_id, captured_at_utc, 'first_capture' FROM odds_snapshots""")
    conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('migration_odds_observations_v1', 'done')")


def _league_three_way(conn: sqlite3.Connection) -> None:
    """Soccer: draw price on league_games, draw probability and price on league_predictions (immutable)."""
    games = [r[1] for r in conn.execute("PRAGMA table_info(league_games)")]
    if games and "ml_draw" not in games:
        conn.execute("ALTER TABLE league_games ADD COLUMN ml_draw REAL")
    for col in ("total_over", "total_under"):   # soccer goals prices
        if games and col not in games:
            conn.execute(f"ALTER TABLE league_games ADD COLUMN {col} REAL")
    preds = [r[1] for r in conn.execute("PRAGMA table_info(league_predictions)")]
    if not preds or "draw_prob" in preds:
        return
    conn.execute("ALTER TABLE league_predictions ADD COLUMN draw_prob REAL")
    conn.execute("ALTER TABLE league_predictions ADD COLUMN ml_draw REAL")
    conn.execute("DROP TRIGGER IF EXISTS trg_league_predictions_immutable")
    conn.execute("""CREATE TRIGGER trg_league_predictions_immutable
        BEFORE UPDATE OF league, game_id, created_at, model_version, home_id, away_id, home_win_prob, pred_margin,
                         pred_total, spread_home, total_line, ml_home, ml_away, draw_prob, ml_draw ON league_predictions
        BEGIN SELECT RAISE(ABORT, 'league predictions are immutable'); END""")


def run_migrations(conn: sqlite3.Connection) -> int:
    _league_three_way(conn)
    _fixtures_allow_cancelled(conn)
    _odds_observations_backfill(conn)
    _predictions_settlement_source(conn)
    done = conn.execute("SELECT value FROM schema_meta WHERE key=?", (MIGRATION_KEY,)).fetchone()
    if done:
        return 0
    from nba_edge.ingestion.csv_importer import _row_hashes
    from nba_edge.ingestion.schema_map import parse_matchup, season_from_id

    df = pd.read_sql_query("SELECT * FROM team_games", conn)
    changed = 0
    if not df.empty:
        new = df.copy()
        sid = season_from_id(new["season_id"])
        new["season"] = sid.fillna(new["season"]).astype(object)

        mp = parse_matchup(new["matchup"].fillna(""))
        listed_home = ((mp["matchup_team"] != new["team_abbreviation"])
                       & (mp["opponent_abbreviation"] == new["team_abbreviation"])
                       & (mp["is_home"] == 0)).fillna(False).to_numpy()
        new.loc[listed_home, "is_home"] = 1
        new.loc[listed_home, "opponent_abbreviation"] = mp.loc[listed_home, "matchup_team"].to_numpy()

        diff = (new["season"] != df["season"]) | listed_home
        if diff.any():
            sub = new[diff].copy()
            sub["row_hash"] = _row_hashes(sub)
            conn.executemany(
                "UPDATE team_games SET season=?, is_home=?, opponent_abbreviation=?, row_hash=? "
                "WHERE game_id=? AND team_id=?",
                [(r.season, None if pd.isna(r.is_home) else int(r.is_home), r.opponent_abbreviation,
                  r.row_hash, r.game_id, int(r.team_id)) for r in sub.itertuples()],
            )
            changed = int(diff.sum())
            # season labels changed -> derived features are stale
            conn.execute("DELETE FROM team_game_features")
    conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)", (MIGRATION_KEY, str(changed)))
    return changed
