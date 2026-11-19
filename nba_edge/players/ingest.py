"""Player game-log ingestion.

Source: NBA Stats LeagueGameFinder with player_or_team='P' (one row per player per
game, regular season). Raw responses are saved to data/raw/players/ before import
so every stored row is traceable. Duplicate (game_id, player_id) rows are skipped;
rows with impossible box scores (made > attempted, negative counts) are rejected.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from nba_edge.config import RAW_DIR, get_db_path
from nba_edge.db import get_connection, init_db
from nba_edge.ingestion.schema_map import normalise_game_id, season_from_id, season_label

PLAYER_RAW_DIR = RAW_DIR / "players"
STAT_COLS = ("min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl",
             "blk", "tov", "pf", "plus_minus")
REQUIRED = ("game_id", "player_id", "player_name", "team_id", "game_date", "min", "pts")
INSERT_COLS = ("game_id", "player_id", "player_name", "team_id", "team_abbreviation", "season", "game_date",
               *STAT_COLS, "source")


@dataclass
class PlayerImportReport:
    source: str
    rows_total: int = 0
    inserted: int = 0
    duplicates: int = 0
    invalid: int = 0
    message: str = ""


def normalise_player_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Return (clean frame, invalid-row mask, missing required columns)."""
    df = raw.rename(columns={c: str(c).strip().lower() for c in raw.columns})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return pd.DataFrame(), pd.Series(dtype=bool), missing
    out = pd.DataFrame(index=df.index)
    out["game_id"] = normalise_game_id(df["game_id"])
    out["player_id"] = pd.to_numeric(df["player_id"], errors="coerce").astype("Int64")
    out["player_name"] = df["player_name"].astype("string").str.strip()
    out["team_id"] = pd.to_numeric(df["team_id"], errors="coerce").astype("Int64")
    out["team_abbreviation"] = df.get("team_abbreviation", pd.Series(pd.NA, index=df.index)).astype("string")
    dates = pd.to_datetime(df["game_date"].astype("string"), errors="coerce", format="mixed")
    out["game_date"] = dates.dt.strftime("%Y-%m-%d")
    sid = season_from_id(df["season_id"]) if "season_id" in df else pd.Series(pd.NA, index=df.index, dtype="string")
    out["season"] = sid.fillna(season_label(dates))
    for c in STAT_COLS:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else float("nan")
    bad = (out["game_id"].isna() | out["player_id"].isna() | out["team_id"].isna() | dates.isna()
           | out["pts"].isna() | out["min"].isna())
    for made, att in (("fgm", "fga"), ("fg3m", "fg3a"), ("ftm", "fta")):
        bad |= (out[made] > out[att]).fillna(False)
    for c in ("min", "pts", "fgm", "fga", "reb", "ast", "stl", "blk", "tov"):
        bad |= (out[c] < 0).fillna(False)
    return out, bad.astype(bool), []


def import_player_frame(raw: pd.DataFrame, source: str, db_path: Path | None = None) -> PlayerImportReport:
    db_path = db_path or get_db_path()
    init_db(db_path)
    rep = PlayerImportReport(source, rows_total=len(raw))
    df, bad, missing = normalise_player_frame(raw)
    if missing:
        rep.message = "Missing required column(s): " + ", ".join(m.upper() for m in missing)
        rep.invalid = len(raw)
        return rep
    rep.invalid = int(bad.sum())
    df = df[~bad]
    dup_in_file = df.duplicated(["game_id", "player_id"])
    df = df[~dup_in_file].assign(source=source)
    rows = [tuple(None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in r)
            for r in df[list(INSERT_COLS)].itertuples(index=False, name=None)]
    with get_connection(db_path) as conn:
        before = conn.total_changes
        conn.executemany(f"INSERT OR IGNORE INTO player_games({','.join(INSERT_COLS)}) "
                         f"VALUES ({','.join('?' * len(INSERT_COLS))})", rows)
        rep.inserted = conn.total_changes - before
    rep.duplicates = int(dup_in_file.sum()) + (len(rows) - rep.inserted)
    rep.message = f"Inserted {rep.inserted:,} player-game rows."
    return rep


def import_player_csv(data: bytes, source_name: str, db_path: Path | None = None) -> PlayerImportReport:
    raw = pd.read_csv(io.BytesIO(data), dtype=str)
    return import_player_frame(raw, source=f"csv:{source_name}", db_path=db_path)


def fetch_player_season(season: str, season_type: str = "Regular Season", timeout: int = 60,
                        out_dir: Path = PLAYER_RAW_DIR, db_path: Path | None = None) -> tuple[Path | None, PlayerImportReport]:
    """Fetch and import player game logs. ``NBA_EDGE_DATA_SOURCE`` picks stats.nba.com, the CDN or auto."""
    from nba_edge.ingestion.cdn_source import data_source
    src = data_source()
    if src == "cdn":
        return fetch_player_season_cdn(season, season_type, out_dir=out_dir, db_path=db_path)
    try:
        return _fetch_player_season_stats(season, season_type, timeout, out_dir, db_path)
    except RuntimeError:
        if src != "auto":
            raise
        return fetch_player_season_cdn(season, season_type, out_dir=out_dir, db_path=db_path)


def fetch_player_season_cdn(season: str, season_type: str = "Regular Season", timeout: int = 30,
                            out_dir: Path = PLAYER_RAW_DIR,
                            db_path: Path | None = None) -> tuple[Path | None, PlayerImportReport]:
    """Incremental import from cdn.nba.com box scores: finished games without player rows yet."""
    from datetime import UTC, datetime

    from nba_edge.db import read_sql
    from nba_edge.ingestion import cdn_source

    init_db(db_path)
    have = set(read_sql("SELECT DISTINCT game_id FROM player_games WHERE season = ?", (season,),
                        path=db_path)["game_id"])
    try:
        df, info = cdn_source.collect(season, season_type, "player", have, timeout=timeout)
    except Exception as exc:
        raise RuntimeError(f"NBA CDN player request failed: {type(exc).__name__}: {exc}") from exc
    note = f" {len(info['failed'])} box score(s) failed: {info['failed'][:3]}" if info["failed"] else ""
    if df.empty:
        return None, PlayerImportReport("nba_cdn", message=f"No new finished games on the NBA CDN.{note}")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (f"nba_cdn_player_games_{season}_{season_type.lower().replace(' ', '_')}_"
                      f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}.csv")
    df.to_csv(path, index=False)
    raw = pd.read_csv(path, dtype=str)
    rep = import_player_frame(raw, source=f"nba_cdn:{path.name}", db_path=db_path)
    rep.message += note
    return path, rep


def _fetch_player_season_stats(season: str, season_type: str, timeout: int, out_dir: Path,
                               db_path: Path | None) -> tuple[Path, PlayerImportReport]:
    try:
        from nba_api.stats.endpoints import leaguegamefinder
        df = leaguegamefinder.LeagueGameFinder(
            player_or_team_abbreviation="P", season_nullable=season, season_type_nullable=season_type,
            league_id_nullable="00", timeout=timeout).get_data_frames()[0]
    except Exception as exc:
        raise RuntimeError(f"NBA Stats player request failed: {type(exc).__name__}: {exc}") from exc
    if df.empty:
        raise RuntimeError(f"No player games returned for {season} {season_type}.")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"nba_api_player_games_{season}_{season_type.lower().replace(' ', '_')}.csv"
    df["GAME_ID"] = df["GAME_ID"].astype(str)
    df.to_csv(path, index=False)
    raw = pd.read_csv(path, dtype=str)
    return path, import_player_frame(raw, source=f"nba_api:{path.name}", db_path=db_path)


def player_coverage(db_path: Path | None = None) -> pd.DataFrame:
    """Per-season counts of team games that have player box scores."""
    from nba_edge.db import read_sql
    # pre-aggregate player rows per (game, team) so the join never scans player_games per team row
    return read_sql("""
        SELECT t.season, COUNT(DISTINCT t.game_id) AS games,
               COUNT(DISTINCT CASE WHEN p.n IS NOT NULL THEN t.game_id END) AS games_with_players,
               COALESCE(SUM(p.n), 0) AS player_rows
        FROM team_games t
        LEFT JOIN (SELECT game_id, team_id, COUNT(*) AS n FROM player_games GROUP BY game_id, team_id) p
          ON p.game_id = t.game_id AND p.team_id = t.team_id
        GROUP BY t.season ORDER BY t.season""", path=db_path)
