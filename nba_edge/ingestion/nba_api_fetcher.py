"""Download real historical team game logs from stats.nba.com via ``nba_api``.

The response is saved verbatim as a CSV in ``data/raw/`` (so every imported
row is traceable to a source file) and then run through the normal CSV
import pipeline, including validation and duplicate detection.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from nba_edge.config import RAW_DIR
from nba_edge.ingestion.csv_importer import ImportReport, import_csv_file

SEASON_TYPES = ("Regular Season", "Playoffs", "PlayIn", "Pre Season")


def season_string(start_year: int) -> str:
    """2023 -> '2023-24'."""
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def available_seasons(first: int = 1996) -> list[str]:
    """Seasons with full box-score coverage on stats.nba.com, newest first."""
    today = date.today()
    current_start = today.year if today.month >= 8 else today.year - 1
    return [season_string(y) for y in range(current_start, first - 1, -1)]


def fetch_season_csv(season: str, season_type: str = "Regular Season", *,
                     out_dir: Path = RAW_DIR, timeout: int = 60) -> Path:
    """Fetch one season of team game logs and save to CSV. Returns the path.

    Raises ``RuntimeError`` with a readable message on network/API failure.
    """
    if season_type not in SEASON_TYPES:
        raise ValueError(f"season_type must be one of {SEASON_TYPES}")
    try:
        from nba_api.stats.endpoints import leaguegamefinder
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("nba_api is not installed in this environment") from exc

    try:
        finder = leaguegamefinder.LeagueGameFinder(
            player_or_team_abbreviation="T",
            season_nullable=season,
            season_type_nullable=season_type,
            league_id_nullable="00",
            timeout=timeout,
        )
        df = finder.get_data_frames()[0]
    except Exception as exc:
        raise RuntimeError(f"NBA Stats API request failed: {type(exc).__name__}: {exc}") from exc

    if df.empty:
        raise RuntimeError(f"NBA Stats API returned no games for {season} {season_type}.")

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = season_type.lower().replace(" ", "_")
    path = out_dir / f"nba_api_team_games_{season}_{slug}.csv"
    # GAME_ID must stay a zero-padded string
    df["GAME_ID"] = df["GAME_ID"].astype(str)
    df.to_csv(path, index=False)
    return path


def fetch_and_import(season: str, season_type: str = "Regular Season", *,
                     db_path: Path | None = None, timeout: int = 60) -> tuple[Path | None, ImportReport]:
    """Fetch and import one season. ``NBA_EDGE_DATA_SOURCE`` picks stats.nba.com, the CDN or auto."""
    from nba_edge.ingestion.cdn_source import data_source
    src = data_source()
    if src == "cdn":
        return fetch_and_import_cdn(season, season_type, db_path=db_path)
    try:
        path = fetch_season_csv(season, season_type, timeout=timeout)
    except RuntimeError:
        if src != "auto":
            raise
        return fetch_and_import_cdn(season, season_type, db_path=db_path)
    return path, import_csv_file(path, db_path=db_path)


def fetch_and_import_cdn(season: str, season_type: str = "Regular Season", *, db_path: Path | None = None,
                         timeout: int = 30, out_dir: Path | None = None) -> tuple[Path | None, ImportReport]:
    """Incremental import from cdn.nba.com box scores: finished games not yet in team_games.

    The rows are saved as a LeagueGameFinder-format CSV in data/raw/ and imported through the normal
    pipeline, so validation, duplicate detection and traceability are identical to stats.nba.com.
    """
    from datetime import UTC, datetime

    from nba_edge.db import init_db, read_sql
    from nba_edge.ingestion import cdn_source

    init_db(db_path)
    have = set(read_sql("SELECT DISTINCT game_id FROM team_games WHERE season = ?", (season,), path=db_path)["game_id"])
    try:
        df, info = cdn_source.collect(season, season_type, "team", have, timeout=timeout)
    except Exception as exc:
        raise RuntimeError(f"NBA CDN request failed: {type(exc).__name__}: {exc}") from exc
    note = f" {len(info['failed'])} box score(s) failed: {info['failed'][:3]}" if info["failed"] else ""
    if df.empty:
        return None, ImportReport("nba_cdn", "skipped", message=f"No new finished games on the NBA CDN.{note}")
    out_dir = out_dir or RAW_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = season_type.lower().replace(" ", "_")
    path = out_dir / f"nba_cdn_team_games_{season}_{slug}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.csv"
    df.to_csv(path, index=False)
    rep = import_csv_file(path, db_path=db_path)
    rep.message += note
    return path, rep
