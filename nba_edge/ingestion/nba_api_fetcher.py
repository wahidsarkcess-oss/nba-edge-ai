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
                     db_path: Path | None = None, timeout: int = 60) -> tuple[Path, ImportReport]:
    path = fetch_season_csv(season, season_type, timeout=timeout)
    return path, import_csv_file(path, db_path=db_path)
