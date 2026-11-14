"""Module 1 - historical data audit.

Inspects the *actual* database every time; never assumes data exists.
Training is refused unless ``AuditReport.ready`` is True.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from nba_edge.db import db_summary, read_sql
from nba_edge.db.schema import STAT_COLUMNS
from nba_edge.ml.config import TrainingConfig

# Box-score columns the advanced feature set needs.
MODEL_STAT_COLUMNS = ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
                      "ast", "stl", "blk", "tov", "min")


@dataclass
class AuditReport:
    summary: dict
    seasons: pd.DataFrame                 # per-season breakdown
    game_structure: dict                  # counts of well-formed / malformed games
    missing_stats: pd.DataFrame           # null counts per stat column
    features_generated: bool
    features_stale: bool
    complete_seasons: list[str]
    incomplete_seasons: list[str]
    blocking: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.blocking

    def to_dict(self) -> dict:
        return {
            "summary": self.summary,
            "seasons": self.seasons.to_dict(orient="records"),
            "game_structure": self.game_structure,
            "missing_stats": self.missing_stats.to_dict(orient="records"),
            "features_generated": self.features_generated,
            "features_stale": self.features_stale,
            "complete_seasons": self.complete_seasons,
            "incomplete_seasons": self.incomplete_seasons,
            "blocking": self.blocking,
            "warnings": self.warnings,
            "ready": self.ready,
        }


def season_end_date(season: str) -> date:
    """Regular season + playoffs are over by 1 July of the season's end year."""
    start = int(season[:4])
    return date(start + 1, 7, 1)


def audit_database(db_path: Path | None = None, config: TrainingConfig | None = None,
                   today: date | None = None) -> AuditReport:
    cfg = config or TrainingConfig()
    today = today or date.today()
    summary = db_summary(db_path)
    blocking: list[str] = []
    warnings: list[str] = []

    if summary["team_rows"] == 0:
        empty = pd.DataFrame()
        return AuditReport(summary, empty, {}, empty, False, False, [], [],
                           blocking=["The database contains no games. Import historical seasons first."])

    tg = read_sql("SELECT game_id, team_id, season, game_date, is_home, "
                  + ", ".join(STAT_COLUMNS) + " FROM team_games", path=db_path)

    # ---- game structure: exactly one home + one away row per game ----
    per_game = tg.groupby("game_id").agg(
        rows=("team_id", "size"),
        teams=("team_id", "nunique"),
        homes=("is_home", lambda s: int((s == 1).sum())),
        aways=("is_home", lambda s: int((s == 0).sum())),
        season=("season", "first"),
    )
    ok = (per_game["rows"] == 2) & (per_game["teams"] == 2) & (per_game["homes"] == 1) & (per_game["aways"] == 1)
    structure = {
        "games": int(len(per_game)),
        "well_formed": int(ok.sum()),
        "single_record": int((per_game["rows"] == 1).sum()),
        "more_than_two_records": int((per_game["rows"] > 2).sum()),
        "home_away_unresolved": int(((per_game["rows"] == 2) & ~ok).sum()),
    }
    bad_frac = 1 - structure["well_formed"] / max(structure["games"], 1)
    structure["malformed_fraction"] = round(bad_frac, 4)
    if bad_frac > cfg.max_bad_game_fraction:
        blocking.append(f"{bad_frac:.1%} of games do not have exactly one home and one away record "
                        f"(limit {cfg.max_bad_game_fraction:.0%}).")
    elif structure["well_formed"] < structure["games"]:
        warnings.append(f"{structure['games'] - structure['well_formed']} malformed game(s) will be excluded.")

    # ---- missing statistics ----
    miss = pd.DataFrame({
        "column": list(STAT_COLUMNS),
        "missing": [int(tg[c].isna().sum()) for c in STAT_COLUMNS],
    })
    miss["missing_pct"] = (miss["missing"] / len(tg)).round(4)
    miss["required_for_models"] = miss["column"].isin(MODEL_STAT_COLUMNS)
    critical = miss[miss["required_for_models"] & (miss["missing_pct"] > 0.05)]
    for r in critical.itertuples():
        blocking.append(f"Column {r.column.upper()} is missing in {r.missing_pct:.1%} of rows.")
    minor = miss[miss["required_for_models"] & (miss["missing"] > 0) & (miss["missing_pct"] <= 0.05)]
    for r in minor.itertuples():
        warnings.append(f"Column {r.column.upper()} has {r.missing} missing value(s); they will be imputed.")

    # ---- seasons ----
    seasons = per_game.assign(well_formed=ok).groupby("season").agg(
        games=("rows", "size"), well_formed=("well_formed", "sum"))
    dates = tg.groupby("season")["game_date"].agg(first_date="min", last_date="max")
    seasons = seasons.join(dates).reset_index().sort_values("season")
    seasons["complete"] = [
        (today >= season_end_date(s)) and (g >= cfg.min_games_per_season)
        for s, g in zip(seasons["season"], seasons["games"])
    ]
    seasons["status"] = [
        "complete" if c else ("in progress" if today < season_end_date(s) else "too few games")
        for s, c in zip(seasons["season"], seasons["complete"])
    ]
    complete = seasons.loc[seasons["complete"], "season"].tolist()
    incomplete = seasons.loc[~seasons["complete"], "season"].tolist()
    if len(complete) < cfg.min_seasons:
        blocking.append(
            f"Only {len(complete)} complete season(s) available ({', '.join(complete) or 'none'}); "
            f"chronological train/validation/test needs at least {cfg.min_seasons}. "
            "Import more historical seasons in the Data Center.")
    for r in seasons[seasons["status"] == "too few games"].itertuples():
        warnings.append(f"Season {r.season} has only {r.games} games (< {cfg.min_games_per_season}); "
                        "it is excluded from validation/test.")
    for r in seasons[seasons["status"] == "in progress"].itertuples():
        warnings.append(f"Season {r.season} is in progress; it is used only for current team form, "
                        "never for training or evaluation.")
    # gaps between consecutive complete seasons
    starts = sorted(int(s[:4]) for s in complete)
    gaps = [f"{a}-{b}" for a, b in zip(starts, starts[1:]) if b - a > 1]
    if gaps:
        warnings.append("Season coverage has gaps between: " + ", ".join(gaps) + ".")

    # ---- Phase 1 feature store ----
    features_generated = summary["feature_rows"] > 0
    features_stale = summary["feature_rows"] != summary["team_rows"]
    if not features_generated:
        warnings.append("Phase 1 feature store is empty (Data Center → Rebuild features). "
                        "Model features are recomputed from raw games, so training is not blocked.")
    elif features_stale:
        warnings.append("Phase 1 feature store is out of date with the games table; rebuild it in the Data Center.")

    return AuditReport(summary, seasons, structure, miss, features_generated, features_stale,
                       complete, incomplete, blocking, warnings)
