"""Totals module configuration. Defaults are fixed a priori (not tuned on test data)."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from nba_edge.config import PROJECT_ROOT

TOTALS_MODELS_DIR = PROJECT_ROOT / "artifacts" / "totals_models"
FEATURE_VERSION = "tf-1.0"

# completed NBA games have 240 team minutes (5 x 48), more with overtime; sources round to 238-242
MIN_COMPLETE_TEAM_MINUTES = 235
OT_TEAM_MINUTES = 245


def models_dir() -> Path:
    """Where totals research outputs are written (NBA_EDGE_TOTALS_MODELS_DIR overrides, e.g. in tests)."""
    override = os.environ.get("NBA_EDGE_TOTALS_MODELS_DIR")
    return Path(override) if override else TOTALS_MODELS_DIR


@dataclass
class TotalsConfig:
    # a season counts as complete after 1 July of its end year and with at least this many games
    min_games_per_season: int = field(
        default_factory=lambda: int(os.environ.get("NBA_EDGE_MIN_GAMES_PER_SEASON", "500")))
    min_seasons: int = 3                     # >= 1 train + 1 validation + 1 test
    test_season: str | None = None           # default: latest complete season
    validation_season: str | None = None     # default: complete season before the test season
    ridge_alphas: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
    league_windows: tuple[int, ...] = (150, 600)   # league scoring environment over the previous N games
    interval_level: float = 0.8
    random_state: int = 42

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ridge_alphas"] = list(self.ridge_alphas)
        d["league_windows"] = list(self.league_windows)
        return d
