"""Training configuration. Defaults are fixed a priori, not tuned on test data."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

from nba_edge.config import PROJECT_ROOT

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
BACKTESTS_DIR = ARTIFACTS_DIR / "backtests"
TUNING_DIR = ARTIFACTS_DIR / "tuning"

CLASSIFIERS = ("logistic_regression", "random_forest", "extra_trees", "xgboost")
REGRESSORS = ("ridge", "random_forest", "extra_trees", "xgboost")
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "ridge": "Ridge Regression",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
    "xgboost": "XGBoost",
    "ensemble": "Ensemble",
}


@dataclass
class TrainingConfig:
    # --- data sufficiency (audit gates) ---
    min_seasons: int = 3                 # >= 1 train + 1 validation + 1 test season
    # a "complete" season must have at least this many games (env override for other leagues/tests)
    min_games_per_season: int = field(
        default_factory=lambda: int(os.environ.get("NBA_EDGE_MIN_GAMES_PER_SEASON", "500")))
    max_bad_game_fraction: float = 0.02  # games without exactly one home + one away row
    # --- split ---
    test_season: str | None = None       # default: most recent complete season
    validation_season: str | None = None  # default: complete season before test
    calibration_fraction: float = 0.2    # chronological tail of training data used to fit calibration
    # --- models ---
    n_estimators: int = 300
    min_samples_leaf: int = 5
    xgb_max_depth: int = 4
    xgb_learning_rate: float = 0.05
    logistic_c: float = 0.05
    ridge_alpha: float = 10.0
    random_state: int = 42
    n_jobs: int = -1
    model_params: dict = field(default_factory=dict)   # {model_name: {param: value}} e.g. from tuning
    lineup_features: bool = False                      # add player-availability features (needs player data)
    classifiers: tuple[str, ...] = CLASSIFIERS
    regressors: tuple[str, ...] = REGRESSORS
    # --- elo ---
    elo_k: float = 20.0
    elo_home_advantage: float = 100.0
    elo_season_regression: float = 0.25
    # --- recency ---
    # weight of a training game halves every ``season_half_life`` seasons back from the newest fitted season
    # (None = every season counts the same, the original behaviour)
    season_half_life: float | None = None
    # add the in-progress season's finished games to the final fit (the out-of-sample check is unchanged)
    include_current_season: bool = False
    # --- ensemble weights ---
    # "optimal": log-loss-optimal weights on the validation rows (the original behaviour, kept so older versions
    # retrain identically); "robust": the same, with ensemble.robust_weights' guards (weak models dropped, small
    # samples get equal weights, shrinkage toward equal weights, a cap per model). Used by new challengers.
    weight_method: str = "optimal"
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["classifiers"] = list(self.classifiers)
        d["regressors"] = list(self.regressors)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> TrainingConfig:
        d = dict(d)
        for k in ("classifiers", "regressors"):
            if k in d:
                d[k] = tuple(d[k])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})
