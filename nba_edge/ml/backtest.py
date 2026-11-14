"""Rolling-origin backtesting (Module 5).

For each fold (expanding window) the full training protocol is re-run:
train on all seasons before the validation season, fit ensemble weights on the
validation season, refit on train+validation and score the following season.
Results are saved to artifacts/backtests/ so the dashboard shows real runs.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.ml import config as mlconfig
from nba_edge.ml.audit import audit_database
from nba_edge.ml.config import TrainingConfig
from nba_edge.ml.registry import _clean
from nba_edge.ml.splits import rolling_origin_folds
from nba_edge.ml.training import InsufficientDataError, Progress, _noop, load_matchups, run_split

CLASS_KEYS = ("logistic_regression", "random_forest", "extra_trees", "xgboost", "ensemble",
              "baseline_home_rate", "baseline_elo")


def backtests_dir() -> Path:
    override = os.environ.get("NBA_EDGE_BACKTESTS_DIR")
    return Path(override) if override else mlconfig.BACKTESTS_DIR


def run_backtest(db_path: Path | None = None, cfg: TrainingConfig | None = None, max_folds: int | None = 4,
                 min_train_seasons: int = 2, progress: Progress = _noop, save: bool = True) -> dict:
    cfg = cfg or TrainingConfig()
    audit = audit_database(db_path, cfg)
    if not audit.ready:
        raise InsufficientDataError(audit)
    m, _ = load_matchups(db_path, cfg)
    folds = rolling_origin_folds(sorted(m["season"].unique()), audit.complete_seasons,
                                 min_train_seasons=min_train_seasons, max_folds=max_folds)
    if not folds:
        raise ValueError("Not enough complete seasons for any backtest fold.")

    class_rows, score_rows, weight_rows, pred_frames = [], [], [], []
    for i, split in enumerate(folds):
        def sub(f, msg, i=i):
            progress((i + f) / len(folds), f"Fold {i + 1}/{len(folds)} (test {split.test_season}) · {msg}")
        res = run_split(m, split, cfg, progress=sub, keep_models=False)
        base = {"fold": i + 1, "test_season": split.test_season, "validation_season": split.validation_season,
                "train_seasons": f"{split.train_seasons[0]} → {split.train_seasons[-1]}",
                "n_train": res.n_games["train"] + res.n_games["validation"], "n_test": res.n_games["test"]}
        for k in CLASS_KEYS:
            if k in res.test:
                class_rows.append({**base, "model": k, **{x: res.test[k].get(x) for x in
                                   ("accuracy", "log_loss", "brier", "roc_auc", "f1")}})
        for k, v in res.test["scores"].items():
            score_rows.append({**base, "model": k, "home_mae": v["home"]["mae"], "away_mae": v["away"]["mae"],
                               "total_mae": v["total_mae"], "margin_mae": v["margin_mae"],
                               "winner_accuracy": v["winner_accuracy"]})
        weight_rows.append({**base, **res.class_weights})
        pred_frames.append(res.predictions.assign(fold=i + 1, game_date=res.predictions["game_date"].astype(str)))

    result = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        "folds": [f.to_dict() for f in folds],
        "classification": class_rows,
        "scores": score_rows,
        "weights": weight_rows,
        "predictions": pd.concat(pred_frames, ignore_index=True).to_dict(orient="records") if pred_frames else [],
    }
    if save:
        d = backtests_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"backtest_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps(_clean(result), indent=2), encoding="utf-8")
        result["path"] = str(path)
    progress(1.0, "Backtest complete")
    return result


def list_backtests() -> list[Path]:
    d = backtests_dir()
    return sorted(d.glob("backtest_*.json"), reverse=True) if d.exists() else []


def load_backtest(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data["classification"] = pd.DataFrame(data["classification"])
    data["scores"] = pd.DataFrame(data["scores"])
    data["weights"] = pd.DataFrame(data["weights"])
    data["predictions"] = pd.DataFrame(data.get("predictions", []))  # older runs did not store per-game rows
    return data
