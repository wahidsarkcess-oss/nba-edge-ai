"""Phase 3 Module 1 - controlled hyper-parameter tuning ("validation" models).

* Chronological: every candidate is fitted on the training seasons and scored on
  the validation season (the same split research training uses). The final test
  season is never loaded into the search.
* Efficient: seeded random search with a fixed per-model budget (random search
  reaches good regions far faster than grid search for these model families).
* Trial 0 for every model is the current default configuration, so tuned and
  original models are compared on identical data.
* A tuned configuration is adopted only if it lowers validation log loss by at
  least ``min_improvement``; otherwise the original configuration is retained.
* Every tested configuration is written to artifacts/tuning/.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.ml import config as mlconfig
from nba_edge.ml.config import TrainingConfig
from nba_edge.ml.evaluation import classification_metrics
from nba_edge.ml.models import CalibratedClassifier
from nba_edge.ml.registry import _clean
from nba_edge.ml.splits import chronological_split
from nba_edge.ml.training import (
    InsufficientDataError,
    Progress,
    _audit_or_raise,
    _noop,
    _prepare,
    load_matchups,
)

SEARCH_SPACES: dict[str, dict[str, list]] = {
    "logistic_regression": {"C": [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]},
    "random_forest": {"n_estimators": [200, 300, 500], "max_depth": [None, 8, 12, 16],
                      "min_samples_leaf": [2, 5, 10, 20, 40], "max_features": ["sqrt", 0.1, 0.2, 0.33]},
    "extra_trees": {"n_estimators": [200, 300, 500], "max_depth": [None, 8, 12, 16],
                    "min_samples_leaf": [2, 5, 10, 20, 40], "max_features": ["sqrt", 0.1, 0.2, 0.33]},
    "xgboost": {"n_estimators": [150, 300, 600], "max_depth": [2, 3, 4, 5], "learning_rate": [0.01, 0.02, 0.05, 0.1],
                "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.3, 0.5, 0.7], "min_child_weight": [1, 5, 10, 20],
                "reg_lambda": [1.0, 5.0, 10.0, 30.0]},
}


def tuning_dir() -> Path:
    override = os.environ.get("NBA_EDGE_TUNING_DIR")
    return Path(override) if override else mlconfig.TUNING_DIR


def default_params(name: str, cfg: TrainingConfig) -> dict:
    """The configuration research training uses when no tuned parameters are supplied."""
    from nba_edge.ml.models import _make_classifier
    model = _make_classifier(name, cfg).named_steps["model"]
    return {k: model.get_params()[k] for k in SEARCH_SPACES[name]}


def sample_candidates(name: str, n_iter: int, seed: int, cfg: TrainingConfig) -> list[dict]:
    rng = random.Random(f"{seed}-{name}")
    space = SEARCH_SPACES[name]
    base = default_params(name, cfg)
    seen = {json.dumps(base, sort_keys=True, default=str)}
    out = [base]
    total = int(np.prod([len(v) for v in space.values()]))
    while len(out) < min(n_iter, total):
        cand = {k: rng.choice(v) for k, v in space.items()}
        key = json.dumps(cand, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out


def tune(db_path: Path | None = None, cfg: TrainingConfig | None = None, n_iter: int = 12,
         models: tuple[str, ...] | None = None, min_improvement: float = 0.0005, seed: int = 42,
         progress: Progress = _noop, save: bool = True, matchups: pd.DataFrame | None = None) -> dict:
    cfg = cfg or TrainingConfig()
    models = tuple(models or cfg.classifiers)
    audit = _audit_or_raise(db_path, cfg)
    m = matchups if matchups is not None else load_matchups(db_path, cfg)[0]
    split = chronological_split(sorted(m["season"].unique()), audit.complete_seasons,
                                cfg.test_season, cfg.validation_season)
    m, X = _prepare(m[m["season"].isin(split.train_seasons + (split.validation_season,))], cfg)
    tr, va = m["season"].isin(split.train_seasons), m["season"] == split.validation_season
    assert split.test_season not in set(m["season"]), "test season must not enter tuning"
    y = m["home_win"].astype(int)

    plans = {n: sample_candidates(n, n_iter, seed, cfg) for n in models}
    total = sum(len(v) for v in plans.values())
    done = 0
    trials, selected, decisions = [], {}, {}
    for name in models:
        for i, params in enumerate(plans[name]):
            t0 = time.time()
            trial_cfg = replace(cfg, model_params={name: params})
            mdl = CalibratedClassifier(name, trial_cfg).fit(X[tr], y[tr])
            met = classification_metrics(y[va], mdl.predict_proba_home(X[va]))
            trials.append({"model": name, "trial": i, "is_default": i == 0, "params": params,
                           "log_loss": met["log_loss"], "brier": met["brier"], "roc_auc": met["roc_auc"],
                           "accuracy": met["accuracy"], "calibrated": mdl.calibration_info.get("calibrated"),
                           "seconds": round(time.time() - t0, 2)})
            done += 1
            progress(done / total, f"{name} trial {i + 1}/{len(plans[name])} · val log loss {met['log_loss']:.4f}")
        mt = [t for t in trials if t["model"] == name]
        default = mt[0]
        best = min(mt, key=lambda t: t["log_loss"])
        gain = default["log_loss"] - best["log_loss"]
        adopt = best["trial"] != 0 and gain >= min_improvement
        decisions[name] = {"default_log_loss": default["log_loss"], "best_log_loss": best["log_loss"],
                           "improvement": gain, "adopted": adopt, "best_trial": best["trial"],
                           "reason": (f"tuned config lowers validation log loss by {gain:.4f}" if adopt else
                                      f"improvement {gain:.4f} < {min_improvement} - original configuration kept")}
        if adopt:
            selected[name] = best["params"]

    result = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "kind": "validation",
        "split": {"train_seasons": list(split.train_seasons), "validation_season": split.validation_season,
                  "test_season_excluded": split.test_season},
        "n_train": int(tr.sum()), "n_validation": int(va.sum()), "n_iter": n_iter, "seed": seed,
        "min_improvement": min_improvement, "search_spaces": SEARCH_SPACES,
        "trials": trials, "decisions": decisions, "selected_params": selected,
        "lineup_features": cfg.lineup_features,
    }
    if save:
        d = tuning_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"tuning_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps(_clean(result), indent=2), encoding="utf-8")
        result["path"] = str(path)
    return result


def list_tuning_runs() -> list[Path]:
    d = tuning_dir()
    return sorted(d.glob("tuning_*.json"), reverse=True) if d.exists() else []


def load_tuning(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def latest_selected_params() -> dict:
    runs = list_tuning_runs()
    return load_tuning(runs[0])["selected_params"] if runs else {}


__all__ = ["InsufficientDataError", "SEARCH_SPACES", "latest_selected_params", "list_tuning_runs", "load_tuning",
           "sample_candidates", "tune"]
