"""Phase C learners for the totals module.

A ``TotalsEstimator`` predicts two targets with one learner each and derives the other two consistently:

    mode "total_margin"  targets total and margin;   home = (T + M) / 2, away = (T - M) / 2
    mode "home_away"     targets home and away pts;  total = H + A,       margin = H - A

Hyper-parameters of tree learners are fixed a priori (not tuned). Linear learners choose their penalty with an
inner chronological split (fit on all seasons but the last training season, validate on it) - never on the
season being scored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RIDGE_ALPHAS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
ENET_ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0)

# a-priori settings for tree learners (moderate depth, strong leaf regularisation for ~15k noisy games)
TREE_PARAMS = {
    "hgb": {"learning_rate": 0.03, "max_iter": 500, "max_leaf_nodes": 15, "min_samples_leaf": 80,
            "l2_regularization": 1.0, "random_state": 42},
    "rf": {"n_estimators": 300, "min_samples_leaf": 25, "max_features": 0.33, "n_jobs": -1, "random_state": 42},
    "xgb": {"n_estimators": 600, "max_depth": 3, "learning_rate": 0.02, "subsample": 0.8, "colsample_bytree": 0.5,
            "min_child_weight": 20, "reg_lambda": 5.0, "tree_method": "hist", "n_jobs": -1, "random_state": 42},
}


def _imputer():
    return ("impute", SimpleImputer(strategy="median", keep_empty_features=True))


def make_learner(kind: str, alpha: float | None = None) -> Pipeline:
    if kind == "ridge":
        return Pipeline([_imputer(), ("scale", StandardScaler()), ("model", Ridge(alpha=alpha or 100.0))])
    if kind == "enet":
        return Pipeline([_imputer(), ("scale", StandardScaler()),
                         ("model", ElasticNet(alpha=alpha or 0.1, l1_ratio=0.5, max_iter=5000))])
    if kind == "hgb":
        return Pipeline([("model", HistGradientBoostingRegressor(**TREE_PARAMS["hgb"]))])
    if kind == "rf":
        return Pipeline([_imputer(), ("model", RandomForestRegressor(**TREE_PARAMS["rf"]))])
    if kind == "xgb":
        from xgboost import XGBRegressor
        return Pipeline([("model", XGBRegressor(**TREE_PARAMS["xgb"]))])
    raise ValueError(f"unknown learner {kind}")


def available_learners() -> list[str]:
    out = ["ridge", "enet", "hgb", "rf"]
    try:
        import xgboost  # noqa: F401
        out.append("xgb")
    except ImportError:  # pragma: no cover
        pass
    return out


def _inner_alpha(kind: str, frame: pd.DataFrame, features: list[str], target: str) -> tuple[float | None, list]:
    """Penalty for linear learners from an inner chronological split of the TRAINING rows only."""
    if kind not in ("ridge", "enet"):
        return None, []
    seasons = sorted(frame["season"].unique())
    if len(seasons) < 2:
        return (100.0 if kind == "ridge" else 0.1), []
    inner_tr, inner_va = frame[frame["season"] < seasons[-1]], frame[frame["season"] == seasons[-1]]
    grid = RIDGE_ALPHAS if kind == "ridge" else ENET_ALPHAS
    rows = []
    for a in grid:
        p = make_learner(kind, a).fit(inner_tr[features], inner_tr[target]).predict(inner_va[features])
        rows.append({"alpha": a, "mae": float(np.mean(np.abs(p - inner_va[target])))})
    return min(rows, key=lambda r: r["mae"])["alpha"], rows


class TotalsEstimator:
    def __init__(self, name: str, features: list[str], learners: dict[str, str], mode: str = "total_margin"):
        if mode not in ("total_margin", "home_away"):
            raise ValueError(mode)
        self.name, self.features, self.learners, self.mode = name, list(features), dict(learners), mode
        self.targets = ("total", "margin") if mode == "total_margin" else ("home_pts", "away_pts")
        self.models: dict = {}
        self.alphas: dict = {}

    def fit(self, frame: pd.DataFrame) -> TotalsEstimator:
        frame = frame.sort_values(["game_date", "game_id"])
        for t in self.targets:
            kind = self.learners[t]
            alpha, _ = _inner_alpha(kind, frame, self.features, t)
            self.alphas[t] = alpha
            self.models[t] = make_learner(kind, alpha).fit(frame[self.features], frame[t])
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = frame[self.features]
        a, b = (np.asarray(self.models[t].predict(X), float) for t in self.targets)
        if self.mode == "total_margin":
            total, margin = a, b
            home, away = (total + margin) / 2, (total - margin) / 2
        else:
            home, away = a, b
            total, margin = home + away, home - away
        return pd.DataFrame({"pred_total": total, "pred_margin": margin, "pred_home_pts": home,
                             "pred_away_pts": away}, index=frame.index)

    def describe(self) -> dict:
        return {"name": self.name, "mode": self.mode, "learners": self.learners, "n_features": len(self.features),
                "alphas": self.alphas}


class AverageEstimator:
    """Pre-specified equal-weight average of member estimators (no weights fitted)."""

    def __init__(self, name: str, members: list[TotalsEstimator]):
        self.name, self.members = name, members

    @property
    def features(self) -> list[str]:
        return sorted({f for m in self.members for f in m.features})

    def fit(self, frame: pd.DataFrame) -> AverageEstimator:
        for m in self.members:
            m.fit(frame)
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        preds = [m.predict(frame) for m in self.members]
        return sum(preds) / len(preds)

    def describe(self) -> dict:
        return {"name": self.name, "average_of": [m.describe() for m in self.members]}
