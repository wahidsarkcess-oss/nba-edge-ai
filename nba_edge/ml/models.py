"""Module 4 - model factories and leak-free probability calibration.

All preprocessing (imputation, scaling) lives inside sklearn Pipelines, so it
is fitted on training rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from nba_edge.ml.config import TrainingConfig

EPS = 1e-6


def _apply_params(pipe: Pipeline, name: str, cfg: TrainingConfig) -> Pipeline:
    params = (cfg.model_params or {}).get(name) or {}
    if params:
        pipe.set_params(**{f"model__{k}": v for k, v in params.items()})
    return pipe


def make_classifier(name: str, cfg: TrainingConfig) -> Pipeline:
    return _apply_params(_make_classifier(name, cfg), name, cfg)


def _make_classifier(name: str, cfg: TrainingConfig) -> Pipeline:
    imp = ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
    if name == "logistic_regression":
        return Pipeline([imp, ("scale", StandardScaler()),
                         ("model", LogisticRegression(C=cfg.logistic_c, max_iter=2000))])
    if name == "random_forest":
        return Pipeline([imp, ("model", RandomForestClassifier(
            n_estimators=cfg.n_estimators, min_samples_leaf=cfg.min_samples_leaf, max_features="sqrt",
            n_jobs=cfg.n_jobs, random_state=cfg.random_state))])
    if name == "extra_trees":
        return Pipeline([imp, ("model", ExtraTreesClassifier(
            n_estimators=cfg.n_estimators, min_samples_leaf=cfg.min_samples_leaf, max_features="sqrt",
            n_jobs=cfg.n_jobs, random_state=cfg.random_state))])
    if name == "xgboost":
        return Pipeline([("model", XGBClassifier(
            n_estimators=cfg.n_estimators, max_depth=cfg.xgb_max_depth, learning_rate=cfg.xgb_learning_rate,
            subsample=0.8, colsample_bytree=0.6, min_child_weight=5, reg_lambda=5.0,
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            n_jobs=cfg.n_jobs, random_state=cfg.random_state))])
    raise ValueError(f"Unknown classifier {name}")


def make_regressor(name: str, cfg: TrainingConfig) -> Pipeline:
    imp = ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
    if name == "ridge":
        return Pipeline([imp, ("scale", StandardScaler()), ("model", Ridge(alpha=cfg.ridge_alpha))])
    if name == "random_forest":
        return Pipeline([imp, ("model", RandomForestRegressor(
            n_estimators=cfg.n_estimators, min_samples_leaf=cfg.min_samples_leaf * 2, max_features="sqrt",
            n_jobs=cfg.n_jobs, random_state=cfg.random_state))])
    if name == "extra_trees":
        return Pipeline([imp, ("model", ExtraTreesRegressor(
            n_estimators=cfg.n_estimators, min_samples_leaf=cfg.min_samples_leaf * 2, max_features="sqrt",
            n_jobs=cfg.n_jobs, random_state=cfg.random_state))])
    if name == "xgboost":
        return Pipeline([("model", XGBRegressor(
            n_estimators=cfg.n_estimators, max_depth=cfg.xgb_max_depth, learning_rate=cfg.xgb_learning_rate,
            subsample=0.8, colsample_bytree=0.6, min_child_weight=5, reg_lambda=5.0,
            tree_method="hist", n_jobs=cfg.n_jobs, random_state=cfg.random_state))])
    raise ValueError(f"Unknown regressor {name}")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_weights(w, rows=slice(None)) -> dict:
    """Keyword arguments that pass per-row weights to a pipeline's final ``model`` step (none when unweighted)."""
    return {} if w is None else {"model__sample_weight": np.asarray(w, dtype=float)[rows]}


class CalibratedClassifier:
    """Base classifier + optional Platt scaling fitted on a chronological hold-out.

    fit():
      1. fit the base model on the earliest (1 - f) of the training rows,
      2. predict the latest f of training rows (still training data, never validation/test),
      3. fit Platt scaling on those predictions; keep it only if it lowers the hold-out Brier score,
      4. refit the base model on all training rows.
    Rows must be passed in chronological order.
    """

    def __init__(self, name: str, cfg: TrainingConfig):
        self.name = name
        self.cfg = cfg
        self.base: Pipeline | None = None
        self.platt: LogisticRegression | None = None
        self.calibration_info: dict = {}

    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight=None) -> CalibratedClassifier:
        n = len(X)
        cut = int(n * (1 - self.cfg.calibration_fraction))
        self.platt = None
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if 0 < cut < n and y.iloc[:cut].nunique() == 2 and y.iloc[cut:].nunique() == 2:
            head = make_classifier(self.name, self.cfg).fit(X.iloc[:cut], y.iloc[:cut], **fit_weights(w, slice(0, cut)))
            raw = head.predict_proba(X.iloc[cut:])[:, 1]
            wt = None if w is None else w[cut:]
            platt = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(raw), y.iloc[cut:], sample_weight=wt)
            cal = platt.predict_proba(_logit(raw))[:, 1]
            b_raw = brier_score_loss(y.iloc[cut:], raw, sample_weight=wt)
            b_cal = brier_score_loss(y.iloc[cut:], cal, sample_weight=wt)
            use = b_cal < b_raw - 5e-4
            self.platt = platt if use else None
            self.calibration_info = {"holdout_rows": int(n - cut), "brier_raw": float(b_raw),
                                     "brier_calibrated": float(b_cal), "calibrated": bool(use)}
        else:
            self.calibration_info = {"holdout_rows": 0, "calibrated": False}
        self.base = make_classifier(self.name, self.cfg).fit(X, y, **fit_weights(w))
        return self

    def predict_proba_home(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.base.predict_proba(X)[:, 1]
        if self.platt is not None:
            return self.platt.predict_proba(_logit(raw))[:, 1]
        return raw

    def feature_importance(self, columns: list[str]) -> pd.Series | None:
        model = self.base.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            vals = model.feature_importances_
        elif hasattr(model, "coef_"):
            vals = np.abs(model.coef_[0])
        else:
            return None
        return pd.Series(vals, index=columns).sort_values(ascending=False)
