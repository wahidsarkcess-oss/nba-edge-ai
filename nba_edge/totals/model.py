"""Total + margin model. Home and away points are derived, so they always add up to the total:

    home = (total + margin) / 2        away = (total - margin) / 2

Each target has its own pipeline (median imputation and scaling are fitted on training rows only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def ridge_pipeline(alpha: float) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("scale", StandardScaler()), ("model", Ridge(alpha=alpha))])


def derive_sides(total: np.ndarray, margin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total, margin = np.asarray(total, float), np.asarray(margin, float)
    return (total + margin) / 2, (total - margin) / 2


class TotalsModel:
    kind = "ridge_total_margin"

    def __init__(self, features: list[str], alpha_total: float, alpha_margin: float):
        self.features = list(features)
        self.alpha_total, self.alpha_margin = float(alpha_total), float(alpha_margin)
        self.total_model: Pipeline | None = None
        self.margin_model: Pipeline | None = None

    def fit(self, frame: pd.DataFrame) -> TotalsModel:
        X = frame[self.features]
        self.total_model = ridge_pipeline(self.alpha_total).fit(X, frame["total"])
        self.margin_model = ridge_pipeline(self.alpha_margin).fit(X, frame["margin"])
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = frame[self.features]
        total = self.total_model.predict(X)
        margin = self.margin_model.predict(X)
        home, away = derive_sides(total, margin)
        return pd.DataFrame({"pred_total": total, "pred_margin": margin, "pred_home_pts": home,
                             "pred_away_pts": away}, index=frame.index)

    def coefficients(self, target: str = "total", top: int = 25) -> dict:
        pipe = self.total_model if target == "total" else self.margin_model
        coef = pd.Series(pipe.named_steps["model"].coef_, index=self.features)
        return coef.reindex(coef.abs().sort_values(ascending=False).index).head(top).round(4).to_dict()
