"""Probability calibration: method selection and reliability diagnostics.

Calibrators map a raw probability to a calibrated one. ``select_calibrator`` compares
none / Platt / isotonic by two-fold chronological cross-fitting on the rows it is given
(the validation season, never the test season): each method is fitted on one half and scored
on the other, so the comparison itself is out-of-sample. Platt replaces "none" only if it lowers
the cross-fitted log loss by more than ``min_gain``; isotonic must beat the best so far by
3 x ``min_gain``. The winner is then refitted on all rows. Calibration never pushes probabilities further from 0.5 than the data supports - it is
fitted to observed frequencies, not to make predictions look stronger.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6
METHODS = ("none", "platt", "isotonic")


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def log_loss(y, p) -> float:
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


class Calibrator:
    def __init__(self, method: str = "none"):
        if method not in METHODS:
            raise ValueError(f"unknown calibration method {method}")
        self.method = method
        self.model = None

    def fit(self, p, y) -> Calibrator:
        p, y = np.asarray(p, float), np.asarray(y, int)
        if self.method == "platt":
            self.model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p).reshape(-1, 1), y)
        elif self.method == "isotonic":
            # bounded away from 0/1: an empirical frequency of 0 or 1 in a bin is not a certainty
            self.model = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(p, y)
        return self

    def transform(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        if self.method == "none" or self.model is None:
            return p
        if self.method == "platt":
            return self.model.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        return self.model.predict(p)

    def describe(self) -> dict:
        d = {"method": self.method}
        if self.method == "platt" and self.model is not None:
            d.update(slope=float(self.model.coef_[0][0]), intercept=float(self.model.intercept_[0]))
        return d


def select_calibrator(p, y, min_gain: float = 0.001) -> tuple[Calibrator, dict]:
    """Choose none / Platt / isotonic by two-fold chronological cross-fitting (rows in time order)."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    n = len(p)
    half = n // 2
    folds = [(np.arange(half, n), np.arange(0, half)), (np.arange(0, half), np.arange(half, n))]
    scores = {}
    for m in METHODS:
        out = np.empty(n)
        for fit_idx, ev_idx in folds:
            if len(np.unique(y[fit_idx])) < 2:
                out[ev_idx] = p[ev_idx]
                continue
            out[ev_idx] = Calibrator(m).fit(p[fit_idx], y[fit_idx]).transform(p[ev_idx])
        scores[m] = {"log_loss": log_loss(y, out), "brier": brier(y, out), "ece": expected_calibration_error(y, out)}
    # isotonic has many more free parameters than Platt (2); on ~1,200 validation games it overfits easily
    # (selection fold 2021-22: chosen by cross-fit, then worse on the test season), so it must beat the
    # current best by three times the margin.
    best = "none"
    for m, gain in (("platt", min_gain), ("isotonic", 3 * min_gain)):
        if scores[m]["log_loss"] < scores[best]["log_loss"] - gain:
            best = m
    cal = Calibrator(best).fit(p, y) if len(np.unique(y)) == 2 else Calibrator("none")
    return cal, {"chosen": best, "crossfit": scores, "rows": int(n), "min_gain": min_gain}


def reliability(y, p, bins: int = 10) -> pd.DataFrame:
    """Reliability diagram data on the probability scale (equal-width bins)."""
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    t = df.groupby("bin", observed=True).agg(mean_predicted=("p", "mean"), observed=("y", "mean"),
                                             count=("y", "size")).reset_index()
    t["bin_low"] = [b.left for b in t["bin"]]
    t["bin_high"] = [b.right for b in t["bin"]]
    return t.drop(columns="bin")


def expected_calibration_error(y, p, bins: int = 10) -> float:
    t = reliability(y, p, bins)
    return float((t["count"] * (t["mean_predicted"] - t["observed"]).abs()).sum() / max(t["count"].sum(), 1))


CONFIDENCE_BUCKETS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 1.0)


def by_confidence_bucket(y, p, edges=CONFIDENCE_BUCKETS) -> pd.DataFrame:
    """Calibration of the *picked side*: stated confidence max(p, 1-p) vs the pick's hit rate."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    conf = np.maximum(p, 1 - p)
    hit = ((p >= 0.5) == (y == 1)).astype(float)
    df = pd.DataFrame({"conf": conf, "hit": hit})
    df["bucket"] = pd.cut(df["conf"], list(edges), include_lowest=True)
    t = df.groupby("bucket", observed=True).agg(n=("hit", "size"), stated=("conf", "mean"),
                                                hit_rate=("hit", "mean")).reset_index()
    t["gap"] = t["hit_rate"] - t["stated"]
    se = np.sqrt(t["stated"] * (1 - t["stated"]) / t["n"].clip(lower=1))
    t["z"] = t["gap"] / se.replace(0, np.nan)
    t["bucket"] = t["bucket"].astype(str)
    return t


def probability_report(y, p) -> dict:
    y, p = np.asarray(y, int), np.asarray(p, float)
    return {"n": int(len(y)), "accuracy": float(np.mean((p >= 0.5) == (y == 1))), "brier": brier(y, p),
            "log_loss": log_loss(y, p), "ece": expected_calibration_error(y, p),
            "mean_confidence": float(np.mean(np.maximum(p, 1 - p)))}
