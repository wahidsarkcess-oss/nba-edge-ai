"""Module 7 - evaluation metrics, calibration analysis and baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

EPS = 1e-6


def classification_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    pred = (p >= 0.5).astype(int)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 and len(np.unique(p)) > 1 else 0.5,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Reliability table: mean predicted vs observed home-win rate per probability bin."""
    df = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    edges = np.linspace(0, 1, bins + 1)
    df["bin"] = pd.cut(df["p"], edges, include_lowest=True)
    out = df.groupby("bin", observed=True).agg(mean_predicted=("p", "mean"), observed=("y", "mean"),
                                               count=("y", "size")).reset_index()
    out["bin_low"] = [b.left for b in out["bin"]]
    out["bin_high"] = [b.right for b in out["bin"]]
    return out.drop(columns="bin")


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    t = calibration_table(y, p, bins)
    return float((t["count"] * (t["mean_predicted"] - t["observed"]).abs()).sum() / max(t["count"].sum(), 1))


def regression_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return {"n": int(len(y)), "mae": float(mean_absolute_error(y, yhat)),
            "rmse": float(np.sqrt(mean_squared_error(y, yhat))),
            "r2": float(r2_score(y, yhat)) if len(y) > 1 else float("nan")}


def score_metrics(home: np.ndarray, away: np.ndarray, home_hat: np.ndarray, away_hat: np.ndarray) -> dict:
    home, away, home_hat, away_hat = (np.asarray(a, float) for a in (home, away, home_hat, away_hat))
    total, total_hat = home + away, home_hat + away_hat
    margin, margin_hat = home - away, home_hat - away_hat
    return {
        "home": regression_metrics(home, home_hat),
        "away": regression_metrics(away, away_hat),
        "total_mae": float(np.mean(np.abs(total - total_hat))),
        "total_bias": float(np.mean(total_hat - total)),
        "margin_mae": float(np.mean(np.abs(margin - margin_hat))),
        "winner_accuracy": float(np.mean((margin_hat > 0) == (margin > 0))),
    }


RESIDUAL_QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def residual_quantiles(home, away, home_hat, away_hat) -> dict:
    """Empirical quantiles of out-of-sample residuals (actual - predicted) for score intervals."""
    home, away, home_hat, away_hat = (np.asarray(a, float) for a in (home, away, home_hat, away_hat))
    res = {"home": home - home_hat, "away": away - away_hat,
           "total": (home + away) - (home_hat + away_hat), "margin": (home - away) - (home_hat - away_hat)}
    out = {k: {f"{q:.2f}": float(np.quantile(v, q)) for q in RESIDUAL_QUANTILES} for k, v in res.items()}
    out["n"] = int(len(home))
    return out


def score_interval(point: float, quantiles: dict, level: float = 0.8) -> tuple[float, float]:
    """Central interval from residual quantiles, e.g. level 0.8 -> [point + q10, point + q90]."""
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    return point + quantiles[f"{lo_q:.2f}"], point + quantiles[f"{hi_q:.2f}"]


def interval_coverage(actual, point, quantiles: dict, level: float = 0.8) -> float:
    actual, point = np.asarray(actual, float), np.asarray(point, float)
    lo, hi = score_interval(0.0, quantiles, level)
    return float(np.mean((actual >= point + lo) & (actual <= point + hi)))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    phat = successes / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (float(centre - half), float(centre + half))


# ------------------------------------------------------------------ baselines

def baseline_home_rate(train_y: np.ndarray, n: int) -> np.ndarray:
    """Constant probability = historical home win rate in the training data."""
    return np.full(n, float(np.mean(train_y)))


def baseline_elo(elo_home_prob: pd.Series) -> np.ndarray:
    """Pre-game Elo probability (fixed a-priori parameters); missing -> 0.5."""
    return elo_home_prob.fillna(0.5).to_numpy(dtype=float)


def baseline_average_scores(train: pd.DataFrame, n: int, recent_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Historical average home and away points (all training seasons, or the latest one)."""
    src = train[train["season"] == train["season"].max()] if recent_only else train
    return np.full(n, src["home_pts"].mean()), np.full(n, src["away_pts"].mean())
