"""Module 6 - validation-weighted ensemble.

Weights are the convex combination that minimises log loss (classification)
or squared error (scores) on the *validation* season. They are never fitted
on test data. Model agreement is reported as a descriptive statistic only;
it is not evidence that a prediction is correct.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

EPS = 1e-6


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def optimize_weights(preds: np.ndarray, y: np.ndarray, kind: str = "logloss") -> np.ndarray:
    """preds: (n_samples, n_models). Returns non-negative weights summing to 1."""
    preds = np.asarray(preds, float)
    y = np.asarray(y, float)
    k = preds.shape[1]
    if k == 1:
        return np.ones(1)

    def loss(z):
        w = _softmax(z)
        p = preds @ w
        if kind == "logloss":
            p = np.clip(p, EPS, 1 - EPS)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return np.mean((p - y) ** 2)

    res = minimize(loss, np.zeros(k), method="L-BFGS-B")
    w = _softmax(res.x)
    w[w < 1e-4] = 0.0
    return w / w.sum()


def combine(preds: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.asarray(preds, float) @ np.asarray(weights, float)


def summarize_game(model_probs: dict[str, float], weights: dict[str, float]) -> dict:
    """Ensemble summary for one game from per-model calibrated home-win probabilities."""
    names = [n for n in model_probs if weights.get(n, 0) > 0] or list(model_probs)
    w = np.array([weights.get(n, 0.0) for n in names])
    w = w / w.sum() if w.sum() > 0 else np.full(len(names), 1 / len(names))
    probs = np.array([model_probs[n] for n in names])
    p_home = float(probs @ w)
    all_probs = np.array(list(model_probs.values()))
    pick_home = p_home >= 0.5
    agree = int(np.sum((all_probs >= 0.5) == pick_home))
    spread = float(np.std(all_probs))
    return {
        "home_win_prob": p_home,
        "away_win_prob": 1.0 - p_home,
        "pick": "home" if pick_home else "away",
        "confidence": max(p_home, 1 - p_home),
        "models_agreeing": agree,
        "models_total": len(all_probs),
        "agreement": agree / len(all_probs),
        "model_spread": spread,
        "uncertainty": "high" if spread > 0.08 or abs(p_home - 0.5) < 0.05 else
                       ("moderate" if spread > 0.04 or abs(p_home - 0.5) < 0.12 else "low"),
    }
