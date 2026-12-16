"""Module 6 - validation-weighted ensemble.

Weights are the convex combination that minimises log loss (classification)
or squared error (scores) on the *validation* season. They are never fitted
on test data. ``robust_weights`` (upgrade part 2) adds guards against small samples and weak models. Model agreement is reported as a descriptive statistic only;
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


# Robust weights (upgrade part 2). The plain optimiser above can hand a large weight to a model on a few hundred
# games by chance. ``robust_weights`` adds four guards, all fixed before looking at results:
ROBUST_MIN_ROWS = 300      # fewer scored games than this: equal weights over the models that pass the guard below
ROBUST_SHRINK_ROWS = 500   # optimised weights are pulled toward equal weights by shrink_rows / (rows + shrink_rows)
ROBUST_MAX_WEIGHT = 0.6    # no single model may carry more than this
ROBUST_WEAK_MARGIN = 0.01  # a model whose own log loss is worse than the best single model by more than this gets 0


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _cap(w: np.ndarray, cap: float) -> np.ndarray:
    """Cap every weight at ``cap`` and hand the excess to the uncapped models in proportion (water-filling)."""
    w = np.asarray(w, float).copy()
    if cap * np.count_nonzero(w) < 1.0 - 1e-12:   # cap impossible with this many models: equal over the non-zero
        nz = w > 0
        w[nz] = 1.0 / nz.sum()
        return w
    for _ in range(len(w)):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = (~over) & (w > 0)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w / w.sum()


def robust_weights(preds: np.ndarray, y: np.ndarray, names: list[str] | None = None,
                   min_rows: int = ROBUST_MIN_ROWS, shrink_rows: int = ROBUST_SHRINK_ROWS,
                   max_weight: float = ROBUST_MAX_WEIGHT, weak_margin: float = ROBUST_WEAK_MARGIN) -> tuple[np.ndarray, dict]:
    """Out-of-sample ensemble weights with guards against small samples and weak models.

    ``preds`` must be predictions on games the models were NOT fitted on (validation rows).
    1. A model whose own log loss is worse than the best single model's by more than ``weak_margin`` gets weight 0.
    2. With fewer than ``min_rows`` rows the remaining models get equal weights (too few games to optimise).
    3. Otherwise the log-loss-optimal weights are shrunk toward equal weights by shrink_rows / (rows + shrink_rows).
    4. No model carries more than ``max_weight`` (when a single model survives step 1 it keeps all the weight:
       the others were clearly worse on the same games).
    Returns (weights, report) where report says what each guard did."""
    preds = np.asarray(preds, float)
    y = np.asarray(y, float)
    k = preds.shape[1]
    names = list(names) if names is not None else [f"m{i}" for i in range(k)]
    own = np.array([_logloss(preds[:, i], y) for i in range(k)])
    keep = own <= own.min() + weak_margin
    report = {"rows": int(len(y)), "own_log_loss": dict(zip(names, map(float, own))),
              "dropped_as_weak": [n for n, kp in zip(names, keep) if not kp]}
    w = np.zeros(k)
    idx = np.flatnonzero(keep)
    if len(y) < min_rows or len(idx) == 1:
        w[idx] = 1.0 / len(idx)
        report["method"] = "equal" if len(idx) > 1 else "single"
        report["shrink"] = 1.0
    else:
        opt = optimize_weights(preds[:, idx], y, "logloss")
        lam = shrink_rows / (len(y) + shrink_rows)
        w[idx] = (1 - lam) * opt + lam / len(idx)
        report["method"] = "shrunk_optimal"
        report["shrink"] = float(lam)
        report["optimal_unshrunk"] = dict(zip([names[i] for i in idx], map(float, opt)))
    if max_weight < 1.0:
        w = _cap(w, max_weight)
    report["weights"] = dict(zip(names, map(float, w)))
    return w, report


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
