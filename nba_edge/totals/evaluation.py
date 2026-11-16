"""Error metrics for totals predictions (all in points)."""

from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def total_metrics(actual_total, pred_total) -> dict:
    a, p = np.asarray(actual_total, float), np.asarray(pred_total, float)
    e = p - a
    return {"n": int(len(a)), "total_mae": float(np.mean(np.abs(e))), "total_rmse": float(np.sqrt(np.mean(e ** 2))),
            "total_bias": float(np.mean(e)), "total_median_ae": float(np.median(np.abs(e))),
            "within_5": float(np.mean(np.abs(e) <= 5)), "within_10": float(np.mean(np.abs(e) <= 10))}


def full_metrics(frame: pd.DataFrame, pred: pd.DataFrame) -> dict:
    """frame has home_pts, away_pts, total, margin; pred has pred_total, pred_margin, pred_home_pts, pred_away_pts."""
    m = total_metrics(frame["total"], pred["pred_total"])
    if "pred_margin" in pred and pred["pred_margin"].notna().all():
        em = pred["pred_margin"].to_numpy() - frame["margin"].to_numpy()
        m["margin_mae"] = float(np.mean(np.abs(em)))
        m["margin_bias"] = float(np.mean(em))
        m["winner_accuracy"] = float(np.mean((pred["pred_margin"].to_numpy() > 0) == (frame["margin"].to_numpy() > 0)))
    if "pred_home_pts" in pred and pred["pred_home_pts"].notna().all():
        m["home_mae"] = float(np.mean(np.abs(pred["pred_home_pts"].to_numpy() - frame["home_pts"].to_numpy())))
        m["away_mae"] = float(np.mean(np.abs(pred["pred_away_pts"].to_numpy() - frame["away_pts"].to_numpy())))
    return m


def residual_quantiles(actual, pred) -> dict:
    r = np.asarray(actual, float) - np.asarray(pred, float)
    return {f"{q:.2f}": float(np.quantile(r, q)) for q in QUANTILES} | {"n": int(len(r)), "std": float(np.std(r))}


def interval(point, q: dict, level: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    point = np.asarray(point, float)
    return point + q[f"{lo_q:.2f}"], point + q[f"{hi_q:.2f}"]


def coverage(actual, point, q: dict, level: float = 0.8) -> float:
    lo, hi = interval(point, q, level)
    a = np.asarray(actual, float)
    return float(np.mean((a >= lo) & (a <= hi)))


def by_season(frame: pd.DataFrame, pred_total: np.ndarray) -> list[dict]:
    d = frame[["season", "total"]].assign(p=np.asarray(pred_total, float))
    return [{"season": s, **total_metrics(g["total"], g["p"])} for s, g in d.groupby("season")]
