"""Reliability diagrams and calibration error without scikit-learn (light enough for the pipeline and the app).

A reliability diagram groups predictions into probability bins and compares the average stated chance with how
often the event happened. Perfect calibration puts every bin on the diagonal. ``ece`` is the expected calibration
error: the gap between stated and observed rates, averaged over bins and weighted by how many predictions each
bin holds (the same definition as ``nba_edge.ml.evaluation.expected_calibration_error``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def reliability_table(y, p, bins: int = 10) -> pd.DataFrame:
    """One row per non-empty bin: bin_low, bin_high, count, mean_predicted, observed, gap (stated - observed)."""
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        rows.append({"bin_low": float(edges[b]), "bin_high": float(edges[b + 1]), "count": int(m.sum()),
                     "mean_predicted": float(p[m].mean()), "observed": float(y[m].mean())})
    t = pd.DataFrame(rows, columns=["bin_low", "bin_high", "count", "mean_predicted", "observed"])
    t["gap"] = t["mean_predicted"] - t["observed"]
    return t


def ece(y, p, bins: int = 10) -> float:
    t = reliability_table(y, p, bins)
    if t.empty:
        return float("nan")
    return float((t["count"] * t["gap"].abs()).sum() / t["count"].sum())


def confidence_table(y, p, bands=(0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 1.0)) -> pd.DataFrame:
    """Picks grouped by how confident they were (max(p, 1-p)): stated confidence vs how often the pick won.
    This is the view the audit used (69% stated vs 59% won)."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    conf = np.maximum(p, 1 - p)
    won = (p >= 0.5) == (y == 1)
    rows = []
    for lo, hi in zip(bands[:-1], bands[1:]):
        m = (conf >= lo) & (conf < hi) if hi < 1.0 else (conf >= lo)
        if m.any():
            rows.append({"band": f"{lo:.0%}-{hi:.0%}", "count": int(m.sum()), "stated": float(conf[m].mean()),
                         "won": float(won[m].mean())})
    return pd.DataFrame(rows, columns=["band", "count", "stated", "won"])
