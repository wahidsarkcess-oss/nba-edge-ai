"""Statistical uncertainty for model comparisons.

Errors of games played on the same date share conditions (league-wide scoring nights, officiating emphasis), so
games are not independent. Differences are therefore bootstrapped by resampling whole GAME DATES (block
bootstrap). For two models A and B on the identical games:

    d_i = |e_A,i| - |e_B,i|          (negative = A more accurate)
    mean difference, 95% percentile interval, and the share of bootstrap means >= 0
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def block_bootstrap_mean(values, blocks, n_boot: int = 2000, seed: int = 0) -> dict:
    v = np.asarray(values, float)
    b = pd.Series(blocks).astype(str).to_numpy()
    keys, inv = np.unique(b, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(keys))
    counts = np.bincount(inv, minlength=len(keys)).astype(float)
    rng = np.random.default_rng(seed)
    k = len(keys)
    draws = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot)        # how often each block is drawn
    means = (draws @ sums) / (draws @ counts)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(v.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_ge_0": float(np.mean(means >= 0)), "n": int(len(v)), "blocks": int(k)}


def paired_abs_error_difference(actual, pred_a, pred_b, blocks, n_boot: int = 2000, seed: int = 0) -> dict:
    a = np.asarray(actual, float)
    d = np.abs(np.asarray(pred_a, float) - a) - np.abs(np.asarray(pred_b, float) - a)
    out = block_bootstrap_mean(d, blocks, n_boot, seed)
    out["significant"] = bool(out["ci_high"] < 0 or out["ci_low"] > 0)
    return out
