"""How sure is a record? 95 % ranges for win rate, return (ROI) and closing-line value, with a plain verdict.

A small record says little: 12 wins from 20 bets at even money is +20 % ROI, but luck alone easily does that. Each
figure gets the range that would hold the true long-run value 19 times in 20:

* win rate: Wilson interval (well behaved for small samples and rates near 0 or 1);
* ROI and average CLV: bootstrap of the bets (resampled 2,000 times with a fixed seed, so a page shows the same
  range on every load). ROI is total profit / total staked, resampled together.

The verdict reads only the range: "likely profitable" when the whole ROI range is above zero, "likely losing" when it
is all below, and otherwise "can't tell yet", with roughly how many bets it would take to tell at the current rate.
numpy only; no network, no bookmaker.
"""

from __future__ import annotations

import math

import numpy as np

Z = 1.96
N_BOOT = 2000
SEED = 7
MIN_BETS = 10     # fewer settled bets than this: no range is shown


def wilson(wins: int, n: int, z: float = Z) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _boot_idx(n: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def mean_range(values, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float] | None:
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) < MIN_BETS:
        return None
    m = v[_boot_idx(len(v), n_boot, seed)].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def roi_range(units, staked=None, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float] | None:
    u = np.asarray(units, float)
    s = np.ones_like(u) if staked is None else np.asarray(staked, float)
    keep = ~np.isnan(u) & ~np.isnan(s)
    u, s = u[keep], s[keep]
    if len(u) < MIN_BETS or s.sum() <= 0:
        return None
    idx = _boot_idx(len(u), n_boot, seed)
    r = u[idx].sum(axis=1) / np.maximum(s[idx].sum(axis=1), 1e-12)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def bets_to_tell(units, staked=None) -> int | None:
    """Roughly how many bets it would take for the ROI range to clear zero if the current ROI held."""
    u = np.asarray(units, float)
    s = np.ones_like(u) if staked is None else np.asarray(staked, float)
    keep = ~np.isnan(u) & ~np.isnan(s)
    u, s = u[keep], s[keep]
    if len(u) < MIN_BETS or s.sum() <= 0:
        return None
    roi = u.sum() / s.sum()
    sd = float(np.std(u / np.where(s > 0, s, 1), ddof=1))
    if roi == 0 or sd == 0:
        return None
    return math.ceil((Z * sd / abs(roi)) ** 2)


def verdict(rng: tuple[float, float] | None, n: int) -> str:
    if rng is None:
        return f"too few bets ({n} of {MIN_BETS})" if n < MIN_BETS else "can't tell yet"
    lo, hi = rng
    if lo > 0:
        return "likely profitable"
    if hi < 0:
        return "likely losing"
    return "can't tell yet"


def fmt(rng: tuple[float, float] | None, signed: bool = True) -> str:
    if rng is None:
        return "-"
    f = "{:+.1%}" if signed else "{:.1%}"
    return f"{f.format(rng[0])} to {f.format(rng[1])}"


def roi_line(units, staked=None) -> str:
    """One plain sentence on the ROI: its range and what it means."""
    u = np.asarray(units, float)
    n = int((~np.isnan(u)).sum())
    rng = roi_range(units, staked)
    v = verdict(rng, n)
    if rng is None:
        return f"With {n} settled bets the return can't be judged yet; a range needs at least {MIN_BETS}."
    text = f"Return range (95%): {fmt(rng)} over {n} bets, so {v}."
    if v == "can't tell yet":
        need = bets_to_tell(units, staked)
        if need and need > n:
            text += f" At the current rate it would take about {need:,} bets to tell."
    return text
