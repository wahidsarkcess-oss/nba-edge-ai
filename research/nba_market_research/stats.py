"""Numbers for one series of bets. numpy only."""
from __future__ import annotations

from math import erfc, sqrt

import numpy as np

Z = 1.959964


def wilson(w: float, n: float) -> tuple[float, float]:
    if n <= 0:
        return np.nan, np.nan
    p, d = w / n, 1 + Z * Z / n
    c, h = p + Z * Z / (2 * n), Z * sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def drawdown(p: np.ndarray) -> float:
    if not len(p):
        return np.nan
    c = np.concatenate([[0.0], np.cumsum(p)])
    return float((np.maximum.accumulate(c) - c).max())


def streaks(r: np.ndarray) -> tuple[int, int]:
    """(longest winning, longest losing) run. A returned stake neither counts nor breaks a run."""
    best = {1.0: 0, 0.0: 0}
    last, run = None, 0
    for x in r[r != 0.5]:
        run = run + 1 if x == last else 1
        last = x
        best[x] = max(best[x], run)
    return best[1.0], best[0.0]


def boot_roi(p: np.ndarray, day: np.ndarray, reps: int = 2000, seed: int = 7) -> tuple[float, float, float]:
    """95% range of the return per unit staked and the share of samples at or below zero. Whole days are drawn, because games of one
    day share news, line moves and scoring conditions."""
    if len(p) < 30:
        return np.nan, np.nan, np.nan
    _, k = np.unique(day, return_inverse=True)
    s, n = np.bincount(k, p), np.bincount(k).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for i in range(0, reps, 250):
        m = min(250, reps - i)
        w = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=m)
        out[i:i + m] = (w @ s) / (w @ n)
    lo, hi = np.quantile(out, [0.025, 0.975])
    return float(lo), float(hi), float((out <= 0).mean())


def p_above(p: np.ndarray, day: np.ndarray) -> float:
    """One-sided p-value for a mean above zero, with errors clustered by day."""
    if len(p) < 30:
        return np.nan
    _, k = np.unique(day, return_inverse=True)
    e = np.bincount(k, p - p.mean())
    se = sqrt((e ** 2).sum()) / len(p)
    return 0.5 * erfc(p.mean() / se / sqrt(2)) if se > 0 else np.nan


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN stays NaN)."""
    p = np.asarray(p, float)
    out, ok = np.full(len(p), np.nan), ~np.isnan(p)
    v = p[ok]
    o = np.argsort(v)
    q = v[o] * len(v) / np.arange(1, len(v) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1].clip(max=1)
    r = np.empty(len(v))
    r[o] = q
    out[ok] = r
    return out


def summary(result, odds, day, reps: int = 0) -> dict:
    """All figures of a series in time order. The money figures use only bets with a price."""
    r, o, day = np.asarray(result, float), np.asarray(odds, float), np.asarray(day)
    k = ~np.isnan(r)
    r, o, day = r[k], o[k], day[k]
    w, l, b = int((r == 1).sum()), int((r == 0).sum()), int((r == 0.5).sum())
    lo, hi = wilson(w, w + l)
    sw, sl = streaks(r)
    out = {"selections": len(r), "wins": w, "losses": l, "pushes_voids": b, "win_pct": w / (w + l) if w + l else np.nan,
           "loss_pct": l / (w + l) if w + l else np.nan, "win_lo": lo, "win_hi": hi, "longest_win_run": sw, "longest_loss_run": sl}
    h = ~np.isnan(o) & (o > 1)
    if h.any():
        rr, oo, dd = r[h], o[h], day[h]
        p = np.where(rr == 1, oo - 1, np.where(rr == 0.5, 0.0, -1.0))
        out |= {"priced": int(h.sum()), "avg_odds": float(oo.mean()), "implied_prob": float((1 / oo).mean()), "profit_units": float(p.sum()),
                "roi": float(p.mean()), "sd_per_bet": float(p.std()), "max_drawdown": drawdown(p),
                "return_over_drawdown": float(p.sum() / drawdown(p)) if drawdown(p) > 0 else np.nan}
        if reps:
            out["roi_lo"], out["roi_hi"], out["share_of_samples_at_or_below_zero"] = boot_roi(p, dd, reps)
            out["p_value"] = p_above(p, dd)
    return out


def pbo(m: np.ndarray, rng_seed: int = 7, limit: int = 2000) -> dict:
    """Probability of backtest overfitting (Bailey, Borwein, Lopez de Prado and Zhu): ``m`` has a row per season and a column per rule.
    The seasons are split into two halves in every way; the best rule of one half is ranked in the other. The share of splits in which it
    ends in the lower half there is the PBO: around 0.5 the choice of a 'best' rule carries no information."""
    from itertools import combinations
    s = len(m) - len(m) % 2
    m = m[-s:]
    splits = list(combinations(range(s), s // 2))
    if len(splits) > limit:
        pick = np.random.default_rng(rng_seed).choice(len(splits), limit, replace=False)
        splits = [splits[i] for i in pick]
    low, out = 0, []
    for a in splits:
        b = [i for i in range(s) if i not in a]
        ins, oos = np.nanmean(m[list(a)], axis=0), np.nanmean(m[b], axis=0)
        best = int(np.nanargmax(ins))
        rank = (np.sum(oos <= oos[best])) / (len(oos) + 1)
        low += rank <= 0.5
        out.append(oos[best])
    return {"splits": len(splits), "rules": m.shape[1], "seasons": s, "pbo": low / len(splits), "mean_result_of_the_chosen_rule_out_of_sample": float(np.mean(out)),
            "share_of_splits_where_it_lost_money": float(np.mean(np.array(out) <= 0))}
