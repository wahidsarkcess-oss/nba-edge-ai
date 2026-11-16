"""Over / Under probabilities from a projected total and an out-of-sample residual distribution.

residual r = actual total - projected total. Given a projection p and a line L:

    half-point line (e.g. 221.5)  P(over) = 1 - F(L - p)                P(under) = F(L - p)          P(push) = 0
    whole-number line (e.g. 221)  P(over) = 1 - F(L + 0.5 - p)          P(under) = F(L - 0.5 - p)
                                  P(push) = F(L + 0.5 - p) - F(L - 0.5 - p)          (totals are integers)

F is either a normal CDF (mean and sd of past residuals) or a kernel-smoothed empirical CDF of past residuals
(Gaussian kernel, Silverman bandwidth). Both carry the model's historical bias, because they are built from
actual - projected. Residuals must come from games the model did NOT see in fitting (earlier out-of-sample
seasons).

No bookmaker lines are invented here: functions take a line as input. Calibration without bookmaker data is
assessed with the probability integral transform (PIT) and with thresholds placed relative to the projection;
neither says anything about profitability against a real market.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sps


class TotalDistribution:
    def __init__(self, residuals, method: str = "empirical"):
        r = np.asarray(residuals, float)
        r = r[np.isfinite(r)]
        if len(r) < 30:
            raise ValueError("need at least 30 out-of-sample residuals")
        if method not in ("empirical", "normal"):
            raise ValueError(method)
        self.method, self.residuals = method, r
        self.mean, self.sd = float(r.mean()), float(r.std(ddof=1))
        self.bandwidth = 1.06 * self.sd * len(r) ** (-1 / 5)

    def cdf(self, x) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, float))
        if self.method == "normal":
            return sps.norm.cdf(x, self.mean, self.sd)
        out = np.empty(len(x))
        for i in range(0, len(x), 2000):                     # chunked to bound memory
            chunk = x[i:i + 2000, None]
            out[i:i + 2000] = sps.norm.cdf((chunk - self.residuals[None, :]) / self.bandwidth).mean(axis=1)
        return out

    def over_under(self, projection, line) -> dict:
        p = np.atleast_1d(np.asarray(projection, float))
        L = np.broadcast_to(np.asarray(line, float), p.shape)
        whole = np.isclose(L % 1, 0)
        up = np.where(whole, L + 0.5, L)
        down = np.where(whole, L - 0.5, L)
        f_up, f_down = self.cdf(up - p), self.cdf(down - p)
        res = {"over": 1 - f_up, "under": f_down, "push": f_up - f_down}
        return {k: (float(v[0]) if v.size == 1 else v) for k, v in res.items()}

    def pit(self, actual, projection) -> np.ndarray:
        return self.cdf(np.asarray(actual, float) - np.asarray(projection, float))


def round_half(x) -> np.ndarray:
    """Nearest half-point line (x.5), so threshold events have no pushes."""
    return np.floor(np.asarray(x, float)) + 0.5


def pit_summary(pits, bins: int = 10) -> dict:
    pits = np.asarray(pits, float)
    counts, _ = np.histogram(pits, bins=bins, range=(0, 1))
    expected = len(pits) / bins
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    return {"n": int(len(pits)), "decile_shares": (counts / len(pits)).round(4).tolist(),
            "max_abs_deviation": float(np.max(np.abs(counts / len(pits) - 1 / bins))),
            "chi2": chi2, "chi2_p_value": float(sps.chi2.sf(chi2, bins - 1)),
            "share_below_0.1": float(np.mean(pits < 0.1)), "share_above_0.9": float(np.mean(pits > 0.9))}


def binary_scores(p, y) -> dict:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return {"n": int(len(y)), "mean_p": float(p.mean()), "observed_rate": float(y.mean()),
            "brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))}


def reliability(p, y, bins=(0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 1.0)) -> list[dict]:
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.digitize(p, bins[1:-1])
    rows = []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum():
            rows.append({"bin": f"{bins[b]:.2f}-{bins[b + 1]:.2f}", "n": int(m.sum()),
                         "mean_p": float(p[m].mean()), "observed": float(y[m].mean())})
    return rows


def required_gap(sd: float, targets=(0.5238, 0.55, 0.60)) -> dict:
    """Projection-minus-line gap needed for P(over) to reach each target under a normal residual distribution
    with this sd (0.5238 = break-even at decimal odds 1.91). Illustrates how much projection difference a
    probability needs; it is NOT evidence that the model beats a market."""
    return {f"{t:.4f}": float(sps.norm.ppf(t) * sd) for t in targets}
