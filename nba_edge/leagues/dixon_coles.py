"""Football score model (Dixon and Coles, 1997): a full probability for every scoreline, from which every goals
market follows consistently.

Goals for each side are Poisson with

    log(home_rate) = mu + home_adv * (not neutral) + attack[home] + defence[away]
    log(away_rate) = mu                            + attack[away] + defence[home]

(``defence`` is goals let in: higher = leakier). Older games count less (weight exp(-xi * age in days)); a small
ridge penalty pulls teams with few games toward average. ``rho`` then corrects the four low scores (0-0, 1-0, 0-1,
1-1), which independent Poisson gets wrong, by maximising the same weighted likelihood.

From the scoreline grid: 1X2, double chance, both teams to score, match and team totals, correct score and Asian
handicap (whole, half and quarter lines, with pushes). Fitting uses games strictly before the day predicted.

Numpy only, no network, no bookmaker: fair odds here are 1 / probability, never a price to bet at.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma

import numpy as np
import pandas as pd

MAX_GOALS = 10
RHO_GRID = np.round(np.arange(-0.20, 0.101, 0.01), 2)


@dataclass(frozen=True)
class DCParams:
    # fixed before any testing: xi = 0.0019/day is the decay Dixon and Coles reported (half life about a year);
    # ridge 1.0 is a mild pull toward average. Not tuned on the test games.
    xi: float = 0.0019
    ridge: float = 1.0
    max_iter: int = 50
    tol: float = 1e-7
    min_games: int = 50


@dataclass
class DCFit:
    teams: dict
    attack: np.ndarray
    defence: np.ndarray
    mu: float
    home_adv: float
    rho: float
    n_games: int

    def rates(self, home, away, neutral: int = 0) -> tuple[float, float]:
        ih, ia = self.teams.get(home), self.teams.get(away)
        ah, dh = (self.attack[ih], self.defence[ih]) if ih is not None else (0.0, 0.0)
        aa, da = (self.attack[ia], self.defence[ia]) if ia is not None else (0.0, 0.0)
        lh = np.exp(self.mu + (0.0 if neutral else self.home_adv) + ah + da)
        la = np.exp(self.mu + aa + dh)
        return float(lh), float(la)

    def grid(self, home, away, neutral: int = 0) -> np.ndarray:
        return score_grid(*self.rates(home, away, neutral), self.rho)

    def known(self, team) -> bool:
        return team in self.teams


def _poisson_pmf(lam: float, n: int = MAX_GOALS) -> np.ndarray:
    k = np.arange(n + 1)
    return np.exp(k * np.log(max(lam, 1e-9)) - lam - np.array([lgamma(i + 1) for i in k]))


def tau(hg, ag, lh, la, rho):
    """Dixon-Coles low-score correction (1 for every score other than 0-0, 1-0, 0-1, 1-1)."""
    hg, ag = np.asarray(hg), np.asarray(ag)
    lh, la = np.asarray(lh, float), np.asarray(la, float)
    t = np.ones(np.broadcast(hg, ag, lh, la).shape)
    t = np.where((hg == 0) & (ag == 0), 1 - lh * la * rho, t)
    t = np.where((hg == 0) & (ag == 1), 1 + lh * rho, t)
    t = np.where((hg == 1) & (ag == 0), 1 + la * rho, t)
    t = np.where((hg == 1) & (ag == 1), 1 - rho, t)
    return t


def score_grid(lh: float, la: float, rho: float = 0.0, n: int = MAX_GOALS) -> np.ndarray:
    """P(home goals = i, away goals = j) for i, j in 0..n; the last row/column carry the tail so it sums to 1."""
    ph, pa = _poisson_pmf(lh, n), _poisson_pmf(la, n)
    ph[-1] += max(0.0, 1 - ph.sum())
    pa[-1] += max(0.0, 1 - pa.sum())
    g = np.outer(ph, pa)
    g[0, 0] *= 1 - lh * la * rho
    g[0, 1] *= 1 + lh * rho
    g[1, 0] *= 1 + la * rho
    g[1, 1] *= 1 - rho
    g = np.clip(g, 0, None)
    return g / g.sum()


def _weights(dates: pd.Series, as_of: pd.Timestamp, xi: float) -> np.ndarray:
    age = (as_of - pd.to_datetime(dates)).dt.days.to_numpy(float)
    return np.exp(-xi * age)


def fit(games: pd.DataFrame, as_of, p: DCParams | None = None) -> DCFit | None:
    """Fit on final games dated strictly before ``as_of``. Columns: game_date, home_id, away_id, home_score,
    away_score, optional neutral and status."""
    p = p or DCParams()
    as_of = pd.Timestamp(as_of)
    g = games
    if "status" in g:
        g = g[g["status"] == "final"]
    g = g[pd.to_datetime(g["game_date"]) < as_of].dropna(subset=["home_score", "away_score"])
    if len(g) < p.min_games:
        return None
    teams = {t: i for i, t in enumerate(pd.unique(pd.concat([g["home_id"], g["away_id"]])))}
    n = len(teams)
    hi = g["home_id"].map(teams).to_numpy()
    ai = g["away_id"].map(teams).to_numpy()
    neutral = g["neutral"].fillna(0).to_numpy(float) if "neutral" in g else np.zeros(len(g))
    w = _weights(g["game_date"], as_of, p.xi)
    hs, as_ = g["home_score"].to_numpy(float), g["away_score"].to_numpy(float)

    # parameters: [mu, home_adv, attack_0..n-1, defence_0..n-1]; each observation touches four of them
    k = 2 + 2 * n
    z = np.zeros(len(g), dtype=int)
    idx = np.vstack([np.column_stack([z, z + 1, 2 + hi, 2 + n + ai]),
                     np.column_stack([z, z + 1, 2 + ai, 2 + n + hi])])
    val = np.vstack([np.column_stack([np.ones(len(g)), 1 - neutral, np.ones(len(g)), np.ones(len(g))]),
                     np.column_stack([np.ones(len(g)), np.zeros(len(g)), np.ones(len(g)), np.ones(len(g))])])
    y = np.concatenate([hs, as_])
    ww = np.concatenate([w, w])
    beta = np.zeros(k)
    beta[0] = np.log(max(np.average(y, weights=ww), 0.1))
    pen = np.r_[0.0, 0.0, np.full(2 * n, p.ridge)]

    def loglik(b):
        eta = (b[idx] * val).sum(1)
        return float(np.sum(ww * (y * eta - np.exp(eta))) - 0.5 * np.sum(pen * b * b))

    ll = loglik(beta)
    for _ in range(p.max_iter):
        eta = (beta[idx] * val).sum(1)
        lam = np.exp(eta)
        grad = np.zeros(k)
        H = np.zeros((k, k))
        r = ww * (y - lam)
        q = ww * lam
        for i in range(4):
            np.add.at(grad, idx[:, i], r * val[:, i])
            for j in range(4):
                np.add.at(H, (idx[:, i], idx[:, j]), q * val[:, i] * val[:, j])
        grad -= pen * beta
        H[np.diag_indices(k)] += pen + 1e-9
        step = np.linalg.solve(H, grad)
        t = 1.0
        while t > 1e-4:
            cand = beta + t * step
            cl = loglik(cand)
            if cl >= ll - 1e-12:
                break
            t /= 2
        beta, gain, ll = cand, cl - ll, cl
        if abs(gain) < p.tol * max(1.0, abs(ll)):
            break
    eta = (beta[idx] * val).sum(1)
    lam_h, lam_a = np.exp(eta[: len(g)]), np.exp(eta[len(g):])
    rho = fit_rho(hs, as_, lam_h, lam_a, w)
    return DCFit(teams=teams, attack=beta[2:2 + n], defence=beta[2 + n:], mu=float(beta[0]),
                 home_adv=float(beta[1]), rho=rho, n_games=len(g))


def fit_rho(hs, as_, lam_h, lam_a, w) -> float:
    """Low-score correction that maximises the weighted likelihood, over a grid that keeps every tau positive."""
    low = (hs <= 1) & (as_ <= 1)
    if not low.any():
        return 0.0
    best, best_ll = 0.0, -np.inf
    for rho in RHO_GRID:
        t = tau(hs[low], as_[low], lam_h[low], lam_a[low], rho)
        if np.any(t <= 0):
            continue
        ll = float(np.sum(w[low] * np.log(t)))
        if ll > best_ll:
            best, best_ll = float(rho), ll
    return best


# ------------------------------------------------------------------ markets from one scoreline grid

def asian_handicap(grid: np.ndarray, line: float) -> dict:
    """Home side at ``line`` (e.g. -0.75). Quarter lines are half on each neighbouring line. Returns the share of
    stake won, pushed and lost, and the fair decimal odds (expected profit zero)."""
    n = grid.shape[0]
    margins = np.subtract.outer(np.arange(n), np.arange(n))
    halves = (line - 0.25, line + 0.25) if abs(line * 4) % 2 == 1 else (line, line)
    win = push = lose = 0.0
    for h in halves:
        adj = margins + h
        win += 0.5 * grid[adj > 1e-9].sum()
        push += 0.5 * grid[np.abs(adj) <= 1e-9].sum()
        lose += 0.5 * grid[adj < -1e-9].sum()
    fair = 1 + lose / win if win > 0 else None
    return {"line": float(line), "win": float(win), "push": float(push), "lose": float(lose),
            "fair_odds": float(fair) if fair else None}


def markets(grid: np.ndarray, top_scores: int = 8) -> dict:
    n = grid.shape[0]
    hg = np.arange(n)[:, None]
    ag = np.arange(n)[None, :]
    home, draw, away = grid[hg > ag].sum(), np.trace(grid), grid[hg < ag].sum()
    total = hg + ag
    out = {
        "home": home, "draw": draw, "away": away,
        "home_or_draw": home + draw, "draw_or_away": draw + away, "home_or_away": home + away,
        "btts_yes": grid[1:, 1:].sum(),
        "exp_home_goals": float((grid.sum(1) * np.arange(n)).sum()),
        "exp_away_goals": float((grid.sum(0) * np.arange(n)).sum()),
    }
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        out[f"over_{line}"] = grid[total > line].sum()
    for line in (0.5, 1.5, 2.5):
        out[f"home_over_{line}"] = grid[np.broadcast_to(hg > line, grid.shape)].sum()
        out[f"away_over_{line}"] = grid[np.broadcast_to(ag > line, grid.shape)].sum()
    flat = [(grid[i, j], f"{i}-{j}") for i in range(n) for j in range(n)]
    flat.sort(reverse=True)
    out["correct_score"] = [{"score": s, "prob": float(pr)} for pr, s in flat[:top_scores]]
    out["asian_handicap"] = [asian_handicap(grid, ln) for ln in np.arange(-2.0, 2.01, 0.25)]
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in out.items()}


def predict_day(games: pd.DataFrame, day, p: DCParams | None = None, fitted: DCFit | None = None) -> pd.DataFrame:
    """Every market for the games on ``day``, from games before that day only."""
    day = pd.Timestamp(day)
    todays = games[pd.to_datetime(games["game_date"]) == day]
    if todays.empty:
        return pd.DataFrame()
    f = fitted or fit(games, day, p)
    if f is None:
        return pd.DataFrame()
    rows = []
    for r in todays.itertuples():
        neutral = int(getattr(r, "neutral", 0) or 0)
        m = markets(f.grid(r.home_id, r.away_id, neutral))
        rows.append({"game_id": r.game_id, "home_known": f.known(r.home_id), "away_known": f.known(r.away_id),
                     "rho": f.rho, **m})
    return pd.DataFrame(rows)
