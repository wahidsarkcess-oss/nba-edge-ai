"""Team-rating model for leagues without the NBA feature set (college basketball first).

Points model, fitted by weighted ridge regression on every earlier game:

    home_pts = mu + hca * (not neutral) + O[home] - D[away] + e
    away_pts = mu                       + O[away] - D[home] + e

O = offensive rating, D = defensive rating (points prevented), mu = league scoring level, hca = home-court
advantage. Weights decay with age (``half_life`` days); games from earlier seasons are further multiplied by
``prior_weight`` so last season acts as a prior that the new season quickly overrides. Ridge (``alpha``) shrinks
teams with few games toward average. Margin = home_pts - away_pts; win probability = Phi(margin / sigma).

Leakage: ``predict_day`` fits only on games strictly before the day being predicted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm, skellam


@dataclass(frozen=True)
class Params:
    """Defaults tuned for college basketball on the 2025-26 season (walk-forward log loss; grid over half life
    30-10000 d, prior weight 0.1-0.7, alpha 0.25-10, sigma 9-18) and then tested once on 2026-27 games."""
    half_life: float = 10000.0   # days; tuning preferred no decay within a season
    prior_weight: float = 0.2    # multiplier for games from earlier seasons
    alpha: float = 0.25          # ridge penalty on O and D
    sigma: float = 12.0          # margin standard deviation for win probability ("normal")
    total_sigma: float = 17.5
    dist: str = "normal"         # "normal" (basketball), "poisson" (hockey: ties go to OT) or "soccer"
    ot_home: float = 0.5         # "poisson": share of regulation ties (OT/shootout) won by the home team
    draw_boost: float = 1.0      # "soccer": multiplier on the independent-Poisson draw probability (renormalised)


LEAGUE_PARAMS: dict[str, Params] = {
    "ncaab": Params(),
    # NFL: tuned on the 2023-24 and 2024-25 seasons (walk-forward log loss; half life 90-10000 d, prior weight
    # 0.2-0.7, alpha 1-30, sigma 12-15), tested once on 2025-26 (63.2% winners, log loss 0.635, 285 games) and
    # 2026-27 to date (62.0%, 0.625, 179 games). total_sigma = out-of-sample total error SD on the tuning seasons.
    "nfl": Params(half_life=180.0, prior_weight=0.7, alpha=3.0, sigma=13.5, total_sigma=13.3),
    # Soccer (three-way on 90 minutes, goals as Poisson): tuned on 2023-24 and 2024-25 (walk-forward 3-way log
    # loss; half life 120-10000 d, prior weight 0.3-1, alpha 1-30, draw boost 1-1.3), tested once on 2025-26 and
    # 2026-27 to date: EPL 47.1% / 49.6% right (log loss 1.026 / 1.020 vs 1.079 / 1.077 for season base rates),
    # La Liga 53.4% / 54.6% (0.979 / 0.949 vs 1.046 / 1.078), Champions League 58.6% / 67.8% (0.920 / 0.855 vs
    # 1.021 / 0.959).
    "epl": Params(half_life=240.0, prior_weight=1.0, alpha=1.0, dist="soccer", draw_boost=1.1),
    "laliga": Params(half_life=10000.0, prior_weight=0.3, alpha=1.0, dist="soccer", draw_boost=1.1),
    "ucl": Params(half_life=365.0, prior_weight=1.0, alpha=3.0, dist="soccer", draw_boost=1.0),
}


# soccer competitions without their own tuning: settings between the three tuned soccer leagues
SOCCER_DEFAULT = Params(half_life=365.0, prior_weight=0.7, alpha=1.0, dist="soccer", draw_boost=1.1)


def params_for(league: str) -> Params:
    """Tuned settings for a league (see each league's entry for how they were chosen)."""
    if league in LEAGUE_PARAMS:
        return LEAGUE_PARAMS[league]
    from nba_edge.leagues import LEAGUES
    return SOCCER_DEFAULT if LEAGUES.get(league, {}).get("three_way") else Params()


def outcome_probs(hg: float, ag: float, p: Params) -> tuple[float, float, float]:
    """Soccer: (home win, draw, away win) from expected goals, independent Poisson with a draw adjustment."""
    lh, la = max(hg, 0.05), max(ag, 0.05)
    home = 1 - skellam.cdf(0, lh, la)
    draw = skellam.pmf(0, lh, la) * p.draw_boost
    away = skellam.cdf(-1, lh, la)
    s = home + draw + away
    return float(home / s), float(draw / s), float(away / s)


def win_prob(hp: float, ap: float, p: Params) -> float:
    """Home win probability from predicted scores (soccer: home win in 90 minutes, draws excluded)."""
    if p.dist == "soccer":
        return outcome_probs(hp, ap, p)[0]
    if p.dist == "poisson":
        lh, la = max(hp, 0.2), max(ap, 0.2)
        ahead = 1 - skellam.cdf(0, lh, la)          # more goals in regulation
        tie = skellam.pmf(0, lh, la)
        return float(ahead + tie * p.ot_home)
    return float(norm.cdf((hp - ap) / p.sigma))


@dataclass
class Fit:
    teams: dict              # team_id -> index
    O: np.ndarray
    D: np.ndarray
    mu: float
    hca: float
    n_games: dict            # team_id -> weighted games (current season)

    def predict(self, home: str, away: str, neutral: int, p: Params) -> dict:
        ih, ia = self.teams.get(home), self.teams.get(away)
        oh, dh = (self.O[ih], self.D[ih]) if ih is not None else (0.0, 0.0)
        oa, da = (self.O[ia], self.D[ia]) if ia is not None else (0.0, 0.0)
        hp = self.mu + (0.0 if neutral else self.hca) + oh - da
        ap = self.mu + oa - dh
        margin = hp - ap
        out = {"pred_home_pts": hp, "pred_away_pts": ap, "pred_margin": margin, "pred_total": hp + ap,
               "home_win_prob": win_prob(hp, ap, p), "known": ih is not None and ia is not None}
        if p.dist == "soccer":
            out["draw_prob"] = outcome_probs(hp, ap, p)[1]
        return out


def fit(games: pd.DataFrame, as_of: pd.Timestamp, season: int, p: Params,
        cols: tuple[str, str] = ("home_score", "away_score")) -> Fit | None:
    """Fit on final games before ``as_of`` (a date). ``season`` is the season being predicted. ``cols`` are the
    per-side quantities to rate (points by default; e.g. shots for hockey)."""
    hcol, acol = cols
    g = games[(games["status"] == "final") & (games["date"] < as_of)].dropna(subset=[hcol, acol])
    if len(g) < 50:
        return None
    teams = {t: i for i, t in enumerate(pd.unique(pd.concat([g["home_id"], g["away_id"]])))}
    n = len(teams)
    hi = g["home_id"].map(teams).to_numpy()
    ai = g["away_id"].map(teams).to_numpy()
    age = (as_of - g["date"]).dt.days.to_numpy(dtype=float)
    w = 0.5 ** (age / p.half_life) * np.where(g["season"].to_numpy() == season, 1.0, p.prior_weight)
    neutral = g["neutral"].to_numpy(dtype=float)
    # unknowns: [mu, hca, O_0..O_n-1, D_0..D_n-1]; two observations per game, each touching 4 unknowns,
    # so the normal equations are accumulated directly (no dense design matrix)
    k = 2 + 2 * n
    zero = np.zeros(len(g), dtype=int)
    cols = np.vstack([np.column_stack([zero, zero + 1, 2 + hi, 2 + n + ai]),     # home points
                      np.column_stack([zero, zero + 1, 2 + ai, 2 + n + hi])])    # away points
    vals = np.vstack([np.column_stack([np.ones(len(g)), 1.0 - neutral, np.ones(len(g)), -np.ones(len(g))]),
                      np.column_stack([np.ones(len(g)), np.zeros(len(g)), np.ones(len(g)), -np.ones(len(g))])])
    y = np.concatenate([g[hcol].to_numpy(float), g[acol].to_numpy(float)])
    ww = np.concatenate([w, w])
    A = np.zeros((k, k))
    b = np.zeros(k)
    for i in range(4):
        np.add.at(b, cols[:, i], ww * vals[:, i] * y)
        for j in range(4):
            np.add.at(A, (cols[:, i], cols[:, j]), ww * vals[:, i] * vals[:, j])
    A[2:, 2:] += p.alpha * np.eye(2 * n)
    sol = np.linalg.solve(A, b)
    cur = g[g["season"] == season]
    counts = pd.concat([cur["home_id"], cur["away_id"]]).value_counts().to_dict()
    return Fit(teams=teams, O=sol[2:2 + n], D=sol[2 + n:], mu=float(sol[0]), hca=float(sol[1]), n_games=counts)


def prepare(games: pd.DataFrame) -> pd.DataFrame:
    g = games.copy()
    g["date"] = pd.to_datetime(g["game_date"])
    return g


def predict_day(games: pd.DataFrame, day, p: Params, fitted: Fit | None = None) -> pd.DataFrame:
    """Predictions for every game on ``day`` using only earlier games."""
    g = games if "date" in games else prepare(games)
    day = pd.Timestamp(day)
    todays = g[g["date"] == day]
    if todays.empty:
        return pd.DataFrame()
    season = int(todays["season"].iloc[0])
    f = fitted or fit(g, day, season, p)
    if f is None:
        return pd.DataFrame()
    rows = []
    for r in todays.itertuples():
        pr = f.predict(r.home_id, r.away_id, int(r.neutral), p)
        rows.append({"game_id": r.game_id, "home_games": f.n_games.get(r.home_id, 0),
                     "away_games": f.n_games.get(r.away_id, 0), **pr})
    return pd.DataFrame(rows)


def backtest(games: pd.DataFrame, seasons: list[int], p: Params, min_season_games: int = 0) -> pd.DataFrame:
    """Walk forward day by day through ``seasons``: each day is predicted from earlier games only."""
    g = prepare(games)
    out = []
    for season in seasons:
        days = sorted(g.loc[(g["season"] == season) & (g["status"] == "final"), "date"].unique())
        for d in days:
            pr = predict_day(g, d, p)
            if pr.empty:
                continue
            out.append(pr.assign(date=d, season=season))
    if not out:
        return pd.DataFrame()
    bt = pd.concat(out, ignore_index=True).merge(
        g[["game_id", "home_score", "away_score", "neutral", "home_id", "away_id", "spread_home", "total_line",
           "ml_home", "ml_away"]], on="game_id")
    bt = bt.dropna(subset=["home_score", "away_score"])
    if min_season_games:
        bt = bt[(bt["home_games"] >= min_season_games) & (bt["away_games"] >= min_season_games)]
    return bt


def rescore(bt: pd.DataFrame, p: Params) -> pd.Series:
    """Home win probabilities of a backtest under different probability settings (same fitted scores)."""
    return pd.Series([win_prob(h, a, p) for h, a in zip(bt["pred_home_pts"], bt["pred_away_pts"])], index=bt.index)


def metrics(bt: pd.DataFrame) -> dict:
    if bt.empty:
        return {"n": 0}
    y = (bt["home_score"] > bt["away_score"]).astype(int).to_numpy()
    q = np.clip(bt["home_win_prob"].to_numpy(float), 1e-6, 1 - 1e-6)
    margin = (bt["home_score"] - bt["away_score"]).to_numpy(float)
    total = (bt["home_score"] + bt["away_score"]).to_numpy(float)
    return {"n": len(bt), "accuracy": float(((q >= 0.5) == y).mean()),
            "log_loss": float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()),
            "brier": float(((q - y) ** 2).mean()),
            "margin_mae": float(np.abs(bt["pred_margin"].to_numpy() - margin).mean()),
            "total_mae": float(np.abs(bt["pred_total"].to_numpy() - total).mean()),
            "margin_sd": float(np.std(bt["pred_margin"].to_numpy() - margin)),
            "total_sd": float(np.std(bt["pred_total"].to_numpy() - total)),
            "home_rate": float(y.mean())}


def params_dict(p: Params) -> dict:
    return asdict(p)
