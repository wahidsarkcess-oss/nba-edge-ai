"""NBA team points: how many points each team should score in an upcoming game.

Model: each team has an attack rating (points it scores above the league average) and a defence rating (points it
lets in above the average), plus one home advantage:

    home points = average + home advantage + attack[home] + defence[away]
    away points = average + attack[away] + defence[home]

Fitted by weighted ridge least squares on final games before the game day only. Recent games weigh more (half-life
about 87 days) and the ratings are pulled toward zero (ridge), so a team with few games stays near average. The
spread of the misses (standard deviation) turns an expected score into a chance of going over a line, with a normal
curve. Both settings were fixed before testing, not tuned on the results.

The game total is the sum of the two team projections. Recording and display only: this changes no saved
prediction, pick or active model.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql

XI = 0.008            # time decay per day (half-life ~87 days)
RIDGE = 20.0          # pull toward average, in games' worth of evidence
WINDOW_DAYS = 730     # games older than this are ignored
MIN_GAMES = 100


@dataclass
class PointsFit:
    teams: dict
    attack: np.ndarray
    defence: np.ndarray
    mu: float
    home_adv: float
    sd_team: float
    sd_total: float
    n_games: int
    sd_margin: float = 12.0   # spread of the final margin around the predicted margin (points)

    def predict(self, home, away, neutral: int = 0) -> tuple[float, float]:
        ih, ia = self.teams.get(home), self.teams.get(away)
        ah, dh = (self.attack[ih], self.defence[ih]) if ih is not None else (0.0, 0.0)
        aa, da = (self.attack[ia], self.defence[ia]) if ia is not None else (0.0, 0.0)
        hp = self.mu + (0.0 if neutral else self.home_adv) + ah + da
        return float(hp), float(self.mu + aa + dh)

    def known(self, team) -> bool:
        return team in self.teams


def team_frame(db_path: Path | None = None) -> pd.DataFrame:
    """One row per final NBA game: date, season, home and away team ids and points."""
    t = read_sql("SELECT game_id, team_id, season, game_date, is_home, pts FROM team_games", path=db_path)
    if t.empty:
        return pd.DataFrame(columns=["game_id", "season", "game_date", "home_id", "away_id", "home_pts", "away_pts"])
    h = t[t["is_home"] == 1].rename(columns={"team_id": "home_id", "pts": "home_pts"})
    a = t[t["is_home"] == 0].rename(columns={"team_id": "away_id", "pts": "away_pts"})[["game_id", "away_id", "away_pts"]]
    g = h.drop(columns="is_home").merge(a, on="game_id").dropna(subset=["home_pts", "away_pts"])
    return g.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)


def fit(games: pd.DataFrame, as_of, xi: float = XI, ridge: float = RIDGE, window: int = WINDOW_DAYS,
        min_games: int = MIN_GAMES) -> PointsFit | None:
    """Fit on games dated strictly before ``as_of`` (and within ``window`` days of it)."""
    as_of = pd.Timestamp(as_of)
    d = pd.to_datetime(games["game_date"])
    g = games[(d < as_of) & (d >= as_of - pd.Timedelta(days=window))]
    if len(g) < min_games:
        return None
    teams = {t: i for i, t in enumerate(pd.unique(pd.concat([g["home_id"], g["away_id"]])))}
    n, m = len(teams), len(g)
    hi, ai = g["home_id"].map(teams).to_numpy(), g["away_id"].map(teams).to_numpy()
    w = np.exp(-xi * (as_of - pd.to_datetime(g["game_date"])).dt.days.to_numpy(float))
    # columns: mu, home_adv, attack_0..n-1, defence_0..n-1; two rows per game
    X = np.zeros((2 * m, 2 + 2 * n))
    r = np.arange(m)
    X[:, 0] = 1
    X[r, 1] = 1
    X[r, 2 + hi] = 1
    X[r, 2 + n + ai] = 1
    X[m + r, 2 + ai] = 1
    X[m + r, 2 + n + hi] = 1
    y = np.concatenate([g["home_pts"].to_numpy(float), g["away_pts"].to_numpy(float)])
    ww = np.concatenate([w, w])
    pen = np.r_[0.0, 0.0, np.full(2 * n, ridge)]
    A = X.T @ (X * ww[:, None]) + np.diag(pen)
    beta = np.linalg.solve(A, X.T @ (ww * y))
    res = y - X @ beta
    tot = res[:m] + res[m:]
    return PointsFit(teams=teams, attack=beta[2:2 + n], defence=beta[2 + n:], mu=float(beta[0]),
                     home_adv=float(beta[1]), sd_team=float(np.sqrt(np.average(res ** 2, weights=ww))),
                     sd_total=float(np.sqrt(np.average(tot ** 2, weights=w))), n_games=m,
                     sd_margin=float(np.sqrt(np.average((res[:m] - res[m:]) ** 2, weights=w))))


def p_over(expected: float, line: float, sd: float) -> float:
    """Chance of finishing above ``line`` with a normal curve around ``expected``."""
    return 0.5 * (1 - erf((line - expected) / (sd * sqrt(2))))


def upcoming(db_path: Path | None = None, days: int = 3, now: datetime | None = None) -> pd.DataFrame:
    """Expected points for every scheduled NBA game in the next ``days`` days."""
    now = now or datetime.now(UTC)
    f = read_sql("SELECT game_id, game_date, tipoff_utc, home_team_id, away_team_id, home_team, away_team, "
                 "is_neutral FROM fixtures WHERE status = 'scheduled'", path=db_path)
    if f.empty:
        return pd.DataFrame()
    f["t"] = pd.to_datetime(f["tipoff_utc"], utc=True, errors="coerce")
    f = f[(f["t"] > now) & (f["t"] <= now + timedelta(days=days))].sort_values("t")
    games = team_frame(db_path)
    fits: dict = {}
    rows = []
    for r in f.itertuples():
        day = pd.Timestamp(r.game_date)
        if day not in fits:
            fits[day] = fit(games, day)
        ft = fits[day]
        if ft is None:
            continue
        hp, ap = ft.predict(r.home_team_id, r.away_team_id, int(r.is_neutral or 0))
        rows.append({"game_id": r.game_id, "t": r.t, "home_team": r.home_team, "away_team": r.away_team,
                     "home_team_id": r.home_team_id, "away_team_id": r.away_team_id,
                     "home_pts": hp, "away_pts": ap, "total": hp + ap, "margin": hp - ap,
                     "sd_team": ft.sd_team, "sd_total": ft.sd_total})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- research log
CHALLENGER = "team points ratings (ridge, time decay)"
BASELINE = "season averages (points scored and allowed)"


def season_average_baseline(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Each team's season-to-date points scored and allowed, averaged with the opponent's (league average for a
    team with fewer than 5 games this season)."""
    season = test["season"].iloc[0]
    cur = train[train["season"] == season]
    league = float(np.concatenate([cur["home_pts"], cur["away_pts"]]).mean()) if len(cur) else \
        float(np.concatenate([train["home_pts"], train["away_pts"]]).mean())
    long = pd.concat([cur[["home_id", "home_pts", "away_pts"]].set_axis(["team", "scored", "allowed"], axis=1),
                      cur[["away_id", "away_pts", "home_pts"]].set_axis(["team", "scored", "allowed"], axis=1)])
    agg = long.groupby("team").agg(n=("scored", "size"), scored=("scored", "mean"), allowed=("allowed", "mean"))
    agg.loc[agg["n"] < 5, ["scored", "allowed"]] = league
    sc = lambda t: agg["scored"].get(t, league)
    al = lambda t: agg["allowed"].get(t, league)
    return pd.DataFrame({"home": [(sc(h) + al(a)) / 2 for h, a in zip(test["home_id"], test["away_id"])],
                         "away": [(sc(a) + al(h)) / 2 for h, a in zip(test["home_id"], test["away_id"])]},
                        index=test.index)


def model_predictions(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    f = fit(train, pd.Timestamp(test["game_date"].min()))
    rows = [(np.nan, np.nan) if f is None else f.predict(h, a) for h, a in zip(test["home_id"], test["away_id"])]
    return pd.DataFrame(rows, columns=["home", "away"], index=test.index)


def run_experiment(db_path: Path | None = None, now=None, seasons: int = 3, block_days: int = 7) -> dict:
    """Log two experiments: team points (each team's score) and game total, on unseen games."""
    from nba_edge import experiments as E
    g = team_frame(db_path)
    keep = sorted(g["season"].unique())[-seasons:]
    g = g[g["season"].isin(keep)].reset_index(drop=True)
    if len(g) < 500:
        return {}
    days = g["game_date"].nunique()
    n_folds = max(4, (days - int(days * 0.4)) // block_days)
    cache: dict = {}

    def both(train, test):
        key = tuple(test.index)
        if key not in cache:
            cache[key] = (season_average_baseline(train, test), model_predictions(train, test))
        return cache[key]

    g["total"] = g["home_pts"] + g["away_pts"]
    out = {}
    tot = E.walk_forward(g, "total", lambda tr, te: both(tr, te)[0].sum(axis=1).to_numpy(),
                         lambda tr, te: both(tr, te)[1].sum(axis=1).to_numpy(), n_folds=n_folds, numeric=True)
    home = E.walk_forward(g, "home_pts", lambda tr, te: both(tr, te)[0]["home"].to_numpy(),
                          lambda tr, te: both(tr, te)[1]["home"].to_numpy(), n_folds=n_folds, numeric=True)
    away = E.walk_forward(g, "away_pts", lambda tr, te: both(tr, te)[0]["away"].to_numpy(),
                          lambda tr, te: both(tr, te)[1]["away"].to_numpy(), n_folds=n_folds, numeric=True)
    team = pd.concat([home, away], ignore_index=True)
    notes = f"seasons {', '.join(keep)}; {block_days}-day test blocks"
    for market, oos, what in (("team points", team, "each team's points"), ("game total", tot, "the game total")):
        oos = oos.dropna(subset=["p_baseline", "p_challenger"])
        eid = E.register(f"Team ratings with time decay predict {what} closer than season averages on unseen games.",
                         "NBA", market, BASELINE, CHALLENGER, db_path, now, notes=notes)
        out[market] = (eid, E.record(eid, oos, db_path, now=now, numeric=True))
    return out


def due(db_path: Path | None = None, now=None, days: int = 28, challenger: str = CHALLENGER) -> bool:
    from nba_edge import experiments as E
    log = E.load(db_path)
    if log.empty:
        return True
    mine = log[(log["challenger"] == challenger) & (log["status"] == "done")]
    if mine.empty:
        return True
    last = pd.to_datetime(mine["created_at_utc"], utc=True, format="ISO8601").max()
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    return (now - last) >= pd.Timedelta(days=days)
