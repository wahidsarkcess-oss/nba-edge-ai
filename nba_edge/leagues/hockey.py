"""NHL model v2: shots, goalie quality and goals, combined into expected goals for a Poisson win model.

    shots model   ridge team ratings on shots on goal (home ice included), like the points model
    goals model   ridge team ratings on goals with the shootout "goal" removed (regulation + overtime goals)
    goalies       save percentage per goalie, shrunk toward the league: (saves + k * lg_sv) / (shots + k)
    expected goals for the home side
        xg_home = w * shots_home * (1 - sv[away goalie]) + (1 - w) * goals_home        (and the same for away)
    win probability: Poisson goals with regulation ties split by ``ot_home`` (model.win_prob)

The goalie is the probable starter before a game (scoreboard probables); in backtests, the goalie who actually
started (summary) stands in for it. Unknown goalies get the league save percentage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nba_edge.leagues import model


@dataclass(frozen=True)
class HockeyParams:
    """Tuned on 2025-26 (walk-forward log loss 0.683 vs 0.686 for the goals-only model; grid w 0-1, k 500/2000,
    alpha 10/30), tested once on 2026-27: log loss 0.669, 60.4% of winners (419 games)."""
    w_shots: float = 1.0
    goalie_k: float = 2000.0
    rating: model.Params = field(default_factory=lambda: model.Params(
        half_life=10000, prior_weight=0.5, alpha=10.0, dist="poisson", ot_home=0.5))


def prepare(games: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Games joined with summary stats; adds shootout-free goals."""
    g = model.prepare(games).merge(stats.drop(columns=["league"], errors="ignore"), on="game_id", how="left")
    so = (g["home_so"].fillna(0) + g["away_so"].fillna(0)) > 0
    home_won = g["home_score"] > g["away_score"]
    g["home_goals"] = g["home_score"] - (so & home_won).astype(float)
    g["away_goals"] = g["away_score"] - (so & ~home_won).astype(float)
    return g


def goalie_table(g: pd.DataFrame, as_of: pd.Timestamp, k: float) -> tuple[dict, float]:
    past = g[(g["status"] == "final") & (g["date"] < as_of)]
    rows = pd.concat([
        past[["home_goalie_id", "home_goalie_sa", "home_goalie_ga"]].set_axis(["gid", "sa", "ga"], axis=1),
        past[["away_goalie_id", "away_goalie_sa", "away_goalie_ga"]].set_axis(["gid", "sa", "ga"], axis=1)])
    rows = rows.dropna()
    if rows.empty:
        return {}, 0.9
    lg = 1 - rows["ga"].sum() / max(rows["sa"].sum(), 1)
    agg = rows.groupby("gid")[["sa", "ga"]].sum()
    sv = ((agg["sa"] - agg["ga"]) + k * lg) / (agg["sa"] + k)
    return sv.to_dict(), float(lg)


@dataclass
class HockeyFit:
    shots: model.Fit | None
    goals: model.Fit
    sv: dict
    lg_sv: float
    p: HockeyParams
    scale: float = 1.0       # league goals / league shots-path goals (adds empty-net goals back)

    def predict(self, home: str, away: str, neutral: int, home_goalie: str | None, away_goalie: str | None) -> dict:
        rp = self.p.rating
        gp = self.goals.predict(home, away, neutral, rp)
        gh, ga = gp["pred_home_pts"], gp["pred_away_pts"]
        if self.shots is not None and self.p.w_shots > 0:
            sp = self.shots.predict(home, away, neutral, rp)
            sv_away = self.sv.get(away_goalie, self.lg_sv)
            sv_home = self.sv.get(home_goalie, self.lg_sv)
            xh = self.p.w_shots * sp["pred_home_pts"] * (1 - sv_away) * self.scale + (1 - self.p.w_shots) * gh
            xa = self.p.w_shots * sp["pred_away_pts"] * (1 - sv_home) * self.scale + (1 - self.p.w_shots) * ga
        else:
            xh, xa = gh, ga
        return {"pred_home_pts": xh, "pred_away_pts": xa, "pred_margin": xh - xa, "pred_total": xh + xa,
                "home_win_prob": model.win_prob(xh, xa, rp), "known": gp["known"]}


def fit(g: pd.DataFrame, as_of: pd.Timestamp, season: int, p: HockeyParams) -> HockeyFit | None:
    goals = model.fit(g, as_of, season, p.rating, cols=("home_goals", "away_goals"))
    if goals is None:
        return None
    shots = model.fit(g, as_of, season, p.rating, cols=("home_shots", "away_shots"))
    sv, lg = goalie_table(g, as_of, p.goalie_k)
    past = g[(g["status"] == "final") & (g["date"] < as_of)].dropna(subset=["home_shots", "away_shots"])
    scale = 1.0
    if len(past):
        actual = (past["home_goals"] + past["away_goals"]).mean()
        from_shots = (past["home_shots"] + past["away_shots"]).mean() * (1 - lg)
        scale = float(actual / from_shots) if from_shots > 0 else 1.0
    return HockeyFit(shots=shots, goals=goals, sv=sv, lg_sv=lg, p=p, scale=scale)


def backtest(g: pd.DataFrame, seasons: list[int], p: HockeyParams) -> pd.DataFrame:
    out = []
    for season in seasons:
        days = sorted(g.loc[(g["season"] == season) & (g["status"] == "final"), "date"].unique())
        for d in days:
            f = fit(g, d, season, p)
            if f is None:
                continue
            for r in g[(g["date"] == d) & (g["status"] == "final")].itertuples():
                pr = f.predict(r.home_id, r.away_id, int(r.neutral), getattr(r, "home_goalie_id", None),
                               getattr(r, "away_goalie_id", None))
                out.append({"game_id": r.game_id, "date": d, "season": season, "home_score": r.home_score,
                            "away_score": r.away_score, **pr})
    return pd.DataFrame(out)


def log_loss(bt: pd.DataFrame) -> float:
    y = (bt["home_score"] > bt["away_score"]).to_numpy(int)
    q = np.clip(bt["home_win_prob"].to_numpy(float), 1e-6, 1 - 1e-6)
    return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())


def usual_goalie(g: pd.DataFrame, team: str, as_of: pd.Timestamp, last: int = 10) -> str | None:
    """The team's most frequent starter over its last ``last`` games before ``as_of`` (fallback when no
    probable starter is posted)."""
    past = g[(g["date"] < as_of) & ((g["home_id"] == team) | (g["away_id"] == team))].tail(last)
    ids = pd.concat([past.loc[past["home_id"] == team, "home_goalie_id"],
                     past.loc[past["away_id"] == team, "away_goalie_id"]]).dropna()
    return None if ids.empty else str(ids.value_counts().index[0])
