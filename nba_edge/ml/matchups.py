"""Module 3 - one matchup record per game (home vs away)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_edge.ml.elo import compute_elo
from nba_edge.ml.pregame import compute_team_pregame, team_feature_columns

ID_COLS = ["game_id", "game_date", "season", "home_team_id", "away_team_id", "home_team", "away_team"]
TARGET_COLS = ["home_win", "home_pts", "away_pts"]

# (name, home-side column, away-side column, description); value = home - away
_DIFF_SPECS = [
    ("home_off_vs_away_def_l10", "off_rtg_l10", "def_rtg_l10", "Home ORtg (last 10) minus away DRtg (last 10)"),
    ("away_off_vs_home_def_l10", "def_rtg_l10", "off_rtg_l10", "Home DRtg (last 10) minus away ORtg (last 10)"),
    ("home_off_vs_away_def_season", "off_rtg_season", "def_rtg_season", "Home ORtg minus away DRtg, season"),
    ("away_off_vs_home_def_season", "def_rtg_season", "off_rtg_season", "Home DRtg minus away ORtg, season"),
    ("net_rtg_diff_l10", "net_rtg_l10", "net_rtg_l10", "Net rating differential, last 10"),
    ("net_rtg_diff_season", "net_rtg_season", "net_rtg_season", "Net rating differential, season"),
    ("pace_diff_season", "pace_season", "pace_season", "Pace differential, season"),
    ("reb_diff_l10", "reb_margin_l10", "reb_margin_l10", "Rebound-margin differential, last 10"),
    ("efg_diff_l10", "efg_pct_l10", "efg_pct_l10", "Effective FG% differential, last 10"),
    ("ts_diff_l10", "ts_pct_l10", "ts_pct_l10", "True shooting differential, last 10"),
    ("tov_diff_l10", "tov_rate_l10", "tov_rate_l10", "Turnover-rate differential, last 10"),
    ("margin_diff_l10", "margin_l10", "margin_l10", "Average margin differential, last 10"),
    ("win_pct_diff_season", "win_pct_season", "win_pct_season", "Win % differential, season"),
    ("rest_diff", "rest_days", "rest_days", "Rest-days differential"),
    ("elo_diff", "elo_pre", "elo_pre", "Pre-game Elo differential (home minus away)"),
]


def diff_feature_columns() -> list[str]:
    return [d[0] for d in _DIFF_SPECS] + ["elo_home_prob"]


def model_feature_columns() -> list[str]:
    tf = team_feature_columns()
    return [f"home_{c}" for c in tf] + [f"away_{c}" for c in tf] + diff_feature_columns()


def describe_matchup_feature(col: str) -> str:
    from nba_edge.ml.pregame import describe_team_feature
    for name, _, _, desc in _DIFF_SPECS:
        if col == name:
            return desc
    if col == "elo_home_prob":
        return "Elo-implied home win probability (fixed a-priori Elo parameters)"
    side, _, rest = col.partition("_")
    return f"{side.capitalize()} team: {describe_team_feature(rest)}"


def build_matchups(tg: pd.DataFrame, team_feats: pd.DataFrame | None = None,
                   elo_kwargs: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Return (matchups, stats). Games without exactly one home and one away row are dropped."""
    if tg.empty:
        return pd.DataFrame(columns=ID_COLS + model_feature_columns() + TARGET_COLS), {"games": 0, "excluded": 0}
    tf = team_feats if team_feats is not None else compute_team_pregame(tg, elo_kwargs)
    fcols = team_feature_columns()

    counts = tg.groupby("game_id")["is_home"].agg(
        n="size", homes=lambda s: int((s == 1).sum()), aways=lambda s: int((s == 0).sum()))
    good = counts[(counts["n"] == 2) & (counts["homes"] == 1) & (counts["aways"] == 1)].index
    tfg = tf[tf["game_id"].isin(good)]
    pts = tg[["game_id", "team_id", "pts"]]

    home = tfg[tfg["is_home"] == 1].merge(pts, on=["game_id", "team_id"])
    away = tfg[tfg["is_home"] == 0].merge(pts, on=["game_id", "team_id"])
    home = home.rename(columns={"team_id": "home_team_id", "team_abbreviation": "home_team", "pts": "home_pts",
                                **{c: f"home_{c}" for c in fcols}}).drop(columns=["is_home"])
    away = away.rename(columns={"team_id": "away_team_id", "team_abbreviation": "away_team", "pts": "away_pts",
                                **{c: f"away_{c}" for c in fcols}}).drop(columns=["is_home", "season", "game_date"])
    m = home.merge(away, on="game_id", how="inner")

    for name, hcol, acol, _ in _DIFF_SPECS:
        m[name] = m[f"home_{hcol}"] - m[f"away_{acol}"]
    pre, _ = compute_elo(tg, **(elo_kwargs or {}))
    m = m.merge(pre[["game_id", "elo_home_prob"]], on="game_id", how="left")

    m["home_win"] = np.where(m["home_pts"].isna() | m["away_pts"].isna(), np.nan,
                             (m["home_pts"] > m["away_pts"]).astype(float))
    m = m.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    stats = {"games": int(counts.shape[0]), "matchups": int(len(m)), "excluded": int(counts.shape[0] - len(good))}
    return m[ID_COLS + model_feature_columns() + TARGET_COLS], stats
