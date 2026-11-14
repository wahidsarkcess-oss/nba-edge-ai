"""Descriptive analytics computed from imported historical data only."""

from __future__ import annotations

import pandas as pd

from nba_edge.features.engineering import add_game_context


def season_standings(tg: pd.DataFrame, season: str) -> pd.DataFrame:
    """W/L record and per-game averages for every team in ``season``."""
    df = tg[tg["season"] == season]
    if df.empty:
        return pd.DataFrame()
    ctx = add_game_context(df)
    home = ctx[ctx["is_home"] == 1].groupby("team_abbreviation")["win"]
    away = ctx[ctx["is_home"] == 0].groupby("team_abbreviation")["win"]
    g = ctx.groupby("team_abbreviation")
    out = pd.DataFrame({
        "team_name": g["team_name"].last(),
        "gp": g.size(),
        "w": g["win"].sum().astype(int),
        "l": (g.size() - g["win"].sum()).astype(int),
        "win_pct": g["win"].mean(),
        "ppg": g["pts"].mean(),
        "opp_ppg": g["opp_pts"].mean(),
        "point_diff": g["point_diff"].mean(),
        "off_rtg": g["off_rtg"].mean(),
        "def_rtg": g["def_rtg"].mean(),
        "net_rtg": g["net_rtg"].mean(),
        "pace": g["pace"].mean(),
        "home": home.sum().astype(int).astype(str) + "-" + (home.size() - home.sum()).astype(int).astype(str),
        "away": away.sum().astype(int).astype(str) + "-" + (away.size() - away.sum()).astype(int).astype(str),
    })
    out = out.sort_values(["win_pct", "point_diff"], ascending=False).reset_index(names="team")
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def league_monthly_trend(tg: pd.DataFrame, season: str) -> pd.DataFrame:
    """League-wide average points, pace and offensive rating by month."""
    df = tg[tg["season"] == season]
    if df.empty:
        return pd.DataFrame()
    ctx = add_game_context(df)
    ctx["month"] = ctx["game_date"].dt.to_period("M").dt.to_timestamp()
    return (ctx.groupby("month")
            .agg(avg_points=("pts", "mean"), avg_pace=("pace", "mean"), avg_off_rtg=("off_rtg", "mean"))
            .reset_index())


def home_win_rate(tg: pd.DataFrame, season: str) -> float | None:
    df = tg[(tg["season"] == season) & (tg["is_home"] == 1)]
    if df.empty or df["wl"].isna().all():
        return None
    return float((df["wl"] == "W").mean())


def feature_outcome_correlation(features: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of each pre-game feature with the game result.

    Descriptive only: shows which historical signals co-move with winning.
    """
    if features.empty or "win" not in features:
        return pd.DataFrame(columns=["feature", "correlation", "n"])
    pre = [c for c in features.columns if c.startswith("pre_")] + ["is_home"]
    rows = []
    for c in pre:
        s = pd.to_numeric(features[c], errors="coerce")
        mask = s.notna() & features["win"].notna()
        if mask.sum() >= 10 and s[mask].nunique() > 1:
            rows.append({"feature": c, "correlation": float(s[mask].corr(features.loc[mask, "win"].astype(float))),
                         "n": int(mask.sum())})
    out = pd.DataFrame(rows, columns=["feature", "correlation", "n"])
    return out.reindex(out["correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)
