"""Player statistics computed from stored player game logs.

Usage rate (Basketball-Reference definition):
    USG% = 100 * (FGA + 0.44*FTA + TOV) * (Team MIN / 5) / (MIN * (Team FGA + 0.44*Team FTA + Team TOV))
Game Score (Hollinger):
    PTS + 0.4*FGM - 0.7*FGA - 0.4*(FTA-FTM) + 0.7*OREB + 0.3*DREB + STL + 0.7*AST + 0.7*BLK - 0.4*PF - TOV
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql


def game_score(df: pd.DataFrame) -> pd.Series:
    return (df["pts"] + 0.4 * df["fgm"] - 0.7 * df["fga"] - 0.4 * (df["fta"] - df["ftm"]) + 0.7 * df["oreb"]
            + 0.3 * df["dreb"] + df["stl"] + 0.7 * df["ast"] + 0.7 * df["blk"] - 0.4 * df["pf"] - df["tov"])


def load_player_games(db_path: Path | None = None, season: str | None = None, team_id: int | None = None,
                      player_id: int | None = None) -> pd.DataFrame:
    where, params = [], []
    for col, val in (("p.season", season), ("p.team_id", team_id), ("p.player_id", player_id)):
        if val is not None:
            where.append(f"{col} = ?")
            params.append(val)
    q = ("SELECT p.*, t.min AS team_min, t.fga AS team_fga, t.fta AS team_fta, t.tov AS team_tov "
         "FROM player_games p LEFT JOIN team_games t ON t.game_id = p.game_id AND t.team_id = p.team_id"
         + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY p.game_date, p.game_id")
    df = read_sql(q, tuple(params), path=db_path)
    if df.empty:
        return df
    df["game_score"] = game_score(df)
    denom = df["min"] * (df["team_fga"] + 0.44 * df["team_fta"] + df["team_tov"])
    df["usg_pct"] = 100 * (df["fga"] + 0.44 * df["fta"] + df["tov"]) * (df["team_min"] / 5) / denom.where(denom > 0)
    return df


def _pct(made, att):
    """made / attempted for Series or scalars; NaN where attempted is 0."""
    if isinstance(att, pd.Series):
        return made / att.where(att > 0)
    return float(made) / float(att) if att and att > 0 else np.nan


def season_summary(pg: pd.DataFrame) -> pd.DataFrame:
    """Per player (and team) season averages; shooting % as ratio of totals."""
    if pg.empty:
        return pd.DataFrame()
    g = pg.groupby(["player_id", "player_name", "team_abbreviation"], dropna=False)
    s = g.agg(gp=("game_id", "nunique"), min=("min", "mean"), pts=("pts", "mean"), reb=("reb", "mean"),
              ast=("ast", "mean"), stl=("stl", "mean"), blk=("blk", "mean"), tov=("tov", "mean"),
              fgm=("fgm", "sum"), fga=("fga", "sum"), fg3m=("fg3m", "sum"), fg3a=("fg3a", "sum"),
              usg_num=("fga", "sum"), game_score=("game_score", "mean"), last_game=("game_date", "max"))
    usage = g.apply(lambda d: np.average(d["usg_pct"].fillna(0), weights=d["min"].clip(lower=0) + 1e-9)
                    if d["usg_pct"].notna().any() else np.nan, include_groups=False)
    s["fg_pct"] = _pct(s["fgm"], s["fga"])
    s["fg3_pct"] = _pct(s["fg3m"], s["fg3a"])
    s["usg_pct"] = usage
    return s.drop(columns=["fgm", "fga", "fg3m", "fg3a", "usg_num"]).reset_index() \
        .sort_values("pts", ascending=False).reset_index(drop=True)


def recent_form(pg: pd.DataFrame, windows: tuple[int, ...] = (5, 10)) -> pd.DataFrame:
    """For every player, averages over his last N games played (most recent appearance = now)."""
    if pg.empty:
        return pd.DataFrame()
    pg = pg.sort_values(["player_id", "game_date"])
    rows = []
    for pid, d in pg.groupby("player_id"):
        rec = {"player_id": pid, "player_name": d["player_name"].iloc[-1],
               "team_abbreviation": d["team_abbreviation"].iloc[-1], "last_game": d["game_date"].iloc[-1]}
        for w in windows:
            t = d.tail(w)
            rec.update({f"l{w}_gp": len(t), f"l{w}_min": t["min"].mean(), f"l{w}_pts": t["pts"].mean(),
                        f"l{w}_reb": t["reb"].mean(), f"l{w}_ast": t["ast"].mean(), f"l{w}_stl": t["stl"].mean(),
                        f"l{w}_blk": t["blk"].mean(), f"l{w}_tov": t["tov"].mean(),
                        f"l{w}_fg_pct": _pct(t["fgm"].sum(), t["fga"].sum()) if t["fga"].sum() > 0 else np.nan,
                        f"l{w}_fg3_pct": _pct(t["fg3m"].sum(), t["fg3a"].sum()) if t["fg3a"].sum() > 0 else np.nan,
                        f"l{w}_usg_pct": t["usg_pct"].mean(), f"l{w}_game_score": t["game_score"].mean()})
        rows.append(rec)
    return pd.DataFrame(rows)


def player_game_log(pg: pd.DataFrame, player_id: int) -> pd.DataFrame:
    d = pg[pg["player_id"] == player_id].sort_values("game_date")
    cols = ["game_date", "team_abbreviation", "min", "pts", "reb", "ast", "stl", "blk", "tov", "fgm", "fga",
            "fg3m", "fg3a", "usg_pct", "game_score", "plus_minus"]
    out = d[cols].copy()
    for w in (5, 10):
        out[f"pts_l{w}"] = d["pts"].rolling(w, min_periods=1).mean().to_numpy()
    return out
