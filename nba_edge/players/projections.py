"""NBA player points projections for upcoming games.

    projected points = scoring rate x expected minutes x opponent factor

* scoring rate: points per minute over the player's recent games, recent games weighted more (half-life 10 games);
* expected minutes: his recent minutes, weighted the same way (half-life 5 games);
* opponent factor: points the opponent has allowed recently (half-life 10 games) / the season's league average.

Every input uses only games before the one projected. Players listed out or doubtful on the latest official injury
report are left out and questionable players are flagged; their minutes are not yet handed to teammates, so a team
missing a star is projected a little low. Display only: no prop prices are used or stored.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql

HL_RATE, HL_MIN, HL_OPP = 10, 5, 10
MIN_GAMES = 5          # games this season before a player is projected
MIN_MINUTES = 10.0     # projections below this many expected minutes are not shown
RECENT_TEAM_GAMES = 5  # roster: players who played in one of the team's last five games
BASELINE = "season average points"
CHALLENGER = "scoring rate x expected minutes x opponent"


def _player_frame(db_path: Path | None = None, seasons: list[str] | None = None) -> pd.DataFrame:
    q = "SELECT game_id, player_id, player_name, team_id, season, game_date, min, pts FROM player_games"
    p = read_sql(q, path=db_path)
    if seasons:
        p = p[p["season"].isin(seasons)]
    return p.dropna(subset=["min", "pts"])


def _opponents(db_path: Path | None = None) -> pd.DataFrame:
    t = read_sql("SELECT game_id, team_id, season, game_date, pts FROM team_games", path=db_path)
    o = t.merge(t[["game_id", "team_id", "pts"]].rename(columns={"team_id": "opp_id", "pts": "opp_pts"}),
                on="game_id")
    return o[o["team_id"] != o["opp_id"]]


def _ewm_prev(s: pd.Series, keys: pd.Series, hl: float) -> pd.Series:
    """Exponentially weighted mean of earlier rows only, within each key."""
    return s.groupby(keys).transform(lambda x: x.shift(1).ewm(halflife=hl, min_periods=1).mean())


def features(players: pd.DataFrame, opp: pd.DataFrame) -> pd.DataFrame:
    """Leak-free inputs for every player row (projected and actual games alike), in date order."""
    p = players.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)
    pid = p["player_id"]
    played = p["min"].fillna(0)
    mins = _ewm_prev(played.where(played > 0), pid, HL_MIN)
    pts_w = _ewm_prev(p["pts"].where(played > 0), pid, HL_RATE)
    min_w = _ewm_prev(played.where(played > 0), pid, HL_RATE)
    p["exp_min"] = mins
    p["rate"] = pts_w / min_w.where(min_w > 0)
    key = [pid, p["season"]]
    p["season_games"] = p.groupby(key)["pts"].transform(lambda x: x.notna().cumsum().shift(1).fillna(0))
    p["season_avg"] = p.groupby(key)["pts"].transform(lambda x: x.shift(1).expanding().mean())

    # opponent factor: what each team has allowed recently against the season's league average
    o = opp.sort_values(["game_date", "game_id"], kind="stable").reset_index(drop=True)
    o["allowed"] = _ewm_prev(o["opp_pts"].astype(float), o["team_id"], HL_OPP)
    lg = o.groupby("season")["opp_pts"].transform(lambda x: x.shift(1).expanding().mean())
    o["opp_factor"] = (o["allowed"] / lg).clip(0.85, 1.15)
    # the factor that applies to a player is his opponent's (the team that allowed the points)
    fac = o[["game_id", "team_id", "opp_factor"]].rename(columns={"team_id": "opp_team"})
    p = p.merge(o[["game_id", "team_id", "opp_id"]], on=["game_id", "team_id"], how="left")
    p = p.merge(fac, left_on=["game_id", "opp_id"], right_on=["game_id", "opp_team"], how="left")
    p["opp_factor"] = p["opp_factor"].fillna(1.0)
    p["projection"] = p["rate"] * p["exp_min"] * p["opp_factor"]
    return p.drop(columns=["opp_team"])


def upcoming(db_path: Path | None = None, days: int = 2, now: datetime | None = None) -> pd.DataFrame:
    """Projected points for the likely players of every scheduled NBA game in the next ``days`` days."""
    now = now or datetime.now(UTC)
    f = read_sql("SELECT game_id, game_date, tipoff_utc, home_team_id, away_team_id, home_team, away_team "
                 "FROM fixtures WHERE status = 'scheduled'", path=db_path)
    if f.empty:
        return pd.DataFrame()
    f["t"] = pd.to_datetime(f["tipoff_utc"], utc=True, errors="coerce")
    f = f[(f["t"] > now) & (f["t"] <= now + timedelta(days=days))]
    if f.empty:
        return pd.DataFrame()
    p = _player_frame(db_path)
    if p.empty:
        return pd.DataFrame()
    season = p["season"].max()
    p = p[p["season"].isin(sorted(p["season"].unique())[-2:])]
    opp = _opponents(db_path)
    opp = opp[opp["season"].isin(p["season"].unique())]

    # placeholder rows for the coming games: players seen in their team's last few games
    last_games = (p[["team_id", "game_id", "game_date"]].drop_duplicates()
                  .sort_values("game_date").groupby("team_id").tail(RECENT_TEAM_GAMES))
    recent = p.merge(last_games[["team_id", "game_id"]], on=["team_id", "game_id"])
    latest_team = p.sort_values("game_date").groupby("player_id")["team_id"].last()
    roster = recent[["player_id", "player_name", "team_id"]].drop_duplicates("player_id")
    roster = roster[roster["team_id"].to_numpy() == latest_team.reindex(roster["player_id"]).to_numpy()]
    rows, orow = [], []
    for g in f.itertuples():
        for team, other, home in ((g.home_team_id, g.away_team_id, 1), (g.away_team_id, g.home_team_id, 0)):
            for r in roster[roster["team_id"] == team].itertuples():
                rows.append({"game_id": g.game_id, "player_id": r.player_id, "player_name": r.player_name,
                             "team_id": team, "season": season, "game_date": g.game_date, "min": np.nan,
                             "pts": np.nan, "home": home})
            orow.append({"game_id": g.game_id, "team_id": team, "season": season, "game_date": g.game_date,
                         "pts": np.nan, "opp_id": other, "opp_pts": np.nan})
    if not rows:
        return pd.DataFrame()
    allp = pd.concat([p.assign(home=np.nan), pd.DataFrame(rows)], ignore_index=True)
    allo = pd.concat([opp, pd.DataFrame(orow)], ignore_index=True)
    feat = features(allp, allo)
    out = feat[feat["game_id"].isin(f["game_id"]) & feat["pts"].isna()]
    out = out[(out["season_games"] >= MIN_GAMES) & (out["exp_min"] >= MIN_MINUTES)].copy()
    out = out.merge(f[["game_id", "t", "home_team", "away_team"]], on="game_id")
    out["status"] = _statuses(out, db_path)
    out = out[~out["status"].isin(["out", "doubtful"])]
    return out[["game_id", "t", "home_team", "away_team", "team_id", "home", "player_id", "player_name", "exp_min",
                "rate", "opp_factor", "projection", "season_avg", "status"]].sort_values(
        ["t", "game_id", "projection"], ascending=[True, True, False]).reset_index(drop=True)


def _statuses(out: pd.DataFrame, db_path: Path | None) -> list[str]:
    """Each player's status on the latest official injury report for his game (blank when not listed)."""
    try:
        from nba_edge.players.injury_impact import _loose, norm_name
        rep = read_sql("SELECT game_date, team, player_name, status, report_ts_et FROM injury_report_entries",
                       path=db_path)
    except Exception:  # noqa: BLE001 - reports are optional
        return [""] * len(out)
    if rep.empty:
        return [""] * len(out)
    rep = rep.sort_values("report_ts_et").drop_duplicates(["game_date", "team", "player_name"], keep="last")
    look = {}
    for r in rep.itertuples():
        k = norm_name(r.player_name)
        look[(str(r.game_date), r.team, k)] = r.status
        look.setdefault((str(r.game_date), r.team, _loose(k)), r.status)
    res = []
    for r in out.itertuples():
        team = r.home_team if r.home == 1 else r.away_team
        k = norm_name(r.player_name)
        res.append(look.get((str(r.game_date), team, k)) or look.get((str(r.game_date), team, _loose(k))) or "")
    return res


def run_experiment(db_path: Path | None = None, now=None, seasons: int = 2, block_days: int = 7) -> dict:
    """Projection vs season average on unseen player games (players with at least MIN_GAMES games that season
    who played)."""
    from nba_edge import experiments as E
    p = _player_frame(db_path)
    keep = sorted(p["season"].unique())[-seasons:]
    p = p[p["season"].isin(keep)]
    if p.empty:
        return {}
    opp = _opponents(db_path)
    feat = features(p, opp[opp["season"].isin(keep)])
    feat = feat[(feat["min"] > 0) & (feat["season_games"] >= MIN_GAMES)].dropna(
        subset=["projection", "season_avg"]).reset_index(drop=True)
    if len(feat) < 500:
        return {}
    days = feat["game_date"].nunique()
    n_folds = max(4, (days - int(days * 0.4)) // block_days)
    # both forecasts use only earlier games already, so each test block just reads them
    oos = E.walk_forward(feat, "pts", lambda tr, te: te["season_avg"].to_numpy(),
                         lambda tr, te: te["projection"].to_numpy(), n_folds=n_folds, numeric=True)
    eid = E.register("Scoring rate x expected minutes x opponent predicts a player's points closer than his season "
                     "average on unseen games.", "NBA", "player points", BASELINE, CHALLENGER, db_path, now,
                     notes=f"seasons {', '.join(keep)}; players with {MIN_GAMES}+ games who played")
    return {"player points": (eid, E.record(eid, oos, db_path, now=now, numeric=True))}
