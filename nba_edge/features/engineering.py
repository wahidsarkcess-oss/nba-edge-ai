"""Leak-free feature engineering on team game logs.

Every ``pre_*`` feature for a game uses **only games played strictly before
it** by the same team in the same season (rolling windows are shifted by one
game). Same-game outcome columns (``pts``, ``opp_pts``, ``win`` ...) are kept
alongside for labels/analysis but are never mixed into ``pre_*`` features.

Possessions use the standard box-score estimate
    POSS = FGA + 0.44 * FTA - OREB + TOV
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.config import ROLLING_WINDOWS, get_db_path
from nba_edge.db.connection import get_connection, init_db, read_sql

ROLLING_BASE = {
    "pts": "Points scored",
    "opp_pts": "Points allowed",
    "point_diff": "Point differential",
    "win": "Win rate",
    "off_rtg": "Offensive rating (pts / 100 poss)",
    "def_rtg": "Defensive rating (opp pts / 100 poss)",
    "net_rtg": "Net rating",
    "pace": "Possessions per game",
    "fg_pct": "Field goal %",
    "fg3_pct": "3-point %",
    "efg_pct": "Effective FG %",
    "tov_rate": "Turnovers per 100 poss",
}


def feature_descriptions(windows: tuple[int, ...] = ROLLING_WINDOWS) -> dict[str, str]:
    d = {
        "pre_games_played": "Games played this season before this game",
        "pre_season_win_pct": "Season-to-date win % before this game",
        "pre_season_net_rtg": "Season-to-date net rating before this game",
        "pre_rest_days": "Days since the team's previous game (this season)",
        "pre_back_to_back": "1 if the team also played the previous day",
        "is_home": "1 home, 0 away (from MATCHUP)",
    }
    for w in windows:
        for base, label in ROLLING_BASE.items():
            d[f"pre_l{w}_{base}"] = f"{label}, average of previous {w} games"
    return d


def load_team_games(db_path: Path | None = None) -> pd.DataFrame:
    return read_sql("SELECT * FROM team_games ORDER BY game_date, game_id, team_id", path=db_path)


def add_game_context(tg: pd.DataFrame) -> pd.DataFrame:
    """Attach opponent box score and per-game derived metrics."""
    df = tg.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    opp_cols = ["game_id", "team_id", "pts", "fga", "fta", "oreb", "tov", "dreb",
                "fgm", "fg3m", "fg3a", "ftm", "reb", "ast", "stl", "blk"]
    opp_cols = [c for c in opp_cols if c in df.columns]
    opp = df[opp_cols].rename(columns={c: f"opp_{c}" for c in opp_cols if c != "game_id"})
    df = df.merge(opp, on="game_id", how="left")
    df = df[(df["team_id"] != df["opp_team_id"]) | df["opp_team_id"].isna()]
    # games with only one side present keep a single row with NaN opponent stats
    df = df.drop_duplicates(subset=["game_id", "team_id"]).reset_index(drop=True)

    def poss(fga, fta, oreb, tov):
        return fga + 0.44 * fta - oreb + tov

    df["poss"] = poss(df["fga"], df["fta"], df["oreb"], df["tov"])
    df["opp_poss"] = poss(df["opp_fga"], df["opp_fta"], df["opp_oreb"], df["opp_tov"])
    game_poss = df[["poss", "opp_poss"]].mean(axis=1, skipna=False)
    df["pace"] = game_poss
    safe = game_poss.where(game_poss > 0)
    df["off_rtg"] = 100 * df["pts"] / safe
    df["def_rtg"] = 100 * df["opp_pts"] / safe
    df["net_rtg"] = df["off_rtg"] - df["def_rtg"]
    df["point_diff"] = df["pts"] - df["opp_pts"]
    df["efg_pct"] = (df["fgm"] + 0.5 * df["fg3m"]) / df["fga"].where(df["fga"] > 0)
    df["tov_rate"] = 100 * df["tov"] / df["poss"].where(df["poss"] > 0)
    win_from_wl = df["wl"].map({"W": 1.0, "L": 0.0})
    win_from_score = np.sign(df["point_diff"]).map({1.0: 1.0, -1.0: 0.0})
    df["win"] = win_from_wl.fillna(win_from_score)
    return df


def compute_features(tg: pd.DataFrame, windows: tuple[int, ...] = ROLLING_WINDOWS) -> pd.DataFrame:
    """Pure function: team_games frame -> feature frame (one row per team-game)."""
    if tg.empty:
        return pd.DataFrame()
    df = add_game_context(tg).sort_values(["team_id", "season", "game_date", "game_id"]).reset_index(drop=True)
    g = df.groupby(["team_id", "season"], sort=False)

    feats = df[["game_id", "team_id", "team_abbreviation", "season", "game_date", "is_home",
                "opponent_abbreviation", "pts", "opp_pts", "point_diff", "win"]].copy()
    feats["pre_games_played"] = g.cumcount()

    prior_wins = g["win"].transform(lambda s: s.shift(1).expanding().sum())
    prior_n = g["win"].transform(lambda s: s.shift(1).expanding().count())
    feats["pre_season_win_pct"] = prior_wins / prior_n.where(prior_n > 0)
    feats["pre_season_net_rtg"] = g["net_rtg"].transform(lambda s: s.shift(1).expanding().mean())

    prev_date = g["game_date"].shift(1)
    feats["pre_rest_days"] = (df["game_date"] - prev_date).dt.days
    feats["pre_back_to_back"] = (feats["pre_rest_days"] == 1).astype("Int64").where(prev_date.notna())

    for w in windows:
        for base in ROLLING_BASE:
            feats[f"pre_l{w}_{base}"] = g[base].transform(
                lambda s, w=w: s.shift(1).rolling(w, min_periods=1).mean()
            )

    feats["game_date"] = feats["game_date"].dt.strftime("%Y-%m-%d")
    return feats.sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)


def build_feature_store(db_path: Path | None = None) -> int:
    """Recompute all features from team_games and replace the feature table."""
    db_path = db_path or get_db_path()
    init_db(db_path)
    feats = compute_features(load_team_games(db_path))
    now = datetime.now(UTC).isoformat(timespec="seconds")
    key_cols = {"game_id", "team_id", "season", "game_date"}
    rows = []
    for rec in feats.to_dict(orient="records"):
        payload = {
            k: (None if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA else
                (v.item() if hasattr(v, "item") else v))
            for k, v in rec.items() if k not in key_cols
        }
        rows.append((rec["game_id"], int(rec["team_id"]), rec["season"], rec["game_date"],
                     json.dumps(payload), now))
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM team_game_features")
        conn.executemany(
            "INSERT INTO team_game_features(game_id, team_id, season, game_date, feature_json, computed_at) "
            "VALUES (?,?,?,?,?,?)",
            rows,
        )
    return len(rows)


def load_features(db_path: Path | None = None) -> pd.DataFrame:
    raw = read_sql("SELECT * FROM team_game_features ORDER BY game_date, game_id, team_id", path=db_path)
    if raw.empty:
        return raw
    expanded = pd.json_normalize(raw["feature_json"].map(json.loads).tolist())
    return pd.concat([raw.drop(columns=["feature_json"]), expanded], axis=1)
