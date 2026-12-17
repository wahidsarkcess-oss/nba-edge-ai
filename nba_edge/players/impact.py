"""Transparent player-impact calculation (master prompt 3).

For each player of a team's next game every number is shown with how it was worked out, from the team's own box
scores of the current season (no outside ratings, nothing invented):

* expected minutes     mean minutes over the team's last 10 games (0 for games he missed), as in ``ml.lineup``
* value per minute     Game Score per minute over his last 10 appearances, split into
      offence  = PTS + 0.4·FGM − 0.7·FGA − 0.4·(FTA − FTM) + 0.7·OREB + 0.7·AST − TOV
      defence  = 0.3·DREB + STL + 0.7·BLK − 0.4·PF
  (the two add up to Hollinger's Game Score, which the model's lineup features use)
* replacement level    minutes-weighted value per minute of the team's own depth players (9th man and below by
                       expected minutes); with fewer than 3 such players, the 20th percentile of the roster
* value over replacement = (value per minute − replacement level) × expected minutes: what the team loses, in
                       Game Score points, if he sits and his minutes go to depth players
* share of team value  his expected value / the team's total expected value

These numbers explain the model's lineup inputs; the model's own estimate of what an absence does to the win
chance is worked out in the prediction by re-running the model with and without the player (see ``ml.predict``).
No probability is changed here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEPTH_RANK = 9
RECENT = 10


def split_game_score(pg: pd.DataFrame) -> pd.DataFrame:
    """Offensive and defensive parts of Game Score for box-score rows (missing stats count as 0)."""
    f = lambda c: pg[c].fillna(0.0) if c in pg else 0.0  # noqa: E731
    off = f("pts") + 0.4 * f("fgm") - 0.7 * f("fga") - 0.4 * (f("fta") - f("ftm")) + 0.7 * f("oreb") + 0.7 * f("ast") - f("tov")
    de = 0.3 * f("dreb") + f("stl") + 0.7 * f("blk") - 0.4 * f("pf")
    return pd.DataFrame({"gs_off": off, "gs_def": de}, index=pg.index)


def player_splits(pg: pd.DataFrame, team_id: int, before: str | None = None, n: int = RECENT) -> pd.DataFrame:
    """Offensive / defensive value per minute over each player's last ``n`` appearances for ``team_id``."""
    rows = pg[(pg["team_id"] == team_id) & (pg["min"] > 0)]
    if before is not None:
        rows = rows[rows["game_date"] < before]
    if rows.empty:
        return pd.DataFrame(columns=["player_id", "off_per_min", "def_per_min", "games_used"])
    rows = rows.assign(**split_game_score(rows)).sort_values("game_date").groupby("player_id").tail(n)
    g = rows.groupby("player_id").agg(m=("min", "sum"), o=("gs_off", "sum"), d=("gs_def", "sum"),
                                      games_used=("game_id", "count")).reset_index()
    g["off_per_min"] = g["o"] / g["m"]
    g["def_per_min"] = g["d"] / g["m"]
    return g[["player_id", "off_per_min", "def_per_min", "games_used"]]


def replacement_level(lineup: pd.DataFrame) -> tuple[float, str]:
    """Value per minute of the team's depth players, with how it was worked out."""
    lu = lineup[lineup["expected_minutes"] > 0].sort_values("expected_minutes", ascending=False)
    depth = lu.iloc[DEPTH_RANK - 1:]
    if len(depth) >= 3 and depth["expected_minutes"].sum() > 0:
        v = float(np.average(depth["value_per_minute"], weights=depth["expected_minutes"]))
        return v, f"minutes-weighted value per minute of the {len(depth)} players ranked {DEPTH_RANK}+ by minutes"
    if lu.empty:
        return 0.0, "no players with minutes this season"
    return float(lu["value_per_minute"].quantile(0.2)), "20th percentile of the roster (fewer than 3 depth players)"


def team_impact(lineup: pd.DataFrame, pg: pd.DataFrame, team_id: int, game_date: str | None = None) -> dict:
    """Per-player impact table for one team (``lineup`` from ``ml.lineup.expected_lineup``)."""
    if lineup is None or lineup.empty:
        return {"players": [], "replacement_level": None, "method": "no box scores for this team yet"}
    repl, how = replacement_level(lineup)
    sp = player_splits(pg, team_id, before=game_date)
    t = lineup.merge(sp, on="player_id", how="left")
    total = float(t["expected_value"].sum())
    t["value_over_replacement"] = (t["value_per_minute"] - repl) * t["expected_minutes"]
    t["share_of_team_value"] = t["expected_value"] / total if total > 0 else np.nan
    t = t.sort_values("value_over_replacement", ascending=False)
    players = []
    for r in t.itertuples():
        if r.expected_minutes <= 0:
            continue
        players.append({
            "player_id": int(r.player_id), "player": r.player_name,
            "expected_minutes": round(float(r.expected_minutes), 1),
            "value_per_minute": round(float(r.value_per_minute), 3),
            "offence_per_minute": None if pd.isna(r.off_per_min) else round(float(r.off_per_min), 3),
            "defence_per_minute": None if pd.isna(r.def_per_min) else round(float(r.def_per_min), 3),
            "expected_value": round(float(r.expected_value), 2),
            "value_over_replacement": round(float(r.value_over_replacement), 2),
            "share_of_team_value": None if pd.isna(r.share_of_team_value) else round(float(r.share_of_team_value), 3),
            "rotation": bool(r.rotation),
        })
    return {"players": players, "replacement_level": round(repl, 3), "method": how,
            "team_expected_value": round(total, 1)}


def depth_summary(lineup: pd.DataFrame, missing_ids: set) -> dict:
    """How deep the team is with the given players out: rotation players left and their share of value."""
    if lineup is None or lineup.empty:
        return {}
    avail = lineup[~lineup["player_id"].isin(missing_ids)]
    total = float(lineup["expected_value"].sum())
    return {"rotation_players": int(lineup["rotation"].sum()),
            "rotation_players_available": int(avail["rotation"].sum()),
            "value_available_share": round(float(avail["expected_value"].sum()) / total, 3) if total > 0 else None}


def back_to_back(tg: pd.DataFrame, team_id: int, game_date: str) -> dict:
    """Whether the team played the day before (fatigue). Shown as context; the model already uses rest days."""
    d = pd.Timestamp(game_date)
    prev = tg[(tg["team_id"] == team_id) & (pd.to_datetime(tg["game_date"]) < d)]
    if prev.empty:
        return {"back_to_back": False, "rest_days": None}
    last = pd.to_datetime(prev["game_date"]).max()
    rest = int((d - last).days) - 1
    return {"back_to_back": rest == 0, "rest_days": rest}
