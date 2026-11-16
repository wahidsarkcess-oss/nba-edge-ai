"""Leak-free totals-specific features.

Built on top of the existing pre-game matchup features (``nba_edge.ml.matchups.build_matchups``, reused
read-only) and adds what matters for the combined score:

league scoring environment   league average game total, pace and offensive rating over the previous N games
                             and season to date - computed only from games on EARLIER dates (same-day games
                             are never visible to each other). Captures the 200 -> 230 scoring drift.
pace x ratings               expected possessions and expected total / margin from each side's offensive and
                             defensive ratings (raw and league-adjusted)
shot mix and overtime        3PA rate, FTA rate (last 10) and overtime rate (last 20), shifted one game
naive totals                 recent points scored + allowed by both teams, also relative to the league

Targets: ``total`` = home_pts + away_pts and ``margin`` = home_pts - away_pts (overtime included, as in the
official final score).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_edge.features.engineering import add_game_context
from nba_edge.ml.matchups import build_matchups, model_feature_columns
from nba_edge.totals.config import OT_TEAM_MINUTES, TotalsConfig

TEAM_EXTRA = ("fg3a_rate_l10", "fta_rate_l10", "ot_rate_l20")


def league_columns(cfg: TotalsConfig) -> list[str]:
    cols = []
    for w in cfg.league_windows:
        cols += [f"lg_total_l{w}", f"lg_pace_l{w}", f"lg_ortg_l{w}"]
    return cols + ["lg_total_season"]


MATCHUP_EXTRA = ("exp_poss_l10", "exp_poss_season", "exp_total_l10", "exp_total_season", "exp_total_adj_season",
                 "exp_margin_l10", "exp_margin_season", "naive_total_l10", "naive_total_l10_rel",
                 "naive_total_season_rel", "fg3a_rate_sum", "fta_rate_sum", "ot_rate_sum", "rest_sum",
                 "b2b_count", "min_games_played")


def totals_feature_columns(cfg: TotalsConfig) -> list[str]:
    """Phase B feature set (feature version tf-1.0) - kept unchanged so saved versions stay reproducible."""
    side = [f"{s}_{c}" for s in ("home", "away") for c in TEAM_EXTRA]
    return model_feature_columns() + side + league_columns(cfg) + list(MATCHUP_EXTRA)


# Phase C feature groups (tf-1.1). All are pre-game: windows are shifted one game and opponent adjustments use the
# opponent's PRE-game ratings.
TEAM_VENUE = ("venue_pts_season", "venue_opp_pts_season")          # season-to-date at this venue type
TEAM_SCHED = ("sched_off_l10", "sched_def_l10", "sched_off_l20", "sched_def_l20")  # opponent-adjusted ratings
MATCHUP_PHASE_C = ("exp_total_sched", "exp_margin_sched", "venue_naive_total", "venue_naive_margin")
CORE_TEAM = ("off_rtg_l10", "def_rtg_l10", "pace_l10", "off_rtg_season", "def_rtg_season", "pace_season",
             "pts_l10", "opp_pts_l10", "rest_days", "back_to_back", "games_last_7d", "elo_pre")


def feature_set(name: str, cfg: TotalsConfig) -> list[str]:
    """base  Phase B set (matchup features + totals extras)
    full  base + home/away venue scoring splits + opponent-adjusted (schedule) ratings
    core  compact set: league environment, pace x ratings, venue and schedule-adjusted summaries, rest, Elo"""
    sides = ("home", "away")
    venue_sched = [f"{s}_{c}" for s in sides for c in TEAM_VENUE + TEAM_SCHED]
    if name == "base":
        return totals_feature_columns(cfg)
    if name == "full":
        return totals_feature_columns(cfg) + venue_sched + list(MATCHUP_PHASE_C)
    if name == "core":
        core = [f"{s}_{c}" for s in sides for c in CORE_TEAM + TEAM_EXTRA]
        return core + venue_sched + league_columns(cfg) + list(MATCHUP_EXTRA) + list(MATCHUP_PHASE_C) + \
            ["elo_diff", "elo_home_prob", "rest_diff"]
    raise ValueError(f"unknown feature set {name}")


def venue_splits(tg: pd.DataFrame) -> pd.DataFrame:
    """Season-to-date points scored / allowed in previous games at the same venue type (home or away)."""
    d = add_game_context(tg)[["game_id", "team_id", "season", "game_date", "is_home", "pts", "opp_pts"]]
    d = d.sort_values(["team_id", "season", "is_home", "game_date", "game_id"]).reset_index(drop=True)
    g = d.groupby(["team_id", "season", "is_home"], sort=False)
    d["venue_pts_season"] = g["pts"].transform(lambda s: s.shift(1).expanding().mean())
    d["venue_opp_pts_season"] = g["opp_pts"].transform(lambda s: s.shift(1).expanding().mean())
    return d[["game_id", "team_id", *TEAM_VENUE]]


def schedule_adjusted(tg: pd.DataFrame, team_pregame: pd.DataFrame) -> pd.DataFrame:
    """Opponent-adjusted ratings: in each past game, the team's offensive rating minus the opponent's PRE-game
    defensive rating (last 10), and its defensive rating minus the opponent's pre-game offensive rating; averaged
    over the previous 10 / 20 games (shifted, so the target game never contributes)."""
    ctx = add_game_context(tg)[["game_id", "team_id", "opp_team_id", "game_date", "off_rtg", "def_rtg"]]
    opp = team_pregame[["game_id", "team_id", "off_rtg_l10", "def_rtg_l10"]].rename(
        columns={"team_id": "opp_team_id", "off_rtg_l10": "opp_pre_off", "def_rtg_l10": "opp_pre_def"})
    d = ctx.merge(opp, on=["game_id", "opp_team_id"], how="left")
    d["_adj_off"] = d["off_rtg"] - d["opp_pre_def"]
    d["_adj_def"] = d["def_rtg"] - d["opp_pre_off"]
    d["game_date"] = pd.to_datetime(d["game_date"])
    d = d.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)
    g = d.groupby("team_id", sort=False)
    for w in (10, 20):
        d[f"sched_off_l{w}"] = g["_adj_off"].transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=3).mean())
        d[f"sched_def_l{w}"] = g["_adj_def"].transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=3).mean())
    return d[["game_id", "team_id", *TEAM_SCHED]]


# ---------------------------------------------------------------- team extras (shifted one game)

def team_extras(tg: pd.DataFrame) -> pd.DataFrame:
    d = tg[["game_id", "team_id", "game_date", "fga", "fg3a", "fta", "min"]].copy()
    d["game_date"] = pd.to_datetime(d["game_date"])
    d = d.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)
    d["_ot"] = np.where(d["min"].isna(), np.nan, (d["min"] > OT_TEAM_MINUTES).astype(float))
    g = d.groupby("team_id", sort=False)

    def roll_sum(col, w):
        return g[col].transform(lambda s: s.shift(1).rolling(w, min_periods=1).sum())

    fga10 = roll_sum("fga", 10)
    d["fg3a_rate_l10"] = roll_sum("fg3a", 10) / fga10.where(fga10 > 0)
    d["fta_rate_l10"] = roll_sum("fta", 10) / fga10.where(fga10 > 0)
    d["ot_rate_l20"] = g["_ot"].transform(lambda s: s.shift(1).rolling(20, min_periods=1).mean())
    return d[["game_id", "team_id", *TEAM_EXTRA]]


# ---------------------------------------------------------------- league environment (earlier dates only)

def league_environment(tg: pd.DataFrame, cfg: TotalsConfig) -> pd.DataFrame:
    """One row per game_id with league averages from games played on strictly earlier dates."""
    ctx = add_game_context(tg)
    games = ctx.groupby("game_id").agg(game_date=("game_date", "first"), season=("season", "first"),
                                       pts=("pts", "sum"), n=("pts", "count"), pace=("pace", "first"))
    games["total"] = games["pts"].where(games["n"] == 2)
    games["poss2"] = 2 * games["pace"]
    # deterministic order (date, game id) so a window boundary that splits a date always picks the same games
    done = games.dropna(subset=["total", "pace"]).reset_index().sort_values(["game_date", "game_id"], kind="stable")
    dates = np.sort(games["game_date"].unique())
    # number of completed games strictly before each date
    d_done = done["game_date"].to_numpy()
    before = np.searchsorted(d_done, dates, side="left")
    cs_total = np.concatenate([[0.0], np.cumsum(done["total"].to_numpy())])
    cs_pace = np.concatenate([[0.0], np.cumsum(done["pace"].to_numpy())])
    cs_poss2 = np.concatenate([[0.0], np.cumsum(done["poss2"].to_numpy())])
    out = pd.DataFrame({"game_date": dates})
    for w in cfg.league_windows:
        lo = np.maximum(before - w, 0)
        n = before - lo
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"lg_total_l{w}"] = np.where(n > 0, (cs_total[before] - cs_total[lo]) / n, np.nan)
            out[f"lg_pace_l{w}"] = np.where(n > 0, (cs_pace[before] - cs_pace[lo]) / n, np.nan)
            out[f"lg_ortg_l{w}"] = np.where(n > 0, 100 * (cs_total[before] - cs_total[lo])
                                            / (cs_poss2[before] - cs_poss2[lo]), np.nan)
    # season to date: completed games of the same season on earlier dates
    days = games[["season", "game_date"]].drop_duplicates()
    daily = done.groupby(["season", "game_date"])["total"].agg(day_sum="sum", day_n="count").reset_index()
    days = days.merge(daily, on=["season", "game_date"], how="left").fillna({"day_sum": 0.0, "day_n": 0})
    days = days.sort_values(["season", "game_date"])
    grp = days.groupby("season")
    days["cum_sum"] = grp["day_sum"].cumsum() - days["day_sum"]
    days["cum_n"] = grp["day_n"].cumsum() - days["day_n"]
    days["lg_total_season"] = (days["cum_sum"] / days["cum_n"]).where(days["cum_n"] > 0)
    gd = games[["game_date", "season"]].reset_index()
    gd = gd.merge(out, on="game_date", how="left")
    gd = gd.merge(days[["season", "game_date", "lg_total_season"]], on=["season", "game_date"], how="left")
    return gd[["game_id", *league_columns(cfg)]]


# ---------------------------------------------------------------- full frame

def build_totals_frame(tg: pd.DataFrame, cfg: TotalsConfig | None = None,
                       elo_kwargs: dict | None = None) -> pd.DataFrame:
    """One row per game: ids, totals feature columns, targets (home_pts, away_pts, total, margin)."""
    from nba_edge.ml.pregame import compute_team_pregame
    cfg = cfg or TotalsConfig()
    cols = list(dict.fromkeys(feature_set("full", cfg) + feature_set("core", cfg)))
    if tg.empty:
        return pd.DataFrame(columns=["game_id", "game_date", "season", "home_team", "away_team", *cols,
                                     "home_pts", "away_pts", "total", "margin"])
    tf = compute_team_pregame(tg, elo_kwargs)
    m, _ = build_matchups(tg, team_feats=tf, elo_kwargs=elo_kwargs)
    team_cols = TEAM_EXTRA + TEAM_VENUE + TEAM_SCHED
    ex = team_extras(tg).merge(venue_splits(tg), on=["game_id", "team_id"], how="left") \
        .merge(schedule_adjusted(tg, tf), on=["game_id", "team_id"], how="left")
    for side in ("home", "away"):
        m = m.merge(ex.rename(columns={"team_id": f"{side}_team_id", **{c: f"{side}_{c}" for c in team_cols}}),
                    on=["game_id", f"{side}_team_id"], how="left")
    m = m.merge(league_environment(tg, cfg), on="game_id", how="left")

    big = max(cfg.league_windows)
    lg_ortg = m[f"lg_ortg_l{big}"]
    for w in ("l10", "season"):
        poss = (m[f"home_pace_{w}"] + m[f"away_pace_{w}"]) / 2
        home_exp = m[f"home_off_rtg_{w}"] + m[f"away_def_rtg_{w}"]
        away_exp = m[f"away_off_rtg_{w}"] + m[f"home_def_rtg_{w}"]
        m[f"exp_poss_{w}"] = poss
        m[f"exp_total_{w}"] = poss * (home_exp + away_exp) / 200
        m[f"exp_margin_{w}"] = poss * (home_exp - away_exp) / 200
    # additive league adjustment: each side scores poss * (own ORtg + opponent DRtg - league ORtg) / 100
    m["exp_total_adj_season"] = m["exp_poss_season"] * (
        m["home_off_rtg_season"] + m["away_def_rtg_season"] + m["away_off_rtg_season"] + m["home_def_rtg_season"]
        - 2 * lg_ortg) / 100
    m["naive_total_l10"] = (m["home_pts_l10"] + m["home_opp_pts_l10"] + m["away_pts_l10"] + m["away_opp_pts_l10"]) / 2
    m["naive_total_l10_rel"] = m["naive_total_l10"] - m[f"lg_total_l{big}"]
    m["naive_total_season_rel"] = m["exp_total_season"] - m[f"lg_total_l{big}"]
    m["fg3a_rate_sum"] = m["home_fg3a_rate_l10"] + m["away_fg3a_rate_l10"]
    m["fta_rate_sum"] = m["home_fta_rate_l10"] + m["away_fta_rate_l10"]
    m["ot_rate_sum"] = m["home_ot_rate_l20"] + m["away_ot_rate_l20"]
    m["rest_sum"] = m["home_rest_days"] + m["away_rest_days"]
    m["b2b_count"] = m["home_back_to_back"] + m["away_back_to_back"]
    m["min_games_played"] = np.minimum(m["home_games_played_season"], m["away_games_played_season"])
    # Phase C: opponent-adjusted expected ratings (league ORtg + own adjusted offence + opponent adjusted defence)
    h_exp = m["home_sched_off_l10"] + m["away_sched_def_l10"]
    a_exp = m["away_sched_off_l10"] + m["home_sched_def_l10"]
    m["exp_total_sched"] = m["exp_poss_l10"] * (2 * lg_ortg + h_exp + a_exp) / 100
    m["exp_margin_sched"] = m["exp_poss_l10"] * (h_exp - a_exp) / 100
    # home team's home-venue split vs away team's away-venue split
    m["venue_naive_total"] = (m["home_venue_pts_season"] + m["home_venue_opp_pts_season"]
                              + m["away_venue_pts_season"] + m["away_venue_opp_pts_season"]) / 2
    m["venue_naive_margin"] = ((m["home_venue_pts_season"] - m["home_venue_opp_pts_season"])
                               - (m["away_venue_pts_season"] - m["away_venue_opp_pts_season"])) / 2
    m["total"] = m["home_pts"] + m["away_pts"]
    m["margin"] = m["home_pts"] - m["away_pts"]
    keep = ["game_id", "game_date", "season", "home_team_id", "away_team_id", "home_team", "away_team", *cols,
            "home_pts", "away_pts", "total", "margin"]
    return m[keep].sort_values(["game_date", "game_id"]).reset_index(drop=True)
