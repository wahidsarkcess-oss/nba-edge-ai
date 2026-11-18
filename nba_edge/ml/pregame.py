
"""Module 2 - advanced leak-free pre-game team features.

For every (game, team) row, every feature is computed from games that team
played strictly before the target game.

Rolling windows run across season boundaries. Season-to-date features reset
each season. All historical statistics are shifted by one game.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_edge.features.engineering import add_game_context
from nba_edge.ingestion.schema_map import season_label
from nba_edge.ml.elo import compute_elo


FORM_WINDOWS = (3, 5, 10, 15)
EFF_WINDOWS = (5, 10)
REST_CAP = 7
OT_MINUTES = 245

FORM_METRICS = {
    "win_pct": ("win", None, 1.0),
    "pts": ("pts", None, 1.0),
    "opp_pts": ("opp_pts", None, 1.0),
    "margin": ("point_diff", None, 1.0),
}

EFF_METRICS = {
    "off_rtg": ("pts", "pace", 100.0),
    "def_rtg": ("opp_pts", "pace", 100.0),
    "net_rtg": ("_net_pts", "pace", 100.0),
    "pace": ("pace", None, 1.0),
    "efg_pct": ("_efg_num", "fga", 1.0),
    "ts_pct": ("pts", "_ts_den", 1.0),
    "fg3_pct": ("fg3m", "fg3a", 1.0),
    "ft_pct": ("ftm", "fta", 1.0),
    "ast_tov": ("ast", "tov", 1.0),
    "oreb_pct": ("oreb", "_oreb_den", 1.0),
    "dreb_pct": ("dreb", "_dreb_den", 1.0),
    "stl": ("stl", None, 1.0),
    "blk": ("blk", None, 1.0),
    "opp_efg_pct": ("_opp_efg_num", "opp_fga", 1.0),
    "tov_rate": ("tov", "poss", 100.0),
    "reb_margin": ("_reb_margin", None, 1.0),
}

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "win_pct": "Win percentage",
    "pts": "Points scored per game",
    "opp_pts": "Points conceded per game",
    "margin": "Average winning margin",
    "off_rtg": "Offensive rating (pts per 100 poss)",
    "def_rtg": "Defensive rating (opp pts per 100 poss)",
    "net_rtg": "Net rating",
    "pace": "Possessions per game",
    "efg_pct": "Effective FG%",
    "ts_pct": "True shooting %",
    "fg3_pct": "3-point %",
    "ft_pct": "Free-throw %",
    "ast_tov": "Assist-to-turnover ratio",
    "oreb_pct": "Offensive rebound %",
    "dreb_pct": "Defensive rebound %",
    "stl": "Steals per game",
    "blk": "Blocks per game",
    "opp_efg_pct": "Opponent effective FG%",
    "tov_rate": "Turnovers per 100 possessions",
    "reb_margin": "Rebound margin per game",
}

KEY_COLS = [
    "game_id",
    "team_id",
    "team_abbreviation",
    "season",
    "game_date",
    "is_home",
]


def team_feature_columns() -> list[str]:
    cols = [f"{m}_l{w}" for w in FORM_WINDOWS for m in FORM_METRICS]
    cols += [f"{m}_l{w}" for w in EFF_WINDOWS for m in EFF_METRICS]
    cols += [f"{m}_season" for m in EFF_METRICS]
    cols += [
        "win_pct_season",
        "margin_season",
        "games_played_season",
        "venue_win_pct_season",
        "venue_margin_season",
        "rest_days",
        "back_to_back",
        "games_last_7d",
        "prev_game_ot",
        "elo_pre",
    ]
    return cols


def describe_team_feature(col: str) -> str:
    if col == "elo_pre":
        return "Pre-game Elo rating"

    special = {
        "games_played_season": "Games already played this season",
        "venue_win_pct_season": "Season-to-date win % at this venue type",
        "venue_margin_season": "Season-to-date margin at this venue type",
        "rest_days": f"Days since previous game (capped at {REST_CAP})",
        "back_to_back": "1 if the team played the previous day",
        "games_last_7d": "Games played in the previous 7 days",
        "prev_game_ot": "1 if the team's previous game went to overtime",
    }

    if col in special:
        return special[col]

    base, _, window = col.rpartition("_")
    label = FEATURE_DESCRIPTIONS.get(base, base)
    return f"{label}, season to date" if window == "season" else (
        f"{label}, previous {window[1:]} games"
    )


def _components(ctx: pd.DataFrame) -> pd.DataFrame:
    c = pd.DataFrame(index=ctx.index)

    for col in (
        "win", "pts", "opp_pts", "point_diff", "pace", "fga", "fg3m",
        "fg3a", "ftm", "fta", "ast", "tov", "oreb", "dreb", "stl",
        "blk", "opp_fga", "poss",
    ):
        c[col] = ctx[col].astype(float) if col in ctx else np.nan

    c["_net_pts"] = ctx["pts"] - ctx["opp_pts"]
    c["_efg_num"] = ctx["fgm"] + 0.5 * ctx["fg3m"]
    c["_ts_den"] = 2 * (ctx["fga"] + 0.44 * ctx["fta"])
    c["_oreb_den"] = ctx["oreb"] + ctx.get("opp_dreb", np.nan)
    c["_dreb_den"] = ctx["dreb"] + ctx.get("opp_oreb", np.nan)
    c["_opp_efg_num"] = ctx.get("opp_fgm", np.nan) + 0.5 * ctx.get(
        "opp_fg3m", np.nan
    )
    c["_reb_margin"] = ctx["reb"] - ctx.get("opp_reb", np.nan)

    c.loc[ctx["win"].isna()] = np.nan
    return c.astype(float)


def _ratio(
    sums: pd.DataFrame,
    counts: pd.DataFrame,
    metrics: dict,
    suffix: str,
) -> dict[str, pd.Series]:
    out = {}

    for name, (num, den, scale) in metrics.items():
        if den is None:
            out[f"{name}_{suffix}"] = (
                sums[num] / counts[num].where(counts[num] > 0)
            )
        else:
            out[f"{name}_{suffix}"] = (
                scale * sums[num] / sums[den].where(sums[den] > 0)
            )

    return out


def _games_in_last_days(dates: pd.Series, days: int) -> np.ndarray:
    d = dates.to_numpy(dtype="datetime64[ns]")
    left = np.searchsorted(
        d, d - np.timedelta64(days, "D"), side="left"
    )
    return np.arange(len(d)) - left


def compute_team_pregame(
    tg: pd.DataFrame,
    elo_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Return one row per (game_id, team_id) with pre-game features."""

    if tg.empty:
        return pd.DataFrame(columns=KEY_COLS + team_feature_columns())

    ctx = add_game_context(tg).sort_values(
        ["team_id", "game_date", "game_id"]
    ).reset_index(drop=True)

    comp = _components(ctx)
    team = ctx["team_id"]
    team_season = [ctx["team_id"], ctx["season"]]
    feats: dict[str, pd.Series] = {}

    # Rolling windows across seasons, shifted one game.
    shifted = comp.groupby(team).shift(1)
    notna = shifted.notna().astype(float)

    for windows, metrics in (
        (FORM_WINDOWS, FORM_METRICS),
        (EFF_WINDOWS, EFF_METRICS),
    ):
        for w in windows:
            sums = (
                shifted.groupby(team)
                .rolling(w, min_periods=1)
                .sum()
                .reset_index(level=0, drop=True)
            )
            cnts = (
                notna.groupby(team)
                .rolling(w, min_periods=1)
                .sum()
                .reset_index(level=0, drop=True)
            )
            sums = sums.where(cnts > 0)
            feats.update(
                _ratio(sums.sort_index(), cnts.sort_index(), metrics, f"l{w}")
            )

    # Season-to-date, shifted one game.
    s_shift = comp.groupby(team_season).shift(1)
    s_sums = s_shift.groupby(team_season).cumsum()
    s_cnts = (
        s_shift.notna().astype(float)
        .groupby(team_season)
        .cumsum()
    )
    s_sums = s_sums.where(s_cnts > 0)

    feats.update(_ratio(s_sums, s_cnts, EFF_METRICS, "season"))
    feats.update(
        _ratio(
            s_sums,
            s_cnts,
            {
                "win_pct": ("win", None, 1.0),
                "margin": ("point_diff", None, 1.0),
            },
            "season",
        )
    )
    feats["games_played_season"] = s_cnts["win"]

    # Venue-specific season-to-date.
    # Games without a verified home and away side are excluded.
    venue_counts = tg.groupby("game_id")["is_home"].agg(
        n="size",
        homes=lambda s: int((s == 1).sum()),
        aways=lambda s: int((s == 0).sum()),
    )

    valid_venue_games = venue_counts.index[
        (venue_counts["n"] == 2)
        & (venue_counts["homes"] == 1)
        & (venue_counts["aways"] == 1)
    ]

    venue_type = ctx["is_home"].where(
        ctx["game_id"].isin(valid_venue_games)
    )
    venue_keys = [ctx["team_id"], ctx["season"], venue_type]

    v_shift = comp[["win", "point_diff"]].groupby(venue_keys).shift(1)
    v_sum = v_shift.groupby(venue_keys).cumsum()
    v_cnt = (
        v_shift.notna()
        .astype(float)
        .groupby(venue_keys)
        .cumsum()
    )

    feats["venue_win_pct_season"] = (
        v_sum["win"] / v_cnt["win"].where(v_cnt["win"] > 0)
    )
    feats["venue_margin_season"] = (
        v_sum["point_diff"]
        / v_cnt["point_diff"].where(v_cnt["point_diff"] > 0)
    )

    # Schedule features.
    prev_date = ctx.groupby(team)["game_date"].shift(1)
    rest = (ctx["game_date"] - prev_date).dt.days

    feats["rest_days"] = (
        rest.clip(upper=REST_CAP).fillna(REST_CAP).astype(float)
    )
    feats["back_to_back"] = (rest == 1).astype(float)

    feats["games_last_7d"] = pd.Series(
        np.concatenate([
            _games_in_last_days(g["game_date"], 7)
            for _, g in ctx.groupby(team, sort=False)
        ]),
        index=np.concatenate([
            g.index.to_numpy()
            for _, g in ctx.groupby(team, sort=False)
        ]),
    ).sort_index().astype(float)

    ot = (ctx["min"] > OT_MINUTES).astype(float).where(ctx["min"].notna())
    feats["prev_game_ot"] = (
        ot.groupby(team).shift(1).where(rest <= REST_CAP).fillna(0.0)
    )

    out = pd.concat(
        [
            ctx[KEY_COLS].reset_index(drop=True),
            pd.DataFrame(feats).reset_index(drop=True),
        ],
        axis=1,
    )

    # Pre-game Elo, assigned to each team by team_id.
    pre, _ = compute_elo(tg, **(elo_kwargs or {}))

    home = pre[
        ["game_id", "home_team_id", "home_elo_pre"]
    ].rename(
        columns={
            "home_team_id": "team_id",
            "home_elo_pre": "elo_pre",
        }
    )

    away = pre[
        ["game_id", "away_team_id", "away_elo_pre"]
    ].rename(
        columns={
            "away_team_id": "team_id",
            "away_elo_pre": "elo_pre",
        }
    )

    elo = pd.concat([home, away], ignore_index=True)
    out = out.merge(elo, on=["game_id", "team_id"], how="left")

    out["game_date"] = pd.to_datetime(out["game_date"])

    return out[KEY_COLS + team_feature_columns()]


def add_placeholder_games(
    tg: pd.DataFrame,
    games: list[tuple[int, int, str]],
) -> pd.DataFrame:
    """Append future games: [(home_team_id, away_team_id, 'YYYY-MM-DD')]."""

    info = (
        tg.sort_values("game_date")
        .groupby("team_id")[
            ["team_abbreviation", "team_name", "game_date"]
        ]
        .last()
    )

    rows = []

    for i, (home_id, away_id, gdate) in enumerate(games):
        for tid in (home_id, away_id):
            if tid not in info.index:
                raise ValueError(f"Unknown team id {tid}")

            if pd.Timestamp(gdate) <= pd.Timestamp(info.loc[tid, "game_date"]):
                raise ValueError(
                    f"{info.loc[tid, 'team_abbreviation']} already has a "
                    f"game on or after {gdate}; choose a later date."
                )

        season = season_label(
            pd.Series([pd.Timestamp(gdate)])
        ).iloc[0]

        home_abbr = info.loc[home_id, "team_abbreviation"]
        away_abbr = info.loc[away_id, "team_abbreviation"]

        for tid, is_home, opponent in (
            (home_id, 1, away_abbr),
            (away_id, 0, home_abbr),
        ):
            rows.append({
                "game_id": f"PRED{i:06d}",
                "team_id": tid,
                "season": season,
                "season_id": None,
                "team_abbreviation": info.loc[tid, "team_abbreviation"],
                "team_name": info.loc[tid, "team_name"],
                "game_date": str(gdate),
                "matchup": None,
                "is_home": is_home,
                "opponent_abbreviation": opponent,
                "wl": None,
            })

    ph = pd.DataFrame(rows)
    return pd.concat(
        [tg, ph.reindex(columns=tg.columns)],
        ignore_index=True,
    )
