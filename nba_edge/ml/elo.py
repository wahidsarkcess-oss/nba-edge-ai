
"""Sequential pre-game Elo ratings.

Pregame ratings are recorded before each game updates the ratings.
Unknown-venue games use zero home advantage and have no home-win probability.
"""

from __future__ import annotations

import math

import pandas as pd

BASE_RATING = 1500.0
MEAN_RATING = 1505.0


def expected_home(home_elo: float, away_elo: float, home_advantage: float) -> float:
    return 1.0 / (1.0 + 10 ** (-(home_elo + home_advantage - away_elo) / 400.0))


def mov_multiplier(margin: float, winner_elo_diff: float) -> float:
    return ((abs(margin) + 3) ** 0.8) / (7.5 + 0.006 * winner_elo_diff)


def game_table(tg: pd.DataFrame) -> pd.DataFrame:
    """One row per valid two-team game, including games with unknown venue."""
    cols = ["game_id", "game_date", "season", "team_id", "team_abbreviation", "pts", "is_home"]
    df = tg[cols].copy()
    rows = []

    for game_id, group in df.groupby("game_id", sort=False):
        if len(group) != 2 or group["team_id"].nunique() != 2:
            continue

        home = group[group["is_home"] == 1]
        away = group[group["is_home"] == 0]

        if len(home) == 1 and len(away) == 1:
            h, a = home.iloc[0], away.iloc[0]
            venue_known = True
        else:
            ordered = group.sort_values("team_id")
            h, a = ordered.iloc[0], ordered.iloc[1]
            venue_known = False

        rows.append({
            "game_id": game_id,
            "game_date": h["game_date"],
            "season": h["season"],
            "home_team_id": h["team_id"],
            "away_team_id": a["team_id"],
            "home_team": h["team_abbreviation"],
            "away_team": a["team_abbreviation"],
            "home_pts": h["pts"],
            "away_pts": a["pts"],
            "venue_known": venue_known,
        })

    columns = [
        "game_id", "game_date", "season", "home_team_id", "away_team_id",
        "home_team", "away_team", "home_pts", "away_pts", "venue_known",
    ]
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["game_date", "game_id"]
    ).reset_index(drop=True)


def compute_elo(
    tg: pd.DataFrame,
    k: float = 20.0,
    home_advantage: float = 100.0,
    season_regression: float = 0.25,
) -> tuple[pd.DataFrame, dict[int, float]]:
    """Return per-game pre-game Elo frame and final rating per team_id."""
    games = game_table(tg)
    ratings: dict[int, float] = {}
    last_season: dict[int, str] = {}
    out = []

    for r in games.itertuples(index=False):
        for tid in (r.home_team_id, r.away_team_id):
            if tid not in ratings:
                ratings[tid] = BASE_RATING
            elif last_season.get(tid) != r.season:
                ratings[tid] = (
                    ratings[tid] * (1 - season_regression)
                    + MEAN_RATING * season_regression
                )
            last_season[tid] = r.season

        h, a = ratings[r.home_team_id], ratings[r.away_team_id]
        advantage = home_advantage if r.venue_known else 0.0
        p_home = expected_home(h, a, advantage)

        out.append((r.game_id, r.home_team_id, r.away_team_id, h, a,
            p_home if r.venue_known else float("nan")))

        if pd.notna(r.home_pts) and pd.notna(r.away_pts) and r.home_pts != r.away_pts:
            margin = r.home_pts - r.away_pts
            home_won = margin > 0
            winner_diff = (
                h + advantage - a if home_won
                else a - h - advantage
            )
            shift = k * mov_multiplier(margin, winner_diff) * (
                (1.0 if home_won else 0.0) - p_home
            )
            ratings[r.home_team_id] = h + shift
            ratings[r.away_team_id] = a - shift

    pre = pd.DataFrame(out, columns=[
    "game_id", "home_team_id", "away_team_id",
    "home_elo_pre", "away_elo_pre", "elo_home_prob"
])
    return pre, ratings


def current_ratings(tg: pd.DataFrame, **kw) -> pd.DataFrame:
    """Latest Elo per team (after its most recent game), highest first."""
    _, ratings = compute_elo(tg, **kw)
    names = tg.sort_values("game_date").groupby("team_id")[
        ["team_abbreviation", "team_name"]
    ].last()
    df = pd.DataFrame({"team_id": list(ratings), "elo": list(ratings.values())})
    df = df.merge(names, left_on="team_id", right_index=True, how="left")
    return df.sort_values("elo", ascending=False).reset_index(drop=True)


def elo_to_prob(diff: float) -> float:
    return 1.0 / (1.0 + math.pow(10, -diff / 400.0))
