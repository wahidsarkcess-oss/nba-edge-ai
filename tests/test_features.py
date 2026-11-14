import math

import pandas as pd
import pytest

from nba_edge.features import build_feature_store, compute_features, load_features, load_team_games
from nba_edge.ingestion import import_csv_file


@pytest.fixture
def loaded(db_path, sample_csv):
    import_csv_file(sample_csv, db_path=db_path)
    return load_team_games(db_path)


def test_one_row_per_team_game(loaded):
    f = compute_features(loaded)
    assert len(f) == len(loaded) == 24
    assert not f.duplicated(["game_id", "team_id"]).any()


def test_first_game_has_no_history(loaded):
    f = compute_features(loaded)
    first = f[f["pre_games_played"] == 0]
    assert len(first) == 4  # four teams
    assert first["pre_l5_pts"].isna().all()
    assert first["pre_season_win_pct"].isna().all()
    assert first["pre_rest_days"].isna().all()


def test_opponent_points_and_win(loaded):
    f = compute_features(loaded)
    for _, game in f.groupby("game_id"):
        a, b = game.iloc[0], game.iloc[1]
        assert a["opp_pts"] == b["pts"] and b["opp_pts"] == a["pts"]
        assert a["win"] + b["win"] == 1


def test_rolling_mean_matches_manual(loaded):
    f = compute_features(loaded)
    team = f[f["team_abbreviation"] == "AAA"].sort_values("game_date").reset_index(drop=True)
    for i in range(1, len(team)):
        prev = team.loc[max(0, i - 5): i - 1, "pts"]
        assert math.isclose(team.loc[i, "pre_l5_pts"], prev.mean())
        assert math.isclose(team.loc[i, "pre_season_win_pct"], team.loc[: i - 1, "win"].mean())


def test_no_future_leakage(loaded):
    """Features for game k must be identical whether or not later games exist."""
    full = compute_features(loaded).set_index(["game_id", "team_id"])
    dates = sorted(loaded["game_date"].unique())
    cutoff = dates[len(dates) // 2]
    truncated = compute_features(loaded[loaded["game_date"] <= cutoff]).set_index(["game_id", "team_id"])
    pre_cols = [c for c in truncated.columns if c.startswith("pre_")]
    pd.testing.assert_frame_equal(
        truncated[pre_cols], full.loc[truncated.index, pre_cols], check_dtype=False
    )


def test_rest_days_and_back_to_back(loaded):
    f = compute_features(loaded)
    team = f[f["team_abbreviation"] == "BBB"].sort_values("game_date").reset_index(drop=True)
    d = pd.to_datetime(team["game_date"])
    assert list(team["pre_rest_days"].iloc[1:]) == list(d.diff().dt.days.iloc[1:])
    assert ((team["pre_back_to_back"] == 1) == (team["pre_rest_days"] == 1)).iloc[1:].all()


def test_ratings_are_sane(loaded):
    f = compute_features(loaded)
    vals = f["pre_l10_off_rtg"].dropna()
    assert vals.between(70, 160).all()


def test_build_and_load_feature_store(db_path, loaded):
    n = build_feature_store(db_path)
    assert n == 24
    stored = load_features(db_path)
    assert len(stored) == 24 and "pre_l5_net_rtg" in stored.columns
    # rebuilding is idempotent
    assert build_feature_store(db_path) == 24


def test_empty_database(db_path):
    assert build_feature_store(db_path) == 0
    assert load_features(db_path).empty
