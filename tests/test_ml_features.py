import math

import numpy as np
import pandas as pd
import pytest

from nba_edge.features import load_team_games
from nba_edge.ml.elo import compute_elo, expected_home
from nba_edge.ml.matchups import TARGET_COLS, build_matchups, model_feature_columns
from nba_edge.ml.pregame import add_placeholder_games, compute_team_pregame, team_feature_columns


@pytest.fixture
def tg(league_db):
    return load_team_games(league_db)


@pytest.fixture
def feats(tg):
    return compute_team_pregame(tg)


def _team(df, abbr):
    return df[df["team_abbreviation"] == abbr].sort_values("game_date").reset_index(drop=True)


def test_one_row_per_team_game(tg, feats):
    assert len(feats) == len(tg)
    assert not feats.duplicated(["game_id", "team_id"]).any()
    assert list(feats.columns[6:]) == team_feature_columns()


def test_rolling_form_matches_manual(tg, feats):
    raw = _team(tg.assign(game_date=pd.to_datetime(tg["game_date"])), "TAA")
    f = _team(feats, "TAA")
    win = (raw["wl"] == "W").astype(float)
    for i in (5, 20, 60):
        assert math.isclose(f.loc[i, "win_pct_l3"], win.iloc[i - 3:i].mean())
        assert math.isclose(f.loc[i, "pts_l5"], raw["pts"].iloc[i - 5:i].mean())
        assert math.isclose(f.loc[i, "pts_l15"], raw["pts"].iloc[max(0, i - 15):i].mean())


def test_ratio_of_sums_shooting(tg, feats):
    raw = _team(tg.assign(game_date=pd.to_datetime(tg["game_date"])), "TBB")
    f = _team(feats, "TBB")
    i = 30
    w = raw.iloc[i - 10:i]
    efg = (w["fgm"] + 0.5 * w["fg3m"]).sum() / w["fga"].sum()
    ts = w["pts"].sum() / (2 * (w["fga"] + 0.44 * w["fta"])).sum()
    fg3 = w["fg3m"].sum() / w["fg3a"].sum()
    assert math.isclose(f.loc[i, "efg_pct_l10"], efg)
    assert math.isclose(f.loc[i, "ts_pct_l10"], ts)
    assert math.isclose(f.loc[i, "fg3_pct_l10"], fg3)
    assert math.isclose(f.loc[i, "ast_tov_l10"], w["ast"].sum() / w["tov"].sum())


def test_season_to_date_resets_but_form_carries_over(feats):
    f = _team(feats, "TCC")
    first_of_season2 = f[f["season"] == "2017-18"].index[0]
    assert np.isnan(f.loc[first_of_season2, "win_pct_season"])
    assert f.loc[first_of_season2, "games_played_season"] == 0 or np.isnan(f.loc[first_of_season2,
                                                                                  "games_played_season"])
    assert not np.isnan(f.loc[first_of_season2, "win_pct_l10"])  # last-10 spans the off-season


def test_schedule_features(tg, feats):
    raw = _team(tg.assign(game_date=pd.to_datetime(tg["game_date"])), "TDD")
    f = _team(feats, "TDD")
    gaps = raw["game_date"].diff().dt.days
    assert f.loc[0, "rest_days"] == 7  # first game: treated as fully rested
    assert (f["rest_days"].iloc[1:] == gaps.iloc[1:].clip(upper=7)).all()
    assert ((f["back_to_back"] == 1) == (gaps == 1)).all()
    i = 40
    d = raw.loc[i, "game_date"]
    expected = ((raw["game_date"] < d) & (raw["game_date"] >= d - pd.Timedelta(days=7))).sum()
    assert f.loc[i, "games_last_7d"] == expected
    prev_ot = (raw["min"].shift(1) > 245).astype(float)
    same_season_gap = gaps <= 7
    assert (f.loc[same_season_gap, "prev_game_ot"] == prev_ot[same_season_gap]).all()


def test_venue_split(tg, feats):
    raw = _team(tg.assign(game_date=pd.to_datetime(tg["game_date"])), "TEE")
    f = _team(feats, "TEE")
    s = raw[raw["season"] == "2018-19"]
    home_idx = s.index[s["is_home"] == 1]
    i = home_idx[5]
    prior_home = s.loc[home_idx[:5]]
    assert math.isclose(f.loc[i, "venue_win_pct_season"], (prior_home["wl"] == "W").mean())


def test_target_game_result_does_not_change_its_features(tg):
    """Leakage check: perturbing a game's box score changes only LATER games' features."""
    base = compute_team_pregame(tg).set_index(["game_id", "team_id"])
    target = tg.sort_values("game_date").iloc[400]
    tg2 = tg.copy()
    mask = (tg2["game_id"] == target["game_id"])
    tg2.loc[mask, ["pts", "fgm", "fga", "reb", "ast"]] += 25
    pert = compute_team_pregame(tg2).set_index(["game_id", "team_id"])
    cols = [c for c in team_feature_columns() if c != "elo_pre"]
    key = (target["game_id"], target["team_id"])
    pd.testing.assert_series_equal(base.loc[key, cols], pert.loc[key, cols], check_names=False)
    assert base.loc[key, "elo_pre"] == pert.loc[key, "elo_pre"]
    later = pert.reset_index()
    later = later[(later["team_id"] == target["team_id"]) & (later["game_date"] > pd.Timestamp(target["game_date"]))]
    nxt = (later.iloc[0]["game_id"], target["team_id"])
    assert base.loc[nxt, "pts_l3"] != pert.loc[nxt, "pts_l3"]


def test_truncation_invariance(tg):
    full = compute_team_pregame(tg).set_index(["game_id", "team_id"])
    cutoff = sorted(tg["game_date"].unique())[len(tg["game_date"].unique()) // 2]
    part = compute_team_pregame(tg[tg["game_date"] <= cutoff]).set_index(["game_id", "team_id"])
    pd.testing.assert_frame_equal(part[team_feature_columns()], full.loc[part.index, team_feature_columns()],
                                  check_dtype=False)


def test_elo_pre_game_and_zero_sum(tg):
    pre, ratings = compute_elo(tg)
    first = pre.iloc[0]
    assert first["home_elo_pre"] == first["away_elo_pre"] == 1500
    assert math.isclose(first["elo_home_prob"], expected_home(1500, 1500, 100))
    assert pre["elo_home_prob"].between(0, 1).all()
    assert len(ratings) == 8


def test_model_features_exclude_same_game_stats():
    cols = model_feature_columns()
    assert not set(cols) & set(TARGET_COLS)
    raw_box = {"home_pts", "away_pts", "home_fgm", "home_wl", "home_plus_minus", "home_reb"}
    assert not set(cols) & raw_box


def test_placeholder_game_features(tg):
    last = pd.to_datetime(tg["game_date"]).max()
    ids = tg.drop_duplicates("team_id").set_index("team_abbreviation")["team_id"]
    aug = add_placeholder_games(tg, [(int(ids["TAA"]), int(ids["TBB"]), str((last + pd.Timedelta(days=3)).date()))])
    m, _ = build_matchups(aug)
    row = m[m["game_id"] == "PRED000000"].iloc[0]
    assert row["home_team"] == "TAA" and row["away_team"] == "TBB"
    assert np.isnan(row["home_win"])
    assert not np.isnan(row["home_pts_l10"]) and not np.isnan(row["elo_diff"])
    with pytest.raises(ValueError):
        add_placeholder_games(tg, [(int(ids["TAA"]), int(ids["TBB"]), "2016-11-01")])
