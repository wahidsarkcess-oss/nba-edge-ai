import numpy as np
import pandas as pd
import pytest

from nba_edge.features import load_team_games
from nba_edge.ml.matchups import build_matchups
from nba_edge.ml.splits import assert_chronological, chronological_split, rolling_origin_folds

SEASONS = ["2016-17", "2017-18", "2018-19", "2019-20"]


@pytest.fixture
def tg(league_db):
    return load_team_games(league_db)


def test_one_matchup_per_game(tg):
    m, stats = build_matchups(tg)
    assert len(m) == tg["game_id"].nunique() == stats["matchups"]
    assert not m["game_id"].duplicated().any()


def test_home_away_assignment_and_targets(tg):
    m, _ = build_matchups(tg)
    g = m.iloc[100]
    rows = tg[tg["game_id"] == g["game_id"]].set_index("is_home")
    assert g["home_team"] == rows.loc[1, "team_abbreviation"]
    assert g["away_team"] == rows.loc[0, "team_abbreviation"]
    assert g["home_pts"] == rows.loc[1, "pts"] and g["away_pts"] == rows.loc[0, "pts"]
    assert g["home_win"] == float(rows.loc[1, "wl"] == "W")


def test_diff_features(tg):
    m, _ = build_matchups(tg)
    r = m.dropna(subset=["home_off_rtg_l10", "away_def_rtg_l10"]).iloc[50]
    assert np.isclose(r["home_off_vs_away_def_l10"], r["home_off_rtg_l10"] - r["away_def_rtg_l10"])
    assert np.isclose(r["elo_diff"], r["home_elo_pre"] - r["away_elo_pre"])


def test_games_with_missing_side_are_excluded(tg):
    gid = tg["game_id"].iloc[10]
    m, stats = build_matchups(tg[~((tg["game_id"] == gid) & (tg["is_home"] == 0))])
    assert gid not in set(m["game_id"]) and stats["excluded"] == 1


def test_missing_stat_values_become_nan_not_crash(tg):
    tg2 = tg.copy()
    tg2.loc[tg2.index[:200], ["oreb", "dreb", "stl"]] = np.nan
    m, _ = build_matchups(tg2)
    assert len(m) == tg2["game_id"].nunique()
    assert m["home_oreb_pct_l5"].notna().any()


def test_chronological_split_defaults():
    s = chronological_split(SEASONS, SEASONS)
    assert s.train_seasons == ("2016-17", "2017-18")
    assert s.validation_season == "2018-19" and s.test_season == "2019-20"


def test_split_rejects_bad_choices():
    with pytest.raises(ValueError):
        chronological_split(SEASONS, ["2019-20"])
    with pytest.raises(ValueError):
        chronological_split(SEASONS, SEASONS, test_season="2018-19", validation_season="2019-20")
    with pytest.raises(ValueError):
        chronological_split(SEASONS, SEASONS, test_season="2017-18")  # nothing left to train on


def test_incomplete_season_never_in_train():
    s = chronological_split(SEASONS + ["2020-21"], SEASONS)
    assert "2020-21" not in s.train_seasons and s.test_season == "2019-20"


def test_split_is_strictly_chronological(tg):
    m, _ = build_matchups(tg)
    s = chronological_split(SEASONS, SEASONS)
    assert_chronological(m, s)
    tr, va, te = s.masks(m)
    assert m.loc[tr, "game_date"].max() < m.loc[va, "game_date"].min()
    assert m.loc[va, "game_date"].max() < m.loc[te, "game_date"].min()
    assert not (tr & va).any() and not (va & te).any()


def test_rolling_origin_folds():
    seasons = [f"{y}-{(y + 1) % 100:02d}" for y in range(2010, 2018)]
    folds = rolling_origin_folds(seasons, seasons, min_train_seasons=2)
    assert [f.test_season for f in folds] == seasons[3:]
    for f in folds:
        assert max(f.train_seasons) < f.validation_season < f.test_season
    assert len(rolling_origin_folds(seasons, seasons, max_folds=2)) == 2
    # expanding window: training sets grow
    assert all(len(a.train_seasons) < len(b.train_seasons) for a, b in zip(folds, folds[1:]))


def test_assert_chronological_catches_overlap():
    m = pd.DataFrame({"season": ["a", "b", "c"], "game_date": pd.to_datetime(["2020-01-05", "2020-01-01",
                                                                             "2020-02-01"])})
    from nba_edge.ml.splits import SeasonSplit
    with pytest.raises(AssertionError):
        assert_chronological(m, SeasonSplit(("a",), "b", "c"))
