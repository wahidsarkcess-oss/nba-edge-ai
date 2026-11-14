import pytest

from nba_edge.analytics import feature_outcome_correlation, home_win_rate, league_monthly_trend, season_standings
from nba_edge.features import build_feature_store, load_features, load_team_games
from nba_edge.ingestion import import_csv_file


@pytest.fixture
def tg(db_path, sample_csv):
    import_csv_file(sample_csv, db_path=db_path)
    build_feature_store(db_path)
    return load_team_games(db_path)


def test_standings_totals(tg):
    st = season_standings(tg, "2023-24")
    assert len(st) == 4
    assert st["w"].sum() == st["l"].sum() == 12
    assert (st["gp"] == st["w"] + st["l"]).all()
    assert st["win_pct"].is_monotonic_decreasing
    assert abs(st["point_diff"].mul(st["gp"]).sum()) < 1e-9  # zero-sum league


def test_standings_unknown_season(tg):
    assert season_standings(tg, "1999-00").empty


def test_monthly_trend(tg):
    tr = league_monthly_trend(tg, "2023-24")
    assert len(tr) >= 1 and tr["avg_points"].between(80, 160).all()


def test_home_win_rate(tg):
    r = home_win_rate(tg, "2023-24")
    assert 0.0 <= r <= 1.0


def test_feature_correlation(db_path, tg):
    corr = feature_outcome_correlation(load_features(db_path))
    assert set(corr.columns) == {"feature", "correlation", "n"}
    assert corr["correlation"].between(-1, 1).all()
