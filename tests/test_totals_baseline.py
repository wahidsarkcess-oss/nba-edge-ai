"""Totals Phase B: read-only data access, eligibility, leak-free features, baseline model and registry.
Synthetic league in temporary databases only."""

import sqlite3

import numpy as np
import pandas as pd
import pytest

from nba_edge.db import get_connection
from nba_edge.totals import registry
from nba_edge.totals.config import TotalsConfig, models_dir
from nba_edge.totals.data import connect_readonly, eligible_games, load_team_games
from nba_edge.totals.features import build_totals_frame, league_environment, totals_feature_columns
from nba_edge.totals.model import derive_sides
from nba_edge.totals.training import choose_split, train_baseline


@pytest.fixture
def cfg():
    return TotalsConfig(min_games_per_season=50, ridge_alphas=(10.0, 1000.0, 1e4, 1e5), league_windows=(20, 60))


def test_readonly_connection_refuses_writes(league_db):
    with connect_readonly(league_db) as conn:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("CREATE TABLE x(a)")


def test_eligibility_excludes_in_progress_and_conflicting_games(league_db):
    tg = load_team_games(league_db)
    g1, g2, g3 = sorted(tg["game_id"].unique())[:3]
    with get_connection(league_db) as conn:
        conn.execute("UPDATE team_games SET wl=NULL, min=36, pts=7 WHERE game_id=? AND is_home=1", (g1,))
        conn.execute("UPDATE team_games SET min=12 WHERE game_id=? AND is_home=0", (g2,))
    tg = load_team_games(league_db)
    home = tg[(tg["game_id"] == g3) & (tg["is_home"] == 1)].iloc[0]
    away = tg[(tg["game_id"] == g3) & (tg["is_home"] == 0)].iloc[0]
    fx = pd.DataFrame([{"game_id": g3, "home_team_id": home["team_id"], "away_team_id": away["team_id"],
                        "home_score": home["pts"] + 10, "away_score": away["pts"]}])
    ok, excl = eligible_games(tg, fx)
    reasons = excl.set_index("game_id")["reason"].to_dict()
    assert reasons[g1].startswith("no final result") and reasons[g2].startswith("incomplete game")
    assert reasons[g3] == "score disagrees with official final fixture"
    assert not ok["game_id"].isin([g1, g2, g3]).any()
    assert ok.groupby("game_id").size().eq(2).all()


def test_features_are_leak_free(league_db, cfg):
    """Truncating every game on/after a cutoff date must leave earlier games' features unchanged."""
    tg = load_team_games(league_db)
    full = build_totals_frame(tg, cfg).set_index("game_id")
    dates = sorted(tg["game_date"].unique())
    cut = dates[len(dates) * 2 // 3]
    part = build_totals_frame(tg[tg["game_date"] < cut], cfg).set_index("game_id")
    cols = totals_feature_columns(cfg)
    common = part.index
    pd.testing.assert_frame_equal(full.loc[common, cols], part.loc[common, cols], check_dtype=False)


def test_league_environment_ignores_same_day_games(league_db, cfg):
    tg = load_team_games(league_db)
    env = league_environment(tg, cfg).merge(tg[["game_id", "game_date"]].drop_duplicates(), on="game_id")
    first_day = env[env["game_date"] == env["game_date"].min()]
    assert first_day["lg_total_l20"].isna().all() and first_day["lg_total_season"].isna().all()
    # all games on one date share the same league environment
    assert env.groupby("game_date")["lg_total_l60"].nunique(dropna=False).max() == 1


def test_home_away_always_add_up():
    t, m = np.array([220.5, 199.0]), np.array([4.5, -11.0])
    h, a = derive_sides(t, m)
    np.testing.assert_allclose(h + a, t)
    np.testing.assert_allclose(h - a, m)


def test_model_recovers_planted_signal():
    from nba_edge.totals.model import TotalsModel
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({"pace": rng.normal(100, 3, n), "gap": rng.normal(0, 5, n), "junk": rng.normal(0, 1, n)})
    df["total"] = 2.2 * df["pace"] + rng.normal(0, 6, n)
    df["margin"] = 1.5 * df["gap"] + 2.5 + rng.normal(0, 6, n)
    tr, te = df.iloc[:2000], df.iloc[2000:]
    p = TotalsModel(["pace", "gap", "junk"], 1.0, 1.0).fit(tr).predict(te)
    # theoretical MAE ratio vs a constant: noise / sqrt(signal^2 + noise^2) = 0.67 (total), 0.62 (margin)
    assert np.mean(np.abs(p["pred_total"] - te["total"])) < 0.8 * np.mean(np.abs(te["total"] - tr["total"].mean()))
    assert np.mean(np.abs(p["pred_margin"] - te["margin"])) < 0.8 * np.mean(np.abs(te["margin"] - tr["margin"].mean()))
    np.testing.assert_allclose(p["pred_home_pts"] - p["pred_away_pts"], p["pred_margin"])


def test_split_rules(cfg):
    assert choose_split(["2019-20", "2020-21", "2021-22", "2022-23"], cfg) == (["2019-20", "2020-21"], "2021-22",
                                                                             "2022-23")
    with pytest.raises(Exception):
        choose_split(["2021-22", "2022-23"], cfg)


def test_train_baseline_end_to_end(league_db, cfg):
    version, res = train_baseline(league_db, cfg)
    assert version and version in registry.list_versions()
    assert models_dir().resolve() != (registry.models_dir().parent / "artifacts").resolve()
    meta = registry.load_metadata(version)
    test = meta["test_metrics"]
    for name in ("model", "historical_average", "last_season_average", "league_recent", "pace_ratings"):
        assert test[name]["n"] == res.data["games"]["test"] > 0
    preds = registry.load_frame("test_predictions", version)
    np.testing.assert_allclose(preds["pred_home_pts"] + preds["pred_away_pts"], preds["pred_total"])
    assert set(preds["season"]) == {res.split["test_season"]}
    # synthetic totals are base + noise and strengths are re-drawn every season, so with ~224 training games no
    # model can beat a constant by much; only check the output is sane (signal recovery is tested separately)
    assert test["model"]["total_mae"] < 1.15 * test["historical_average"]["total_mae"]
    assert test["model"]["margin_mae"] < 1.15 * test["historical_average"]["margin_mae"]
    assert 0.5 < test["model"]["interval_coverage"]["total"] <= 1.0
    assert (models_dir() / version / "exclusions.csv").exists()


def test_training_never_writes_to_the_database(league_db, cfg):
    before = league_db.read_bytes()
    train_baseline(league_db, cfg, save=False)
    assert league_db.read_bytes() == before
