import numpy as np
import pandas as pd
import pytest

from nba_edge.ml import registry
from nba_edge.ml.backtest import list_backtests, load_backtest, run_backtest
from nba_edge.ml.ensemble import combine, optimize_weights, summarize_game
from nba_edge.ml.evaluation import calibration_table, classification_metrics, score_metrics, wilson_interval
from nba_edge.ml.predict import NoModelError, predict_matchup
from nba_edge.ml.training import InsufficientDataError, train_models

# ---------------------------------------------------------------- pure functions


def test_optimize_weights_prefers_informative_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    good = np.clip(0.5 + (y - 0.5) * 0.5 + rng.normal(0, 0.1, 2000), 0.01, 0.99)
    noise = rng.uniform(0.01, 0.99, 2000)
    w = optimize_weights(np.column_stack([good, noise]), y)
    assert np.isclose(w.sum(), 1) and (w >= 0).all()
    assert w[0] > 0.8


def test_combine_and_summary():
    p = combine(np.array([[0.6, 0.8]]), np.array([0.5, 0.5]))
    assert np.isclose(p[0], 0.7)
    s = summarize_game({"a": 0.6, "b": 0.8, "c": 0.4}, {"a": 0.5, "b": 0.5, "c": 0.0})
    assert np.isclose(s["home_win_prob"], 0.7) and np.isclose(s["away_win_prob"], 0.3)
    assert s["pick"] == "home" and s["models_agreeing"] == 2 and s["models_total"] == 3
    assert np.isclose(s["confidence"], 0.7)
    assert s["model_spread"] > 0


def test_classification_metrics_bounds():
    y = np.array([1, 0, 1, 1, 0, 0])
    m = classification_metrics(y, np.array([0.9, 0.1, 0.8, 0.4, 0.3, 0.6]))
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert 0 <= m["brier"] <= 1 and m["log_loss"] > 0 and 0 <= m["roc_auc"] <= 1


def test_calibration_table_and_scores():
    y = np.array([0, 1, 1, 0, 1])
    t = calibration_table(y, np.array([0.1, 0.9, 0.85, 0.2, 0.55]), bins=5)
    assert t["count"].sum() == 5
    s = score_metrics([110, 100], [100, 105], [108, 102], [101, 104])
    assert s["home"]["mae"] == 2 and s["total_mae"] == pytest.approx(1.0)
    assert s["winner_accuracy"] == 1.0
    lo, hi = wilson_interval(60, 100)
    assert lo < 0.6 < hi


# ---------------------------------------------------------------- end-to-end on synthetic league


def test_training_blocked_on_insufficient_data(db_path, sample_csv, ml_env, fast_cfg):
    from nba_edge.ingestion import import_csv_file
    import_csv_file(sample_csv, db_path=db_path)
    with pytest.raises(InsufficientDataError):
        train_models(db_path, fast_cfg)
    assert registry.list_versions() == []


@pytest.fixture
def trained(league_db, fast_cfg):
    version, res, audit = train_models(league_db, fast_cfg)
    return version, res


def test_training_run_produces_valid_outputs(trained):
    version, res = trained
    assert res.split.test_season == "2019-20" and res.split.validation_season == "2018-19"
    assert res.n_games == {"train": 224, "validation": 112, "test": 112}
    for name in ("logistic_regression", "random_forest", "extra_trees", "xgboost", "ensemble",
                 "baseline_elo", "baseline_home_rate"):
        m = res.test[name]
        assert 0 <= m["accuracy"] <= 1 and 0 <= m["brier"] <= 1 and m["n"] == 112
    assert np.isclose(sum(res.class_weights.values()), 1.0)
    for t in ("home_pts", "away_pts"):
        assert np.isclose(sum(res.score_weights[t].values()), 1.0)
    p = res.predictions
    prob_cols = [c for c in p.columns if c.startswith("p_")]
    assert ((p[prob_cols] >= 0) & (p[prob_cols] <= 1)).all().all()
    assert p["pred_home_pts"].between(80, 140).all() and p["pred_away_pts"].between(80, 140).all()
    assert set(res.test["scores"]) >= {"ridge", "xgboost", "ensemble", "baseline_historical_average"}


def test_ensemble_uses_validation_weights(trained):
    _, res = trained
    p = res.predictions
    names = list(res.class_weights)
    manual = sum(p[f"p_{n}"] * res.class_weights[n] for n in names)
    assert np.allclose(manual, p["p_ensemble"])


def test_registry_versions_and_rollback(league_db, fast_cfg):
    v1, _, _ = train_models(league_db, fast_cfg)
    v2, _, _ = train_models(league_db, fast_cfg)
    assert v1 != v2 and registry.active_version() == v2
    assert (registry.models_dir() / v1 / "models.joblib").exists()  # previous retained
    meta = registry.load_metadata(v2)
    for key in ("version", "trained_at", "split", "n_games", "features", "validation_metrics",
                "test_metrics", "config"):
        assert key in meta
    registry.set_active(v1)
    assert registry.active_version() == v1
    with pytest.raises(ValueError):
        registry.set_active("v999_nope")
    assert len(registry.list_versions()) == 2


def test_predict_matchup(trained, league_db):
    from nba_edge.features import load_team_games
    tg = load_team_games(league_db)
    ids = tg.drop_duplicates("team_id").set_index("team_abbreviation")["team_id"]
    last = pd.to_datetime(tg["game_date"]).max()
    out = predict_matchup(int(ids["TCC"]), int(ids["TDD"]), str((last + pd.Timedelta(days=200)).date()),
                          db_path=league_db)
    assert out["home_team"] == "TCC" and out["away_team"] == "TDD"
    assert 0 < out["home_win_prob"] < 1 and np.isclose(out["home_win_prob"] + out["away_win_prob"], 1)
    assert set(out["model_probs"]) == {"logistic_regression", "random_forest", "extra_trees", "xgboost"}
    assert 70 < out["pred_home_pts"] < 150
    with pytest.raises(ValueError):
        predict_matchup(int(ids["TCC"]), int(ids["TCC"]), "2030-01-01", db_path=league_db)


def test_predict_without_model(league_db):
    with pytest.raises(NoModelError):
        predict_matchup(1700000001, 1700000002, "2030-01-01", db_path=league_db)


def test_backtest(league_db, fast_cfg):
    r = run_backtest(league_db, fast_cfg, max_folds=None, min_train_seasons=1)
    assert [f["test_season"] for f in r["folds"]] == ["2018-19", "2019-20"]
    saved = load_backtest(list_backtests()[0])
    cls = saved["classification"]
    assert set(cls["fold"]) == {1, 2}
    assert {"ensemble", "baseline_elo", "xgboost"} <= set(cls["model"])
    assert cls["accuracy"].between(0, 1).all()
    assert len(saved["scores"]) > 0
