"""Phase 3: tuning, production training, registry kinds and rollback, score intervals, calibration."""

import json

import numpy as np
import pytest

from nba_edge.ml import registry
from nba_edge.ml.evaluation import interval_coverage, residual_quantiles, score_interval
from nba_edge.ml.models import make_classifier
from nba_edge.ml.training import train_models, train_production
from nba_edge.ml.tuning import list_tuning_runs, load_tuning, sample_candidates, tune


@pytest.fixture
def tune_env(ml_env, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_TUNING_DIR", str(ml_env / "tuning"))
    return ml_env


# ---------------------------------------------------------------- tuning

def test_candidates_start_with_default_and_are_unique(fast_cfg):
    c = sample_candidates("xgboost", 8, 1, fast_cfg)
    assert len(c) == 8
    assert c[0]["n_estimators"] == fast_cfg.n_estimators and c[0]["max_depth"] == fast_cfg.xgb_max_depth
    assert len({json.dumps(x, sort_keys=True, default=str) for x in c}) == 8
    assert sample_candidates("xgboost", 8, 1, fast_cfg) == c  # seeded


def test_model_params_override(fast_cfg):
    from dataclasses import replace
    cfg = replace(fast_cfg, model_params={"random_forest": {"max_depth": 7}})
    assert make_classifier("random_forest", cfg).named_steps["model"].max_depth == 7
    assert make_classifier("extra_trees", cfg).named_steps["model"].max_depth is None


def test_tuning_records_every_trial_and_never_sees_test(league_db, fast_cfg, tune_env):
    r = tune(league_db, fast_cfg, n_iter=3, models=("logistic_regression", "xgboost"))
    assert r["split"]["test_season_excluded"] == "2019-20"
    assert "2019-20" not in r["split"]["train_seasons"] and r["split"]["validation_season"] == "2018-19"
    assert len(r["trials"]) == 6
    assert sum(t["is_default"] for t in r["trials"]) == 2
    for t in r["trials"]:
        assert {"log_loss", "brier", "roc_auc", "accuracy", "params"} <= set(t)
    saved = load_tuning(list_tuning_runs()[0])
    assert len(saved["trials"]) == 6


def test_original_kept_when_no_improvement(league_db, fast_cfg, tune_env):
    r = tune(league_db, fast_cfg, n_iter=3, models=("logistic_regression",), min_improvement=10.0)
    d = r["decisions"]["logistic_regression"]
    assert d["adopted"] is False and "original configuration kept" in d["reason"]
    assert r["selected_params"] == {}


def test_tuned_params_adopted_when_better(league_db, fast_cfg, tune_env):
    r = tune(league_db, fast_cfg, n_iter=4, models=("logistic_regression",), min_improvement=-10.0)
    d = r["decisions"]["logistic_regression"]
    if d["best_trial"] != 0:
        assert d["adopted"] and r["selected_params"]["logistic_regression"]


# ---------------------------------------------------------------- production

def test_production_uses_all_complete_seasons(league_db, fast_cfg):
    v, res, audit = train_production(league_db, fast_cfg)
    assert res.kind == "production"
    assert set(res.split.train_seasons) | {res.split.validation_season} == set(audit.complete_seasons)
    assert res.n_games["train"] == 448 and res.n_games["test"] == 0
    meta = registry.load_metadata(v)
    assert meta["kind"] == "production" and meta["test_metrics"] == {}
    assert meta["residual_quantiles"]["n"] == 112


def test_production_excludes_incomplete_season(league_db, fast_cfg):
    from datetime import date
    from unittest.mock import patch
    import nba_edge.ml.audit as audit_mod
    real = audit_mod.audit_database
    with patch("nba_edge.ml.training.audit_database",
               lambda db, cfg: real(db, cfg, today=date(2020, 3, 1))):
        _, res, audit = train_production(league_db, fast_cfg, save=False)
    assert "2019-20" in audit.incomplete_seasons
    assert res.n_games["train"] == 336 and res.split.validation_season == "2018-19"


def test_production_and_research_have_separate_pointers_and_rollback(league_db, fast_cfg):
    r1, _, _ = train_models(league_db, fast_cfg)
    p1, _, _ = train_production(league_db, fast_cfg)
    p2, _, _ = train_production(league_db, fast_cfg)
    assert registry.active_version("research") == r1
    assert registry.active_version("production") == p2
    assert registry.deployment_version() == (p2, "production")
    meta = registry.load_metadata(p2)
    assert meta["reference_evaluation"]["version"] == r1  # held-out results preserved
    registry.set_active(p1)  # rollback production only
    assert registry.active_version("production") == p1 and registry.active_version("research") == r1
    kinds = {v["version"]: v["kind"] for v in registry.list_versions()}
    assert kinds == {r1: "research", p1: "production", p2: "production"}


def test_deployment_falls_back_to_research(league_db, fast_cfg):
    r1, _, _ = train_models(league_db, fast_cfg)
    assert registry.deployment_version() == (r1, "research")


# ---------------------------------------------------------------- intervals & calibration

def test_residual_quantiles_and_coverage():
    rng = np.random.default_rng(0)
    pred_h, pred_a = np.full(4000, 110.0), np.full(4000, 108.0)
    act_h, act_a = pred_h + rng.normal(0, 12, 4000), pred_a + rng.normal(0, 12, 4000)
    q = residual_quantiles(act_h, act_a, pred_h, pred_a)
    lo, hi = score_interval(110.0, q["home"], 0.8)
    assert lo < 110 < hi and abs((hi - lo) - 2 * 1.2816 * 12) < 2.0
    assert abs(interval_coverage(act_h, pred_h, q["home"], 0.8) - 0.8) < 0.01
    assert q["total"]["0.95"] > q["home"]["0.95"]  # totals are noisier than one side


def test_research_intervals_come_from_test_residuals(league_db, fast_cfg):
    _, res, _ = train_models(league_db, fast_cfg, save=False)
    q = res.residual_quantiles
    assert q["n"] == res.n_games["test"] and "held-out test" in q["source"]
    p = res.predictions
    cov = interval_coverage(p["home_pts"], p["pred_home_pts"], q["home"], 0.8)
    assert abs(cov - 0.8) < 0.05  # in-sample to the residuals, so near nominal by construction


def test_calibrated_probabilities_are_valid(league_db, fast_cfg):
    _, res, _ = train_models(league_db, fast_cfg, save=False)
    for name, mdl in res.classifiers.items():
        info = mdl.calibration_info
        assert "calibrated" in info
        if info["calibrated"]:
            assert info["brier_calibrated"] < info["brier_raw"]
    for rows in res.calibration.values():
        for r in rows:
            assert 0 <= r["mean_predicted"] <= 1 and 0 <= r["observed"] <= 1
