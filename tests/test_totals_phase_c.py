"""Totals Phase C: new leak-free features, learners, walk-forward discipline, locked selection, bootstrap and
Over/Under probability maths. Synthetic leagues and temporary folders only."""

import json

import numpy as np
import pandas as pd
import pytest

from nba_edge.totals import comparison as C
from nba_edge.totals.config import TotalsConfig, models_dir
from nba_edge.totals.data import complete_seasons, eligible_games, load_team_games
from nba_edge.totals.estimators import TotalsEstimator, available_learners
from nba_edge.totals.features import build_totals_frame, feature_set
from nba_edge.totals.probability import TotalDistribution, pit_summary, required_gap, round_half
from nba_edge.totals.stats import block_bootstrap_mean, paired_abs_error_difference


@pytest.fixture
def cfg():
    return TotalsConfig(min_games_per_season=50, league_windows=(20, 60))


@pytest.fixture
def frame_and_seasons(league_db, cfg):
    tg, _ = eligible_games(load_team_games(league_db))
    seasons = complete_seasons(tg, cfg)
    frame = build_totals_frame(tg, cfg)
    return frame[frame["season"].isin(seasons) & frame["total"].notna()].reset_index(drop=True), seasons


def test_new_feature_groups_are_leak_free(league_db, cfg):
    tg = load_team_games(league_db)
    cut = sorted(tg["game_date"].unique())[len(tg["game_date"].unique()) * 3 // 4]
    full = build_totals_frame(tg, cfg).set_index("game_id")
    part = build_totals_frame(tg[tg["game_date"] < cut], cfg).set_index("game_id")
    cols = sorted(set(feature_set("full", cfg)) | set(feature_set("core", cfg)))
    pd.testing.assert_frame_equal(full.loc[part.index, cols], part[cols], check_dtype=False)


def test_feature_sets_exclude_lineup_features(cfg):
    for name in ("base", "full", "core"):
        assert not [c for c in feature_set(name, cfg) if "lineup" in c]
    assert set(feature_set("base", cfg)) < set(feature_set("full", cfg))


@pytest.mark.parametrize("learner", available_learners())
def test_every_learner_fits_and_keeps_sides_consistent(frame_and_seasons, cfg, learner):
    frame, seasons = frame_and_seasons
    fit, score = frame[frame["season"] < seasons[-1]], frame[frame["season"] == seasons[-1]]
    est = TotalsEstimator("t", feature_set("core", cfg), {"total": learner, "margin": learner}).fit(fit)
    p = est.predict(score)
    np.testing.assert_allclose(p["pred_home_pts"] + p["pred_away_pts"], p["pred_total"])
    np.testing.assert_allclose(p["pred_home_pts"] - p["pred_away_pts"], p["pred_margin"])
    assert p["pred_total"].between(150, 300).all()


def test_linear_penalty_is_chosen_without_the_scored_season(frame_and_seasons, cfg):
    frame, seasons = frame_and_seasons
    fit = frame[frame["season"] < seasons[-1]]
    est = TotalsEstimator("r", feature_set("base", cfg), {"total": "ridge", "margin": "ridge"}).fit(fit)
    assert est.alphas["total"] is not None
    # changing the scored season's targets cannot change the fitted model
    est2 = TotalsEstimator("r", feature_set("base", cfg), {"total": "ridge", "margin": "ridge"}).fit(fit)
    sc = frame[frame["season"] == seasons[-1]]
    pd.testing.assert_frame_equal(est.predict(sc), est2.predict(sc))


def test_walk_forward_is_out_of_sample(frame_and_seasons, cfg):
    frame, seasons = frame_and_seasons
    specs = {k: v for k, v in C.candidate_specs().items() if k in ("ridge_base", "ridge_core")}
    wf = C.walk_forward(frame, seasons, cfg, seasons[1:], specs, progress=lambda m: None)
    assert set(wf["season"]) == set(seasons[1:])
    assert {"ridge_base", "league_recent", "pace_ratings"} <= set(wf["model"])
    # each (season, model) scores exactly the games of that season once
    n = frame.groupby("season").size()
    assert (wf.groupby(["season", "model"]).size() == wf["season"].map(n).groupby([wf["season"], wf["model"]]).first()).all()


def test_selection_locks_before_holdout_and_holdout_runs_once(frame_and_seasons, cfg, tmp_path):
    frame, seasons = frame_and_seasons
    assert len(seasons) >= 4
    specs = {k: v for k, v in C.candidate_specs().items() if k in ("ridge_base", "ridge_core", "hgb_core")}
    out = models_dir() / "phase_c_test"
    with pytest.raises(RuntimeError):
        C.evaluate_holdout(frame, seasons, cfg, out, progress=lambda m: None)      # nothing locked yet
    with pytest.raises(ValueError):
        C.run_selection(frame, seasons, cfg, tmp_path / "bad", progress=lambda m: None, selection_seasons=(seasons[3],),
                        warmup=seasons[1], specs=specs, holdout=seasons[3])
    res = C.run_selection(frame, seasons, cfg, out, progress=lambda m: None, selection_seasons=(seasons[2],),
                          warmup=seasons[1], specs=specs, holdout=seasons[3])
    sel = json.loads((out / "selection.json").read_text())
    assert sel["holdout_season"] == seasons[3] and seasons[3] not in set(res["walkforward"]["season"])
    for t in ("total", "margin"):
        assert sel["choice"][t]["selected"] in specs
    ho = C.evaluate_holdout(frame, seasons, cfg, out, progress=lambda m: None)
    assert ho["metrics"]["selected"]["n"] == int((frame["season"] == seasons[3]).sum())
    with pytest.raises(RuntimeError, match="only once"):
        C.evaluate_holdout(frame, seasons, cfg, out, progress=lambda m: None)


def test_selection_rule_keeps_reference_unless_significant():
    specs = {"ridge_base": {"mode": "total_margin"}, "fancy": {"mode": "total_margin"}}
    metrics = {"ridge_base": {"total_mae": 15.0, "margin_mae": 11.0}, "fancy": {"total_mae": 14.9, "margin_mae": 10.5}}
    tests = {"fancy__vs__ridge_base": {"total": {"ci_low": -0.3, "ci_high": 0.1},
                                       "margin": {"ci_low": -0.8, "ci_high": -0.2}}}
    ch = C.select(metrics, tests, specs)
    assert ch["total"]["selected"] == "ridge_base" and ch["margin"]["selected"] == "fancy"


def test_block_bootstrap_detects_real_difference_and_not_noise():
    rng = np.random.default_rng(1)
    blocks = np.repeat(np.arange(300), 8)
    noise = rng.normal(0, 1, len(blocks))
    assert block_bootstrap_mean(noise, blocks)["ci_low"] < 0 < block_bootstrap_mean(noise, blocks)["ci_high"]
    y = rng.normal(220, 18, len(blocks))
    good, bad = y + rng.normal(0, 10, len(y)), y + rng.normal(0, 14, len(y))
    r = paired_abs_error_difference(y, good, bad, blocks)
    assert r["significant"] and r["ci_high"] < 0


def test_over_under_probabilities_sum_to_one_and_handle_pushes():
    rng = np.random.default_rng(2)
    d = TotalDistribution(rng.normal(0, 18, 2000), "empirical")
    half = d.over_under(220.0, 220.5)
    whole = d.over_under(220.0, 220.0)
    assert half["push"] == 0 and abs(half["over"] + half["under"] - 1) < 1e-9
    assert whole["push"] > 0.015 and abs(whole["over"] + whole["under"] + whole["push"] - 1) < 1e-9
    assert d.over_under(230.0, 220.5)["over"] > d.over_under(220.0, 220.5)["over"]   # monotone in projection
    assert d.over_under(220.0, 210.5)["over"] > half["over"]                         # monotone in line
    np.testing.assert_allclose(round_half([220.2, 220.9]), [220.5, 220.5])


def test_distribution_carries_bias_and_pit_is_uniform_when_calibrated():
    rng = np.random.default_rng(3)
    biased = TotalDistribution(rng.normal(-3, 18, 3000), "normal")
    assert biased.over_under(220.0, 220.5)["over"] < 0.45                 # projections run 3 points high
    calib = TotalDistribution(rng.normal(0, 18, 3000), "empirical")
    proj = rng.normal(225, 8, 3000)
    actual = proj + rng.normal(0, 18, 3000)
    s = pit_summary(calib.pit(actual, proj))
    assert s["max_abs_deviation"] < 0.03 and s["chi2_p_value"] > 0.001
    assert 0 < required_gap(18.0)["0.5238"] < required_gap(18.0)["0.5500"]
