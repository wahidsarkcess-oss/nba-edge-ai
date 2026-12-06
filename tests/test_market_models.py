"""Three-market engine: ratings leakage, probability maths, calibration and the walk-forward protocol."""

import numpy as np
import pandas as pd
import pytest

from nba_edge.ml.calibration import Calibrator, by_confidence_bucket, select_calibrator
from nba_edge.ml.market_models import MarketConfig, run_split, spread_probabilities, total_probabilities
from nba_edge.ml.splits import SeasonSplit
from nba_edge.ml.ratings import RATING_FEATURES, RatingParams, compute_ratings, fit_params
from nba_edge.ml.walkforward import confidence_buckets, distribution_checks, paired_bootstrap, prob_metrics


@pytest.fixture
def league(league_db):
    from nba_edge.features import load_team_games
    from nba_edge.ml.matchups import build_matchups
    tg = load_team_games(league_db)
    m, _ = build_matchups(tg)
    return tg, m


# ---------------------------------------------------------------- leakage

def test_ratings_are_pregame_truncation_invariant(league):
    """Removing every game after a date must leave all earlier pre-game ratings unchanged."""
    tg, _ = league
    full = compute_ratings(tg).set_index("game_id")
    cut = sorted(tg["game_date"].unique())[len(tg["game_date"].unique()) // 2]
    part = compute_ratings(tg[tg["game_date"] <= cut]).set_index("game_id")
    pd.testing.assert_frame_equal(full.loc[part.index, RATING_FEATURES], part[RATING_FEATURES])


def test_ratings_ignore_the_games_own_result(league):
    """Changing a game's score changes nothing about that game's pre-game rating row."""
    tg, _ = league
    gid = sorted(tg["game_id"].unique())[300]
    tampered = tg.copy()
    tampered.loc[tampered["game_id"] == gid, "pts"] += 40
    a = compute_ratings(tg).set_index("game_id").loc[gid]
    b = compute_ratings(tampered).set_index("game_id").loc[gid]
    pd.testing.assert_series_equal(a, b)


def test_rating_params_fitted_on_training_seasons_only(league):
    """fit_params must give the same answer whether or not later seasons exist in the data."""
    tg, _ = league
    seasons = sorted(tg["season"].unique())
    train = seasons[:2]
    p_all, _ = fit_params(tg, train, grid={"k": (0.03, 0.08), "season_regression": (0.2,), "k_level": (0.004,)})
    p_cut, _ = fit_params(tg[tg["season"].isin(train)], train,
                          grid={"k": (0.03, 0.08), "season_regression": (0.2,), "k_level": (0.004,)})
    assert p_all == p_cut


def test_home_advantage_is_learned_not_assumed(league):
    """Synthetic league has a home edge; the learned home advantage must move away from its start value."""
    tg, _ = league
    r = compute_ratings(tg, RatingParams(init_home=0.0, k_home=0.01))
    assert r["rt_home_adv"].iloc[-1] > 0.5


def test_market_split_scores_only_unseen_test_games(league):
    tg, m = league
    seasons = sorted(m["season"].unique())
    cfg = MarketConfig(rating_params=RatingParams().to_dict(), xgb_n_estimators=30, absence_proxy=False)
    res = run_split(tg, m, SeasonSplit(tuple(seasons[:2]), seasons[2], seasons[3]), cfg)
    preds, comb = res["predictions"], res["combiner"]
    assert set(preds["season"]) == {seasons[3]}
    assert res["n_games"]["test"] == len(preds) > 0
    assert preds["p_home"].between(0.01, 0.99).all()
    assert comb["sigma"]["margin"] > 0 and comb["sigma"]["total"] > 0
    assert comb["calibrator"]["method"] in ("none", "platt", "isotonic")
    assert sum(comb["clf_weights"].values()) == pytest.approx(1)


def test_market_split_refuses_overlapping_periods(league):
    tg, m = league
    seasons = sorted(m["season"].unique())
    with pytest.raises(AssertionError):
        run_split(tg, m, SeasonSplit(tuple(seasons[:3]), seasons[1], seasons[3]),
                  MarketConfig(rating_params=RatingParams().to_dict(), xgb_n_estimators=30, absence_proxy=False))


# ---------------------------------------------------------------- market probabilities (independent checks)

def test_spread_half_point_line_has_no_push_and_is_symmetric():
    p = spread_probabilities(0.0, 12.0, -0.5)          # pick'em margin, home -0.5: needs to win
    assert p["push"] == 0 and p["home"] + p["away"] == pytest.approx(1)
    assert p["home"] == pytest.approx(0.5 - (0.5 - 0.4834), abs=1e-3)   # P(Z > 0.5/12)
    a = spread_probabilities(5.0, 12.0, -5.5)["home"]
    b = spread_probabilities(-5.0, 12.0, 5.5)["away"]
    assert a == pytest.approx(b)


def test_spread_integer_line_has_push_mass():
    p = spread_probabilities(3.0, 12.0, -3.0)
    assert 0.02 < p["push"] < 0.04
    assert p["home"] == pytest.approx(p["away"], abs=1e-9)       # centred exactly on the line
    assert p["home"] + p["push"] + p["away"] == pytest.approx(1)


def test_spread_probability_moves_with_line():
    lines = np.array([-10.5, -5.5, -0.5, 4.5])
    p = spread_probabilities(np.full(4, 5.0), 12.0, lines)["home"]
    assert np.all(np.diff(p) > 0)                                    # easier lines cover more often
    assert p[1] == pytest.approx(0.5 - 0.0166, abs=2e-3)            # 0.5 point beyond the expectation


def test_total_probabilities():
    p = total_probabilities(225.0, 18.0, 225.5)
    assert p["over"] < 0.5 < p["under"] and p["push"] == 0
    q = total_probabilities(225.0, 18.0, 225.0)
    assert q["over"] == pytest.approx(q["under"]) and q["push"] > 0
    assert total_probabilities(240.0, 18.0, 225.5)["over"] > 0.75


# ---------------------------------------------------------------- calibration

def test_calibration_fixes_overconfidence_and_never_inflates():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.3, 0.7, 6000)
    y = (rng.uniform(size=6000) < true_p).astype(int)
    over = 1 / (1 + np.exp(-3 * np.log(true_p / (1 - true_p))))     # 3x overconfident in logit space
    for method in ("platt", "isotonic"):
        cal = Calibrator(method).fit(over[:3000], y[:3000])
        fixed = cal.transform(over[3000:])
        assert prob_metrics(y[3000:], fixed)["ece"] < prob_metrics(y[3000:], over[3000:])["ece"]
        assert np.mean(np.abs(fixed - 0.5)) < np.mean(np.abs(over[3000:] - 0.5))   # confidence shrinks
    cal, info = select_calibrator(over, y)
    assert info["chosen"] != "none"
    assert info["crossfit"][info["chosen"]]["log_loss"] < info["crossfit"]["none"]["log_loss"]


def test_calibration_leaves_calibrated_probabilities_alone():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.2, 0.8, 8000)
    y = (rng.uniform(size=8000) < p).astype(int)
    fixed = Calibrator("platt").fit(p[:4000], y[:4000]).transform(p[4000:])
    assert np.max(np.abs(fixed - p[4000:])) < 0.05


def test_confidence_buckets_report_realised_rate():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.85, 0.2, 0.6, 0.55, 0.45])
    b = {r["bucket"]: r for r in confidence_buckets(y, p)}
    assert b["0.80-1.00"]["n"] == 3 and b["0.80-1.00"]["realised"] == 1.0   # 0.9, 0.85, 0.2 (=0.8 away)
    assert sum(r["n"] for r in b.values()) == 6


def test_distribution_checks_detect_well_specified_sigma():
    rng = np.random.default_rng(2)
    pred = rng.normal(0, 5, 20000)
    actual = pred + rng.normal(0, 12, 20000)
    good = distribution_checks(actual, pred, 12.0)
    bad = distribution_checks(actual, pred, 6.0)
    assert abs(good["interval_coverage"]["80%"] - 0.8) < 0.01
    assert bad["interval_coverage"]["80%"] < 0.55 and bad["pit_max_dev"] > good["pit_max_dev"]


def test_paired_bootstrap_sign():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.2, 0.8, 3000)
    y = (rng.uniform(size=3000) < p).astype(int)
    noisy = np.clip(p + rng.normal(0, 0.15, 3000), 0.01, 0.99)
    r = paired_bootstrap(y, p, noisy)
    assert r["brier"]["diff"] < 0 and r["brier"]["ci_high"] < 0 and r["log_loss"]["p_new_better"] > 0.99


def test_select_calibrator_keeps_none_for_calibrated_input():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.25, 0.75, 4000)
    y = (rng.uniform(size=4000) < p).astype(int)
    assert select_calibrator(p, y)[1]["chosen"] == "none"


def test_by_confidence_bucket_matches_walkforward_buckets():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.85, 0.2, 0.6, 0.55, 0.45])
    t = by_confidence_bucket(y, p)
    assert t["n"].sum() == 6 and t.iloc[-1]["hit_rate"] == 1.0


# ---------------------------------------------------------------- pre-game lineup features (fair backtests)

def _lineup_matchups(db):
    from nba_edge.features import load_team_games
    from nba_edge.ml.lineup import add_lineup_features
    from nba_edge.ml.matchups import build_matchups
    tg = load_team_games(db)
    return add_lineup_features(build_matchups(tg)[0], db, tg=tg)


def test_previous_game_lineup_uses_only_the_teams_previous_game(player_db):
    from nba_edge.ml.lineup import TEAM_COLS, previous_game_lineup
    m = _lineup_matchups(player_db)
    pre = previous_game_lineup(m)
    assert list(pre.columns) == list(m.columns) and len(pre) == len(m)
    long = pd.concat([m[["game_id", "game_date", f"{s}_team_id", f"{s}_lineup_missing_value"]].set_axis(
        ["game_id", "game_date", "team_id", "v"], axis=1) for s in ("home", "away")]).sort_values(
        ["team_id", "game_date", "game_id"])
    team = long["team_id"].iloc[100]
    games = long[long["team_id"] == team]
    g_prev, g_now = games.iloc[5], games.iloc[6]
    row = pre[pre["game_id"] == g_now["game_id"]].iloc[0]
    side = "home" if row["home_team_id"] == team else "away"
    assert row[f"{side}_lineup_missing_value"] == pytest.approx(g_prev["v"])
    first = pre[pre["game_id"] == games.iloc[0]["game_id"]].iloc[0]
    assert np.isnan(first[f"{'home' if first['home_team_id'] == team else 'away'}_lineup_missing_value"])
    assert set(TEAM_COLS) <= {c.split("_", 1)[1] for c in pre.columns if c.startswith("home_")}


def test_previous_game_lineup_ignores_the_games_own_absences(player_db):
    """Changing a game's (hindsight) lineup values must not change that game's pre-game values."""
    from nba_edge.ml.lineup import previous_game_lineup
    m = _lineup_matchups(player_db)
    gid = m["game_id"].iloc[len(m) // 2]
    tampered = m.copy()
    tampered.loc[tampered["game_id"] == gid, ["home_lineup_missing_value", "away_lineup_missing_value"]] = 999.0
    a = previous_game_lineup(m).set_index("game_id").loc[gid]
    b = previous_game_lineup(tampered).set_index("game_id").loc[gid]
    pd.testing.assert_series_equal(a, b)


def test_served_frame_switches_only_the_test_season(player_db):
    from nba_edge.ml.lineup import previous_game_lineup
    from nba_edge.ml.walkforward import served_frame
    m = _lineup_matchups(player_db)
    pre = previous_game_lineup(m)
    test = sorted(m["season"].unique())[-1]
    s = served_frame(m, pre, test).set_index("game_id")
    col = "home_lineup_missing_value"
    hind, prev = m.set_index("game_id")[col], pre.set_index("game_id")[col]
    in_test = m.set_index("game_id")["season"] == test
    pd.testing.assert_series_equal(s.loc[in_test[in_test].index, col], prev[in_test], check_names=False)
    pd.testing.assert_series_equal(s.loc[in_test[~in_test].index, col], hind[~in_test], check_names=False)
