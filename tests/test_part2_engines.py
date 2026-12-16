"""Part 2 of the engine review: calibration methods, ensemble weight guards, sport-specific score models,
champion/challenger decisions, uncertainty from missing inputs, and reproducibility."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from nba_edge import score_engine as SE
from nba_edge import uncertainty as U
from nba_edge.ml import champion_gate as G
from nba_edge.ml import live_calibration as LC
from nba_edge.ml.config import TrainingConfig
from nba_edge.ml.ensemble import ROBUST_MAX_WEIGHT, robust_weights
from nba_edge.ml.reliability import confidence_table, ece, reliability_table


def _record(n=240, slope=1.8, seed=0, start="2026-10-01"):
    """An overconfident model: stated chance sigmoid(slope * true logit)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 0.8, n)
    p_true = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p_true).astype(int)
    p_raw = 1 / (1 + np.exp(-slope * z))
    days = pd.date_range(start, periods=n // 4 + 1, freq="D").repeat(4)[:n]
    return pd.DataFrame({"game_id": [f"g{i}" for i in range(n)], "game_date": days.strftime("%Y-%m-%d"),
                         "p_raw": p_raw, "home_win": y})


# ------------------------------------------------------------------ probability validity / calibration

def test_every_calibration_method_returns_valid_probabilities():
    rec = _record()
    for m in LC.METHODS:
        wf = LC.walk_forward(rec, m, 60)
        p = wf["p_cal"].dropna().to_numpy()
        assert len(p) > 0 and np.all((p > 0) & (p < 1)), m


def test_platt_is_bounded_and_shrinks_an_overconfident_record():
    rec = _record(600)
    a, b = LC.fit_platt(rec["p_raw"], rec["home_win"], LC.RIDGE)
    assert 0.25 <= a < 1.0 and abs(b) <= LC.MAX_INTERCEPT


def test_slope_adjustment_never_flips_the_pick():
    cal = {"active": True, "slope": 0.6, "intercept": 0.0}
    for p in (0.05, 0.3, 0.49, 0.51, 0.7, 0.95):
        q = LC.adjust(p, cal)
        assert (q >= 0.5) == (p >= 0.5) and abs(q - 0.5) <= abs(p - 0.5)


def test_live_calibration_method_none_is_inactive_and_raw_is_kept(db_path):
    cal = LC.live_calibration("vX", before="2026-12-01", record=_record(), method="none")
    assert cal["active"] is False and LC.adjust(0.7, cal) == pytest.approx(0.7)


def test_compare_methods_scores_identical_games_and_reports_calibration():
    comp = LC.compare_methods(_record(320), min_games=60)
    assert comp["games"] > 0 and set(comp["methods"]) == set(LC.METHODS)
    for m, row in comp["methods"].items():
        assert row["n"] == comp["games"] and 0 <= row["ece"] <= 1
        assert ("vs_current" in row) == (m != LC.METHOD)
    # an overconfident record: any adjustment beats doing nothing on calibration error
    assert comp["methods"][LC.METHOD]["ece"] < comp["methods"]["none"]["ece"]


def test_choose_method_needs_enough_games_and_a_clear_log_loss_win():
    few = {"current": "slope", "games": 40, "methods": {}}
    assert LC.choose_method(few)["switch"] is False
    tie = {"current": "slope", "games": 200, "methods": {"platt": {"log_loss": 0.67, "vs_current": {
        "log_loss": {"diff": -0.001, "p_new_better": 0.7}, "brier": {"diff": -0.001}}}}}
    assert LC.choose_method(tie)["method"] == "slope" and LC.choose_method(tie)["switch"] is False
    clear = {"current": "slope", "games": 200, "methods": {"platt": {"log_loss": 0.65, "vs_current": {
        "log_loss": {"diff": -0.02, "p_new_better": 0.99}, "brier": {"diff": -0.004}}}}}
    out = LC.choose_method(clear)
    assert out["method"] == "platt" and out["switch"] is True


def test_reliability_tables_and_ece():
    y = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.8, 0.7, 0.3, 0.2, 0.6, 0.4])
    t = reliability_table(y, p, bins=5)
    assert t["count"].sum() == len(y) and t["mean_predicted"].between(0, 1).all()
    assert ece(y, np.full(8, 0.5)) == pytest.approx(0.0)
    c = confidence_table(y, p)
    assert {"games", "won"} <= set(c.columns) or len(c) > 0


# ------------------------------------------------------------------ leakage prevention

def test_walk_forward_uses_only_earlier_dates():
    rec = _record(200)
    wf = LC.walk_forward(rec, LC.METHOD, 60)
    first_day = wf.loc[wf["p_cal"].notna(), "game_date"].min()
    # the first adjusted day must have at least 60 games strictly before it
    assert (rec["game_date"] < first_day).sum() >= 60
    # changing the results of a day (and every later day) never changes the adjustment of that day
    day = sorted(rec["game_date"].unique())[30]
    tampered = rec.copy()
    tampered.loc[tampered["game_date"] >= day, "home_win"] = 1 - tampered.loc[tampered["game_date"] >= day, "home_win"]
    a = LC.walk_forward(rec, LC.METHOD, 60)
    b = LC.walk_forward(tampered, LC.METHOD, 60)
    k = rec["game_date"] == day
    assert np.allclose(a.loc[k, "p_cal"].fillna(-1), b.loc[k, "p_cal"].fillna(-1))


def test_live_calibration_ignores_games_on_or_after_the_date():
    rec = _record(300)
    cut = sorted(rec["game_date"].unique())[50]
    a = LC.live_calibration("vX", before=cut, record=rec)
    b = LC.live_calibration("vX", before=cut, record=rec[rec["game_date"] < cut])
    assert a == b


def test_points_ratings_fit_only_on_earlier_games():
    rows = []
    for i in range(160):
        d = pd.Timestamp("2026-10-01") + pd.Timedelta(days=i // 4)
        rows.append({"game_id": f"g{i}", "game_date": d, "home_id": i % 6, "away_id": (i + 1) % 6,
                     "home_pts": 110 + (i % 7), "away_pts": 105 + (i % 5)})
    g = pd.DataFrame(rows)
    day = pd.Timestamp("2026-11-01")
    f1 = SE.points_fit_as_of(g, day)
    later = g.copy()
    later.loc[later["game_date"] >= day, "home_pts"] = 200
    SE._FIT_CACHE.clear()
    f2 = SE.points_fit_as_of(later, day)
    assert f1.predict(0, 1) == pytest.approx(f2.predict(0, 1))


# ------------------------------------------------------------------ ensemble weighting

def _preds(n, seed=1):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    good = 1 / (1 + np.exp(-z))
    noisy = 1 / (1 + np.exp(-(z + rng.normal(0, 0.12, n))))
    awful = rng.uniform(0.05, 0.95, n)
    return {"good": good, "noisy": noisy, "awful": awful}, y


def _rw(preds: dict, y):
    names = list(preds)
    w, rep = robust_weights(np.column_stack([preds[n] for n in names]), y, names)
    return dict(zip(names, map(float, w))), rep


def test_weak_model_gets_no_weight_and_weights_sum_to_one():
    preds, y = _preds(2000)
    w, rep = _rw(preds, y)
    assert w["awful"] == 0.0 and "awful" in rep["dropped_as_weak"]
    assert sum(w.values()) == pytest.approx(1.0) and all(v >= 0 for v in w.values())
    assert max(w.values()) <= ROBUST_MAX_WEIGHT + 1e-9


def test_small_samples_get_equal_weights():
    preds, y = _preds(150)
    preds.pop("awful")
    w, rep = _rw(preds, y)
    assert rep["method"] == "equal" and w["good"] == pytest.approx(w["noisy"])


def test_a_lone_survivor_takes_all_the_weight_rather_than_sharing_with_weak_models():
    preds, y = _preds(2000)
    preds["noisy"] = 1 / (1 + np.exp(-(np.log(preds["good"] / (1 - preds["good"])) * 0.2)))
    w, rep = _rw(preds, y)
    assert w["good"] == 1.0 and rep["method"] == "single"


def test_weight_cap_holds_even_when_one_model_dominates():
    preds, y = _preds(3000, seed=4)
    preds["noisy2"] = np.clip(preds["noisy"] + 0.02, 0.01, 0.99)
    w, _ = _rw(preds, y)
    assert max(w.values()) <= ROBUST_MAX_WEIGHT + 1e-9


# ------------------------------------------------------------------ score predictions

def test_nba_blend_keeps_scores_consistent_and_probabilities_valid():
    out = SE.nba_blend(115, 108, 111, 110, margin_line=3.5, total_line=225.5)
    assert out["pred_home_pts"] == pytest.approx(113) and out["pred_away_pts"] == pytest.approx(109)
    assert out["pred_margin"] == pytest.approx(4) and out["pred_total"] == pytest.approx(222)
    for k in ("margin", "total", "home", "away"):
        lo, hi = out["intervals"][k]
        assert lo < hi
    assert 0.5 < out["home_win_prob_from_margin"] < 1
    assert 0 < out["p_margin_above_line"]["prob"] < 1 and out["p_total_over_line"]["prob"] < 0.5
    wide = SE.nba_blend(115, 108, 111, 110, widen={"total": 1.2})
    assert wide["sd_total"] == pytest.approx(1.2 * SE.SD_TOTAL) and wide["sd_margin"] == pytest.approx(SE.SD_MARGIN)
    with pytest.raises(ValueError):
        SE.nba_blend(1, 1, 1, 1, weight=1.5)


def test_nba_score_mode_is_champion_by_default(monkeypatch):
    monkeypatch.delenv(SE.NBA_SCORES_ENV, raising=False)
    assert SE.nba_score_mode() == "champion"
    monkeypatch.setenv(SE.NBA_SCORES_ENV, "blend")
    assert SE.nba_score_mode() == "blend"
    monkeypatch.setenv(SE.NBA_SCORES_ENV, "anything else")
    assert SE.nba_score_mode() == "champion"


def test_football_rates_mix_home_current_and_away_dixon_coles():
    assert SE.football_goal_rates(1.5, 1.2, 1.4, 0.9) == (1.5, 0.9)
    assert SE.football_goal_rates(1.5, 1.2, None, None) == (1.5, 1.2)     # Dixon-Coles missing: current model
    assert SE.football_goal_rates(0.0, -1.0, None, None) == (0.05, 0.05)


def test_football_summary_is_a_proper_distribution():
    s = SE.football_summary(1.6, 1.1, rho=-0.05)
    assert s["home_win"] + s["draw"] + s["away_win"] == pytest.approx(1.0)
    assert sum(s["goal_difference"].values()) == pytest.approx(1.0)
    assert s["exp_total_goals"] == pytest.approx(s["exp_home_goals"] + s["exp_away_goals"])
    assert s["over"]["0.5"] > s["over"]["2.5"] > s["over"]["4.5"]
    assert s["home_win"] > s["away_win"] and 0 < s["btts_yes"] < 1
    assert s["likely_scores"][0]["prob"] >= s["likely_scores"][-1]["prob"]


def test_football_mode_is_current_by_default(monkeypatch):
    monkeypatch.delenv(SE.FOOTBALL_RATES_ENV, raising=False)
    assert SE.football_rates_mode() == "current"
    monkeypatch.setenv(SE.FOOTBALL_RATES_ENV, "mixed")
    assert SE.football_rates_mode() == "mixed"


def test_points_frame_from_team_games_pairs_home_and_away():
    tg = pd.DataFrame({"game_id": ["a", "a", "b"], "team_id": [1, 2, 3], "game_date": ["2026-10-01"] * 3,
                       "is_home": [1, 0, 1], "pts": [110, 100, 99]})
    f = SE.points_frame_from_team_games(tg)
    assert len(f) == 1 and f.iloc[0][["home_id", "away_id", "home_pts", "away_pts"]].tolist() == [1, 2, 110, 100]
    assert SE.points_frame_from_team_games(pd.DataFrame()).empty


# ------------------------------------------------------------------ model promotion

def _paired(n, better=True, seed=3, start="2026-10-01"):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 0.9, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    sharp = 1 / (1 + np.exp(-z))
    blunt = 1 / (1 + np.exp(-0.3 * z))
    days = pd.date_range(start, periods=n, freq="D")[:n] if n < 400 else pd.date_range(start, periods=n, freq="6h")
    return pd.DataFrame({"home_win": y, "game_date": days.strftime("%Y-%m-%d"), "champion": "v004",
                         "p_champion": blunt if better else sharp, "p_challenger": sharp if better else blunt})


def test_gate_requires_a_minimum_sample():
    res = G.evaluate(_paired(120))
    assert res["decision"] == "too_few_games" and res["passed"] is False


def test_gate_passes_a_clearly_better_challenger_and_rejects_a_worse_one():
    assert G.evaluate(_paired(600))["decision"] == "passed"
    res = G.evaluate(_paired(600, better=False))
    assert res["decision"] == "rejected" and any(r.startswith("failed: log loss") for r in res["reasons"])


def test_gate_never_promotes_on_accuracy_alone():
    d = _paired(600, better=False)
    # challenger picks the same side but is far overconfident: accuracy identical or higher, log loss worse
    d["p_challenger"] = np.where(d["p_champion"] >= 0.5, 0.97, 0.03)
    res = G.evaluate(d)
    assert res["passed"] is False


def test_decisions_are_recorded_and_promotion_refuses_without_a_passed_review(db_path):
    activated = []
    out = G.promote("v009", "looks good", db_path=db_path, activate=activated.append)
    assert out["promoted"] is False and activated == []
    rid = G.record_decision(G.evaluate(_paired(120)), "v004", "v009", db_path=db_path)
    assert G.promote("v009", "try again", db_path=db_path, activate=activated.append)["promoted"] is False
    G.record_decision(G.evaluate(_paired(600)), "v004", "v009", db_path=db_path)
    ok = G.promote("v009", "passed the gate", db_path=db_path, activate=activated.append)
    assert ok["promoted"] is True and activated == ["v009"]
    hist = G.decisions(db_path, "v009")
    assert list(hist["decision"]) == ["promotion_refused", "too_few_games", "promotion_refused", "passed", "promoted"]
    assert rid in hist["decision_id"].tolist()
    assert json.loads(hist.iloc[-1]["reasons_json"]) == ["passed the gate"]
    with pytest.raises(ValueError):
        G.promote("v009", "  ", db_path=db_path, activate=activated.append)


def test_forced_promotion_records_its_reason(db_path):
    activated = []
    out = G.promote("v010", "owner decision", force_reason="manual override for a test", db_path=db_path,
                    activate=activated.append)
    assert out["promoted"] and any("forced" in r for r in out["reasons"]) and activated == ["v010"]


def test_decisions_are_append_only(db_path):
    from nba_edge.db import get_connection
    G.record_decision(G.evaluate(_paired(120)), "v004", "v011", db_path=db_path)
    with pytest.raises(Exception):
        with get_connection(db_path) as conn:
            conn.execute("UPDATE model_decisions SET decision = 'passed'")
    with pytest.raises(Exception):
        with get_connection(db_path) as conn:
            conn.execute("DELETE FROM model_decisions")


# ------------------------------------------------------------------ missing data / uncertainty

def test_complete_inputs_are_good_quality_and_not_widened():
    a = U.assess("2026-12-20", "2026-12-19", lineup_complete=True, injury_stale=False, games_played=(20, 22),
                 calibration_active=True)
    assert a["info_quality"] == "good" and set(a["widen"].values()) == {1.0}


def test_missing_and_stale_inputs_widen_ranges_and_lower_quality():
    a = U.assess("2026-12-20", "2026-12-10", lineup_complete=False, injury_stale=False, games_played=(2, 30))
    assert a["info_quality"] == "poor"
    assert a["widen"]["total"] > a["widen"]["margin"] > 1.0
    assert all(v <= U.MAX_WIDEN for v in a["widen"].values())
    assert a["widen_sources"]["stale_results"]["source"].startswith("assumption")
    iv = U.widen_intervals({"total": (200, 240)}, a["widen"])
    assert iv["total"][0] < 200 and iv["total"][1] > 240 and np.mean(iv["total"]) == pytest.approx(220)


def test_unknown_inputs_are_reported_not_assumed_fine():
    a = U.assess("2026-12-20", None, lineup_complete=None, games_played=(None, 10))
    keys = {i["key"] for i in a["issues"]}
    assert {"results_unknown", "lineup_unknown", "games_played_unknown"} <= keys


def test_poor_information_lowers_the_label_never_raises_it():
    levels = ("toss-up", "lean", "moderate", "strong")
    assert U.adjust_confidence("strong", levels, "poor")[0] == "moderate"
    assert U.adjust_confidence("toss-up", levels, "poor")[0] == "toss-up"
    assert U.adjust_confidence("lean", levels, "good") == ("lean", [])


def test_report_separates_confidence_agreement_and_reliability():
    a = U.assess("2026-12-20", "2026-12-19", lineup_complete=True, games_played=(20, 20))
    rel = {"games": 40, "accuracy": 0.58, "ci_low": 0.43, "ci_high": 0.72, "source": "live", "label": "live"}
    r = U.report(0.72, {"a": 0.7, "b": 0.74, "c": 0.45}, 0.12, rel, a)
    assert r["stated_confidence"] == pytest.approx(0.72)
    assert r["model_agreement"]["agreeing"] == 2 and r["model_agreement"]["total"] == 3
    assert r["measured_reliability"]["gap_vs_stated"] == pytest.approx(0.58 - 0.72)
    assert "not a promise" in r["note"]


def test_prediction_carries_uncertainty_and_side_by_side_scores(player_db, fast_cfg, monkeypatch):
    from nba_edge.features import load_team_games
    from nba_edge.ml.predict import predict_matchup
    from nba_edge.ml.training import train_models, train_production
    monkeypatch.delenv(SE.NBA_SCORES_ENV, raising=False)
    cfg = replace(fast_cfg, lineup_features=True)
    train_models(player_db, cfg)
    train_production(player_db, cfg)
    tg = load_team_games(player_db)
    ids = tg.drop_duplicates("team_id").set_index("team_abbreviation")["team_id"]
    last = pd.to_datetime(tg["game_date"]).max()
    p = predict_matchup(int(ids["TAA"]), int(ids["TBB"]), str((last + pd.Timedelta(days=30)).date()), db_path=player_db)
    assert p["score_source"] == "champion"
    assert p["champion_scores"]["pred_home_pts"] == pytest.approx(p["pred_home_pts"])
    assert p["uncertainty"]["info_quality"] == "poor"              # newest result is 30 days old
    for k, (lo, hi) in p["intervals"].items():
        rlo, rhi = p["intervals_raw"][k]
        assert lo <= rlo and hi >= rhi
    sc = p["score_challenger"]
    assert sc is None or "error" in sc or sc["pred_total"] == pytest.approx(sc["pred_home_pts"] + sc["pred_away_pts"])
    assert "not a promise" in p["uncertainty_report"]["note"]
    monkeypatch.setenv(SE.NBA_SCORES_ENV, "blend")
    q = predict_matchup(int(ids["TAA"]), int(ids["TBB"]), str((last + pd.Timedelta(days=30)).date()), db_path=player_db)
    if sc and "pred_home_pts" in sc:
        assert q["score_source"] == "blend" and q["pred_home_pts"] == pytest.approx(sc["pred_home_pts"])
    assert q["home_win_prob"] == pytest.approx(p["home_win_prob"])   # scores never move the win chance


# ------------------------------------------------------------------ historical reproducibility

def test_old_model_configs_keep_the_original_weight_method():
    old = TrainingConfig().to_dict() if hasattr(TrainingConfig(), "to_dict") else None
    if old is None:
        from dataclasses import asdict
        old = asdict(TrainingConfig())
    old.pop("weight_method", None)
    assert TrainingConfig.from_dict(old).weight_method == "optimal"


def test_review_outputs_are_deterministic():
    rec = _record(260, seed=9)
    a = LC.compare_methods(rec, min_games=60)
    b = LC.compare_methods(rec.copy(), min_games=60)
    assert json.dumps(a, sort_keys=True, default=float) == json.dumps(b, sort_keys=True, default=float)
    preds, y = _preds(800, seed=5)
    assert _rw(preds, y) == _rw(preds, y)
    assert G.evaluate(_paired(600)) == G.evaluate(_paired(600))


def test_football_mixed_rates_are_off_by_default_and_recorded_under_their_own_version(db_path, monkeypatch):
    from datetime import UTC, datetime

    from nba_edge.db import read_sql
    from nba_edge.leagues import daily, store
    from tests.test_soccer_league import _row
    rows = []
    for i in range(60):   # league games: S beats W 3-0 every time
        d = (datetime(2026, 8, 1, tzinfo=UTC) + pd.Timedelta(days=i)).date().isoformat()
        rows.append(_row(f"L{i}", 0, 0, 3, 0, "final") | {"game_id": f"L{i}", "game_date": d,
                    "tipoff_utc": d + "T15:00Z", "home_id": "S", "away_id": "W", "home_abbr": "S", "away_abbr": "W"})
    store.upsert_games(rows, db_path)
    cup = _row("C1", 0, 0) | {"league": "ucl", "game_id": "C1", "game_date": "2026-12-09",
                              "tipoff_utc": "2026-12-09T20:00Z", "home_id": "S", "away_id": "W",
                              "home_abbr": "S", "away_abbr": "W"}
    store.upsert_games([cup], db_path)
    now = datetime(2026, 12, 9, 6, 0, tzinfo=UTC)
    monkeypatch.delenv(SE.FOOTBALL_RATES_ENV, raising=False)
    assert daily.predict("ucl", db_path, now) == 1
    monkeypatch.setenv(SE.FOOTBALL_RATES_ENV, "mixed")
    assert daily.predict("ucl", db_path, now) == 1
    p = read_sql("SELECT model_version, home_win_prob, draw_prob, pred_home_pts, pred_away_pts FROM league_predictions "
                 "WHERE league='ucl' ORDER BY prediction_id", path=db_path)
    assert list(p["model_version"]) == ["ucl-pooled-v2", "ucl-pooled-v2" + SE.MIXED_VERSION_SUFFIX]
    assert p.loc[1, "pred_home_pts"] == pytest.approx(p.loc[0, "pred_home_pts"])   # home side: current model
    assert p.loc[1, "home_win_prob"] > 0.7 and 0 < p.loc[1, "draw_prob"] < 1
    assert daily.predict("ucl", db_path, now) == 0                                 # once per game and version
