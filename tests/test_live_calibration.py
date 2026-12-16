"""Honest confidence from the live record (nba_edge.ml.live_calibration), upgrade Phase 1."""

import json
from datetime import date, timedelta

import numpy as np
import pytest

from nba_edge.db import get_connection
from nba_edge.ml import live_calibration as LC

VERSION = "v_test"


def _add(db_path, gid, day, p, home_won, raw=None, label="lean", version=VERSION):
    hp, ap = (110, 100) if home_won else (100, 110)
    details = json.dumps({"raw_home_win_prob": raw} if raw is not None else {})
    with get_connection(db_path) as conn:
        conn.execute(
            """INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, home_team_id,
               away_team_id, home_team, away_team, home_win_prob, away_win_prob, uncertainty, details_json,
               actual_home_pts, actual_away_pts, settled_at)
               VALUES (?, ?, ?, 'production', ?, 1, 2, 'AAA', 'BBB', ?, ?, ?, ?, ?, ?, ?)""",
            (gid, f"{day}T00:00:00+00:00", version, day, p, 1 - p, label, details, hp, ap, f"{day}T23:00:00+00:00"))


def _overconfident(db_path, n=150, start=date(2026, 11, 1), seed=1):
    """Shown chances far from 50% while the true chance is much closer to it."""
    rng = np.random.default_rng(seed)
    for i in range(n):
        p = float(rng.choice([0.2, 0.3, 0.7, 0.8]))
        true = 0.5 + (p - 0.5) * 0.3
        _add(db_path, f"g{i:04d}", (start + timedelta(days=i // 5)).isoformat(), p, rng.random() < true)


def test_fit_slope_shrinks_an_overconfident_record_and_never_sharpens():
    rng = np.random.default_rng(0)
    p = rng.choice([0.2, 0.8], 2000)
    over = rng.random(2000) < 0.5 + (p - 0.5) * 0.3
    assert LC.fit_slope(p, over) < 0.6
    honest = rng.random(2000) < p
    assert LC.fit_slope(p, honest) == pytest.approx(1.0, abs=0.1)
    under = p >= 0.5                                         # the model was too cautious: still capped at 1
    assert LC.fit_slope(p, under) == 1.0


def test_adjust_keeps_the_pick_and_only_moves_toward_even():
    cal = {"active": True, "slope": 0.5}
    for p in (0.05, 0.3, 0.49, 0.5, 0.51, 0.7, 0.95):
        q = LC.adjust(p, cal)
        assert (q >= 0.5) == (p >= 0.5)
        assert abs(q - 0.5) <= abs(p - 0.5) + 1e-12
    assert LC.adjust(0.8, {"active": False, "slope": 0.5}) == 0.8
    assert LC.adjust(0.8, None) == 0.8


def test_no_adjustment_until_enough_settled_live_picks(db_path):
    _overconfident(db_path, n=LC.MIN_GAMES - 1)
    cal = LC.live_calibration(VERSION, db_path=db_path)
    assert cal["games"] == LC.MIN_GAMES - 1 and not cal["active"] and cal["slope"] == 1.0
    assert "Not adjusted yet" in cal["note"]


def test_calibration_uses_only_earlier_games_of_the_same_version(db_path):
    _overconfident(db_path, n=150)
    _add(db_path, "other", "2026-11-02", 0.9, False, version="v_other")
    cal = LC.live_calibration(VERSION, db_path=db_path)
    assert cal["active"] and cal["games"] == 150 and cal["slope"] < 0.8
    cut = LC.live_calibration(VERSION, before="2026-11-21", db_path=db_path)   # 20 days x 5 games
    assert cut["games"] == 100 and cut["through"] == "2026-11-20"
    assert LC.live_calibration(VERSION, before="2026-11-01", db_path=db_path)["games"] == 0


def test_a_passed_in_record_is_cut_at_the_date_too(db_path):
    _overconfident(db_path, n=150)
    rec = LC.load_live_record(VERSION, db_path=db_path)
    cut = LC.live_calibration(VERSION, before="2026-11-21", record=rec)
    assert cut["games"] == 100 and cut["through"] == "2026-11-20"
    assert LC.live_calibration(VERSION, before="2026-11-10", record=rec)["games"] == 45


def test_fit_reads_the_raw_chance_when_the_row_holds_an_adjusted_one(db_path):
    _add(db_path, "a", "2026-11-01", 0.62, True, raw=0.75)
    _add(db_path, "b", "2026-11-01", 0.70, True)
    rec = LC.load_live_record(VERSION, db_path=db_path).set_index("game_id")
    assert rec.loc["a", "p_raw"] == pytest.approx(0.75) and rec.loc["b", "p_raw"] == pytest.approx(0.70)


def test_live_band_and_label_rates(db_path):
    for i in range(20):
        _add(db_path, f"h{i}", "2026-11-05", 0.72, i < 12, label="moderate")
    rec = LC.load_live_record(VERSION, db_path=db_path)
    band = LC.live_band(0.70, rec)
    assert band["source"] == "live" and band["games"] == 20 and band["correct"] == 12
    assert band["ci_low"] < 0.6 < band["ci_high"]
    assert LC.live_band(0.95, rec) is None                     # nothing at that confidence
    rates = LC.label_hit_rates(VERSION, db_path)
    assert rates["moderate"]["games"] == 20 and rates["moderate"]["rate"] == pytest.approx(0.6)
    assert LC.label_chip_text("moderate", rates) == "moderate · 60% live (20)"
    assert LC.label_chip_text("strong", rates) == "strong"


def test_predict_reliability_prefers_the_live_record():
    import pandas as pd

    from nba_edge.ml import predict
    rec = pd.DataFrame({"game_id": [f"g{i}" for i in range(20)], "game_date": ["2026-11-05"] * 20,
                        "p_raw": [0.7] * 20, "home_win": [1] * 14 + [0] * 6, "uncertainty": ["lean"] * 20})
    rel = predict._reliability({"version": "none", "split": {}}, 0.7, rec)
    assert rel["source"] == "live" and rel["accuracy"] == pytest.approx(0.7)
    s = predict._apply_live({"home_win_prob": 0.8, "away_win_prob": 0.2, "confidence": 0.8},
                            {"active": True, "slope": 0.5})
    assert 0.5 < s["home_win_prob"] < 0.8 and s["away_win_prob"] == pytest.approx(1 - s["home_win_prob"])
    assert s["confidence"] == pytest.approx(s["home_win_prob"])


def test_accumulator_nba_legs_use_the_adjusted_chance(db_path, monkeypatch):
    from datetime import UTC, datetime

    from nba_edge import accumulator as A
    A._CAL.clear()
    _overconfident(db_path, n=150)
    now = datetime(2026, 12, 20, 12, tzinfo=UTC)
    with get_connection(db_path) as conn:
        for gid, p, details in (("up_old", 0.8, "{}"), ("up_new", 0.64, json.dumps({"raw_home_win_prob": 0.8}))):
            conn.execute(
                """INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
                   home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, details_json)
                   VALUES (?, ?, ?, 'production', '2026-12-21', '2026-12-21T00:30:00Z', 1, 2, 'BOS', 'NYK', ?, ?, ?)""",
                (gid, now.isoformat(), VERSION, p, 1 - p, details))
    legs = A._nba_picks(now, now + timedelta(days=2), db_path).set_index("key")
    old = legs.loc["nba:up_old:pick"]
    assert old["side"] == "home" and 0.5 < old["prob"] < 0.8          # adjusted for the live record
    assert legs.loc["nba:up_new:pick", "prob"] == pytest.approx(0.64)    # already adjusted when saved: kept
    assert not legs["beats_market"].any()                                # no prices stored: never a value leg
    assert A._passes_price_rule(0.05) and not A._passes_price_rule(0.01) and not A._passes_price_rule(0.2)
    assert not A._passes_price_rule(float("nan"))
    assert A.beats(np.bool_(True)) and not A.beats(float("nan")) and not A.beats(None)


def test_pregame_recheck_compares_on_the_same_scale():
    import pandas as pd

    from nba_edge.pregame import _same_scale
    cal = {"active": True, "slope": 0.5}
    df = pd.DataFrame([
        {"orig_home_win_prob": 0.8, "orig_details": "{}", "home_win_prob": LC.adjust(0.8, cal),
         "details_json": json.dumps({"live_calibration": cal})},
        {"orig_home_win_prob": 0.62, "orig_details": json.dumps({"raw_home_win_prob": 0.75}),
         "home_win_prob": 0.62, "details_json": json.dumps({"live_calibration": cal})},
        {"orig_home_win_prob": 0.7, "orig_details": "{}", "home_win_prob": 0.7, "details_json": "{}"}])
    out = _same_scale(df)
    assert out.loc[0, "orig_home_win_prob"] == pytest.approx(out.loc[0, "home_win_prob"])   # no false move
    assert out.loc[1, "orig_home_win_prob"] == 0.62 and out.loc[2, "orig_home_win_prob"] == 0.7
