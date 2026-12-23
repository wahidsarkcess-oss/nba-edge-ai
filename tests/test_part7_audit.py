"""Part 7 post-upgrade audit: regression tests for gaps the existing suite did not cover.

Each test pins behaviour that the upgrade (parts 1-6) must keep, or a bad-data case found during the audit:
missing data, stale data, duplicate fixtures, a failed external source, conflicting results, void legs,
saved-accumulator safety, champion selection and historical reproducibility (no look-ahead).
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge import acc_eval as E
from nba_edge import acc_quality as Q
from nba_edge.cloud import storage
from nba_edge.leagues import draw_calibration as DC
from nba_edge.leagues import store
from nba_edge.markets import moneyline_rule as ML
from nba_edge.ml import champion_gate as G
from nba_edge.ml import live_calibration as LC
from nba_edge.ui import terminal_view as V

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- thresholds the upgrade must not have moved

def test_existing_accumulator_and_pick_thresholds_are_unchanged(monkeypatch):
    for var in ("NBA_EDGE_ML_MIN_VALUE", "NBA_EDGE_ML_MAX_VALUE", "NBA_EDGE_ACC_PREDICTION_MAX_AGE_HOURS",
                "NBA_EDGE_ACC_ODDS_MAX_AGE_HOURS", "NBA_EDGE_ACC_KICKOFF_MOVED_MINUTES"):
        monkeypatch.delenv(var, raising=False)
    page = (ROOT / "app_pages" / "accumulator.py").read_text(encoding="utf-8")
    # builder defaults: a month ahead (5 days until December 23 2026), minimum leg probability 0.70 (range 0.50-0.99)
    assert re.search(r'select_slider\("Days ahead", options=V\.DAYS, value=V\.POOL_DAYS', page) and V.POOL_DAYS == 30
    assert re.search(r'slider\("Minimum leg probability", 0\.50, 0\.99, 0\.70, 0\.01', page)
    assert (ML.min_value(), ML.max_value(), ML.MIN_BOOKS) == (0.02, 0.10, 3)
    assert (Q.prediction_max_age_hours(), Q.odds_max_age_hours(), Q.kickoff_moved_minutes()) == (48.0, 6.0, 15.0)
    assert (LC.MIN_GAMES, LC.METHOD, DC.MIN_GAMES) == (100, "slope", 100)
    assert G.GateCriteria().min_games == 200 and G.GateCriteria().min_prob_better == 0.95


def test_price_rule_band_edges():
    assert not A._passes_price_rule(0.0199) and A._passes_price_rule(0.02)
    assert A._passes_price_rule(0.10) and not A._passes_price_rule(0.1001)     # above 10 %: a stale quote
    assert not A._passes_price_rule(float("nan")) and not A._passes_price_rule(None)


# ---------------------------------------------------------------- void legs and mixed NBA + football slips

def _game(league, gid, status, hs=None, as_=None):
    return {"league": league, "game_id": gid, "season": 2027, "game_date": "2026-12-05",
            "tipoff_utc": "2026-12-05T15:00Z", "home_id": "H", "home_name": "Home FC", "home_abbr": "HOM",
            "away_id": "A", "away_name": "Away FC", "away_abbr": "AWY", "neutral": 0, "status": status,
            "home_score": hs, "away_score": as_}


def _nba_fixture(db, gid, status, hs=None, as_=None):
    with sqlite3.connect(db) as con:
        con.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, home_team,"
                    " away_team, status, home_score, away_score, source, updated_at) VALUES (?, '2026-27', "
                    "'2026-12-05', '2026-12-05T23:00Z', 1, 2, 'BOS', 'NYK', ?, ?, ?, 't', 'now')", (gid, status, hs, as_))


def _leg(key, side, prob=0.8, price=None):
    league, gid, _ = key.split(":", 2)
    return {"key": key, "match_key": f"{league}:{gid}", "sport": "x", "competition": "x", "match": key,
            "t": "2026-12-05T15:00:00+00:00", "market": side, "side": side, "prob": prob, "price": price}


def _grade(db, *legs):
    return A.grade([{"id": "s", "name": "s", "price": 2.0, "legs": list(legs)}], db)[0]


def test_postponed_nba_leg_is_void_and_mixed_slip_still_wins(db_path):
    store.upsert_games([_game("epl", "1", "final", 2, 0)], db_path)
    _nba_fixture(db_path, "0022600900", "postponed")
    g = _grade(db_path, _leg("nba:0022600900:pick", "home"), _leg("epl:1:home", "home"))
    assert [x["status"] for x in g["legs"]] == ["void", "won"] and g["status"] == "won" and g["legs_won"] == 1
    # a won slip with a void leg gets no profit: bookmakers' void rules are not verified
    assert E.slip_profit("won", 2.0, g["legs"]) is None
    assert E.slip_profit("won", 2.0, [{"status": "won"}]) == pytest.approx(1.0)


def test_every_leg_void_makes_the_slip_void_and_a_lost_leg_still_loses(db_path):
    store.upsert_games([_game("ucl", "4", "final_et", 1, 1), _game("epl", "5", "cancelled"),
                        _game("epl", "6", "final", 0, 1)], db_path)
    assert _grade(db_path, _leg("ucl:4:home", "home"), _leg("epl:5:home", "home"))["status"] == "void"
    lost = _grade(db_path, _leg("ucl:4:home", "home"), _leg("epl:6:home", "home"))
    assert lost["status"] == "lost" and E.slip_profit("lost", 3.0, lost["legs"]) == -1.0


def test_missing_scores_and_unknown_games_stay_pending(db_path):
    _nba_fixture(db_path, "0022600901", "final", None, None)          # official final, scores not in yet
    store.upsert_games([_game("epl", "7", "final", None, None)], db_path)
    g = _grade(db_path, _leg("nba:0022600901:pick", "home"), _leg("epl:7:home", "home"),
               _leg("epl:404:home", "home"))                           # never collected
    assert [x["status"] for x in g["legs"]] == ["pending", "pending", "pending"] and g["status"] == "pending"


# ---------------------------------------------------------------- saved accumulator persistence

def test_a_failed_read_never_overwrites_saved_accumulators(monkeypatch):
    writes = []

    def broken_read(name, token=None):
        raise storage.StorageError("network error: ConnectionError")

    monkeypatch.setattr(storage, "read_json", broken_read)
    monkeypatch.setattr(storage, "write_json", lambda name, obj, token=None: writes.append(obj))
    monkeypatch.setenv("NBA_EDGE_STORAGE_WRITE_TOKEN", "w")
    legs = pd.DataFrame([{**_leg("epl:1:home", "home", 0.8, 1.5), "t": pd.Timestamp("2026-12-05T15:00Z")}])
    with pytest.raises(storage.StorageError):
        A.save_slip("x", legs)
    with pytest.raises(storage.StorageError):
        A.delete_slip("abc")
    assert writes == []


def test_saved_accumulators_survive_a_json_round_trip_unchanged(monkeypatch):
    box = {}
    monkeypatch.setattr(storage, "read_json", lambda name, token=None: box.get(name))
    monkeypatch.setattr(storage, "write_json",
                        lambda name, obj, token=None: box.__setitem__(name, __import__("json").loads(
                            __import__("json").dumps(obj, default=str))))
    monkeypatch.setenv("NBA_EDGE_STORAGE_WRITE_TOKEN", "w")
    legs = pd.DataFrame([{**_leg("epl:1:home", "home", 0.8, 1.5), "t": pd.Timestamp("2026-12-05T15:00Z")},
                         {**_leg("nba:0022600902:pick", "away", 0.66, None), "t": pd.Timestamp("2026-12-06T00:00Z")}])
    s = A.save_slip("Round trip", legs)
    back = A.load_slips()
    assert len(back) == 1 and back[0]["id"] == s["id"] and back[0]["legs"] == s["legs"]
    assert back[0]["legs"][1]["price"] is None and back[0]["prob"] == pytest.approx(0.8 * 0.66)


# ---------------------------------------------------------------- failed external data sources

def test_a_failing_price_feed_leaves_nba_legs_as_leans(monkeypatch, db_path):
    from nba_edge.cloud import notify

    def down(*a, **k):
        raise ConnectionError("odds feed down")

    monkeypatch.setattr(notify, "moneyline_edges", down)
    p = pd.DataFrame([{"prediction_id": 1, "game_id": "0022600903"}])
    assert A._nba_fair(p, db_path) == {}


def test_a_failing_calibration_read_falls_back_to_the_stored_chance(monkeypatch, db_path):
    def boom(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(A, "_cal_cache", boom)
    row = {"home_win_prob": 0.71, "details_json": "{}", "model_version": "v", "game_date": "2026-12-05"}
    assert A._nba_shown_prob(row, db_path) == pytest.approx(0.71)


def test_unreadable_details_json_does_not_break_the_shown_chance(monkeypatch, db_path):
    monkeypatch.setattr(A, "_cal_cache", lambda *a, **k: {"active": True, "slope": 0.5})
    row = {"home_win_prob": 0.8, "details_json": "{not json", "model_version": "v", "game_date": "2026-12-05"}
    q = A._nba_shown_prob(row, db_path)
    assert 0.5 < q < 0.8          # adjusted toward 50 %, same side


# ---------------------------------------------------------------- stale data

def test_stale_and_missing_timestamps_never_pass(monkeypatch):
    for var in ("NBA_EDGE_ACC_PREDICTION_MAX_AGE_HOURS", "NBA_EDGE_ACC_ODDS_MAX_AGE_HOURS"):
        monkeypatch.delenv(var, raising=False)
    now = pd.Timestamp("2026-12-17T12:00Z")
    leg = {"sport": "NBA", "price": 1.8, "key": "nba:1:pick", "side": "home"}
    f = {"prediction_found": True, "prediction_at": "2026-12-15T11:59Z", "odds_at": "2026-12-17T05:59Z"}
    assert Q.prediction_freshness_check(leg, f, now)[0] == Q.WARN       # 48 h + 1 min
    assert Q.odds_freshness_check(leg, f, now)[0] == Q.WARN             # 6 h + 1 min
    f = {"prediction_found": True, "prediction_at": None, "odds_at": "garbage"}
    assert Q.prediction_freshness_check(leg, f, now)[0] == Q.UNKNOWN
    assert Q.odds_freshness_check(leg, f, now)[0] == Q.UNKNOWN
    assert Q.prediction_freshness_check(leg, {"prediction_found": False}, now)[0] == Q.FAIL


# ---------------------------------------------------------------- duplicate fixtures and conflicting results

def test_duplicate_fixture_refreshes_keep_one_row(db_path):
    from nba_edge.fixtures import upsert_fixtures
    row = {"game_id": "0022600904", "season": "2026-27", "game_date": "2026-12-05",
           "tipoff_utc": "2026-12-05T23:00:00Z", "home_team_id": 1, "away_team_id": 2, "home_team": "BOS",
           "away_team": "NYK", "status": "scheduled", "status_text": "s", "home_score": None, "away_score": None,
           "arena": "X", "is_neutral": 0, "game_type": "regular", "source": "t", "updated_at": "now"}
    upsert_fixtures(pd.DataFrame([row, row]), db_path)
    upsert_fixtures(pd.DataFrame([{**row, "status": "final", "home_score": 101, "away_score": 99}]), db_path)
    with sqlite3.connect(db_path) as con:
        rows = con.execute("SELECT status, home_score FROM fixtures WHERE game_id='0022600904'").fetchall()
    assert rows == [("final", 101)]
    store.upsert_games([_game("epl", "8", "scheduled"), _game("epl", "8", "final", 1, 0)], db_path)
    store.upsert_games([_game("epl", "8", "final", 1, 0)], db_path)
    with sqlite3.connect(db_path) as con:
        assert con.execute("SELECT COUNT(*) FROM league_games WHERE league='epl' AND game_id='8'").fetchone()[0] == 1


# ---------------------------------------------------------------- prediction history stays immutable

def test_prediction_history_cannot_be_rewritten_or_deleted(db_path):
    from nba_edge.tracker import record_prediction
    pred = {"version": "v_test", "model_kind": "production", "game_date": "2030-01-01", "home_team_id": 1,
            "away_team_id": 2, "home_team": "BOS", "away_team": "NYK", "home_win_prob": 0.6, "away_win_prob": 0.4,
            "pred_home_pts": 110.0, "pred_away_pts": 105.0, "pred_total": 215.0, "pred_margin": 5.0,
            "intervals": {}, "lineup": {"complete": False, "notes": []}}
    pid = record_prediction(pred, game_id="0022600905", db_path=db_path)
    with sqlite3.connect(db_path) as con:
        with pytest.raises(sqlite3.DatabaseError, match="immutable"):
            con.execute("UPDATE predictions SET home_win_prob = 0.9 WHERE prediction_id = ?", (pid,))
        with pytest.raises(sqlite3.DatabaseError, match="cannot be deleted"):
            con.execute("DELETE FROM predictions WHERE prediction_id = ?", (pid,))


# ---------------------------------------------------------------- champion selection

def test_challenger_is_never_promoted_without_a_passed_review(db_path):
    called = []
    res = G.promote("v_challenger", "audit", db_path=db_path, activate=called.append)
    assert not res["promoted"] and called == []
    rv = G.review(db_path, "v_challenger")
    assert rv["decision"] == "too_few_games" and not rv["passed"]
    res = G.promote("v_challenger", "audit again", db_path=db_path, activate=called.append)
    assert not res["promoted"] and called == []
    d = G.decisions(db_path, "v_challenger")["decision"].tolist()
    assert d == ["promotion_refused", "too_few_games", "promotion_refused"]


def test_gate_ignores_accuracy_and_needs_200_paired_games():
    rng = np.random.default_rng(7)
    n = 150
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({"game_date": pd.date_range("2026-11-01", periods=n, freq="6h").strftime("%Y-%m-%d"),
                       "home_win": y, "p_champion": np.full(n, 0.5),
                       "p_challenger": np.where(y == 1, 0.99, 0.01)})      # perfect, but only 150 games
    assert G.evaluate(df)["decision"] == "too_few_games"


# ---------------------------------------------------------------- historical reproducibility (no look-ahead)

def _record(n_days=60, per_day=4, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-10-01", periods=n_days).strftime("%Y-%m-%d")
    rows = []
    for i, d in enumerate(np.repeat(days, per_day)):
        p = rng.uniform(0.2, 0.8)
        rows.append({"game_id": f"g{i}", "game_date": d, "p_raw": p,
                     "home_win": int(rng.random() < 0.5 + (p - 0.5) * 0.5), "uncertainty": None})
    return pd.DataFrame(rows)


def test_nba_replay_is_reproducible_and_never_uses_later_games():
    rec = _record()
    a = LC.walk_forward(rec)
    b = LC.walk_forward(rec.sample(frac=1, random_state=3))       # input order must not matter
    pd.testing.assert_series_equal(a["p_cal"], b["p_cal"])
    # adding later games, or changing the results of a day's games and every later one, must not change the
    # adjusted chance of that day or any earlier day (each day is scored with a fit on earlier days only)
    later = _record(n_days=80, seed=1)
    day = rec["game_date"].unique()[45]
    later.loc[later["game_date"] >= day, "home_win"] ^= 1
    c = LC.walk_forward(later).set_index("game_id")
    keep = a[a["game_date"] <= day]
    assert keep["p_cal"].notna().any()
    np.testing.assert_allclose(keep["p_cal"].to_numpy(float), c.loc[keep["game_id"], "p_cal"].to_numpy(float))
    assert a["p_cal"].notna().sum() > 0 and a.loc[a["p_cal"].notna(), "game_date"].min() > rec["game_date"].min()


def test_football_draw_factor_never_uses_the_day_it_scores():
    rng = np.random.default_rng(2)
    n = 400
    days = pd.date_range("2026-11-01", periods=n, freq="3h").strftime("%Y-%m-%d")
    h = rng.uniform(0.3, 0.55, n)
    d = rng.uniform(0.2, 0.28, n)
    rec = pd.DataFrame({"league": "epl", "game_id": [str(i) for i in range(n)], "game_date": days,
                        "p_home": h, "p_draw": d, "p_away": 1 - h - d, "outcome": rng.integers(0, 3, n)})
    day = days[300]
    k1 = DC.draw_calibration(day, record=rec)
    flipped = rec.copy()
    flipped.loc[flipped["game_date"] >= day, "outcome"] = 1                 # every later game a draw
    k2 = DC.draw_calibration(day, record=flipped)
    assert k1 == k2 and k1["games"] == int((rec["game_date"] < day).sum())
