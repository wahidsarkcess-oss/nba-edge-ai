"""Phase 3: advanced predictions, tracker immutability and settlement, monitoring."""

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from nba_edge.daily import predict_day, predict_fixture
from nba_edge.db import get_connection
from nba_edge.features import load_team_games
from nba_edge.fixtures import normalize_schedule, upsert_fixtures
from nba_edge.ml.predict import confidence_level, predict_matchup
from nba_edge.ml.training import train_models, train_production
from nba_edge.monitoring import (
    by_confidence,
    by_group,
    by_team,
    historical_records,
    live_records,
    rolling_accuracy,
    summary_metrics,
    vs_elo,
)
from nba_edge.players.availability import record_status
from nba_edge.tracker import latest_per_game, load_predictions, record_prediction, settle


@pytest.fixture
def prod_lineup(player_db, fast_cfg):
    cfg = replace(fast_cfg, lineup_features=True)
    train_models(player_db, cfg)
    v, _, _ = train_production(player_db, cfg)
    return player_db, v


def _ids(db):
    tg = load_team_games(db)
    return tg.drop_duplicates("team_id").set_index("team_abbreviation")["team_id"], pd.to_datetime(
        tg["game_date"]).max()


# ---------------------------------------------------------------- prediction engine

def test_confidence_never_upgraded_by_agreement():
    assert confidence_level(0.80, 0.01, True)[0] == "strong"
    assert confidence_level(0.80, 0.12, True)[0] == "moderate"
    assert confidence_level(0.80, 0.12, False)[0] == "lean"
    assert confidence_level(0.52, 0.0, True)[0] == "toss-up"


def test_prediction_outputs_and_intervals(prod_lineup):
    db, v = prod_lineup
    ids, last = _ids(db)
    p = predict_matchup(int(ids["TAA"]), int(ids["TBB"]), str((last + pd.Timedelta(days=200)).date()), db_path=db)
    assert p["version"] == v and p["model_kind"] == "production"
    assert np.isclose(p["home_win_prob"] + p["away_win_prob"], 1.0)
    assert np.isclose(p["pred_total"], p["pred_home_pts"] + p["pred_away_pts"])
    assert np.isclose(p["pred_margin"], p["pred_home_pts"] - p["pred_away_pts"])
    for k in ("home", "away", "total", "margin"):
        lo, hi = p["intervals"][k]
        assert lo < hi
    assert p["intervals"]["total"][1] - p["intervals"]["total"][0] > p["intervals"]["home"][1] - p["intervals"]["home"][0]
    assert "out-of-sample" in p["interval_source"] and p["interval_level"] == 0.8


def test_missing_lineup_information_is_flagged(prod_lineup):
    db, _ = prod_lineup
    ids, last = _ids(db)
    p = predict_matchup(int(ids["TCC"]), int(ids["TDD"]), str((last + pd.Timedelta(days=3)).date()), db_path=db)
    assert p["lineup"]["uses_lineup"] and p["lineup"]["complete"] is False
    assert any("incomplete" in n for n in p["lineup"]["notes"])
    assert p["lineup"]["teams"]["home"]["uncertain_rotation_players"]
    assert "questionable_and_doubtful_sit" in p["lineup_scenarios"]


def test_confirmed_absence_changes_prediction(prod_lineup):
    db, _ = prod_lineup
    ids, last = _ids(db)
    date = str((last + pd.Timedelta(days=3)).date())
    home = int(ids["TEE"])
    from nba_edge.ml.lineup import expected_lineup
    lu = expected_lineup(home, date, db)
    st = pd.DataFrame({"player_id": lu["player_id"], "status": "available"})
    away = int(ids["TFF"])
    lu_a = expected_lineup(away, date, db)
    st = pd.concat([st, pd.DataFrame({"player_id": lu_a["player_id"], "status": "available"})])
    full = predict_matchup(home, away, date, db_path=db, statuses=st)
    assert full["lineup"]["complete"] is True
    st.loc[st["player_id"] == lu.iloc[0]["player_id"], "status"] = "out"
    without = predict_matchup(home, away, date, db_path=db, statuses=st)
    assert without["lineup"]["teams"]["home"]["out"] == [lu.iloc[0]["player_name"]]
    assert without["lineup"]["estimated_effect"]["margin"] != 0
    assert full["lineup"]["estimated_effect"]["margin"] == pytest.approx(0, abs=1e-9)


def test_model_without_lineup_features_reports_it(league_db, fast_cfg):
    train_models(league_db, fast_cfg)
    ids, last = _ids(league_db)
    p = predict_matchup(int(ids["TAA"]), int(ids["TBB"]), str((last + pd.Timedelta(days=5)).date()), db_path=league_db)
    assert p["lineup"]["complete"] is False and p["model_kind"] == "research"
    assert p["confidence_level"] in ("toss-up", "lean", "moderate")  # incomplete lineup caps the level


# ---------------------------------------------------------------- fixtures -> predictions -> tracker

def _fixture(db, ids, last, status=1, game_id="0029900001", tip_offset_days=3):
    date = last + pd.Timedelta(days=tip_offset_days)
    df = pd.DataFrame([{"gameId": game_id, "gameDateEst": f"{date.date()}T00:00:00Z",
                        "gameDateTimeUTC": f"{date.date()}T23:00:00Z", "gameStatus": status, "gameStatusText": "x",
                        "homeTeam_teamId": int(ids["TAA"]), "awayTeam_teamId": int(ids["TBB"]),
                        "homeTeam_teamTricode": "TAA", "awayTeam_teamTricode": "TBB", "homeTeam_score": 0,
                        "awayTeam_score": 0, "arenaName": "A", "isNeutral": 0}])
    upsert_fixtures(normalize_schedule(df, "2020-21"), db)
    return str(date.date())


def test_fixture_prediction_recorded_and_completed_games_refused(prod_lineup):
    db, _ = prod_lineup
    ids, last = _ids(db)
    date = _fixture(db, ids, last)
    now = datetime(2000, 1, 1, tzinfo=UTC)
    out = predict_day(date, db, now=now)
    assert len(out) == 1 and "error" not in out[0] and out[0]["prediction_id"] > 0
    _fixture(db, ids, last, status=2)  # game goes live
    out2 = predict_day(date, db, now=now)
    assert "error" in out2[0] and "live" in out2[0]["error"]
    assert len(load_predictions(db)) == 1


def test_prediction_refused_when_an_earlier_game_is_unplayed(prod_lineup):
    """Audit 3.1: predicting past an unplayed game builds stale form/rest/Elo; it must be refused, not recorded."""
    from nba_edge.daily import input_readiness
    db, _ = prod_lineup
    ids, last = _ids(db)
    _fixture(db, ids, last, game_id="0029900002", tip_offset_days=2)   # earlier game, still scheduled
    date = _fixture(db, ids, last, game_id="0029900001", tip_offset_days=4)
    fx = {"game_id": "0029900001", "status": "scheduled", "tipoff_utc": f"{date}T23:00:00Z",
          "home_team_id": int(ids["TAA"]), "away_team_id": int(ids["TBB"]), "game_date": date}
    now = datetime(2000, 1, 1, tzinfo=UTC)
    ready = input_readiness(fx, db)
    assert not ready["ready"] and "earlier game" in ready["reasons"][0]
    out = predict_fixture(fx, db, now=now)
    assert "error" in out and "not up to date" in out["error"]
    assert len(load_predictions(db)) == 0
    # the earlier game itself is predictable (nothing before it is pending)
    first = predict_fixture(fx | {"game_id": "0029900002", "game_date": str((last + pd.Timedelta(days=2)).date())},
                            db, now=now, record=False)
    assert "error" not in first
    # an explicit override exists for manual what-if analysis
    assert "error" not in predict_fixture(fx, db, now=now, record=False, allow_stale=True)


def test_repeated_predictions_never_overwrite(prod_lineup):
    """A fixture is predicted once per model version: a repeat request returns the original record."""
    db, _ = prod_lineup
    ids, last = _ids(db)
    date = _fixture(db, ids, last)
    now = datetime(2000, 1, 1, tzinfo=UTC)
    fx = {"game_id": "0029900001", "status": "scheduled", "tipoff_utc": f"{date}T23:00:00Z",
          "home_team_id": int(ids["TAA"]), "away_team_id": int(ids["TBB"]), "game_date": date}
    a = predict_fixture(fx, db, now=now)
    first = load_predictions(db).iloc[0].copy()
    b = predict_fixture(fx, db, now=now)
    preds = load_predictions(db)
    assert len(preds) == 1 and b.get("duplicate") and b["prediction_id"] == a["prediction_id"]
    assert preds.iloc[0]["created_at"] == first["created_at"]
    assert preds.iloc[0]["home_win_prob"] == first["home_win_prob"]
    assert len(latest_per_game(preds)) == 1
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db) as conn:
            conn.execute("UPDATE predictions SET home_win_prob=0.99 WHERE prediction_id=?", (a["prediction_id"],))
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db) as conn:
            conn.execute("DELETE FROM predictions")


def test_settlement_fills_outcomes_only(prod_lineup):
    db, _ = prod_lineup
    ids, last = _ids(db)
    date = _fixture(db, ids, last)
    pred = predict_fixture({"game_id": "0029900001", "status": "scheduled", "tipoff_utc": f"{date}T23:00:00Z",
                            "home_team_id": int(ids["TAA"]), "away_team_id": int(ids["TBB"]), "game_date": date},
                           db, now=datetime(2000, 1, 1, tzinfo=UTC))
    assert settle(db) == 0  # not final yet
    df = pd.DataFrame([{"gameId": "0029900001", "gameDateEst": f"{date}T00:00:00Z",
                        "gameDateTimeUTC": f"{date}T23:00:00Z", "gameStatus": 3, "gameStatusText": "Final",
                        "homeTeam_teamId": int(ids["TAA"]), "awayTeam_teamId": int(ids["TBB"]),
                        "homeTeam_teamTricode": "TAA", "awayTeam_teamTricode": "TBB", "homeTeam_score": 120,
                        "awayTeam_score": 99, "arenaName": "A", "isNeutral": 0}])
    upsert_fixtures(normalize_schedule(df, "2020-21"), db)
    assert settle(db) == 1
    row = load_predictions(db).iloc[0]
    assert row["actual_home_pts"] == 120 and row["actual_winner"] == "TAA"
    assert row["correct"] == int(pred["home_win_prob"] >= 0.5)
    assert row["home_win_prob"] == pytest.approx(pred["home_win_prob"])  # prediction unchanged
    assert settle(db) == 0  # idempotent
    live = live_records(db)
    assert len(live) == 1 and live["home_win"].iloc[0] == 1


def test_manual_prediction_recorded(prod_lineup):
    db, _ = prod_lineup
    ids, last = _ids(db)
    p = predict_matchup(int(ids["TGG"]), int(ids["THH"]), str((last + pd.Timedelta(days=4)).date()), db_path=db)
    pid = record_prediction(p, source="manual", db_path=db)
    row = load_predictions(db).set_index("prediction_id").loc[pid]
    assert row["source"] == "manual" and pd.isna(row["game_id"]) and row["model_kind"] == "production"
    assert row["total_lo"] < row["pred_total"] < row["total_hi"]


# ---------------------------------------------------------------- monitoring

def _frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.2, 0.8, n)
    y = (rng.uniform(size=n) < p).astype(int)
    return pd.DataFrame({"game_date": pd.date_range("2020-01-01", periods=n).astype(str), "home_team": "A",
                         "away_team": rng.choice(["B", "C"], n), "p_home": p, "home_win": y,
                         "elo_home_prob": np.clip(p + rng.normal(0, 0.1, n), 0.01, 0.99),
                         "pred_home_pts": 110.0, "pred_away_pts": 108.0, "home_pts": 110 + rng.normal(0, 10, n),
                         "away_pts": 108 + rng.normal(0, 10, n), "season": np.where(np.arange(n) < 150, "s1", "s2")})


def test_monitoring_metrics():
    df = _frame()
    m = summary_metrics(df)
    assert {"accuracy", "log_loss", "brier", "total_mae"} <= set(m)
    r = rolling_accuracy(df)
    assert r["rolling_30"].isna().sum() == 29 and r["rolling_100"].isna().sum() == 99
    assert r["cumulative"].iloc[-1] == pytest.approx(m["accuracy"])
    c = by_confidence(df)
    assert c["games"].sum() == len(df)
    assert set(by_group(df, "season")["season"]) == {"s1", "s2"}
    t = by_team(df)
    assert {"home_accuracy", "away_accuracy"} <= set(t.columns)
    e = vs_elo(df)
    assert e["games"] == len(df) and "log_loss" in e["elo"]


def test_historical_records_from_research_and_backtest(league_db, fast_cfg):
    from nba_edge.ml.backtest import run_backtest
    train_models(league_db, fast_cfg)
    run_backtest(league_db, fast_cfg, max_folds=1, min_train_seasons=1)
    h = historical_records()
    assert set(h["source"]) == {"research test", "backtest"}
    assert h["p_home"].between(0, 1).all() and len(h) == 224
