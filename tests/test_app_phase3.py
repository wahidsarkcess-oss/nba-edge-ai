"""Headless UI tests for Phase 3 pages and buttons."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge.fixtures import upsert_fixtures
from nba_edge.ml import registry
from nba_edge.tracker import load_predictions

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
TIMEOUT = 240


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("NBA_EDGE_MIN_GAMES_PER_SEASON", "50")
    monkeypatch.setenv("NBA_EDGE_TUNING_DIR", str(tmp_path / "tuning"))
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def trained(player_db, fast_cfg):
    from nba_edge.ml.training import train_models, train_production
    cfg = replace(fast_cfg, lineup_features=True)
    train_models(player_db, cfg)
    train_production(player_db, cfg)
    return player_db


def _page(page: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    return at


def _alerts(at) -> str:
    return " ".join(str(e.proto) for k in ("success", "warning", "error", "info") for e in getattr(at, k))


def _today_fixture(db, status="scheduled"):
    tip = (datetime.now(UTC) + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    row = {"game_id": "0029900777", "season": "2020-21", "game_date": str(date.today()), "tipoff_utc": tip,
           "home_team_id": 1700000001, "away_team_id": 1700000002, "home_team": "TAA", "away_team": "TBB",
           "status": status, "status_text": "7:00 pm ET", "home_score": None, "away_score": None, "arena": "Test",
           "is_neutral": 0, "game_type": "regular", "source": "test", "updated_at": tip}
    upsert_fixtures(pd.DataFrame([row]), db)


# ---------------------------------------------------------------- Daily Games

def test_daily_games_empty_and_api_failure_fallback(db_path, ml_env, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("NBA schedule request failed: offline")
    monkeypatch.setattr("nba_edge.fixtures.refresh_schedule", boom)
    at = _page("daily_games")
    at.button(key="btn_refresh_schedule").click().run()
    assert not at.exception
    text = _alerts(at)
    assert "offline" in text and "manual matchup" in text


def test_daily_games_predict_and_record(trained):
    _today_fixture(trained)
    at = _page("daily_games")
    btn = at.button(key="btn_predict_day")
    assert not btn.disabled
    btn.click().run()
    assert not at.exception, at.exception
    p = load_predictions(trained)
    assert len(p) == 1 and p["game_id"].iloc[0] == "0029900777" and p["source"].iloc[0] == "fixture"


def test_daily_games_does_not_predict_live_games(trained):
    _today_fixture(trained, status="live")
    at = _page("daily_games")
    assert at.button(key="btn_predict_day").disabled


# ---------------------------------------------------------------- Predictions page

def test_predictions_page_save_to_tracker(trained):
    at = _page("ensemble_predictions")
    at.button(key="btn_predict").click().run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    assert "Projected total" in labels and "Projected margin" in labels
    assert "incomplete" in _alerts(at).lower()  # no statuses recorded -> flagged
    at.button(key="btn_save_pred").click().run()
    assert not at.exception, at.exception
    assert len(load_predictions(trained)) == 1


# ---------------------------------------------------------------- Player Intelligence

def test_players_page_no_data(db_path, ml_env):
    at = _page("players")
    assert "No player data" in _alerts(at)


def test_players_stats_and_manual_status(player_db):
    at = _page("players")
    assert len(at.dataframe) >= 2
    at.segmented_control(key="pl_view").set_value("Availability").run()
    assert not at.exception, at.exception
    assert "no confirmed status" in _alerts(at)
    at.selectbox(key="av_status").select("out")  # form value is committed by the submit click
    at.button(key="btn_record_status").click().run()
    assert not at.exception, at.exception
    from nba_edge.players.availability import status_history
    h = status_history(player_db)
    assert len(h) == 1 and h["status"].iloc[0] == "out" and h["source"].iloc[0] == "manual"


def test_players_espn_button(player_db, monkeypatch):
    payload = {"injuries": [{"displayName": "Synthetic TAA", "injuries": [
        {"status": "Out", "athlete": {"displayName": "TAA Player 1"}}]}]}
    from nba_edge.players import availability
    real = availability.fetch_espn_injuries
    monkeypatch.setattr("nba_edge.players.availability.fetch_espn_injuries",
                        lambda *a, **k: real(payload=payload))
    at = _page("players")
    at.button(key="btn_espn").click().run()
    assert not at.exception, at.exception
    assert "1 statuses recorded" in _alerts(at)


# ---------------------------------------------------------------- Team Analytics / Tracker / Monitoring

def test_team_analytics(player_db):
    at = _page("team_analytics")
    assert len(at.metric) >= 5
    at.selectbox(key="ta_team").select(1700000003).run()
    assert not at.exception, at.exception


def test_tracker_and_settle(trained):
    at = _page("prediction_tracker")
    assert "No predictions recorded" in _alerts(at)
    from nba_edge.ml.predict import predict_matchup
    from nba_edge.tracker import record_prediction
    record_prediction(predict_matchup(1700000001, 1700000002, "2030-01-01"), source="manual")
    at = _page("prediction_tracker")
    cards = [m.value for m in at.markdown if 'class="edge-card"' in str(m.value)]
    assert len(cards) == 1 and cards[0].count('class="edge-card"') == 1 and "Pending" in cards[0]  # default view
    at.session_state["tr_layout"] = "Table"
    at.run()
    assert len(at.dataframe) == 1
    at.button(key="btn_settle").click().run()
    assert "No newly finished games" in _alerts(at)


def test_performance_monitoring(trained):
    at = _page("performance_monitoring")
    assert not at.exception
    assert "No settled live predictions yet" in _alerts(at)
    assert len(at.dataframe) >= 3


def test_performance_monitoring_empty(db_path, ml_env):
    at = _page("performance_monitoring")
    assert "Nothing to monitor yet" in _alerts(at)


# ---------------------------------------------------------------- Training centre / comparison

def test_tuning_button(player_db):
    at = _page("model_training")
    at.select_slider(key="tune_iter").set_value(4)
    at.multiselect(key="tune_models").set_value(["logistic_regression"])
    at.button(key="btn_tune").click().run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 1  # decisions table


def test_production_training_button(player_db):
    at = _page("model_training")
    at.segmented_control(key="cfg_kind").set_value("Production").run()
    at.select_slider(key="cfg_trees").set_value(100)
    at.toggle(key="cfg_lineup").set_value(True)
    at.button(key="btn_train").click().run()
    assert not at.exception, at.exception
    assert registry.active_version("production") is not None
    assert "Training complete" in _alerts(at)


def test_model_comparison_production_view(trained):
    at = _page("model_comparison")
    prod = registry.active_version("production")
    at.selectbox(key="cmp_version").select(prod).run()
    assert not at.exception, at.exception
    assert "no untouched test season" in _alerts(at)


@pytest.mark.parametrize("page", ["dashboard", "statistical_intelligence", "backtesting_lab", "data_center",
                                  "feature_lab"])
def test_existing_pages_render_with_phase3_data(trained, page):
    _page(page)


def test_daily_games_flags_stale_status_after_tipoff(trained):
    """Regression: a fixture still stored as 'scheduled' after tipoff must not look like an upcoming game."""
    tip = (datetime.now(UTC) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    row = {"game_id": "0029900778", "season": "2020-21", "game_date": str(date.today()), "tipoff_utc": tip,
           "home_team_id": 1700000003, "away_team_id": 1700000004, "home_team": "TCC", "away_team": "TDD",
           "status": "scheduled", "status_text": "7:00 pm ET", "home_score": None, "away_score": None, "arena": "T",
           "is_neutral": 0, "game_type": "regular", "source": "test", "updated_at": tip}
    upsert_fixtures(pd.DataFrame([row]), trained)
    at = _page("daily_games")
    captions = " ".join(str(c.value) for c in at.caption)
    assert "not refreshed since tipoff" in captions
    assert at.button(key="btn_predict_day").disabled  # never predicted after tipoff
    assert len(load_predictions(trained)) == 0


def test_daily_games_shows_saved_predictions_after_reload(trained):
    """Saved predictions are read back from the tracker in a fresh session."""
    _today_fixture(trained)
    at = _page("daily_games")
    at.button(key="btn_predict_day").click().run()
    fresh = _page("daily_games")  # new AppTest = new session
    cards = [m.value for m in fresh.markdown if "edge-bar" in str(m.value)]  # game card with a saved prediction
    assert len(cards) == 1 and "80% ranges" in cards[0] and "Lineup incomplete" in cards[0]
    assert fresh.button(key="btn_predict_day").disabled  # already predicted by this version
