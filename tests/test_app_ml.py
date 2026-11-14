"""Headless UI tests for the Phase 2 pages and every new button."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge.ml import registry
from nba_edge.ml.backtest import list_backtests

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
TIMEOUT = 180


@pytest.fixture(autouse=True)
def _clear_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def ml_league(league_db, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_MIN_GAMES_PER_SEASON", "50")
    return league_db


@pytest.fixture
def trained_league(ml_league, fast_cfg):
    from nba_edge.ml.training import train_models
    train_models(ml_league, fast_cfg)
    return ml_league


def _page(page: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    return at


def _text(at) -> str:
    return " ".join(str(e.value) for kind in ("success", "warning", "error", "info", "caption", "markdown")
                    for e in getattr(at, kind))


# ---------------------------------------------------------------- empty / blocked states

def test_statistical_intelligence_blocked_on_empty_db(db_path, ml_env):
    at = _page("statistical_intelligence")
    assert "Training is blocked" in str([e.proto for e in at.error])


def test_training_button_disabled_when_audit_fails(db_path, sample_csv, ml_env):
    from nba_edge.ingestion import import_csv_file
    import_csv_file(sample_csv, db_path=db_path)
    at = _page("model_training")
    assert at.button(key="btn_train").disabled


@pytest.mark.parametrize("page", ["model_comparison", "ensemble_predictions"])
def test_model_pages_without_model(db_path, ml_env, page):
    at = _page(page)
    assert len(at.info) >= 1


# ---------------------------------------------------------------- populated

def test_statistical_intelligence_ready(ml_league):
    at = _page("statistical_intelligence")
    assert "Ready for model training" in str([e.proto for e in at.success])
    assert len(at.dataframe) >= 2


def test_train_button_creates_version(ml_league):
    at = _page("model_training")
    assert not at.button(key="btn_train").disabled
    at.select_slider(key="cfg_trees").set_value(100)
    at.button(key="btn_train").click().run()
    assert not at.exception, at.exception
    versions = registry.list_versions()
    assert len(versions) == 1 and versions[0]["active"]
    assert "Training complete" in str([e.proto for e in at.success])


def test_activate_button_rolls_back(trained_league, fast_cfg):
    from nba_edge.ml.training import train_models
    v2, _, _ = train_models(trained_league, fast_cfg)
    v1 = [v["version"] for v in registry.list_versions() if v["version"] != v2][0]
    at = _page("model_training")
    at.selectbox(key="reg_pick").select(v1).run()
    at.button(key="btn_activate").click().run()
    assert not at.exception, at.exception
    assert registry.active_version() == v1


def test_model_comparison_page(trained_league):
    at = _page("model_comparison")
    assert len(at.dataframe) >= 2
    at.segmented_control(key="imp_model").set_value("random_forest").run()
    assert not at.exception, at.exception


def test_predict_button(trained_league):
    at = _page("ensemble_predictions")
    at.button(key="btn_predict").click().run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    assert any("win probability" in lbl for lbl in labels)
    assert any(lbl == "Projected score" for lbl in labels)


def test_backtest_button(ml_league):
    at = _page("backtesting_lab")
    at.select_slider(key="bt_trees").set_value(100)
    at.button(key="btn_backtest").click().run()
    assert not at.exception, at.exception
    assert len(list_backtests()) == 1
    assert len(at.dataframe) >= 2


def test_phase1_pages_still_render(trained_league):
    for page in ("dashboard", "data_center", "feature_lab"):
        _page(page)
