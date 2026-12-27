"""Headless UI tests: every page renders and every Data Center button acts."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge.db import db_summary
from nba_edge.ingestion import import_csv_file

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
TIMEOUT = 30


@pytest.fixture(autouse=True)
def _clear_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


def _goto(at: AppTest, page: str) -> AppTest:
    at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    return at


def _alerts(at) -> str:
    return " ".join(str(e.value) for kind in ("success", "warning", "error", "info") for e in getattr(at, kind))


# ---------------------------------------------------------------- empty state

def test_dashboard_empty_state(db_path):
    # the prediction terminal's Overview is the home page now (upgrade part 6); the league dashboard is kept
    at = _goto(_app(), "dashboard")
    assert any("No data yet" in str(i.proto) for i in at.info)


def test_feature_lab_empty_state(db_path):
    at = _goto(_app(), "feature_lab")
    assert any("Feature store is empty" in str(i.proto) for i in at.info)


def test_data_center_renders_empty(db_path):
    at = _goto(_app(), "data_center")
    assert at.button(key="btn_rebuild").disabled
    assert at.button(key="btn_reset").disabled


# ---------------------------------------------------------------- buttons

def test_upload_button_imports_and_builds_features(db_path, sample_bytes):
    at = _goto(_app(), "data_center")
    at.file_uploader[0].upload("sample.csv", sample_bytes)
    at.button(key="btn_upload").click().run()
    assert not at.exception, at.exception
    s = db_summary(db_path)
    assert s["team_rows"] == 24 and s["feature_rows"] == 24
    assert "Inserted 24 new rows" in _alerts(at)
    # metrics reflect the import immediately
    assert any(m.value == "24" for m in at.metric)


def test_upload_button_without_files_shows_error(db_path):
    at = _goto(_app(), "data_center")
    at.button(key="btn_upload").click().run()
    assert "Choose at least one CSV" in _alerts(at)


def test_folder_import_button(db_path, sample_csv, tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "games.csv").write_bytes(sample_csv.read_bytes())
    monkeypatch.setattr("nba_edge.config.RAW_DIR", raw)
    at = _goto(_app(), "data_center")
    btn = at.button(key="btn_folder")
    assert not btn.disabled
    btn.click().run()
    assert not at.exception, at.exception
    assert db_summary(db_path)["team_rows"] == 24


def test_api_button_success(db_path, sample_csv, monkeypatch):
    def fake_fetch_and_import(season, season_type, **kw):
        return sample_csv, import_csv_file(sample_csv)
    monkeypatch.setattr("nba_edge.ingestion.nba_api_fetcher.fetch_and_import", fake_fetch_and_import)
    at = _goto(_app(), "data_center")
    at.button(key="btn_api").click().run()
    assert not at.exception, at.exception
    assert db_summary(db_path)["team_rows"] == 24


def test_api_button_failure_is_reported(db_path, monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("NBA Stats API request failed: offline")
    monkeypatch.setattr("nba_edge.ingestion.nba_api_fetcher.fetch_and_import", boom)
    at = _goto(_app(), "data_center")
    at.button(key="btn_api").click().run()
    assert "offline" in _alerts(at)
    assert db_summary(db_path)["team_rows"] == 0


def test_rebuild_button(db_path, sample_csv):
    import_csv_file(sample_csv, db_path=db_path)
    at = _goto(_app(), "data_center")
    assert db_summary(db_path)["feature_rows"] == 0
    at.button(key="btn_rebuild").click().run()
    assert db_summary(db_path)["feature_rows"] == 24


def test_reset_requires_confirmation_and_clears(db_path, sample_csv):
    import_csv_file(sample_csv, db_path=db_path)
    at = _goto(_app(), "data_center")
    assert at.button(key="btn_reset").disabled
    at.text_input(key="reset_confirm").set_value("RESET").run()
    assert not at.button(key="btn_reset").disabled
    at.button(key="btn_reset").click().run()
    assert not at.exception, at.exception
    assert db_summary(db_path)["team_rows"] == 0


def test_download_buttons_present_with_data(db_path, sample_csv):
    import_csv_file(sample_csv, db_path=db_path)
    at = _goto(_app(), "data_center")
    keys = {b.key for b in at.get("download_button")}
    assert "dl_view" in keys


# ---------------------------------------------------------------- populated pages

@pytest.fixture
def populated(db_path, sample_csv):
    from nba_edge.features import build_feature_store
    import_csv_file(sample_csv, db_path=db_path)
    build_feature_store(db_path)
    return db_path


def test_dashboard_with_data(populated):
    at = _goto(_app(), "dashboard")
    assert len(at.dataframe) >= 1
    assert at.selectbox(key="dash_season").value == "2023-24"
    at.selectbox(key="dash_team").select("BBB").run()
    assert not at.exception, at.exception


def test_feature_lab_with_data(populated):
    at = _goto(_app(), "feature_lab")
    at.selectbox(key="fl_team").select("AAA").run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 2


def test_dashboard_with_games_but_no_features(db_path, sample_csv):
    """Regression: dashboard must not crash before the feature store is built."""
    import_csv_file(sample_csv, db_path=db_path)
    at = _goto(_app(), "dashboard")
    assert any("rebuild features" in str(c.value).lower() for c in at.caption)


# ---------------------------------------------------------------- navigation and sidebar (UI refinement)

SECTIONS = ["Main", "Prediction Terminal", "Overview", "NBA Centre", "Football Centre", "Tennis Centre", "AI Predictions",
            "Value Scanner", "Accumulator Lab", "Live Centre", "Research Centre", "Model Lab", "Performance Lab", "Data Centre", "Admin"]


def _nav_source() -> str:
    return Path(APP).read_text(encoding="utf-8")


def test_every_page_is_in_the_sidebar_exactly_once():
    import re
    src = _nav_source()
    personal = src[src.index("PERSONAL_NAV = {"):src.index("# server side")]
    registered = re.findall(r'P\("app_pages/(\w+)\.py"', personal)
    files = sorted(p.stem for p in (Path(APP).parent / "app_pages").glob("*.py"))
    assert sorted(registered) == files                                    # nothing lost, nothing duplicated
    assert re.findall(r'^    "([^"]+)": \[', personal, re.M) == SECTIONS     # main pages, the terminal, the 13 centres
    first = {s: re.findall(r'P\("app_pages/(\w+)\.py"', personal.split(f'"{s}": [')[1].split("],")[0])
             for s in SECTIONS}
    assert first["Main"] == ["terminal_overview", "today", "terminal_predictions", "best_markets", "price_check",
                             "accumulator", "mixed_slip", "live_slips", "terminal_performance"]
    assert first["Prediction Terminal"] == ["terminal_models", "terminal_markets", "terminal_accumulators",
                                            "terminal_data_health"]
    assert first["Overview"][0] == "dashboard" and first["Live Centre"] == ["live"]
    assert first["Accumulator Lab"] == ["ai_operator", "booking_codes", "slip_check"] and first["Admin"] == ["workspace"]
    assert first["Research Centre"][0] == "research_log" and "data_collection" in first["Data Centre"]
    assert "performance_ledger" in first["Performance Lab"] and "goals_screener" in first["Football Centre"]
    assert first["Tennis Centre"] == ["tennis"]
    # the menu shows the main pages; the rest sit behind "View more"
    assert 'position="sidebar"' in src and "expanded=MAIN_PAGES if" in src and 'len(PERSONAL_NAV["Main"])' in src


def test_every_route_opens(db_path):
    at = _app()
    for p in sorted(x.stem for x in (Path(APP).parent / "app_pages").glob("*.py")):
        at.switch_page(f"app_pages/{p}.py").run()
        assert not at.exception, (p, at.exception)


def test_sidebar_is_navigation_only_and_status_moved(db_path):
    at = _app()
    side = " ".join(str(m.value) for m in at.sidebar.markdown) + " ".join(str(c.value) for c in at.sidebar.caption)
    assert "Cloud view" not in side and "Last download" not in side and "v0." not in side
    assert [t.label for t in at.sidebar.toggle] == ["Preview as Pro"]       # kept, in its own panel
    at = _goto(at, "workspace")
    assert at.title[0].value == "System Status"
    assert any("NBA EDGE AI v" in c.value for c in at.caption)
    assert any("Local run" in c.value for c in at.caption)                  # cloud details live here now


def test_theme_css_targets_exist_in_this_streamlit():
    """Every data-testid the theme styles must exist in the installed Streamlit frontend; after an upgrade a
    renamed one would silently drop its style (as stVerticalBlockBorderWrapper did)."""
    import re

    from nba_edge.ui import theme
    static = Path(st.__file__).parent / "static" / "static" / "js"
    bundle = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in static.glob("*.js"))
    for tid in sorted(set(re.findall(r'data-testid="(\w+)"', theme.CSS))):
        assert f"`{tid}`" in bundle or f'"{tid}"' in bundle, tid
    assert '"aria-current":' in bundle                                     # the active page marker


def test_app_survives_a_cloud_process_holding_the_old_app_sync(db_path, monkeypatch):
    """Streamlit Cloud keeps the Python process across deploys: a module imported before the update lacks the
    new functions. The app must load the new file instead of crashing on every page."""
    from nba_edge.cloud import app_sync
    for name in ("sidebar_alert", "status_panel"):
        monkeypatch.delattr(app_sync, name)
    at = _app()                                                           # _app asserts no exception
    assert hasattr(app_sync, "sidebar_alert")
    monkeypatch.delattr(app_sync, "status_panel")
    _goto(at, "workspace")
    assert hasattr(app_sync, "status_panel")
