"""Guided tour: opens once on a first visit, steps through the main pages, can be skipped or replayed, and
touches no app data."""

import re
import sqlite3
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge.ui import tour

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "streamlit_app.py")


@pytest.fixture(autouse=True)
def _clear_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def _heads(at) -> list[str]:
    return [h.value for h in at.subheader]


def _button(at, key):
    return next(b for b in at.button if b.key == key)


def test_every_step_points_at_a_page_its_role_can_open():
    src = (ROOT / "streamlit_app.py").read_text()
    pro_nav = src[src.index("PRO_NAV = ["):src.index("PERSONAL_NAV = {")]
    personal_nav = src[src.index("PERSONAL_NAV = {"):]
    for personal, nav in ((True, personal_nav), (False, pro_nav)):
        all_steps = tour.steps(personal)
        assert 4 <= len(all_steps) <= 8                                    # short
        pages = [p for *_, p in all_steps if p]
        assert len(pages) == len(set(pages)) >= 3
        for icon, title, text, page in all_steps:
            assert icon.startswith(":material/") and title and text
            if page:
                assert (ROOT / page).exists() and f'"{page}"' in nav, page
    # the personal tour covers the phone tab bar's pages
    from nba_edge.ui import theme
    assert {p for p, *_ in theme.MOBILE_TABS} <= {p for *_, p in tour.PERSONAL_STEPS if p}


def test_first_visit_opens_the_tour_and_next_back_move_through_it(db_path):
    at = _app()
    assert "Welcome to NBA EDGE AI" in _heads(at)
    assert any(b.key == "edge_tour_open" for b in at.sidebar.button)       # replay from the menu
    _button(at, "edge_tour_next").click().run()
    assert "Home: today at a glance" in _heads(at)
    _button(at, "edge_tour_back").click().run()
    assert "Welcome to NBA EDGE AI" in _heads(at)


def test_skip_closes_it_remembers_the_device_and_replay_reopens(db_path):
    at = _app()
    _button(at, "edge_tour_skip").click().run()
    assert not at.exception
    assert "Welcome to NBA EDGE AI" not in _heads(at)
    assert at.session_state[tour.SEEN_KEY] is True
    html = " ".join(str(getattr(h, "body", h.proto)) for h in at.get("html"))
    assert re.search(r"edge_tour=done; Max-Age=31536000", html)              # one first-party cookie, one year
    at.run()
    assert "Welcome to NBA EDGE AI" not in _heads(at)                       # not again this visit
    at.sidebar.button(key="edge_tour_open").click().run()
    assert "Welcome to NBA EDGE AI" in _heads(at)


def test_open_this_page_goes_there_and_the_tour_resumes_from_the_menu(db_path):
    at = _app()
    _button(at, "edge_tour_next").click().run()
    _button(at, "edge_tour_next").click().run()
    assert "Today: every sport on one page" in _heads(at)
    _button(at, "edge_tour_go").click().run()
    assert not at.exception and at.title[0].value == "Today (all sports)"
    assert "Today: every sport on one page" not in _heads(at)                      # out of the way to look at the page
    at.sidebar.button(key="edge_tour_open").click().run()
    assert "Today: every sport on one page" in _heads(at)                          # carries on where it paused


def test_finish_on_the_last_step(db_path):
    at = _app()
    for _ in range(len(tour.PERSONAL_STEPS) - 1):
        _button(at, "edge_tour_next").click().run()
    assert "Finding your way" in _heads(at)
    assert not any(b.key == "edge_tour_next" for b in at.button)
    _button(at, "edge_tour_finish").click().run()
    assert "Finding your way" not in _heads(at) and at.session_state[tour.SEEN_KEY] is True


def test_a_device_that_finished_it_is_not_shown_it_again(db_path, monkeypatch):
    monkeypatch.setattr(tour, "_seen_on_device", lambda: True)
    at = _app()
    assert "Welcome to NBA EDGE AI" not in _heads(at)
    assert any(b.key == "edge_tour_open" for b in at.sidebar.button)


def test_pro_viewers_get_the_pro_tour(db_path):
    at = _app()
    at.sidebar.toggle[0].set_value(True).run()                              # owner's "Preview as Pro"
    at.session_state[tour.SEEN_KEY] = False
    at.run()
    assert "Welcome to NBA EDGE Pro" in _heads(at)


def _snapshot(db):
    with sqlite3.connect(db) as c:
        tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: c.execute(f"SELECT * FROM {t}").fetchall() for t in tables}


def test_the_tour_writes_no_app_data(db_path):
    at = _app()
    before = _snapshot(db_path)
    for _ in range(3):
        _button(at, "edge_tour_next").click().run()
    _button(at, "edge_tour_skip").click().run()
    assert _snapshot(db_path) == before
