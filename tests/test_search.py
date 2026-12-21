"""App-wide search: pages by name or purpose, NBA teams by name, nickname or code, and stored predictions for a
team's games. Read-only: the search page shows stored rows unchanged and writes nothing."""

import sqlite3
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import search as S
from nba_edge.system_operator import knowledge as K
from nba_edge.teams import NBA_TEAMS

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


@pytest.fixture(autouse=True)
def _clear_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


NAV = [
    {"section": "Value Scanner", "path": "app_pages/odds_explorer.py", "title": "Odds Explorer",
     "help": "Odds by game, bookmaker and market."},
    {"section": "Accumulator Lab", "path": "app_pages/accumulator.py", "title": "Accumulator Builder",
     "help": "Combine selections from any sport."},
    {"section": "Prediction Terminal", "path": "app_pages/terminal_accumulators.py", "title": "Mixed Accumulators",
     "help": "NBA and football legs together."},
    {"section": "NBA Centre", "path": "app_pages/match_centre.py", "title": "Match Centre", "help": "Each game."},
    {"section": "Pro", "path": "app_pages/match_centre.py", "title": "Match Centre", "help": "Today's games."},
]


def test_pages_match_title_section_and_description_best_first():
    assert [p["title"] for p in S.pages("acc", NAV)] == ["Accumulator Builder", "Mixed Accumulators"]
    assert [p["title"] for p in S.pages("bookmaker", NAV)] == ["Odds Explorer"]       # from the description
    assert [p["title"] for p in S.pages("value scan", NAV)] == ["Odds Explorer"]      # from the section
    assert [p["title"] for p in S.pages("match", NAV)] == ["Match Centre"]            # listed twice, shown once
    assert S.pages("a", NAV) == [] and S.pages("  ", NAV) == []                       # too short
    assert S.pages("zzqx", NAV) == []


def test_every_real_page_can_be_found_by_its_own_title():
    nav = K.nav()
    assert any(p["path"] == "app_pages/search.py" for p in nav)
    for page in nav:
        assert page["path"] in [p["path"] for p in S.pages(page["title"], nav, limit=50)], page["title"]


def test_nba_teams_by_code_nickname_and_city():
    assert S.nba_teams("lakers", NBA_TEAMS) == ["LAL"]
    assert S.nba_teams("LAL", NBA_TEAMS) == ["LAL"]
    assert set(S.nba_teams("los angeles", NBA_TEAMS)) == {"LAL", "LAC"}
    assert S.nba_teams("golden st", NBA_TEAMS) == ["GSW"]
    assert S.nba_teams("trail blazers", NBA_TEAMS) == ["POR"]
    assert S.nba_teams("x", NBA_TEAMS) == [] and S.nba_teams("arsenal", NBA_TEAMS) == []


def _row(sport, home, away, start, status="prediction"):
    return {"sport": sport, "home": home, "away": away, "match": f"{away} @ {home}",
            "start_utc": pd.Timestamp(start, tz="UTC"), "status": status, "pick_prob": 0.61}


ROWS = pd.DataFrame([
    _row("NBA", "LAL", "BOS", "2026-12-20 03:00", "settled"),
    _row("NBA", "DEN", "LAL", "2026-12-23 03:00"),
    _row("NBA", "MIA", "NYK", "2026-12-22 00:30"),
    _row("NBA", "PHX", "LAL", "2026-12-18 03:00", "settled"),
    _row("NBA", "LAL", "UTA", "2026-12-22 03:00"),
    _row("Football", "Atlético Madrid", "Sevilla", "2026-12-21 20:00"),
    _row("Football", "Arsenal", "Chelsea", "2026-12-22 15:00"),
])


def test_predictions_for_a_team_upcoming_first_then_latest_settled():
    found = S.predictions("lakers", ROWS, S.nba_teams("lakers", NBA_TEAMS))
    assert list(found["match"]) == ["UTA @ LAL", "LAL @ DEN", "BOS @ LAL", "LAL @ PHX"]
    pd.testing.assert_frame_equal(found.loc[[1]], ROWS.loc[[1]])                   # stored rows, unchanged


def test_predictions_match_football_names_without_accents_or_case():
    assert list(S.predictions("atletico", ROWS)["home"]) == ["Atlético Madrid"]
    assert list(S.predictions("CHELSEA", ROWS)["away"]) == ["Chelsea"]
    assert S.predictions("zzqx", ROWS).empty and S.predictions("a", ROWS).empty
    assert S.predictions("lakers", ROWS.iloc[0:0]).empty


# ---------------------------------------------------------------- the app

def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def _snapshot(db):
    with sqlite3.connect(db) as c:
        tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: c.execute(f"SELECT * FROM {t}").fetchall() for t in tables}


def test_sidebar_search_opens_the_search_page_and_writes_nothing(db_path):
    at = _app()
    before = _snapshot(db_path)
    at.sidebar.text_input(key="edge_search").input("odds").run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Search" and at.text_input(key="search_q").value == "odds"
    assert at.query_params["q"] == ["odds"] or at.query_params["q"] == "odds"
    assert at.sidebar.text_input(key="edge_search").value == ""            # the box is cleared for the next one
    heads = [h.value for h in at.subheader]
    assert any(h.startswith("Pages ·") for h in heads)
    at.text_input(key="search_q").input("lakers").run()
    assert not at.exception, at.exception
    assert any(h.startswith("NBA teams ·") for h in (h.value for h in at.subheader))
    assert at.button(key="search_team_LAL").disabled                       # no games imported: said, not faked
    assert any("No stored predictions" in c.value for c in at.caption)
    at.text_input(key="search_q").input("zzqx").run()
    assert any("Nothing matches" in str(m.value) for m in at.info)
    assert _snapshot(db_path) == before


def test_search_page_with_no_query_explains_itself(db_path):
    at = _app()
    at.switch_page("app_pages/search.py").run()
    assert not at.exception, at.exception
    assert any("at least two letters" in c.value for c in at.caption)


def test_pro_viewers_get_no_search_box(db_path):
    at = _app()
    assert any(t.key == "edge_search" for t in at.sidebar.text_input)
    at.sidebar.toggle[0].set_value(True).run()                              # owner's "Preview as Pro"
    assert not any(t.key == "edge_search" for t in at.sidebar.text_input)
