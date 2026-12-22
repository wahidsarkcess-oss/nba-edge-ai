"""Price check record: saved before the game, first check counts, graded from final scores, never flattered."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from nba_edge import mixed_slip_store as S
from nba_edge import price_check as C
from nba_edge import price_record as R
from nba_edge.db import get_connection, init_db
from tests.test_price_check import _match

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
FOOT = {"league": "epl", "game_id": "m1", "t": pd.Timestamp(NOW + timedelta(hours=5)), "home": "Alpha", "away": "Beta",
        "p_home": .5, "p_draw": .3, "p_away": .2, "goals": 2.7}
NBA = {"game_id": "0022600500", "t": pd.Timestamp(NOW + timedelta(hours=9)), "home": "Boston Celtics",
       "away": "New York Knicks", "p_home": .6, "total_mu": 225.0, "margin_mu": 4.0}


@pytest.fixture(autouse=True)
def local(tmp_path, monkeypatch):
    for name in ("NBA_EDGE_STORAGE_REPO", "NBA_EDGE_STORAGE_TOKEN", "NBA_EDGE_STORAGE_WRITE_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(S, "WAIT_SECONDS", 0)
    path = tmp_path / "price_checks.json"
    monkeypatch.setenv("NBA_EDGE_PRICE_CHECKS_PATH", str(path))
    monkeypatch.setenv("NBA_EDGE_MIXED_SLIPS_PATH", str(tmp_path / "mixed_slips.json"))
    return path


def _check(market="Match result", sel="home", line=None, odds=2.2, g=FOOT, sport="Football", now=NOW):
    return R.new_check(sport, g, market, sel, line, odds, f"{sel} {line or ''}".strip(), now=now)


def test_a_check_keeps_what_was_known_and_round_trips(local):
    r = R.save(_check())
    assert r["win"] == .5 and r["verdict"] == "good" and r["value"] == pytest.approx(.10)
    assert R.load() == [r] and json.loads(local.read_text())[0]["odds"] == 2.2
    assert S.load() == [] and not local.with_name("mixed_slips.json").exists()      # the saved slips are another file


def test_only_before_the_start_and_only_the_first_check_counts():
    with pytest.raises(ValueError, match="already started"):
        _check(now=NOW + timedelta(hours=6))
    R.save(_check())
    with pytest.raises(ValueError, match="already saved"):
        R.save(_check(odds=2.6))
    R.save(_check(sel="away", odds=6))
    assert len(R.load()) == 2 and {r["odds"] for r in R.load()} == {2.2, 6.0}


def test_removing_is_refused_once_the_game_has_started():
    r = R.save(_check())
    with pytest.raises(ValueError, match="stays in the record"):
        R.remove(r["id"], now=NOW + timedelta(hours=6))
    assert len(R.load()) == 1
    R.remove(r["id"], now=NOW)
    assert R.load() == []
    R.save(_check(odds=2.4))                                      # removed in time: it can be saved again
    assert [x["odds"] for x in R.load()] == [2.4]


def test_damaged_files_are_refused_and_left_alone(local):
    good = _check()
    for bad in ('{"a": 1}', "[{}]", json.dumps([{**good, "verdict": "great"}]), json.dumps([{**good, "odds": "2"}]),
                json.dumps([good]).replace("2.2", "NaN")):
        local.write_text(bad)
        with pytest.raises(S.StoreError, match="saved price checks"):
            R.save(_check())
        assert local.read_text() == bad


@pytest.mark.parametrize("market, sel, line, home, away, want", [
    ("Match result", "draw", None, 1, 1, "won"), ("Match result", "home", None, 1, 1, "lost"),
    ("Double chance", "home_draw", None, 0, 0, "won"), ("Double chance", "home_away", None, 0, 0, "lost"),
    ("Goals over/under", "over", 2.5, 2, 1, "won"), ("Goals over/under", "under", 2.5, 2, 1, "lost"),
    ("Total points", "over", 224.0, 112, 112, "push"), ("Total points", "under", 224.5, 112, 112, "won"),
    ("Winner", "away", None, 100, 101, "won"), ("Handicap", "home", -5.5, 105, 100, "lost"),
    ("Handicap", "home", -5.0, 105, 100, "push"), ("Handicap", "away", 5.5, 105, 100, "won")])
def test_outcomes(market, sel, line, home, away, want):
    assert R.outcome({"market": market, "selection": sel, "line": line}, home, away) == want


def _league_game(db, gid, status, score=(None, None)):
    with get_connection(db) as conn:
        conn.execute("INSERT INTO league_games(league, game_id, season, game_date, tipoff_utc, home_id, home_name, away_id, "
                     "away_name, status, home_score, away_score, updated_at) VALUES ('epl', ?, '2026', '2026-12-22', "
                     "'2026-12-22T17:00:00Z', 1, 'Alpha', 2, 'Beta', ?, ?, ?, 't')", (gid, status, *score))


def test_grading_and_summary_by_verdict(db_path):
    init_db(db_path)
    for gid, status, score in (("m1", "final", (2, 0)), ("m2", "final", (0, 1)), ("m3", "final_et", (2, 1)),
                               ("m4", "scheduled", (None, None)), ("m5", "postponed", (None, None))):
        _league_game(db_path, gid, status, score)
    recs = [_check(g={**FOOT, "game_id": f"m{i}"}) for i in (1, 2, 3, 4, 5, 6)] + [_check(sel="away", odds=4.0)]
    d = R.settle(recs, db_path)
    assert list(d["status"]) == ["won", "lost", "void", "pending", "void", "pending", "lost"]
    assert d["score"].iloc[0] == "2-0" and d["units"].iloc[0] == pytest.approx(1.2) and pd.isna(d["units"].iloc[2])
    s = R.summary(d).set_index("verdict")
    good, skip = s.loc["Good price"], s.loc["Skip"]
    assert good["checks"] == 2 and good["won"] == .5 and good["units"] == pytest.approx(.2)
    assert good["return"] == pytest.approx(.1) and good["expected"] == pytest.approx(.1)
    assert skip["checks"] == 1 and skip["units"] == -1
    assert R.settle([], db_path).empty and R.summary(R.settle([], db_path)).empty


def test_nba_checks_use_the_official_fixture(db_path):
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, home_team, "
                     "away_team, status, home_score, away_score, source, updated_at) VALUES ('0022600500', '2026-27', "
                     "'2026-12-22', 't', 1610612738, 1610612752, 'BOS', 'NYK', 'final', 118, 110, 't', 't')")
    d = R.settle([_check("Total points", "over", 224.5, 1.9, NBA, "NBA"), _check("Winner", "away", None, 2.4, NBA, "NBA")],
                 db_path)
    assert list(d["status"]) == ["won", "lost"] and set(d["score"]) == {"110-118"}


def test_page_saves_a_check_and_lists_it(db_path):
    pytest.importorskip("streamlit")
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    page = str(Path(__file__).resolve().parent.parent / "app_pages" / "price_check.py")
    init_db(db_path)
    _match(db_path)
    st.cache_data.clear()
    at = AppTest.from_file(page, default_timeout=60).run()
    at.number_input(key="pc_odds").set_value(1.70).run()
    at.button(key="pc_save").click().run()
    assert not at.exception and any("Saved: Over 2.5 at 1.70" in x.value for x in at.success)
    at.button(key="pc_save").click().run()
    assert any("already saved" in w.value for w in at.warning)
    at.segmented_control(key="pc_view").set_value("My record").run()
    assert not at.exception and at.dataframe[0].value["Pick"].tolist() == ["Over 2.5"]
    assert {m.label: m.value for m in at.metric} == {"Saved": "1", "Waiting": "1", "Graded": "0"}
    with get_connection(db_path) as conn:
        conn.execute("UPDATE league_games SET status='final', home_score=3, away_score=1")
    at.run()
    assert not at.exception and at.dataframe[0].value["verdict"].tolist() == [C.VERDICTS["skip"]]
    assert any("mostly luck" in w.value for w in at.warning)
    at.button(key="pc_remove").click().run()
    assert not at.exception and any("No saved checks yet" in i.value for i in at.info)
    st.cache_data.clear()
