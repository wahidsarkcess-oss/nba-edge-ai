"""Mixed SportyBet slip screen (app_pages/mixed_slip.py): built from the Accumulator Builder's picked legs."""

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import accumulator as A
from nba_edge import mixed_slip as M

ROOT = Path(__file__).resolve().parent.parent
PAGE = str(ROOT / "app_pages" / "mixed_slip.py")
APP = str(ROOT / "streamlit_app.py")
T = pd.Timestamp("2030-01-05T20:00:00Z")


def _row(key, sport, match, market, side, prob, price=float("nan"), t=T, competition=None):
    league, gid, _ = key.split(":", 2)
    return {"key": key, "match_key": f"{league}:{gid}", "sport": sport, "competition": competition or league,
            "match": match, "t": t, "market": market, "side": side, "prob": prob, "price": price, "source": "model"}


NBA = _row("nba:1:pick", "NBA", "New York Knicks @ Boston Celtics", "Boston Celtics to win", "home", 0.72, 1.45,
           competition="NBA")
EPL = _row("epl:2:o25", "Soccer", "Arsenal vs Everton", "Over 2.5", "o25", 0.71, 1.80, competition="Premier League")
GHA = _row("ghana:3:dc1x", "Soccer", "Hearts of Oak vs Asante Kotoko", "Hearts of Oak or draw (1X)", "dc1x", 0.76,
           competition="Ghana Premier League")
NHL = _row("nhl:4:pick", "NHL", "Rangers @ Bruins", "Bruins to win", "home", 0.70, 1.6, competition="NHL")
NO_TIME = _row("laliga:5:home", "Soccer", "Barcelona vs Getafe", "Barcelona to win", "home", 0.78, 1.3, t=pd.NaT,
               competition="La Liga")


@pytest.fixture(autouse=True)
def _clear_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _page(monkeypatch, rows, legs, days=None) -> tuple[AppTest, list]:
    calls = []
    pool = pd.DataFrame(rows, columns=A.COLS)

    def fake_pool(days=5, **k):
        calls.append(days)
        return pool
    monkeypatch.setattr(A, "pool", fake_pool)
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.session_state["acc_legs"] = list(legs)
    if days is not None:
        at.session_state["acc_days"] = days
    at.run()
    assert not at.exception, at.exception
    return at, calls


def _text(at) -> str:
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [w.value for w in at.warning]
                     + [e.value for e in at.error] + [s.value for s in at.success] + [i.value for i in at.info])


def _metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_no_legs_points_to_the_accumulator_builder(monkeypatch):
    at, calls = _page(monkeypatch, [NBA], [])
    assert "No legs picked yet" in _text(at) and calls == []           # nothing is scanned without a selection
    assert "Not verified with SportyBet" in _text(at)
    assert at.session_state["acc_legs"] == []


def test_every_leg_shows_sport_event_market_selection_kickoff_and_status(monkeypatch):
    legs = [NBA["key"], EPL["key"], GHA["key"], NHL["key"], "epl:99:o15"]   # last one has left the pool
    at, calls = _page(monkeypatch, [NBA, EPL, GHA, NHL], legs, days=3)
    text = _text(at)
    assert calls == [3]                                                 # the Accumulator Builder's own window
    assert at.session_state["acc_legs"] == legs                         # the selection is never changed
    for expected in ("Sport: Basketball (NBA)", "New York Knicks @ Boston Celtics", "Winner, including overtime",
                     "Selection: Home: Boston Celtics", "Sport: Football (Soccer)", "Arsenal vs Everton",
                     "Total goals over/under 2.5 (90 minutes)", "Selection: Over 2.5",
                     "Selection: 1X: Hearts of Oak or draw", f"Kick-off (Ghana time): {M.kickoff_gh(T)}",
                     "NHL is not supported", "SportyBet odds needed", "1 picked leg(s) are no longer available",
                     "Not ready", "Not verified with SportyBet", "never creates a booking code"):
        assert expected in text, expected
    assert len([k for k in at.text_input if k.key.startswith("mix_odds_")]) == 4
    assert at.text_input(key=f"mix_odds_{NHL['key']}").disabled           # unsupported legs take no odds
    assert not at.success


def test_reference_and_sportybet_odds_stay_separate_and_slip_becomes_ready(monkeypatch):
    at, _ = _page(monkeypatch, [NBA, EPL, GHA], [NBA["key"], EPL["key"], GHA["key"]])
    assert _metric(at, "Combined reference price (app)") == "-"            # GHA has no stored price
    assert _metric(at, "Combined SportyBet odds (you entered)") == "-"
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.50").run()
    at.text_input(key=f"mix_odds_{EPL['key']}").input("1.60").run()   # 11% under the reference
    assert not at.success and "1 leg(s) still need SportyBet odds" in _text(at)
    at.text_input(key=f"mix_odds_{GHA['key']}").input("1.30").run()
    assert not at.exception and at.success and "has not checked it with SportyBet" in at.success[0].value
    assert _metric(at, "Combined SportyBet odds (you entered)") == f"{1.50 * 1.60 * 1.30:.2f}"
    assert _metric(at, "Combined reference price (app)") == "-"            # typed odds never fill the reference
    assert _metric(at, "Combined model probability") == f"{0.72 * 0.71 * 0.76:.1%}"
    table = at.dataframe[0].value
    assert table["Reference price (app)"].tolist()[:2] == [1.45, 1.80] and pd.isna(table["Reference price (app)"][2])
    assert table["SportyBet odds (you entered)"].tolist() == [1.50, 1.60, 1.30]
    assert table["Status"].tolist() == ["Ready", "Odds differ from the reference", "Ready"]
    assert "Arsenal vs Everton | Total goals over/under 2.5 (90 minutes) -> Over 2.5" in at.code[0].value
    assert at.session_state["acc_legs"] == [NBA["key"], EPL["key"], GHA["key"]]


@pytest.mark.parametrize("bad", ["inf", "-inf", "nan", "0", "-2", "1.00", "abc"])
def test_invalid_odds_block_the_slip(monkeypatch, bad):
    at, _ = _page(monkeypatch, [NBA], [NBA["key"]])
    at.text_input(key=f"mix_odds_{NBA['key']}").input(bad).run()
    assert not at.exception and not at.success
    assert "finite number above 1.00" in _text(at) and "1 leg(s) are blocked" in _text(at)
    assert _metric(at, "Combined SportyBet odds (you entered)") == "-"


def test_not_found_and_missing_kickoff_block_the_slip(monkeypatch):
    at, _ = _page(monkeypatch, [NBA, NO_TIME], [NBA["key"], NO_TIME["key"]])
    assert "Kick-off time is missing" in _text(at) and "Kick-off (Ghana time): Kick-off time unknown" in _text(at)
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    at.checkbox(key=f"mix_nf_{NBA['key']}").check().run()
    assert not at.success and "Marked as not found on SportyBet" in _text(at)
    assert "2 leg(s) are blocked" in _text(at)


def test_duplicate_match_is_blocked(monkeypatch):
    same = _row("epl:2:btts", "Soccer", "Arsenal vs Everton", "Both Teams to Score", "btts", 0.7)
    at, _ = _page(monkeypatch, [EPL, same], [EPL["key"], same["key"]])
    assert _text(at).count("Another leg is from the same match") == 2 and not at.success


def test_page_makes_no_network_requests(monkeypatch):
    import requests

    def boom(*a, **k):
        raise AssertionError("network request made")
    monkeypatch.setattr(requests.Session, "request", boom)
    at, _ = _page(monkeypatch, [NBA, EPL], [NBA["key"], EPL["key"]])
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    assert not at.exception


def test_picked_legs_flow_from_the_accumulator_builder_and_back(db_path, monkeypatch):
    """Integration with the real Accumulator Builder page: legs added there appear on the slip, unchanged, and are
    still picked when going back."""
    pool = pd.DataFrame([NBA, EPL, NHL], columns=A.COLS)
    monkeypatch.setattr(A, "pool", lambda days=5, **k: pool)
    monkeypatch.setattr(A, "history_check", lambda *a, **k: None)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    at.switch_page("app_pages/accumulator.py").run()
    at.button(key=f"acc_add_{NBA['key']}").click().run()
    at.button(key=f"acc_add_{EPL['key']}").click().run()
    assert at.session_state["acc_legs"] == [NBA["key"], EPL["key"]]
    at.switch_page("app_pages/mixed_slip.py").run()
    assert not at.exception, at.exception
    assert at.session_state["acc_legs"] == [NBA["key"], EPL["key"]]
    assert "Home: Boston Celtics" in _text(at) and "Total goals over/under 2.5 (90 minutes)" in _text(at)
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()     # a rerun on this page keeps the legs
    assert at.session_state["acc_legs"] == [NBA["key"], EPL["key"]]
    at.switch_page("app_pages/accumulator.py").run()
    assert not at.exception, at.exception
    assert at.session_state["acc_legs"] == [NBA["key"], EPL["key"]]
    assert any(m.label == "Combined probability" and m.value == f"{0.72 * 0.71:.1%}" for m in at.metric)
