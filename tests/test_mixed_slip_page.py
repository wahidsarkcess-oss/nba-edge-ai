"""Mixed SportyBet slip screen (app_pages/mixed_slip.py): built from the Accumulator Builder's picked legs."""

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import accumulator as A
from nba_edge import mixed_slip as M
from nba_edge import mixed_slip_store as S
from nba_edge import share

ROOT = Path(__file__).resolve().parent.parent
PAGE = str(ROOT / "app_pages" / "mixed_slip.py")
APP = str(ROOT / "streamlit_app.py")
T = pd.Timestamp("2030-01-05T20:00:00Z")
SOON = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=30)).floor("h")     # inside the shortest window used here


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


@pytest.fixture(autouse=True)
def _slips_file(tmp_path, monkeypatch):
    """Saved slips go to a temporary local file: never the data store or the repository's data folder."""
    for name in ("NBA_EDGE_STORAGE_REPO", "NBA_EDGE_STORAGE_TOKEN", "NBA_EDGE_STORAGE_WRITE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "mixed_slips.json"
    monkeypatch.setenv("NBA_EDGE_MIXED_SLIPS_PATH", str(path))
    return path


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


def _combined_shown(at) -> bool:
    return any(m.label.startswith("Combined") for m in at.metric)


def test_no_legs_points_to_the_accumulator_builder(monkeypatch):
    at, calls = _page(monkeypatch, [NBA], [])
    assert "No legs picked yet" in _text(at) and calls == []           # nothing is scanned without a selection
    assert "Not verified with SportyBet" in _text(at)
    assert at.session_state["acc_legs"] == []


def test_every_leg_shows_sport_event_market_selection_kickoff_and_status(monkeypatch):
    legs = [NBA["key"], EPL["key"], GHA["key"], NHL["key"], "epl:99:o15"]   # last one has left the pool
    at, calls = _page(monkeypatch, [NBA, EPL, GHA, NHL], legs, days=3)
    text = _text(at)
    assert calls == [30]                                     # the pool of every page, whatever the Builder's list shows
    assert at.session_state["acc_legs"] == legs                         # the selection is never changed
    for expected in ("Sport: Basketball (NBA)", "Boston Celtics vs New York Knicks", "Winner, including overtime",
                     "Selection: Home: Boston Celtics", "Sport: Football (Soccer)", "Arsenal vs Everton",
                     "Total goals over/under 2.5 (90 minutes)", "Selection: Over 2.5",
                     "Selection: 1X: Hearts of Oak or draw", f"Kick-off (Ghana time): {M.kickoff_gh(T)}",
                     "NHL is not supported", "SportyBet odds needed", "1 picked leg(s) are missing from the slip",
                     "Picked leg: `epl:99:o15`", "Blocked: missing leg",
                     "Not ready", "Not verified with SportyBet", "never creates a booking code"):
        assert expected in text, expected
    assert "under **Winner (incl. overtime)** tap **Home (Boston Celtics)**" in text
    assert "On SportyBet: **Boston Celtics vs New York Knicks** (Basketball > USA NBA" in text
    assert len([k for k in at.text_input if k.key.startswith("mix_odds_")]) == 4
    assert at.text_input(key=f"mix_odds_{NHL['key']}").disabled           # unsupported legs take no odds
    assert not at.success


def test_reference_and_sportybet_odds_stay_separate_and_slip_becomes_ready(monkeypatch):
    at, _ = _page(monkeypatch, [NBA, EPL, GHA], [NBA["key"], EPL["key"], GHA["key"]])
    assert not _combined_shown(at)                                         # not ready: no combined figures
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.50").run()
    at.text_input(key=f"mix_odds_{EPL['key']}").input("1.60").run()   # 11% under the reference
    assert not at.success and "1 leg(s) still need SportyBet odds" in _text(at) and not _combined_shown(at)
    at.text_input(key=f"mix_odds_{GHA['key']}").input("1.30").run()
    assert not at.exception and at.success and "has not checked it with SportyBet" in at.success[0].value
    assert _metric(at, "Combined SportyBet odds (you entered)") == f"{1.50 * 1.60 * 1.30:.2f}"
    assert _metric(at, "Combined reference price (app)") == "-"            # typed odds never fill the reference
    assert _metric(at, "Combined model probability") == f"{0.72 * 0.71 * 0.76:.1%}"
    table = at.dataframe[0].value
    assert table["Reference price (app)"].tolist()[:2] == [1.45, 1.80] and pd.isna(table["Reference price (app)"][2])
    assert table["SportyBet odds (you entered)"].tolist() == [1.50, 1.60, 1.30]
    assert table["Status"].tolist() == ["Ready", "Odds differ from the reference", "Ready"]
    checklist = at.code[0].value                                           # in SportyBet's own words
    assert "Boston Celtics vs New York Knicks" in checklist
    assert "Winner (incl. overtime): Home (Boston Celtics) @ 1.50" in checklist
    assert "Arsenal vs Everton" in checklist and "Over/Under: Over 2.5 @ 1.60" in checklist
    assert "Double Chance: Home or Draw @ 1.30" in checklist and "Saturday 05/01 20:00" in checklist
    assert at.session_state["acc_legs"] == [NBA["key"], EPL["key"], GHA["key"]]


@pytest.mark.parametrize("bad", ["inf", "-inf", "nan", "0", "-2", "1.00", "abc"])
def test_invalid_odds_block_the_slip(monkeypatch, bad):
    at, _ = _page(monkeypatch, [NBA], [NBA["key"]])
    at.text_input(key=f"mix_odds_{NBA['key']}").input(bad).run()
    assert not at.exception and not at.success
    assert "finite number above 1.00" in _text(at) and "1 leg(s) are blocked" in _text(at)
    assert not _combined_shown(at)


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


# ------------------------------------------------------------------ Phase 2 correction pass

GONE = "epl:99:o15"                                                    # picked, but no longer in the pool


def test_one_missing_leg_blocks_ready_and_is_named(monkeypatch):
    at, _ = _page(monkeypatch, [NBA, EPL], [NBA["key"], EPL["key"], GONE])
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    at.text_input(key=f"mix_odds_{EPL['key']}").input("1.80").run()     # every leg that is present is fine
    text = _text(at)
    assert not at.exception and not at.success and not _combined_shown(at)
    assert "Not ready: 1 picked leg(s) are missing from the slip" in text
    assert f"Picked leg: `{GONE}`" in text and "not in the app's list of upcoming games" in text
    assert _metric(at, "Picked legs") == "3" and _metric(at, "Ready legs") == "2 of 3"
    assert at.dataframe[0].value["Status"].tolist() == ["Blocked: missing leg", "Ready", "Ready"]
    assert at.session_state["acc_legs"] == [NBA["key"], EPL["key"], GONE]   # the selection is never changed


def test_leg_that_kicked_off_says_so_with_its_name(monkeypatch):
    past = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=5)
    calls = []
    monkeypatch.setattr(A, "pool", lambda days=5, **k: calls.append(days) or pd.DataFrame([NBA], columns=A.COLS))
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.session_state["acc_legs"] = [NBA["key"], EPL["key"]]
    at.session_state["mix_seen_legs"] = {EPL["key"]: {"match": "Arsenal vs Everton", "competition": "Premier League",
                                                      "selection": "Over 2.5", "t": past}}
    at.run()
    text = _text(at)
    assert not at.exception and not at.success
    assert "Arsenal vs Everton · Premier League" in text and "Selection: Over 2.5" in text
    assert f"It kicked off at {M.kickoff_gh(past)} (Ghana time)" in text and "Blocked: missing leg" in text


def test_leg_that_drops_out_after_being_seen_is_still_named(monkeypatch):
    rows = [NBA, EPL]
    monkeypatch.setattr(A, "pool", lambda days=5, **k: pd.DataFrame(rows, columns=A.COLS))
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.session_state["acc_legs"] = [NBA["key"], EPL["key"]]
    at.run()
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    at.text_input(key=f"mix_odds_{EPL['key']}").input("1.80").run()
    assert at.success
    rows.remove(EPL)                                                    # the leg leaves the upcoming list
    st.cache_data.clear()
    at.run()
    assert not at.exception and not at.success and not _combined_shown(at)
    assert "Arsenal vs Everton · England - Premier League" in _text(at)
    assert "no longer in the app's list of upcoming games" in _text(at)


def test_naive_kickoff_is_shown_in_ghana_time(monkeypatch):
    naive = {**EPL, "t": pd.Timestamp("2030-01-05 20:00:00")}            # no timezone: read as UTC
    at, _ = _page(monkeypatch, [naive], [EPL["key"]])
    assert f"Kick-off (Ghana time): {M.kickoff_gh(T)}" in _text(at)
    assert at.dataframe[0].value["Kick-off (Ghana)"].tolist() == [M.kickoff_gh(T)]
    at.text_input(key=f"mix_odds_{EPL['key']}").input("1.80").run()
    assert at.success                                                    # a naive time is still a valid time


def test_malformed_leg_data_blocks_the_slip_without_crashing(monkeypatch):
    broken = {**_row("seriea:7:home", "Soccer", None, "Home win", "home", 0.8, 1.5), "prob": "abc"}
    legs = [NBA["key"], broken["key"], None, ""]
    at, _ = _page(monkeypatch, [NBA, broken], legs)
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    text = _text(at)
    assert not at.exception and not at.success and not _combined_shown(at)
    assert "2 picked leg(s) are missing from the slip" in text and "1 leg(s) are blocked" in text
    assert text.count("The saved selection is unreadable") == 2
    assert at.text_input(key=f"mix_odds_{broken['key']}").disabled
    assert at.session_state["acc_legs"] == legs


@pytest.mark.parametrize("problem", ["missing", "unsupported", "not_found", "no_kickoff", "invalid_odds",
                                     "no_odds", "malformed"])
def test_ready_stays_blocked_whenever_any_picked_leg_fails(monkeypatch, problem):
    bad = {"missing": None, "unsupported": NHL, "not_found": EPL, "no_kickoff": NO_TIME, "invalid_odds": EPL,
           "no_odds": EPL, "malformed": {**EPL, "side": None}}[problem]
    rows = [NBA] + ([bad] if bad is not None else [])
    legs = [NBA["key"], bad["key"] if bad is not None else GONE]
    at, _ = _page(monkeypatch, rows, legs)
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    if bad is not None and problem != "no_odds" and not at.text_input(key=f"mix_odds_{bad['key']}").disabled:
        at.text_input(key=f"mix_odds_{bad['key']}").input("0" if problem == "invalid_odds" else "1.80").run()
    if problem == "not_found":
        at.checkbox(key=f"mix_nf_{EPL['key']}").check().run()
    assert not at.exception and not at.success and not _combined_shown(at) and "Not ready" in _text(at)


def test_partial_totals_are_never_shown_as_the_whole_slip(monkeypatch):
    at, _ = _page(monkeypatch, [NBA, EPL], [NBA["key"], EPL["key"]])
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    assert not _combined_shown(at)
    assert "shown only once every picked leg is ready" in _text(at)
    assert "The slip is not ready until every leg has its odds" in _text(at)
    at.text_input(key=f"mix_odds_{EPL['key']}").input("1.80").run()
    assert at.success and _combined_shown(at)
    assert _metric(at, "Combined SportyBet odds (you entered)") == f"{1.45 * 1.80:.2f}"
    assert "Legs to add on SportyBet" in _text(at) and "The slip is not ready" not in _text(at)
    at, _ = _page(monkeypatch, [NBA, EPL, NHL], [NBA["key"], EPL["key"], NHL["key"]])                  # one is blocked
    assert "The slip is not ready, so this is not the whole slip" in _text(at) and "Bruins" not in at.code[0].value


def _app_with_legs(monkeypatch, calls):
    pool = pd.DataFrame([{**r, "t": SOON} for r in (NBA, EPL, NHL)], columns=A.COLS)

    def fake_pool(days=5, **k):
        calls.append(days)
        return pool
    monkeypatch.setattr(A, "pool", fake_pool)
    monkeypatch.setattr(A, "history_check", lambda *a, **k: None)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.switch_page("app_pages/accumulator.py").run()
    assert not at.exception, at.exception
    return at


def test_typed_sportybet_odds_survive_leaving_the_page(db_path, monkeypatch):
    at = _app_with_legs(monkeypatch, [])
    at.button(key=f"acc_add_{NBA['key']}").click().run()
    at.button(key=f"acc_add_{EPL['key']}").click().run()
    at.switch_page("app_pages/mixed_slip.py").run()
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    at.checkbox(key=f"mix_nf_{EPL['key']}").check().run()
    at.switch_page("app_pages/accumulator.py").run()
    assert not at.exception, at.exception
    at.switch_page("app_pages/mixed_slip.py").run()
    assert not at.exception, at.exception
    assert at.text_input(key=f"mix_odds_{NBA['key']}").value == "1.45"
    assert at.checkbox(key=f"mix_nf_{EPL['key']}").value is True
    assert "Marked as not found on SportyBet" in _text(at)
    assert not any(w.value.startswith("The widget with key") for w in at.warning)   # no Streamlit state warning


def test_day_window_is_kept_and_other_accumulator_settings_reset_as_before(db_path, monkeypatch):
    calls = []
    at = _app_with_legs(monkeypatch, calls)
    at.select_slider(key="acc_days").set_value(2).run()
    at.slider(key="acc_min").set_value(0.72).run()          # NBA (0.72) still listed
    at.button(key=f"acc_add_{NBA['key']}").click().run()
    calls.clear()
    st.cache_data.clear()            # the pages share one cached pool: make the slip page fetch its own window
    at.switch_page("app_pages/mixed_slip.py").run()
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()      # reruns on this page keep the window
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.50").run()
    assert not at.exception and calls and at.session_state["acc_days"] == 2
    at.switch_page("app_pages/accumulator.py").run()
    assert not at.exception, at.exception
    assert at.select_slider(key="acc_days").value == 2                  # the approved change
    assert at.slider(key="acc_min").value == 0.70                       # unchanged: still resets, as before
    assert at.session_state["acc_legs"] == [NBA["key"]]
    assert not any(w.value.startswith("The widget with key") for w in at.warning)


@pytest.fixture
def gated(db_path, monkeypatch, tmp_path):
    from nba_edge import access
    from nba_edge.ui import password_gate
    monkeypatch.setenv(password_gate.SECRET, "owner-pass-1")
    monkeypatch.setenv(access.PRO_SECRET, "pro-pass-2")
    monkeypatch.setenv("NBA_EDGE_NOTES_PATH", str(tmp_path / "notes.json"))
    monkeypatch.delenv("NBA_EDGE_STORAGE_REPO", raising=False)
    monkeypatch.setattr(A, "pool", lambda days=5, **k: pd.DataFrame([NBA], columns=A.COLS))
    return db_path


def _login(password: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.text_input[0].input(password)
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


def test_personal_session_opens_the_slip_and_pro_keeps_its_own_pages(gated):
    """The slip is a personal-workspace page, like the Accumulator Builder whose legs it uses. A personal session is
    never blocked from it; a Pro session keeps every Pro page and gets no slip, exactly as with the Accumulator."""
    from nba_edge import access
    owner = _login("owner-pass-1")
    owner.session_state["acc_legs"] = [NBA["key"]]
    owner.switch_page("app_pages/mixed_slip.py").run()
    assert not owner.exception and not any("personal workspace" in e.value for e in owner.error)
    assert "Home: Boston Celtics" in _text(owner)
    pro = _login("pro-pass-2")
    for p in access.PRO_PAGES:                                          # Pro pages are not blocked by this change
        pro.switch_page(f"app_pages/{p}.py").run()
        assert not pro.exception and not pro.error, (p, [e.value for e in pro.error])
    for p in ("accumulator", "mixed_slip"):                             # personal-only, same as before
        with pytest.raises(ValueError, match="Could not find a navigation page"):
            pro.switch_page(f"app_pages/{p}.py")
    page = AppTest.from_file(PAGE, default_timeout=60)
    page.session_state[access.ROLE_KEY] = access.PRO
    page.session_state["acc_legs"] = [NBA["key"]]
    page.run()
    assert [e.value for e in page.error] == ["This section is part of the personal workspace."]
    assert not page.metric and not page.text_input


# ------------------------------------------------------------------ an NBA pick that switches teams

KNICKS = {**NBA, "market": "New York Knicks to win", "side": "away", "prob": 0.55, "price": 2.10}


def _switchable(monkeypatch, rows):
    monkeypatch.setattr(A, "pool", lambda days=5, **k: pd.DataFrame(list(rows), columns=A.COLS))
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.session_state["acc_legs"] = [NBA["key"], EPL["key"]]
    at.run()
    assert not at.exception, at.exception
    return at


def _refresh(at, rows, new_rows):
    rows[:] = new_rows                                                  # a refreshed prediction
    st.cache_data.clear()
    at.run()
    assert not at.exception, at.exception


def test_celtics_pick_switching_to_knicks_clears_odds_and_blocks_ready(monkeypatch):
    rows = [NBA, EPL]
    at = _switchable(monkeypatch, rows)
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    at.text_input(key=f"mix_odds_{EPL['key']}").input("1.80").run()
    assert at.success                                                   # Celtics + Over 2.5 ready
    _refresh(at, rows, [KNICKS, EPL])
    text = _text(at)
    assert not at.success and not _combined_shown(at)
    assert "The app's pick changed from Home: Boston Celtics to Away: New York Knicks" in text
    assert "The old SportyBet odds were cleared" in text and "Selection: Away: New York Knicks" in text
    assert at.text_input(key=f"mix_odds_{NBA['key']}").value == ""      # Celtics odds never move to the Knicks
    assert at.session_state["mix_saved_odds"].get(NBA["key"], {}).get("value", "") == ""
    assert at.dataframe[0].value["Status"].tolist() == ["Blocked: pick changed", "Ready"]
    assert at.text_input(key=f"mix_odds_{EPL['key']}").value == "1.80"  # the football leg is untouched
    at.run()                                                            # a plain rerun keeps it blocked
    assert not at.success and "Blocked: pick changed" in _text(at)


def test_fresh_odds_for_the_new_team_are_needed_before_ready_returns(monkeypatch):
    rows = [NBA, EPL]
    at = _switchable(monkeypatch, rows)
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    at.text_input(key=f"mix_odds_{EPL['key']}").input("1.80").run()
    _refresh(at, rows, [KNICKS, EPL])
    assert not at.success
    at.text_input(key=f"mix_odds_{NBA['key']}").input("2.10").run()      # fresh odds typed for the Knicks
    assert not at.exception and at.success and _combined_shown(at)
    assert "The SportyBet odds now entered are for Away: New York Knicks" in _text(at)
    assert _metric(at, "Combined SportyBet odds (you entered)") == f"{2.10 * 1.80:.2f}"


def test_switch_while_away_never_restores_the_old_teams_odds(db_path, monkeypatch):
    rows = [NBA, EPL]
    monkeypatch.setattr(A, "pool", lambda days=5, **k: pd.DataFrame(list(rows), columns=A.COLS))
    monkeypatch.setattr(A, "history_check", lambda *a, **k: None)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.switch_page("app_pages/accumulator.py").run()
    at.button(key=f"acc_add_{NBA['key']}").click().run()
    at.switch_page("app_pages/mixed_slip.py").run()
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    at.switch_page("app_pages/accumulator.py").run()
    rows[:] = [KNICKS, EPL]                                             # the pick switches while away
    st.cache_data.clear()
    at.switch_page("app_pages/mixed_slip.py").run()
    assert not at.exception, at.exception
    assert at.text_input(key=f"mix_odds_{NBA['key']}").value == ""
    assert "changed from Home: Boston Celtics to Away: New York Knicks" in _text(at) and not at.success


def test_unchanged_nba_pick_keeps_its_odds(monkeypatch):
    rows = [NBA, EPL]
    at = _switchable(monkeypatch, rows)
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    at.text_input(key=f"mix_odds_{EPL['key']}").input("1.80").run()
    _refresh(at, rows, [{**NBA, "prob": 0.68, "price": 1.50}, EPL])      # refreshed, still the Celtics
    assert not at.exception and at.success
    assert at.text_input(key=f"mix_odds_{NBA['key']}").value == "1.45"
    assert "pick changed" not in _text(at)


def test_football_selections_are_unaffected_by_refreshes(monkeypatch):
    rows = [NBA, EPL]
    at = _switchable(monkeypatch, rows)
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.45").run()
    at.text_input(key=f"mix_odds_{EPL['key']}").input("1.80").run()
    _refresh(at, rows, [NBA, {**EPL, "prob": 0.64, "price": 1.78}])      # football leg refreshed (same pick)
    assert not at.exception and at.success
    assert at.text_input(key=f"mix_odds_{EPL['key']}").value == "1.80"
    assert "pick changed" not in _text(at)
    assert at.dataframe[0].value["Status"].tolist() == ["Ready", "Ready"]


# ---------------------------------------------------------------- phase 3: booking code paste and saved slips

def _ready(monkeypatch):
    at, _ = _page(monkeypatch, [NBA, EPL], [NBA["key"], EPL["key"]])
    at.text_input(key=f"mix_odds_{NBA['key']}").input("1.50").run()
    at.text_input(key=f"mix_odds_{EPL['key']}").input("1.80").run()
    assert at.success and not at.exception
    return at


def _save(at, code, stake=None):
    at.text_input(key="mix_booking_code").input(code)
    if stake is not None:
        at.number_input(key="mix_stake").set_value(stake)
    at.button(key="mix_save").click().run()
    assert not at.exception, at.exception
    return at


def test_save_section_only_when_the_slip_is_ready(monkeypatch):
    at, _ = _page(monkeypatch, [NBA, EPL], [NBA["key"], EPL["key"]])
    assert not [t for t in at.text_input if t.key == "mix_booking_code"]
    assert "Saved slips" in [h.value for h in at.subheader] and "No saved slips yet" in _text(at)
    at = _ready(monkeypatch)
    assert at.text_input(key="mix_booking_code").value == "" and not at.button(key="mix_save").disabled
    assert "does not check it with SportyBet and never creates one" in _text(at)


def test_saving_a_ready_slip_stores_the_code_and_lists_it(monkeypatch, db_path, _slips_file):
    at = _save(_ready(monkeypatch), "  SB7Q2K  ", 20)
    assert "Saved booking code SB7Q2K." in _text(at)
    assert at.text_input(key="mix_booking_code").value == ""            # field cleared for the next slip
    (rec,) = S.load()
    assert rec["booking_code"] == "SB7Q2K" and rec["stake"] == 20 and rec["booking_code_verified"] is False
    assert [x["key"] for x in rec["legs"]] == [NBA["key"], EPL["key"]]
    assert [x["sportybet_odds"] for x in rec["legs"]] == [1.5, 1.8] and rec["legs"][0]["reference_price"] == 1.45
    assert "SB7Q2K" in [c.value for c in at.code]
    links = [e.proto.url for e in at.get("link_button")]                # opens SportyBet with the code to load, or WhatsApp
    picks = ["Boston Celtics to win · Boston Celtics vs New York Knicks", "Over 2.5 · Arsenal vs Everton"]
    said = share.code("SportyBet Ghana", "SB7Q2K", picks, f"{1.5 * 1.8:.2f}", "https://www.sportybet.com/gh/?shareCode=SB7Q2K")
    assert links == ["https://www.sportybet.com/gh/?shareCode=SB7Q2K", share.whatsapp(said)]
    text = _text(at)
    assert "Not checked with SportyBet" in text and "No result yet" in text
    legs = next(d.value for d in at.dataframe if "App result (provisional)" in d.value.columns)
    assert legs["App result (provisional)"].tolist() == ["No result yet", "No result yet"]
    assert legs["Sport"].tolist() == ["Basketball", "Football"]
    assert at.session_state["acc_legs"] == [NBA["key"], EPL["key"]]   # the Accumulator selection is unchanged
    at.button(key="mix_save").click().run()                             # a second tap after saving does nothing
    assert len(S.load()) == 1 and not at.error


def test_duplicate_or_blank_codes_are_refused(monkeypatch, db_path):
    at = _save(_ready(monkeypatch), "SB7Q2K")
    at = _save(at, "SB7Q2K")
    assert any("already saved" in e.value for e in at.error) and len(S.load()) == 1
    at = _save(at, "two codes")
    assert any("doesn't look like one booking code" in e.value for e in at.error) and len(S.load()) == 1


def test_same_selections_under_a_new_code_warn(monkeypatch, db_path):
    at = _save(_save(_ready(monkeypatch), "SB7Q2K"), "SB9X1Z")
    assert any("same selections before under booking code SB7Q2K" in w.value for w in at.warning)
    assert {r["booking_code"] for r in S.load()} == {"SB7Q2K", "SB9X1Z"}


def test_saving_is_off_without_the_write_token(monkeypatch):
    monkeypatch.setattr(S, "can_save", lambda: False)
    at = _ready(monkeypatch)
    assert at.button(key="mix_save").disabled and at.text_input(key="mix_booking_code").disabled
    assert "needs the NBA_EDGE_STORAGE_WRITE_TOKEN secret" in _text(at)


def test_saved_slips_show_without_picked_legs_and_can_be_removed(monkeypatch, db_path):
    _save(_ready(monkeypatch), "SB7Q2K")
    (rec,) = S.load()
    at, calls = _page(monkeypatch, [NBA, EPL], [])
    assert "No legs picked yet" in _text(at) and calls == []
    assert "SB7Q2K" in [c.value for c in at.code]
    at.button(key=f"mix_remove_{rec['id']}").click().run()
    assert not at.exception and "Removed booking code SB7Q2K" in _text(at)
    assert S.load() == [] and S.load(include_removed=True)[0]["removed_at"]
    assert "SB7Q2K" not in [c.value for c in at.code]


def test_settled_slip_shows_result_and_estimated_return(monkeypatch, db_path):
    _save(_ready(monkeypatch), "SB7Q2K", 10)
    monkeypatch.setattr(M, "settle", lambda records, db_path=None: [
        {**r, "status": "won", "legs": [{**x, "status": "won"} for x in r["legs"]], "legs_won": 2,
         "return": 27.0, "return_source": "estimated", "profit": 17.0} for r in records])
    at, _ = _page(monkeypatch, [NBA, EPL], [])
    assert "Won (provisional)" in _text(at) and "Every result here is provisional" in _text(at)
    assert _metric(at, "Return (estimated, provisional)") == "27.00" and _metric(at, "Profit/loss") == "+17.00"


@pytest.mark.parametrize("slip_status", ["won", "pending"])
def test_a_void_leg_keeps_the_result_provisional_with_no_return(monkeypatch, db_path, slip_status):
    """The app voids some markets SportyBet may settle (e.g. a cup game decided in extra time): never "Won", no
    estimated return, and a clear note to check the slip on SportyBet."""
    _save(_ready(monkeypatch), "SB7Q2K", 10)
    monkeypatch.setattr(M, "settle", lambda records, db_path=None: [
        {**r, "status": slip_status, "legs_won": 1, "return": 27.0, "return_source": "estimated", "profit": 17.0,
         "legs": [{**r["legs"][0], "status": "won"}, {**r["legs"][1], "status": "void"}]} for r in records])
    at, _ = _page(monkeypatch, [NBA, EPL], [])
    text = _text(at)
    assert "Provisional: a leg is void" in text and "Won (provisional)" not in text
    assert any("SportyBet may settle it differently" in w.value for w in at.warning)
    assert not [m for m in at.metric if m.label.startswith("Return") or m.label == "Profit/loss"]
    legs = next(d.value for d in at.dataframe if "App result (provisional)" in d.value.columns)
    assert legs["App result (provisional)"].tolist() == ["Won (provisional)", "Void (provisional)"]


def test_lost_slip_with_a_void_leg_stays_lost_and_provisional(monkeypatch, db_path):
    _save(_ready(monkeypatch), "SB7Q2K", 10)
    monkeypatch.setattr(M, "settle", lambda records, db_path=None: [
        {**r, "status": "lost", "legs_won": 0, "return": 0.0, "return_source": "estimated", "profit": -10.0,
         "legs": [{**r["legs"][0], "status": "lost"}, {**r["legs"][1], "status": "void"}]} for r in records])
    at, _ = _page(monkeypatch, [NBA, EPL], [])
    assert "Lost (provisional)" in _text(at)
    assert any("SportyBet may settle it differently" in w.value for w in at.warning)


def test_unreadable_saved_slips_pause_saving_and_overwrite_nothing(monkeypatch, _slips_file):
    _slips_file.write_text("{broken", encoding="utf-8")
    at = _ready(monkeypatch)
    assert any("can't be read right now" in e.value for e in at.error)
    assert at.button(key="mix_save").disabled
    assert _slips_file.read_text(encoding="utf-8") == "{broken"



# ---------------------------------------------------------------- phase 4: actual return from SportyBet

def test_entering_the_actual_return_replaces_the_estimate(monkeypatch, db_path):
    _save(_ready(monkeypatch), "SB7Q2K", 10)
    (rec,) = S.load()
    real = M.settle
    monkeypatch.setattr(M, "settle", lambda records, db_path=None: [
        {**s, "status": "won", "legs_won": 2, "legs": [{**x, "status": "won"} for x in s["legs"]],
         **({} if s["return_source"] == "entered" else
            {"return": 27.0, "return_source": "estimated", "profit": 17.0})}
        for s in real(records, db_path)])
    at, _ = _page(monkeypatch, [NBA, EPL], [])
    assert _metric(at, "Return (estimated, provisional)") == "27.00"
    at.number_input(key=f"mix_return_{rec['id']}").set_value(25.5)
    at.button(key=f"mix_return_save_{rec['id']}").click().run()
    assert not at.exception and "Saved a return of 25.50 for booking code SB7Q2K." in _text(at)
    assert S.load()[0]["actual_return"] == 25.5
    assert _metric(at, "Return (from SportyBet, you entered)") == "25.50" and _metric(at, "Profit/loss") == "+15.50"
    at.button(key=f"mix_return_clear_{rec['id']}").click().run()
    assert not at.exception and S.load()[0]["actual_return"] is None
    assert _metric(at, "Return (estimated, provisional)") == "27.00"


def test_entered_return_shows_even_with_a_void_leg_or_no_stake(monkeypatch, db_path):
    _save(_ready(monkeypatch), "SB7Q2K")                                  # no stake
    (rec,) = S.load()
    S.set_return(rec["id"], 12)
    monkeypatch.setattr(M, "settle", lambda records, db_path=None: [
        {**r, "status": "won", "legs_won": 1, "return": 12.0, "return_source": "entered", "profit": None,
         "legs": [{**r["legs"][0], "status": "won"}, {**r["legs"][1], "status": "void"}]} for r in records])
    at, _ = _page(monkeypatch, [NBA, EPL], [])
    assert _metric(at, "Return (from SportyBet, you entered)") == "12.00"
    assert not [m for m in at.metric if m.label == "Profit/loss"]


def test_save_return_without_an_amount_changes_nothing(monkeypatch, db_path, _slips_file):
    _save(_ready(monkeypatch), "SB7Q2K", 10)
    (rec,) = S.load()
    before = _slips_file.read_text(encoding="utf-8")
    at, _ = _page(monkeypatch, [NBA, EPL], [])
    assert not [b for b in at.button if b.key == f"mix_return_clear_{rec['id']}"]
    at.button(key=f"mix_return_save_{rec['id']}").click().run()
    assert any("Type the amount SportyBet paid first" in e.value for e in at.error)
    assert _slips_file.read_text(encoding="utf-8") == before


def test_the_stake_can_be_entered_or_changed_later(monkeypatch, db_path):
    _save(_ready(monkeypatch), "SB7Q2K")                                  # no stake
    (rec,) = S.load()
    at, _ = _page(monkeypatch, [NBA, EPL], [])
    assert not [m for m in at.metric if m.label == "Stake"] and not [b for b in at.button if b.key == f"mix_stake_clear_{rec['id']}"]
    for amount in (10, 25.5):
        at.number_input(key=f"mix_stake_{rec['id']}").set_value(amount)
        at.button(key=f"mix_stake_save_{rec['id']}").click().run()
        assert not at.exception and f"Saved a stake of {amount:.2f} for booking code SB7Q2K." in _text(at)
        assert _metric(at, "Stake") == f"{amount:.2f}" and S.load() == [{**rec, "stake": amount}]


def test_a_slip_with_a_result_is_not_sent_any_more(monkeypatch, db_path):
    _save(_ready(monkeypatch), "SB7Q2K")
    real = M.settle
    for status, sent in (("pending", True), ("won", False), ("lost", False), ("void", False)):
        monkeypatch.setattr(M, "settle", lambda records, db_path=None, s=status: [{**r, "status": s} for r in real(records, db_path)])
        at, _ = _page(monkeypatch, [NBA, EPL], [])
        assert [e.proto.label for e in at.get("link_button")] == ["Open on SportyBet"] + ["WhatsApp"] * sent


def test_stake_entry_is_off_without_the_write_token(monkeypatch, db_path):
    _save(_ready(monkeypatch), "SB7Q2K", 10)
    (rec,) = S.load()
    monkeypatch.setattr(S, "can_save", lambda: False)
    at, _ = _page(monkeypatch, [NBA, EPL], [])
    assert at.number_input(key=f"mix_stake_{rec['id']}").disabled
    assert at.button(key=f"mix_stake_save_{rec['id']}").disabled and at.button(key=f"mix_stake_clear_{rec['id']}").disabled


def test_return_entry_is_off_without_the_write_token(monkeypatch, db_path):
    _save(_ready(monkeypatch), "SB7Q2K", 10)
    (rec,) = S.load()
    monkeypatch.setattr(S, "can_save", lambda: False)
    at, _ = _page(monkeypatch, [NBA, EPL], [])
    assert at.number_input(key=f"mix_return_{rec['id']}").disabled
    assert at.button(key=f"mix_return_save_{rec['id']}").disabled


def test_failed_return_save_says_nothing_was_saved(monkeypatch, db_path):
    _save(_ready(monkeypatch), "SB7Q2K", 10)
    (rec,) = S.load()

    def fail(slip_id, amount):
        raise S.StoreError("network error")
    at, _ = _page(monkeypatch, [NBA, EPL], [])
    monkeypatch.setattr(S, "set_return", fail)
    at.number_input(key=f"mix_return_{rec['id']}").set_value(5)
    at.button(key=f"mix_return_save_{rec['id']}").click().run()
    assert any("Nothing was saved. network error" in e.value for e in at.error)
    assert S.load()[0]["actual_return"] is None
