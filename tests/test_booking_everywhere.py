"""A booking code from every page that shows picks: the bar that leads from the picked legs to Booking Codes, the Add buttons of the pages
that had none, and what is said about picks that can't be in a code. Invented games, chances and prices only. The provider is the mock of
test_booking_codes; no test uses the network."""
# ruff: noqa: F811 - the fixtures come from other test files

from __future__ import annotations

import re
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import access
from nba_edge import accumulator as A
from nba_edge import price_check as PC
from nba_edge import sportybet_names as N
from nba_edge.booking import workflow as W
from nba_edge.db import get_connection
from nba_edge.leagues import LEAGUES
from nba_edge.markets.ingest import ingest
from nba_edge.ui import glass, slip, spotlight
from tests import test_booking_browser as BB
from tests import test_booking_page as BP
from tests import test_risky_picks as RP
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_booking_codes import provider  # noqa: F401
from tests.test_booking_page import _started_anew, fixtures  # noqa: F401
from tests.test_college_over_under import _put
from tests.test_college_over_under import db as college  # noqa: F401 - tonight's college games
from tests.test_ghana_time import late  # noqa: F401 - 23:59 today in New York
from tests.test_market_evidence import BOS, LAL, Book, _fixture
from tests.test_market_evidence import edb as edb  # noqa: PLC0414 - a database with NBA teams
from tests.test_mixed_slip_page import _login, gated  # noqa: F401 - the app behind its passwords
from tests.test_navigation import _app, _bar, _captions, _go, _labels, _leg, _links, _picks, _use
from tests.test_sportybet_names_shown import (  # noqa: F401
    KEY,
    SPORTY,
    _all,
    _open,
    _own_files,
    _stored,
    db,
)
from tests.test_tennis import board, played  # noqa: F401 - tennis matches to come, and yesterday's
from tests.test_terminal import _nba

ROOT = Path(__file__).resolve().parent.parent
GID = "0022600999"                                            # the NBA game of _night
CODE = "Get a booking code"
ADD = re.compile(r"_add_")


def _bars(at) -> list[tuple[str, str]]:
    """(page, label) of the bar with the picked legs: at most one."""
    return [(page, label) for page, label in _links(at) if label.endswith(f"** · {CODE}")]


def _reads(monkeypatch) -> list:
    """How often the pool is collected from now on. (An error in the pool would not do: every page with cards goes on without it.)"""
    calls, real = [], A.pool
    monkeypatch.setattr(A, "pool", lambda *a, **k: calls.append(1) or real(*a, **k))
    st.cache_data.clear()
    return calls


def _adds(at) -> dict[str, tuple]:
    """The Add buttons of a page: {key: (label, disabled)}."""
    return {k: v for k, v in _labels(at).items() if ADD.search(k or "")}


# ---------------------------------------------------------------- which picks can be in a code
def test_the_sports_with_codes_are_those_that_booking_codes_can_look_up():
    assert set(slip.CODES) == set(W.PROVIDER_SPORT) and not set(slip.CODES) & set(slip.NO_CODES)
    assert {slip.sport(f"{league}:1:x") for league in ["nba", *LEAGUES]} == {*slip.CODES, *slip.NO_CODES}


def test_a_leg_says_its_sport_by_itself(college):
    """The bar is on every page and does not wait for the pool, so it reads the sport from the key. The pool calls it the same."""
    for league in ("nhl", "nfl"):
        _put(college, league, "Boston", "Toronto", t=pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=5), p=.6, league=league)
    p = A.pool(30)
    assert {k: slip.sport(k) for k in p["key"]} == dict(zip(p["key"], p["sport"], strict=True))
    assert set(p["sport"]) >= {"NCAAB", "NHL", "NFL"}
    assert {slip.sport(f"{x}:1:home") for x, c in LEAGUES.items() if c.get("three_way")} == {"Soccer"}
    assert slip.sport("nba:1:pick") == "NBA" and slip.sport("atp:1:pick") == slip.sport("wta:1:pick") == "Tennis"
    for odd in ("", ":", "xyz:1:home", "NBA:1:pick", "home"):
        assert slip.sport(odd) is None and slip.bookable([odd]) == []


@pytest.mark.parametrize(("sports", "says"), [
    ([], ""), (["Soccer", "NBA", "NCAAB"], ""), (["NHL"], "No booking codes for the NHL yet."),
    (["Soccer", "Tennis", "NFL", "NFL"], "No booking codes for the NFL and tennis yet."),
    (["Tennis", "NHL", "NFL"], "No booking codes for the NFL, the NHL and tennis yet.")])
def test_the_sports_without_codes_are_named(sports, says):
    assert slip.no_codes(sports) == says


# ---------------------------------------------------------------- the bar
EPL, NBA_, COLLEGE, HOCKEY, NFL_, TENNIS = "epl:1:o15", "nba:2:pick", "ncaab:3:points", "nhl:4:pick", "nfl:5:pick", "atp:6:pick"


@pytest.mark.parametrize(("legs", "says"), [
    ([EPL], "1 pick"), ([EPL, NBA_, COLLEGE], "3 picks"),
    ([EPL, NBA_, COLLEGE, HOCKEY, TENNIS], "3 of 5 picks"),
    ([NBA_, NFL_], "1 of 2 picks"), ([], None), ([HOCKEY, NFL_, TENNIS], None)])
def test_the_bar_says_how_many_of_the_picked_legs_can_be_in_a_code(db, legs, says):
    at = _app(acc_legs=legs)
    assert _bars(at) == ([("booking_codes", f"**{says}** · {CODE}")] if says else [])
    assert at.session_state["acc_legs"] == legs                                            # it changes nothing


def test_the_bar_is_on_every_page_but_booking_codes(db):
    at = _app(acc_legs=[f"{KEY}:home", f"{KEY}:o15"])
    for page in ("today", "terminal_predictions", "accumulator", "mixed_slip", "search", "best_markets", "goals_screener", "risky_picks",
                 "tennis", "leagues", "price_check", "ai_operator", "terminal_performance"):
        assert _bars(_go(at, page)) == [("booking_codes", f"**2 picks** · {CODE}")], page
        order = [label for _, label in _links(at)]
        assert order[4] == "More" and order[5].endswith(CODE), page                        # after the tabs, before the page
    assert _bars(_go(at, "booking_codes")) == []                                           # there already
    assert "Owner only" in _all(at)                                                        # and the door is as closed as ever
    assert _bars(_go(at, "today")) != []


def test_the_bar_follows_every_tap(db):
    at = _app()
    assert not _bars(at)
    at.button(key=f"home_add_{KEY}:o15").click().run()
    assert _bars(at) == [("booking_codes", f"**1 pick** · {CODE}")] and _bar(at)["Builder"] == "Builder :orange-badge[1]"
    at.button(key="home_best_add_0_0").click().run()                                       # another pick of the match, on the same page
    assert _bars(at) == [("booking_codes", f"**2 picks** · {CODE}")]
    _go(at, "accumulator").button(key="acc_clear").click().run()
    assert not _bars(at)


def test_a_leg_whose_game_has_started_is_not_in_the_bar(db):
    minute = int(time.time() // 60)
    at = _app(acc_legs=[EPL, NBA_], **{slip.STARTS: {EPL: minute + 300, NBA_: minute - 1}})
    assert _bars(at) == [("booking_codes", f"**1 pick** · {CODE}")] and at.session_state["acc_legs"] == [EPL, NBA_]


def test_the_bar_needs_neither_the_pool_nor_the_provider(db, monkeypatch):
    at = _app(acc_legs=[EPL])
    reads = _reads(monkeypatch)
    assert len(_bars(_go(at, "terminal_performance"))) == 1 and reads == []
    assert _go(at, "accumulator").session_state["acc_legs"] == [] and reads == [1]         # the Builder reads it, and drops this leg
    assert not _bars(at.run())
    quiet = "import sys, nba_edge.ui.slip; sys.exit(any(m.startswith('nba_edge.booking') for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", quiet], cwd=ROOT, check=False).returncode == 0


def test_viewers_with_the_pro_password_have_no_bar(gated, monkeypatch):
    monkeypatch.setattr(slip, "_on_device", lambda: "nba:1:pick@0")
    pro = _login("pro-pass-2")
    assert not _bars(pro) and "booking_codes" not in [page for page, _ in _links(pro)]
    owner = _login("owner-pass-1")
    assert _bars(owner) == [("booking_codes", f"**1 pick** · {CODE}")]
    owner.session_state[access.PREVIEW_KEY] = True
    assert not _bars(owner.run()) and not owner.exception


# ---------------------------------------------------------------- Add buttons on the pages that had none
@pytest.mark.parametrize(("page", "session", "button", "leg", "says"), [
    ("terminal_overview", {}, "home_best_add_0_0", f"{KEY}:home", f"{SPORTY} to win"),
    ("search", {"search_q": "athletic"}, "search_cards_add_0_0", f"{KEY}:home", f"{SPORTY} to win"),
    ("price_check", {}, "pc_add_0", f"{KEY}:o25", "Over 2.5")])
def test_football_cards_add_their_pick(db, page, session, button, leg, says):
    before, at = _stored(db), _open(page, **session)
    assert at.button(key=button).label == f"Add: {says}"
    at.button(key=button).click().run()
    assert not at.exception and at.session_state["acc_legs"] == [leg] and at.button(key=button).label == f"Added: {says}"
    assert _open("accumulator", acc_legs=[leg]).button(key=f"acc_drop_{leg}")              # the Builder knows this leg
    at.button(key=button).click().run()
    assert at.session_state["acc_legs"] == [] and _stored(db) == before


def _night(edb, late, p) -> None:
    """One NBA game at 23:59 in New York: the model gives Boston ``p``, the bookmakers favour Boston."""
    before = late - timedelta(days=1)
    _fixture(edb, GID, BOS, LAL, tip=late)
    ingest(Book(GID, BOS, LAL, before), edb)
    _nba(edb, GID, BOS, LAL, p, tip=late, created_at=f"{before:%Y-%m-%dT%H:%M:%SZ}", pred_home_pts=114.0, pred_away_pts=110.0,
         pred_margin=4.0, margin_lo=-9.0, margin_hi=17.0, pred_total=224.0, total_lo=205.0, total_hi=243.0, uncertainty="medium")


NBA_PAGES = [("match_centre", f"mc_add_{GID}_0"), ("daily_games", f"dg_add_{GID}_0"), ("prediction_tracker", "tr_add_0_0"),
             ("dashboard", "spot_add_0"), ("terminal_overview", "home_best_add_0_0"), ("search", "search_cards_add_0_0"),
             ("price_check", "pc_add_0")]


def _nba_page(page, late) -> AppTest:
    day = (late - timedelta(hours=5)).date()
    return _go(_app(mc_day=day, dg_date=day, search_q="celtics", pc_sport="NBA"), page)


@pytest.mark.parametrize(("page", "button"), NBA_PAGES)
def test_nba_cards_add_their_winner(edb, late, page, button):
    _night(edb, late, .62)
    at = _nba_page(page, late)
    assert at.button(key=button).label == "Add: Boston Celtics to win" and not _bars(at)
    at.button(key=button).click().run()
    assert not at.exception and at.session_state["acc_legs"] == [f"nba:{GID}:pick"]
    assert at.button(key=button).label == "Added: Boston Celtics to win" and "No booking codes" not in _captions(at)
    assert _bars(at) == [("booking_codes", f"**1 pick** · {CODE}")]


@pytest.mark.parametrize(("page", "button"), NBA_PAGES[:4])
def test_pages_with_the_models_own_chance_add_the_models_winner(edb, late, page, button):
    """These four show the model's chance, not the combined one. So their pick is always the one that the Builder has."""
    _night(edb, late, .38)
    at = _nba_page(page, late)
    assert at.button(key=button).label == "Add: Los Angeles Lakers to win" and "The Builder has" not in _captions(at)


@pytest.mark.parametrize(("page", "date"), [("daily_games", "dg_date"), ("match_centre", "mc_day")])
def test_a_game_that_is_off_or_under_way_or_over_gets_no_button_and_the_pool_is_left_alone(edb, late, monkeypatch, page, date):
    _night(edb, late, .62)
    reads, here = _reads(monkeypatch), {date: (late - timedelta(hours=5)).date()}
    assert len(_adds(_open(page, **here))) == 1 and reads == [1]
    for change in ("status = 'postponed'", "status = 'final', home_score = 100, away_score = 90",
                   "status = 'scheduled', tipoff_utc = '2026-01-01T00:00:00Z'"):           # started, but the feed has not said so yet
        with get_connection(edb) as c:
            c.execute(f"UPDATE fixtures SET {change} WHERE game_id = ?", (GID,))
        st.cache_data.clear()
        at = _open(page, **here)
        assert "Boston Celtics" in _all(at) and not _adds(at) and reads == [1], change


def test_match_centre_has_no_add_buttons_for_pro_viewers(edb, late, monkeypatch):
    _night(edb, late, .62)
    reads, day = _reads(monkeypatch), (late - timedelta(hours=5)).date()
    monkeypatch.setattr(access, "current_role", lambda *a, **k: access.PRO)
    at = _open("match_centre", mc_day=day)
    assert "Boston Celtics" in _all(at) and not _adds(at) and "Add button" not in _captions(at) and reads == []
    monkeypatch.setattr(access, "current_role", lambda *a, **k: access.PERSONAL)
    assert len(_adds(_open("match_centre", mc_day=day))) == 1 and reads == [1]


def test_tennis_matches_found_by_the_search_can_be_added(played):
    at = _open("search", search_q="alva")                                                  # one to come, two of yesterday
    assert _labels(at) == {"search_tennis_add_0_0": ("Add: Ana Alvarez to win", False)}
    at.button(key="search_tennis_add_0_0").click().run()
    [leg] = at.session_state["acc_legs"]
    assert leg == "atp:30-1-2:pick" and slip.sport(leg) == A.pool(3).set_index("key").at[leg, "sport"] == "Tennis"
    assert "No booking codes for tennis yet." in _captions(at)


def test_the_prediction_tracker_keeps_every_card(edb, late):
    """Those of games still to come first, each with its button, then the others as before."""
    _night(edb, late, .62)
    cols = "created_at, model_version, model_kind, home_team_id, away_team_id"
    with get_connection(edb) as c:
        for game, day, start, home, away in (("NULL", "game_date", "tipoff_utc", "NYK", "MIA"),              # made by hand: no game
                                             ("'old'", "'2026-01-01'", "'2026-01-02T00:00:00Z'", "MIA", "NYK")):
            c.execute("INSERT INTO predictions(game_id, game_date, tipoff_utc, home_team, away_team, home_win_prob, away_win_prob, "
                      f"{cols}) SELECT {game}, {day}, {start}, '{home}', '{away}', .7, .3, {cols} FROM predictions LIMIT 1")
    at = _open("prediction_tracker")
    single, block = "".join(h.proto.body for h in at.get("html")), "".join(m.value for m in at.markdown)
    assert single.count('class="edge-card"') == 1 and "Boston Celtics" in single
    assert block.count('class="edge-card"') == 2 and "New York Knicks" in block and "Miami Heat" in block
    assert "Boston Celtics" not in block
    assert list(_adds(at)) == ["tr_add_0_0"]


# ---------------------------------------------------------------- Price Check: the app's own pick of the same kind
def test_price_check_knows_the_same_selection_in_the_pool(db):
    """Every choice of the page for the match, against the real pool: the same side with the same words, or none."""
    p = A.pool(2).set_index("key", drop=False)
    g = {"league": "laliga", "game_id": "up", "home": SPORTY, "away": "Barcelona", "p_home": .7, "goals": 2.9}
    seen = set()
    for market, picks in PC.markets("Football", g).items():
        for selection, name in picks.items():
            for line in PC.GOAL_LINES if market == "Goals over/under" else (None,):
                for key, side in PC.pool_pick("Football", g, market, selection, line):
                    row = p.loc[key]
                    assert row["side"] == side and key == f"{KEY}:{side}"
                    if line is not None:
                        assert row["market"] == f"{selection.title()} {line}"
                    elif market == "Match result":
                        assert N.row(row.to_dict())["market"] == ("Draw" if selection == "draw" else f"{name} to win")
                    seen.add(side)
    assert seen == set(p.loc[p["match_key"] == KEY, "side"]) - {"btts", "h1o05"} and len(seen) == 12


@pytest.mark.parametrize(("sport", "market", "selection", "line", "want"), [
    ("NBA", "Winner", "home", None, ("nba:7:pick", "home")), ("NBA", "Winner", "away", None, ("nba:7:pick", "away")),
    ("NBA", "Total points", "over", 220.5, None), ("NBA", "Handicap", "home", -5.5, None),
    ("Football", "Double chance", "home_draw", None, ("nba:7:dc1x", "dc1x")),
    ("Football", "Double chance", "home_away", None, ("nba:7:dc12", "dc12")),
    ("Football", "Double chance", "draw_away", None, ("nba:7:dcx2", "dcx2")),
    ("Football", "Goals over/under", "over", 0.5, ("nba:7:o05", "o05")),
    ("Football", "Goals over/under", "under", 5.5, ("nba:7:u55", "u55")),
    ("Football", "Goals over/under", "over", 3.5, None), ("Football", "Goals over/under", "under", 2.5, None),
    ("Football", "Match result", "yes", None, None), ("Football", "Corners", "over", 1.5, None)])
def test_price_check_offers_no_pick_of_another_kind(sport, market, selection, line, want):
    assert PC.pool_pick(sport, {"league": "nba", "game_id": "7"}, market, selection, line) == ([want] if want else [])


def _tip(db):
    """The kick-off of the match to come."""
    with get_connection(db) as c:
        return pd.Timestamp(c.execute("SELECT tipoff_utc FROM league_games WHERE game_id = 'up'").fetchone()[0]).to_pydatetime()


def test_price_check_says_why_there_is_no_button(db):
    none = "The app has no prediction of its own for this line, so no Add button."
    RP._match(db, "new", odds=(1.9, 3.4, 4.2), t=_tip(db), predicted=False)                # only the bookmaker's odds are stored
    with get_connection(db) as c:
        c.execute("UPDATE league_games SET updated_at = ? WHERE game_id = 'new'", (f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%dT%H:%M:%SZ}",))
    at = _open("price_check", pc_game_Football="up")
    assert _adds(at) == {"pc_add_0": ("Add: Over 2.5", False)} and none not in _captions(at)
    at.select_slider(key="pc_line_up").set_value(3.5).run()                                # the app predicts Under 3.5, not Over 3.5
    assert not at.exception and not _adds(at) and _captions(at).count(none) == 1
    at.selectbox(key="pc_game_Football").set_value("new").run()
    assert not at.exception and "Alpha" in _all(at) and not _adds(at) and _captions(at).count(none) == 1


# ---------------------------------------------------------------- Risky Picks: long shots stay under the app's own line of 50%
LONG = ("Long shots mostly have no Add button: the Accumulator Builder and Booking Codes only take picks that the app's model gives 50% "
        "or more.")


def test_risky_picks_have_a_button_only_from_half_on(db):
    at = RP._open(db)
    assert "edge-card" in "".join(m.value for m in at.markdown) and not _adds(at)
    assert _captions(at).count(LONG) == 1 and "Under 50%" not in _captions(at)             # said once, not under every card
    RP._match(db, "long", app=(.55, .25), odds=(2.6, 3.6, 2.6), t=_tip(db))                # the app gives it more than the bookmakers
    at = RP._open(db)
    [(key, label)] = _adds(at).items()
    assert label == ("Add: Alpha to win", False) and _captions(at).count(LONG) == 1
    at.button(key=key).click().run()
    assert not at.exception and at.session_state["acc_legs"] == ["epl:long:home"] and len(_bars(at)) == 1


def test_risky_picks_of_a_finished_day_say_nothing_about_buttons(db):
    with get_connection(db) as c:
        c.execute("UPDATE league_games SET status = 'final', home_score = 1, away_score = 1 WHERE game_id = 'up'")
    at = RP._open(db)
    assert "edge-card" in "".join(m.value for m in at.markdown) and LONG not in _captions(at) and not _adds(at)


def test_a_pick_of_risky_picks_from_half_on_can_be_added(monkeypatch):
    """A page like it: cards drawn by ``st.markdown``, and no word about the others under each of them."""
    def page():
        import pandas as pd
        import streamlit as st

        from nba_edge.ui import slip
        s = st.session_state
        room = slip.card_list(pd.DataFrame(s["rows"]), lambda r: f"<b>card {r['key']}</b>", lambda r: [(r["key"], r["side"])], "x",
                              draw=lambda card: st.markdown(card, unsafe_allow_html=True))
        slip.add_buttons(room, s["get"], say_low=False)
    rows = [_leg("epl:1:home", .52), _leg("epl:2:home", .41)]
    at = AppTest.from_function(page, default_timeout=30)
    at.session_state["rows"], at.session_state["get"] = rows, lambda: pd.DataFrame(rows, columns=A.COLS)
    at.run()
    assert not at.exception and _labels(at) == {"x_add_0_0": ("Add: Market home", False)} and not at.caption and not at.get("html")
    assert [m.value for m in at.markdown] == ["<b>card epl:1:home</b>", "<b>card epl:2:home</b>"]


# ---------------------------------------------------------------- the pick that a card shows
def _stored_pick(**new) -> dict:
    return {"sport": "Football", "league": "epl", "game_id": 9, "status": "prediction", "p_home": .5, "p_draw": .3, "p_away": .2,
            "combined_p_home": np.nan, **new}


@pytest.mark.parametrize(("row", "picks"), [
    ({}, [("epl:9:home", "home")]), ({"p_home": .2, "p_away": .5}, [("epl:9:away", "away")]),
    ({"p_home": .3, "p_draw": .4, "p_away": .3}, [("epl:9:draw", "draw")]), ({"p_draw": np.nan, "p_away": .6}, [("epl:9:away", "away")]),
    ({"p_home": np.nan, "p_draw": np.nan, "p_away": np.nan}, []), ({"status": "settled"}, []),
    ({"sport": "NBA", "league": "nba"}, [("nba:9:pick", "home")]), ({"sport": "NBA", "p_home": .49}, [("nba:9:pick", "away")]),
    ({"sport": "NBA", "p_home": .49, "combined_p_home": .55}, [("nba:9:pick", "home")]),
    ({"sport": "NBA", "p_home": .6, "combined_p_home": .4}, [("nba:9:pick", "away")]),
    ({"sport": "NBA", "p_home": np.nan}, []), ({"sport": "NBA", "status": "settled"}, [])])
def test_the_pick_of_a_stored_prediction_is_the_one_on_its_card(row, picks):
    assert slip.winner(_stored_pick(**row)) == picks


def test_only_cards_with_a_pick_collect_the_pool():
    nobody = lambda: pytest.fail("the pool was collected for nothing")                     # noqa: E731
    assert slip.add_buttons([([], "a", None), ([], "b", None)], nobody) is None
    assert [slip.nba("7", p) for p in (np.nan, .5, .4999)] == [[], [("nba:7:pick", "home")], [("nba:7:pick", "away")]]


def test_a_pick_without_booking_codes_says_so_once_it_is_picked():
    rows = [_leg("nhl:1:pick", .6, "NHL"), _leg("atp:2:pick", .7, "Tennis"), _leg("epl:3:home", .8)]
    at = _picks(rows)
    assert not at.caption
    for i, says in ((0, "No booking codes for the NHL yet."), (1, "No booking codes for tennis yet."), (2, None)):
        before = [c.value for c in at.caption]
        at.button(key=f"x_add_{i}_0").click().run()
        assert [c.value for c in at.caption] == before + ([says] if says else [])
    assert at.session_state["acc_legs"] == [r["key"] for r in rows]


# ---------------------------------------------------------------- the Builder and My Slips
def _named(at, text) -> list[tuple[str, str]]:
    return [(page, label) for page, label in _links(at) if text in label]


def test_the_builder_leads_to_a_code_for_its_legs(db, monkeypatch, mem_store):
    _use(monkeypatch, _leg("epl:1:home", .8, match="Alpha vs Beta"),
         _leg("nhl:2:pick", .7, "NHL", match="Boston @ Toronto") | {"market": "Toronto to win"})
    at = _go(_app(acc_legs=["epl:1:home"]), "accumulator")
    assert _named(at, "these legs") == [("booking_codes", f"{CODE} for these legs"),
                                        ("mixed_slip", "Put these legs on SportyBet (My Slips)")]
    assert "No booking codes" not in _captions(at)
    at = _go(_app(acc_legs=["epl:1:home", "nhl:2:pick"]), "accumulator")
    assert _named(at, "these legs")[0] == ("booking_codes", f"{CODE} for 1 of these legs")
    assert "No booking codes for the NHL yet. That leaves out Toronto to win." in _captions(at)
    at = _go(_app(acc_legs=["nhl:2:pick"]), "accumulator")
    assert not _named(at, "booking code") and "No booking codes for the NHL yet." in _captions(at)


def test_my_slips_leads_to_booking_codes_too(db, monkeypatch, mem_store):
    _use(monkeypatch, _leg("epl:1:home", .8, match="Alpha vs Beta"), _leg("nhl:2:pick", .7, "NHL"))
    at = _go(_app(acc_legs=["epl:1:home"]), "mixed_slip")
    assert _named(at, "Booking Codes") == [("booking_codes", "Or let Booking Codes make the code")]
    assert not _named(_go(_app(acc_legs=["nhl:2:pick"]), "mixed_slip"), "Booking Codes")
    assert not _named(_go(_app(), "mixed_slip"), "Booking Codes")


# ---------------------------------------------------------------- Booking Codes: picks that can't be in a code
def _mine(at) -> dict[str, str]:
    """What the page shows of each chosen pick: {key: html}."""
    out, html = {}, ""
    for e in at.main:
        html = e.value if getattr(e, "type", "") == "markdown" else html                   # the pick stands before its buttons
        if (getattr(e, "key", None) or "").startswith("bc_drop_"):
            out[e.key.removeprefix("bc_drop_")] = html
    return out


def test_a_pick_without_codes_is_named_before_anything_is_checked(monkeypatch, fixtures):
    at = BB._open(monkeypatch, rows=BB.MIXED, legs=["nhl:6:pick", "epl:1:o25", "nba:4:pick"])
    text = BP._text(at)
    assert "No booking codes for the NHL yet. Remove that pick below." in text and "**3 picks chosen**" in text
    assert {k: "No booking codes for the NHL yet." in html for k, html in _mine(at).items()} == {
        "nhl:6:pick": True, "epl:1:o25": False, "nba:4:pick": False}
    assert BB._marked(at) == {} and BP._button(at, "bc_tidy") is None                      # one pick has its own Remove
    assert not at.button(key="bc_check").disabled and fixtures.calls == []
    at.button(key="bc_check").click().run()                                                # and a check would still refuse it, unasked
    assert "1 pick did not pass" in at.error[0].value and fixtures.calls == [] and BP._button(at, "bc_generate_") is None
    at.button(key="bc_drop_nhl:6:pick").click().run()
    assert "No booking codes for the NHL yet. Remove" not in BP._text(at) and list(_mine(at)) == ["epl:1:o25", "nba:4:pick"]
    at.button(key="bc_check").click().run()
    assert BP._button(at, "bc_generate_") is not None and "/book" not in fixtures.paths()


def test_several_picks_that_cannot_be_used_go_with_one_tap(monkeypatch, fixtures):
    tennis = {**BB.MIXED[-1], "key": "atp:9:pick", "match_key": "atp:9", "sport": "Tennis", "match": "Sinner vs Ruud",
              "market": "Sinner to win"}
    at = BB._open(monkeypatch, rows=[*BB.MIXED, tennis], legs=["nhl:6:pick", "epl:1:o25", "atp:9:pick", "nba:4:pick"])
    assert "No booking codes for the NHL and tennis yet. Remove those picks below." in BP._text(at)
    tidy = BP._button(at, "bc_tidy")
    assert tidy.label == "Remove the 2 that can't be used"
    BB._data(monkeypatch, *BB.MIXED[2:], tennis)                                           # and now Arsenal's match is off the list as well
    tidy = BP._button(at.run(), "bc_tidy")
    assert tidy.label == "Remove the 3 that can't be used" and list(BB._marked(at)) == ["epl:1:o25"]
    tidy.click().run()
    assert BB._chosen(at) == ["nba:4:pick"] and BP._session(at)["acc_legs"] == ["nhl:6:pick", "epl:1:o25", "atp:9:pick", "nba:4:pick"]
    assert BP._button(at, "bc_tidy") is None and fixtures.calls == []


def test_a_pick_without_codes_that_is_gone_is_only_called_gone(monkeypatch, fixtures):
    at = BB._open(monkeypatch, rows=BB.MIXED, legs=["nhl:6:pick", "nba:4:pick"])
    BB._data(monkeypatch, *(r for r in BB.MIXED if r["sport"] != "NHL"))
    at.run()
    assert BB._marked(at) == {"nhl:6:pick": "Not available: The app's list doesn't have this pick right now."}
    assert "No booking codes for the NHL yet. Remove" not in BP._text(at) and "No booking codes" not in _mine(at)["nhl:6:pick"]


# ---------------------------------------------------------------- one way to draw a stored prediction
def test_an_older_answer_of_the_spotlight_has_no_button(monkeypatch):
    """Right after an update of the app the kept answer can still be one without the game's number."""
    monkeypatch.setattr(spotlight, "_tonight", lambda *a: {"picks": [{"pick_home": True}]})
    monkeypatch.setattr(spotlight, "html_for", lambda d: "<b>old</b>")
    assert spotlight.render() == []


def test_every_page_that_shows_stored_predictions_offers_to_add_them():
    assert not hasattr(glass, "prediction_cards") and not hasattr(glass, "prediction_cards_html")                # the cards without buttons
    pages = {p.stem: p.read_text(encoding="utf-8") for p in (ROOT / "app_pages").glob("*.py")}
    drawing = {name for name, code in pages.items() if re.search(r"glass\.prediction_card_html|cards\.prediction_card\b", code)}
    assert drawing >= {"terminal_overview", "terminal_predictions", "search", "prediction_tracker"}
    assert [name for name in sorted(drawing) if "slip.add_buttons(" not in pages[name]] == []
