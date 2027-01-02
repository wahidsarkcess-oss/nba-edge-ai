"""Getting around the app, mostly on a phone: the bar at the bottom, the tiles, the Add buttons under the cards, and the
picked legs, which every page shares and this device keeps. Invented games, chances and prices only."""

import re
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import accumulator as A
from nba_edge import best_markets as B
from nba_edge import mixed_slip as M
from nba_edge import price_check as PC
from nba_edge.db import get_connection
from nba_edge.leagues import goals, store
from nba_edge.markets.ingest import ingest
from nba_edge.system_operator import constraints
from nba_edge.system_operator import knowledge as K
from nba_edge.ui import slip, theme, tour
from nba_edge.ui import terminal_view as V
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_college_over_under import _put
from tests.test_college_over_under import db as college  # noqa: F401 - tonight's college games
from tests.test_ghana_time import late  # noqa: F401 - 23:59 today in New York
from tests.test_market_evidence import BOS, LAL, Book, _fixture
from tests.test_market_evidence import edb as edb  # noqa: PLC0414 - a database with NBA teams
from tests.test_mixed_slip_page import _login, gated  # noqa: F401 - the app behind its passwords
from tests.test_sportybet_names_shown import (  # noqa: F401
    ESPN,
    KEY,
    SPORTY,
    _all,
    _game,
    _open,
    _own_files,
    _stored,
    db,
)
from tests.test_terminal import _nba

ROOT = Path(__file__).resolve().parent.parent
SOON = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=5)).floor("min")


def _leg(key, prob, sport="Soccer", hours=0, price=np.nan, source="model", match="A vs B"):
    """A row of the pool; the last part of the key is the side ("pick": the home team)."""
    side = key.split(":")[-1]
    side = "home" if side == "pick" else side
    return {"key": key, "match_key": key.rpartition(":")[0], "sport": sport, "competition": "Test League", "match": match,
            "t": SOON + pd.Timedelta(hours=hours), "market": f"Market {side}", "side": side, "prob": prob, "price": price,
            "source": source}


def _use(monkeypatch, *rows):
    """The pages see this pool, most likely first as always."""
    pool = pd.DataFrame(rows, columns=A.COLS).sort_values("prob", ascending=False, kind="stable", ignore_index=True)
    monkeypatch.setattr(A, "pool", lambda days=5, **k: pool)
    return pool


def _app(**session) -> AppTest:
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90)
    for k, v in {tour.SEEN_KEY: True, **session}.items():                                  # without the tour on top
        at.session_state[k] = v
    at.run()
    assert not at.exception, at.exception
    return at


def _go(at, page) -> AppTest:
    at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    return at


def _links(at) -> list[tuple[str, str]]:
    """(page, label) of the links in the page, in order: first those of the phone's bar."""
    return [(e.proto.page, e.proto.label) for e in at.get("page_link")]


def _bar(at) -> dict[str, str]:
    return {label.split(" :")[0]: label for _, label in _links(at)[:5]}


def _captions(at) -> str:
    return "\n".join(c.value for c in at.caption)


def _cookies(at) -> list[str]:
    return re.findall(r"document\.cookie = 'edge_legs=([^']*)'", "".join(h.proto.body for h in at.get("html")))


# ---------------------------------------------------------------- the bar and the tiles
def test_the_bar_goes_from_the_picks_to_the_slip_and_then_to_everything_else(db):  # noqa: F811
    at = _app()
    assert [label for _, label in _links(at)[:5]] == ["Home", "Today", "Builder", "My Slips", "More"]
    assert [p for p, _ in _links(at)[1:5]] == ["today", "accumulator", "mixed_slip", "search"]


def test_the_builder_tab_counts_the_picked_legs_on_every_page(db):  # noqa: F811
    at = _app()
    assert _bar(at)["Builder"] == "Builder"
    at.button(key=f"home_add_{KEY}:o15").click().run()
    assert _bar(at)["Builder"] == "Builder :orange-badge[1]" and _bar(at)["Home"] == "Home"
    _go(at, "leagues")
    at.selectbox(key="lg_league").set_value("laliga").run()
    at.button(key="league_laliga_add_0_0").click().run()
    for page in ("today", "terminal_predictions", "search", "terminal_performance", "mixed_slip", "accumulator"):
        assert _bar(_go(at, page))["Builder"] == "Builder :orange-badge[2]", page
        assert at.session_state["acc_legs"] == [f"{KEY}:o15", f"{KEY}:home"], page
    at.button(key="acc_clear").click().run()
    assert _bar(at)["Builder"] == "Builder"


def test_a_leg_whose_game_has_started_is_not_counted(monkeypatch):
    monkeypatch.setattr(slip.st, "session_state", state := {})
    now = pd.Timestamp.now(tz="UTC")
    slip.toggle("a:1:home", now + pd.Timedelta(minutes=5))
    slip.toggle("a:2:home", now - pd.Timedelta(minutes=5))
    slip.toggle("a:3:home")                                                                # kick-off not known
    slip.toggle("a:4:home", "not a time")
    assert slip.legs() == ["a:1:home", "a:2:home", "a:3:home", "a:4:home"]
    assert slip.waiting() == ["a:1:home", "a:3:home", "a:4:home"]
    assert set(state[slip.STARTS]) == {"a:1:home", "a:2:home"}


def test_more_lists_every_page_of_the_menu_once(db):  # noqa: F811
    at = _go(_app(), "search")
    every = K.nav()
    want = [("" if p["title"] == "Home" else Path(p["path"]).stem, p["title"]) for p in every]
    assert _links(at)[5:] == want and len(want) == len(set(want)) > 50
    heads = [s.value for s in at.subheader]
    assert heads[0] == "Main pages" and heads[1:] == list(dict.fromkeys(p["section"] for p in every))[1:]
    icons = {e.proto.label: e.proto.icon for e in at.get("page_link")[5:]}
    assert icons == {p["title"]: p["icon"] for p in every} and all(icons.values())
    at.text_input(key="search_q").set_value("celtics").run()                               # a search shows its results only
    assert not at.exception and len(_links(at)) < 20 and "Main pages" not in [s.value for s in at.subheader]


def test_home_links_to_the_other_daily_pages(db):  # noqa: F811
    links = _links(_app())[5:]
    for page, title in (("terminal_predictions", "Picks"), ("best_markets", "Best Markets"), ("risky_picks", "Risky Picks"),
                        ("tennis", "Tennis"), ("leagues", "More Leagues"), ("goals_screener", "Goals Screener"),
                        ("price_check", "Price Check"), ("terminal_performance", "Results"),
                        ("ai_operator", "Ask the AI Operator")):
        assert links.count((page, title)) == 1, page


def test_a_tile_or_link_to_a_page_this_menu_does_not_have_is_left_out():
    def page():
        from nba_edge.ui import slip, theme
        theme.tiles([("app_pages/accumulator.py", "Builder", ":material/apps:")], "x")
        slip.link("app_pages/mixed_slip.py", "My Slips", ":material/receipt:")
    at = AppTest.from_function(page).run()
    assert not at.exception and not at.get("page_link")


# ---------------------------------------------------------------- the Add button under a card
@pytest.mark.parametrize(("page", "session", "button", "leg", "says"), [
    ("today", {}, "goals_add_0_0", f"{KEY}:o15", "Over 1.5"),
    ("terminal_predictions", {}, "pc_fb_add_0_0", f"{KEY}:home", f"{SPORTY} to win"),
    ("best_markets", {}, "bm_add_0_0", f"{KEY}:u55", "Under 5.5"),
    ("best_markets", {}, "bm_add_0_1", f"{KEY}:o15", "Over 1.5"),
    ("goals_screener", {}, "gs_top_0_add_0", f"{KEY}:o15", "Over 1.5"),
    ("goals_screener", {}, "gs_league_0_add_0", f"{KEY}:o15", "Over 1.5"),
    ("leagues", {"lg_league": "laliga"}, "league_laliga_add_0_0", f"{KEY}:home", f"{SPORTY} to win")])
def test_one_tap_adds_the_pick_of_the_card_and_the_next_takes_it_out(db, page, session, button, leg, says):  # noqa: F811
    before, at = _stored(db), _open(page, **session)
    assert at.button(key=button).label == f"Add: {says}"
    at.button(key=button).click().run()
    assert not at.exception and at.session_state["acc_legs"] == [leg] and at.button(key=button).label == f"Added: {says}"
    assert at.session_state[slip.STARTS][leg] > time.time() / 60
    row = _open("accumulator", acc_legs=[leg])                                             # the Builder knows this leg
    assert row.session_state["acc_legs"] == [leg] and row.button(key=f"acc_drop_{leg}")
    at.button(key=button).click().run()
    assert at.session_state["acc_legs"] == [] and at.button(key=button).label == f"Add: {says}"
    assert _stored(db) == before


def test_more_leagues_starts_with_the_games(college):  # noqa: F811
    at = _open("leagues", lg_league="ncaab")
    [fold] = [e for e in at.expander if e.label.startswith("Record")]
    assert fold.label == "Record so far: 2-0 (100.0% right)"                               # the winners, as before
    assert {m.label: m.value for m in fold.metric}["Record"] == "2-0" and len(fold.metric) == 8
    assert "80% to 90%" in _all(fold) and "Yale Bulldogs" not in _all(fold)
    with get_connection(college) as c:
        assert c.execute("SELECT COUNT(*) FROM league_predictions WHERE settled_at IS NOT NULL").fetchone()[0] == 2


def test_college_cards_add_their_over_under(college):  # noqa: F811
    at = _open("today", td_show="College basketball")
    first, second = (at.button(key=f"ncaab_add_{i}_0") for i in (0, 1))
    assert (first.label, second.label) == ("Add: Over 141.5 points", "Add: Under 155.5 points")
    second.click().run()
    assert at.session_state["acc_legs"] == ["ncaab:open:points"]
    assert "ncaab_add_2_0" not in [b.key for b in at.button]                               # no line out yet, so no pick
    at = _open("leagues", lg_league="ncaab", acc_legs=["ncaab:open:pick"])                 # the winner of that game
    labels = {b.key: (b.label, b.disabled) for b in at.button if "_add_" in b.key}
    assert ("You have a leg from this game", True) in labels.values()
    assert ("Add: Over 141.5 points", False) in labels.values()


def _pick_page():
    """Cards from ``rows`` with their Add buttons from ``get()``, as every page with cards does it."""
    import pandas as pd
    import streamlit as st

    from nba_edge.ui import slip
    s = st.session_state
    room = slip.card_list(pd.DataFrame(s["rows"]), lambda r: f"<b>card {r['key']}</b>", lambda r: [(r["key"], r["side"])], "x")
    slip.add_buttons(room, s["get"])


def _picks(rows, pool=None, **session) -> AppTest:
    at = AppTest.from_function(_pick_page, default_timeout=30)
    at.session_state["rows"] = rows
    at.session_state["get"] = lambda: pd.DataFrame(rows if pool is None else pool, columns=A.COLS)
    for k, v in session.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, at.exception
    return at


def _labels(at) -> dict[str, tuple]:
    return {b.key: (b.label, b.disabled) for b in at.button}


def test_only_a_pick_the_pool_has_just_like_that_gets_a_button():
    a, b, c, d = (_leg(f"epl:{i}:home", p) for i, p in ((1, .8), (2, .5), (3, .49), (4, .7)))
    pool = [a, b, c, d | {"side": "away", "market": "Market away"}]                       # the model has turned round
    at = _picks([a, b, c, d, _leg("epl:5:home", .9)], pool)                               # and one game has started
    assert _labels(at) == {f"x_add_{i}_0": ("Add: Market home", False) for i in (0, 1)}
    assert [x.value for x in at.caption] == ["Under 50% in the Builder, so no Add button.",
                                             "The Builder has Market away for this game, so no Add button."]
    assert slip.LOWEST == constraints.MIN_PROB_RANGE[0]
    assert f'"Minimum leg probability", {slip.LOWEST:.2f}, 0.99' in (ROOT / "app_pages/accumulator.py").read_text()


def test_one_leg_per_match_except_full_time_football():
    nba, spread = _leg("nba:1:pick", .8, "NBA"), _leg("nba:1:over220.5", .6, "NBA")
    win, over, half = _leg("epl:1:home", .7), _leg("epl:1:o15", .8), _leg("epl:1:h1o05", .75)
    rows = [nba, spread, win, over, half]
    at = _picks(rows, acc_legs=["nba:1:pick", "epl:1:home"])
    got = _labels(at)
    assert got["x_add_0_0"] == ("Added: Market home", False) and got["x_add_1_0"] == ("You have a leg from this game", True)
    assert got["x_add_3_0"] == ("Add: Market o15", False)                                  # the score model can combine them
    assert got["x_add_4_0"] == ("You have a leg from this game", True)                     # not a first-half leg
    at = _picks(rows, acc_legs=["epl:1:h1o05"])
    assert [_labels(at)[f"x_add_{i}_0"][1] for i in range(5)] == [False, False, True, True, False]


def test_a_full_slip_takes_no_more_but_gives_back():
    full = [f"nhl:{i}:pick" for i in range(slip.MAX_LEGS - 1)] + ["epl:1:home"]
    rows = [_leg("epl:1:home", .8), _leg("epl:2:home", .8)]
    at = _picks(rows, acc_legs=full)
    assert _labels(at) == {"x_add_0_0": ("Added: Market home", False), "x_add_1_0": ("Add: Market home", True)}
    at.button(key="x_add_0_0").click().run()
    assert len(at.session_state["acc_legs"]) == slip.MAX_LEGS - 1 and not at.button(key="x_add_1_0").disabled


def test_the_cards_stay_when_the_pool_cannot_be_read():
    def broken():
        raise OSError("pool offline")
    at = AppTest.from_function(_pick_page, default_timeout=30)
    at.session_state["rows"], at.session_state["get"] = [_leg("epl:1:home", .8)], broken
    at.run()
    assert not at.exception and not at.button and "card epl:1:home" in at.get("html")[0].proto.body
    assert _captions(at) == "The Add buttons could not be shown (OSError: pool offline)."


def test_a_long_list_starts_with_eight_cards():
    rows = [_leg(f"epl:{i}:home", .8) for i in range(30)]
    at = _picks(rows)
    for shown, left in ((8, 22), (24, 6)):
        assert len(at.get("html")) == shown and len([b for b in at.button if "_add_" in b.key]) == shown
        assert at.button(key="x_more").label == f"Show more ({left} left)"
        at.button(key="x_more").click().run()
    assert len(at.get("html")) == 30 and "x_more" not in _labels(at)
    assert "card epl:29:home" in at.get("html")[29].proto.body
    assert "x_more" not in _labels(_picks(rows[:8]))


def test_a_page_without_cards_does_not_collect_the_pool():
    assert slip.add_buttons([], lambda: pytest.fail("the pool was collected for nothing")) is None


def _nba_night(edb, late, p):  # noqa: F811
    """One NBA game at 23:59 in New York: the model gives Boston ``p``, the bookmakers favour Boston."""
    before, gid = late - timedelta(days=1), "0022600999"
    _fixture(edb, gid, BOS, LAL, tip=late)
    ingest(Book(gid, BOS, LAL, before), edb)
    _nba(edb, gid, BOS, LAL, p, tip=late, created_at=f"{before:%Y-%m-%dT%H:%M:%SZ}")


def test_nba_and_hockey_cards_add_their_winner(edb, late):  # noqa: F811
    _nba_night(edb, late, .62)
    _put(edb, "ice", "Boston Bruins", "Toronto Maple Leafs", t=late, p=.38, league="nhl", line=6.5, price=(2.4, 1.6))
    at = _open("today")
    assert at.button(key="nba_add_0_0").label == "Add: Boston Celtics to win"
    at.button(key="nhl_add_0_0").click().run()
    assert at.session_state["acc_legs"] == ["nhl:ice:pick"]
    assert at.button(key="nhl_add_0_0").label == "Added: Toronto Maple Leafs to win"
    assert _open("terminal_predictions").button(key="pc_nba_add_0_0").label == "Add: Boston Celtics to win"
    assert _open("leagues", lg_league="nhl").button(key="league_nhl_add_0_0").label == "Add: Toronto Maple Leafs to win"


@pytest.mark.parametrize("page", ["today", "terminal_predictions"])
def test_an_nba_card_does_not_add_the_other_team(edb, late, page):  # noqa: F811
    """The card shows the combined chance (mostly the bookmakers'), the Builder the model's: they can pick different
    teams. The button would add the other team than the card shows, so there is none and the page says why."""
    _nba_night(edb, late, .49)
    leg = A.pool(2).set_index("key").loc["nba:0022600999:pick"]
    at = _open(page)
    card = next(h.proto.body for h in at.get("html") if "Los Angeles Lakers" in h.proto.body)
    assert leg["market"] == "Los Angeles Lakers to win" and "then Home (Boston Celtics)." in card
    assert not [b for b in at.button if "_add_" in b.key]
    assert "The Builder has Los Angeles Lakers to win for this game, so no Add button." in _captions(at)


def test_a_football_pick_under_half_has_no_button(db):  # noqa: F811
    with get_connection(db) as c:                                                          # the same evening, a closer match
        cols = "season, game_date, tipoff_utc, home_id, home_name, home_abbr, away_id, away_name, away_abbr, status, updated_at"
        c.execute(f"INSERT INTO league_games(league, game_id, {cols}) SELECT league, 'close', season, game_date, tipoff_utc, "
                  "'Getafe', 'Getafe', 'GET', 'Levante', 'Levante', 'LEV', status, updated_at FROM league_games "
                  "WHERE game_id = 'up'")
        c.execute("INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, tipoff_utc, home_id, "
                  "home_name, away_id, away_name, home_win_prob, draw_prob, pred_home_pts, pred_away_pts) SELECT league, "
                  "'close', created_at, model_version, game_date, tipoff_utc, 'Getafe', 'Getafe', 'Levante', 'Levante', .44, "
                  ".3, 1.2, 1.1 FROM league_predictions WHERE game_id = 'up'")
    at = _open("terminal_predictions")
    assert "Getafe" in _all(at) and [b.label for b in at.button if "_add_" in b.key] == [f"Add: {SPORTY} to win"]
    assert _captions(at).count("Under 50% in the Builder, so no Add button.") == 1


# ---------------------------------------------------------------- the picked legs stay
def test_legs_come_back_on_this_device_until_their_game_starts(db, monkeypatch):  # noqa: F811
    later, gone = int(time.time() // 60) + 300, int(time.time() // 60) - 1
    kept = f"{KEY}:home@{later}~epl:7:o15@{gone}~{KEY}:u55@0"
    monkeypatch.setattr(slip, "_on_device", lambda: kept)
    at = _app()
    assert at.session_state["acc_legs"] == [f"{KEY}:home", f"{KEY}:u55"]
    assert _bar(at)["Builder"] == "Builder :orange-badge[2]"
    assert _cookies(at) == [f"{KEY}:home@{later}~{KEY}:u55@0; Max-Age=2678400; Path=/; SameSite=Lax"]
    _go(at, "accumulator").button(key="acc_clear").click().run()
    assert _cookies(at) == ["; Max-Age=0; Path=/; SameSite=Lax"]                          # nothing left behind
    assert _go(at, "today").session_state["acc_legs"] == []                                # read once per visit only


def test_what_this_visit_has_already_is_not_replaced(db, monkeypatch):  # noqa: F811
    monkeypatch.setattr(slip, "_on_device", lambda: f"{KEY}:home@0")
    assert _app(acc_legs=[f"{KEY}:u55"]).session_state["acc_legs"] == [f"{KEY}:u55"]
    assert _app(acc_legs=[]).session_state["acc_legs"] == []


@pytest.mark.parametrize("value", [
    None, "", "x", "epl:1:home", "epl:1:home@", "epl:1:home@-5", "epl:1:home@12.5", "@99999999", "home@99999999",
    "epl:1:<b>@99999999", "epl:1:a'b@99999999", "epl:1:home@99999999;x", "epl:1:home@9999999999", 7])
def test_anything_else_in_the_cookie_is_ignored(value):
    assert slip._read(value) == {}


def test_the_cookie_holds_keys_and_kick_offs_only(monkeypatch):
    monkeypatch.setattr(slip.st, "session_state", {})
    t = pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=9)
    slip.toggle("epl:1:o15", t)
    slip.toggle("epl:2:x'; alert(1); '", t)                                                # never reaches the page's script
    slip.toggle("ncaab:401812345:points")
    slip.toggle("nba:3:pick", pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1))
    minutes = int(t.timestamp() // 60)
    assert slip._cookie() == f"epl:1:o15@{minutes}~ncaab:401812345:points@0"
    assert slip._read(slip._cookie()) == {"epl:1:o15": minutes, "ncaab:401812345:points": 0}
    slip.clear()
    for i in range(slip.MAX_LEGS):
        slip.toggle(f"facup:4018{i:05d}:points", t)
    assert len(slip._cookie()) <= slip.ROOM and list(slip._read(slip._cookie())) == slip.legs()
    many = "~".join(f"epl:{i}:home@0" for i in range(70))
    assert len(slip._read(many)) == slip.MAX_LEGS


def test_a_pro_visit_neither_reads_nor_leaves_legs(gated, monkeypatch):  # noqa: F811
    asked = []
    monkeypatch.setattr(slip, "_on_device", lambda: asked.append(1) or "nba:1:pick@0")
    pro = _login("pro-pass-2")
    assert not asked and not _cookies(pro) and "acc_legs" not in pro.session_state
    assert [label for _, label in _links(pro)[:3]] == ["Games", "Record", "Teams"]
    owner = _login("owner-pass-1")
    assert asked and owner.session_state["acc_legs"] == ["nba:1:pick"] and len(_cookies(owner)) == 1


# ---------------------------------------------------------------- the Builder
LIST = [_leg("ncaab:9:pick", .97, "NCAAB"), _leg("epl:1:o05", .95), _leg("epl:1:o15", .90), _leg("epl:2:o15", .88),
        _leg("nba:1:pick", .80, "NBA"), _leg("epl:3:u45", .75), _leg("nba:2:pick", .60, "NBA")]


ANY = {"acc_odds": 0}                                # every pick, however little it pays


def _fill(at, size):
    return at.button(key=f"acc_fill_{size}")


def _fill_labels(at) -> list[str]:
    """The three buttons' texts, whose spaces are partly fixed so that they break in the right place on a phone."""
    return [_fill(at, n).label.replace("\u00a0", " ") for n in (3, 5, 10)]


def _tail(chance) -> str:
    return f" · {chance:.0%} fair {1 / chance:.2f}"


def test_filling_the_slip_takes_the_most_likely_ones_one_per_match(db_path, monkeypatch):
    _use(monkeypatch, *LIST)                         # a college winner without a price: SportyBet probably locks it
    at = _open("accumulator", **ANY)
    assert _fill_labels(at) == [f"3 legs{_tail(.95 * .88 * .80)}", "5 legs", "10 legs"] and "· 67% fair 1.50" in _fill_labels(at)[0]
    _fill(at, 3).click().run()
    assert at.session_state["acc_legs"] == ["epl:1:o05", "epl:2:o15", "nba:1:pick"] and _fill(at, 3).disabled
    assert not _fill(at, 5).disabled and "Only" not in _captions(at)
    _fill(at, 5).click().run()                                                             # four matches, never a made-up fifth
    assert at.session_state["acc_legs"] == ["epl:1:o05", "epl:2:o15", "nba:1:pick", "epl:3:u45"]
    assert "Only 4 instead of 5: the list has no more selections from other matches." in _captions(at)
    assert all(_fill(at, n).disabled for n in (3, 5, 10)) and not at.exception
    at.button(key="acc_drop_epl:3:u45").click().run()
    assert "Only 4" not in _captions(at)


def test_the_builder_says_how_such_picks_did_before(db_path, monkeypatch):
    """The numbers beside the buttons are the audit's, for each choice of the smallest odds."""
    audit = (ROOT / "docs/audit/10_MONTH_AHEAD.md").read_text(encoding="utf-8")
    table = audit.split("| Smallest odds | Different picks | Stated | Won |")[1]
    _use(monkeypatch, *LIST, _leg("ncaab:4:over141.5", .66, "NCAAB"), *(_leg(f"epl:{n}:u35", p) for n, p in
                                                                      ((11, .78), (12, .66), (13, .61))))
    at = _open("accumulator")
    for least, name in ((0, "Any"), (1.10, "1.10"), (1.25, "1.25"), (1.40, "1.40"), (1.60, "1.60")):
        stated, won = re.search(rf"\| {name} \| [\d,]+ \| (\d+%) \| (\d+%) \|", table).groups()
        at.pills(key="acc_odds").set_value(least).run()
        assert f"On past matches such football picks won {won} of the time (stated: {stated})." in _captions(at), name
    at.pills(key="acc_kind").set_value(A.COLLEGE_POINTS).run()                             # it is about football
    assert "On past matches" not in _captions(at) and "**Fill my slip**" not in _captions(at)     # 66%: under 1.60
    at.pills(key="acc_odds").set_value(1.25).run()
    assert "On past matches" not in _captions(at) and "**Fill my slip**" in _captions(at)


def test_filling_keeps_what_is_picked(db_path, monkeypatch):
    _use(monkeypatch, *LIST)
    at = _open("accumulator", acc_legs=["nba:2:pick"], **ANY)                              # under the slider's 70%
    assert _fill_labels(at)[0] == f"3 legs{_tail(.60 * .95 * .88)}"
    _fill(at, 3).click().run()
    assert at.session_state["acc_legs"] == ["nba:2:pick", "epl:1:o05", "epl:2:o15"]
    linked = _open("accumulator", acc_legs=["epl:1:o05", "epl:1:o15"], **ANY)              # not simply a product
    assert _fill_labels(linked) == ["3 legs", "5 legs", "10 legs"]


def test_filling_follows_the_filters_and_says_when_a_slip_is_hopeless(db_path, monkeypatch):
    _use(monkeypatch, *(_leg(f"epl:{i}:o15", .55) for i in range(12)), _leg("nba:1:pick", .52, "NBA"))
    at = _open("accumulator", acc_min=.50)
    assert _fill_labels(at) == ["3 legs · 17% fair 6.01", "5 legs · 5% fair 19.87", "10 legs · 1 in 395"]
    at.pills(key="acc_kind").set_value("NBA").run()
    _fill(at, 3).click().run()
    assert at.session_state["acc_legs"] == ["nba:1:pick"] and "Only 1 instead of 3" in _captions(at)
    at.pills(key="acc_kind").set_value("All").run()
    _fill(at, 10).click().run()
    assert len(at.session_state["acc_legs"]) == 10 and at.session_state["acc_legs"][0] == "nba:1:pick"


def test_the_builder_starts_with_the_slip_so_far(db_path, monkeypatch):
    _use(monkeypatch, *LIST)
    at = _open("accumulator", **ANY)
    assert "Your slip is empty: tap Add on the picks you like." in _captions(at)
    at.button(key="acc_add_epl:2:o15").click().run()
    assert "**1 leg picked** · **88%** that it wins · [See them](#your-legs)" in _captions(at)
    at.button(key="acc_add_nba:1:pick").click().run()
    assert "**2 legs picked** · **70%** that all of them win · [See them](#your-legs)" in _captions(at)
    assert "Your slip is empty" not in _captions(at)
    assert [m.value for m in at.metric if m.label == "Combined probability"] == ["70.4%"]


def test_picked_legs_can_be_from_any_day_whatever_the_list_shows(db_path, monkeypatch):
    late_one = _leg("epl:8:o15", .85, hours=70)
    _use(monkeypatch, *LIST, late_one)
    at = _open("accumulator", acc_legs=["epl:8:o15", "epl:2:o15"], acc_days=1)
    keys = [b.key for b in at.button]
    assert "acc_add_epl:8:o15" not in keys and "acc_drop_epl:8:o15" in keys                # not in the list, but in the slip
    assert at.session_state["acc_legs"] == ["epl:8:o15", "epl:2:o15"] and "**75%** that all" in _captions(at)
    _use(monkeypatch, late_one)
    st.cache_data.clear()
    at = _open("accumulator", acc_legs=["epl:8:o15"], acc_days=1)                          # no selection at all that day
    assert "acc_drop_epl:8:o15" in [b.key for b in at.button] and "No selection matches these filters." in _captions(at)
    slip_page = _open("mixed_slip", acc_legs=["epl:8:o15"], acc_days=1)
    assert "missing from the slip" not in _all(slip_page) and "Over/Under: Over 1.5" in slip_page.code[0].value
    assert slip_page.session_state["acc_days"] == 1
    at = _open("accumulator", acc_days=1)
    assert at.info[0].value == "No upcoming selections in this window yet."


def test_the_kick_off_of_every_picked_leg_is_kept(db_path, monkeypatch):
    _use(monkeypatch, *LIST)
    minutes, at = int(SOON.timestamp() // 60), _go(_app(), "accumulator")
    at.pills(key="acc_odds").set_value(0).run()
    _fill(at, 3).click().run()
    assert _cookies(at)[0].startswith(f"epl:1:o05@{minutes}~epl:2:o15@{minutes}~nba:1:pick@{minutes};")
    at.session_state["acc_by_name"] = True                                                 # found by name
    at.run().multiselect(key="acc_legs").select("epl:3:u45").run()
    assert at.session_state[slip.STARTS]["epl:3:u45"] == minutes
    past = {k: minutes - 600 for k in ("epl:1:o05", "epl:2:o15")}
    at = _app(acc_legs=[*past, "nba:1:pick"], **{slip.STARTS: past})
    assert _bar(at)["Builder"] == "Builder :orange-badge[1]" and _cookies(at)[0].startswith("nba:1:pick@0;")


def test_no_match_with_these_filters(db_path, monkeypatch):
    _use(monkeypatch, *LIST)
    at = _open("accumulator", acc_find="zzz")
    assert "No selection matches these filters." in _captions(at) and not [b for b in at.button if "_fill_" in b.key]


# ---------------------------------------------------------------- My Slips and Home
def _kinds(at) -> list[str]:
    return [type(e).__name__ for e in at.main]


def test_my_slips_starts_with_the_list_to_copy(db_path, monkeypatch):
    rows = [_leg("epl:1:o15", .9, match="Arsenal vs Everton"), _leg("epl:2:home", .8, match="Fulham vs Brentford")]
    _use(monkeypatch, *rows)
    at = _open("mixed_slip", acc_legs=["epl:1:o15", "epl:2:home"])
    kinds = _kinds(at)
    assert kinds.index("Metric") < kinds.index("Code") < kinds.index("TextInput")          # counts, the list, then the odds
    assert "type its odds below. The slip is not ready until every leg has its odds:" in _captions(at)
    assert "Over/Under: Over 1.5" in at.code[0].value and "1X2: Home" in at.code[0].value
    for r in rows:
        at.text_input(key=f"mix_odds_{r['key']}").input("1.40").run()
    assert "then add each leg on SportyBet and check its total" in _captions(at) and "is not ready" not in _captions(at)


def test_home_shows_the_strongest_with_a_button_each(db):  # noqa: F811
    at = _app()
    assert "Strongest today" in [s.value for s in at.subheader]
    rows = [m.value for m in at.markdown if 'class="edge-leg"' in m.value]
    assert len(rows) == 1 and SPORTY in rows[0] and "Over 1.5" in rows[0] and "78%" in rows[0]    # one per match, and not
    assert "These are goals-screener estimates, not saved predictions." in _captions(at)          # Under 5.5 at 94%
    assert "Picks worth less than 1.25, such as Under 5.5 goals, are only in the Builder." in _captions(at)
    links = _links(at)
    assert ("accumulator", "More selections in the Accumulator Builder") in links
    at.button(key=f"home_add_{KEY}:o15").click().run()
    assert at.button(key=f"home_add_{KEY}:o15").label == "Added"
    assert ("accumulator", "Your 1 picked leg in the Accumulator Builder") in _links(at)


def test_the_glance_is_short_and_keeps_every_line(db):  # noqa: F811
    from nba_edge.system_operator import engine
    lines = engine.K.briefing(pool_fn=lambda days: V.acc_pool(V.key(), days), include_slips=False).lines
    at = _app()
    box = next(m.value for m in at.markdown if m.value.startswith("- "))
    assert box.startswith("- 14 selections from 1 matches (1 Soccer).\n") and "Strongest" not in box
    fold = next(e for e in at.expander if e.label == "Yesterday's results and more")
    folded = "\n".join(m.value for m in fold.markdown)
    for x in lines[2:]:                                              # all but the head line and the strongest selection
        assert x in folded or x in box, x


class _Summary:
    title, table, keys = "Daily briefing: Friday 18 December 2026", None, ("epl:1:o05", "epl:9:o15")
    lines = ("Today (Fri 18 Dec, Africa/Accra time): 7 selections from 2 matches (2 Soccer). Strongest, one per match:",
             "  A vs B - Over 0.5: 95.0%", "  C vs D - Over 1.5: 90.0%", "Left out: 2 college basketball winner(s).",
             "Yesterday: Football match winner 3 of 5 won.", "Slips: 1 saved slip(s) still pending (Pending).",
             "Close to winning: Weekend, 2 of 3 legs won, 1 left:", "  E vs F - Over 1.5",
             "Data: 1 of 2 data sources are stale. Odds: stale.")


def test_the_glance_puts_first_what_needs_a_look(db_path, monkeypatch):
    from nba_edge.system_operator import engine
    monkeypatch.setattr(engine.K, "briefing", lambda **k: _Summary())
    _use(monkeypatch, *LIST)                                                               # one of the two has started
    at = _app()
    box = next(m.value for m in at.markdown if m.value.startswith("- "))
    assert box.split("\n") == ["- 7 selections from 2 matches (2 Soccer).", "- Slips: 1 saved slip(s) still pending (Pending).",
                               "- Close to winning: Weekend, 2 of 3 legs won, 1 left:", "    - E vs F - Over 1.5",
                               "- Data: 1 of 2 data sources are stale."]
    fold = next(e for e in at.expander if e.label == "Yesterday's results and more")
    assert fold.markdown[0].value.split("\n") == [f"- {_Summary.lines[i]}" for i in (3, 4, 8)]
    assert [b.key for b in at.button if b.key.startswith("home_add_")] == ["home_add_epl:1:o05"]
    assert "goals-screener" not in _captions(at)                                           # this one is the model's


class _Old:
    """A briefing that Streamlit kept from the older code: it has no keys."""
    title, lines, table = "Daily briefing: Friday", ["Today (Fri): 1 selections.", "  A - B: 80.0%"], None


def test_home_opens_with_a_summary_from_before_an_update(db, monkeypatch):  # noqa: F811
    from nba_edge.system_operator import engine
    monkeypatch.setattr(engine.K, "briefing", lambda **k: _Old())
    at = _app()
    assert "Strongest today" not in [s.value for s in at.subheader] and "could not be shown" not in _captions(at)
    assert any("A - B: 80.0%" in m.value for m in at.markdown)


# ---------------------------------------------------------------- Today
def test_today_can_show_one_sport_only(college):  # noqa: F811
    at = _open("today")
    show = at.pills(key="td_show")
    assert list(show.options) == ["All", "College basketball · 3", "Football"] and show.value == "All"
    assert [s.value.split(": ")[-1] for s in at.subheader] == ["College basketball", "Soccer goals - Top 10"]
    show.set_value("Football").run()
    assert [s.value.split(": ")[-1] for s in at.subheader] == ["Soccer goals - Top 10"]
    at.pills(key="td_show").set_value("College basketball").run()
    assert [s.value.split(": ")[-1] for s in at.subheader] == ["College basketball"]
    at.segmented_control(key="td_day").set_value("Tomorrow").run()                         # no college game: back to all
    assert not at.exception and at.pills(key="td_show").value == "All"


# ---------------------------------------------------------------- worked out once, and the same numbers
def test_every_page_uses_one_football_table_and_one_pool(db, monkeypatch):  # noqa: F811
    calls, real, pool = [], goals.screen, A.pool
    monkeypatch.setattr(goals, "screen", lambda *a, **k: calls.append("screen") or real(*a, **k))
    monkeypatch.setattr(A, "pool", lambda *a, **k: calls.append("pool") or pool(*a, **k))
    for page in ("today", "best_markets", "goals_screener", "accumulator", "terminal_predictions"):
        _open(page)
    assert sorted(calls) == ["pool", "screen"]


def test_a_shorter_window_is_a_part_of_the_month(db):  # noqa: F811
    t = pd.Timestamp.now(tz="UTC")
    store.upsert_games([_game(f"d{d}", ESPN, "Barcelona", (None, None), (t + timedelta(days=d, hours=-2)).to_pydatetime())
                        for d in range(1, 32)], db)
    now, whole = V._acc_pool(V.key())
    assert whole["match_key"].nunique() == 31                                              # today's and the next 30 days'
    assert V.DAYS == (1, 2, 3, 4, 5, 7, 14, 30) and V.POOL_DAYS == 30
    for days in V.DAYS:
        want = A.pool(days, now=now)
        pd.testing.assert_frame_equal(V.acc_pool(V.key(), days), want)
        assert want["match_key"].nunique() == days + 1


def _centre(d, first, second, sd):
    """``price_check._centre`` as it was: a table per bookmaker."""
    out = []
    for _, x in d.groupby("bookmaker"):
        s = x[x["snapshot_id"] == x["snapshot_id"].iloc[-1]].drop_duplicates("selection", keep="last").set_index("selection")
        if {first, second} <= set(s.index):
            a, b, line = (float(v) for v in (s.at[first, "decimal_odds"], s.at[second, "decimal_odds"], s.at[first, "line"]))
            if a > 1 and b > 1 and np.isfinite(line):
                out.append((line if first == "over" else -line) + sd * float(PC.norm.ppf((1 / a) / (1 / a + 1 / b))))
    return float(np.median(out)) if out else None


def test_the_faster_numbers_are_the_same_numbers():
    rng, seen = np.random.default_rng(7), set()
    for i in range(120):
        n = int(rng.integers(1, 14))
        first, second = [("over", "under"), ("home", "away")][i % 2]
        d = pd.DataFrame({"bookmaker": rng.choice(["a", "b", "c", None], n, p=[.4, .3, .2, .1]),
                          "snapshot_id": np.sort(rng.integers(1, 4, n)), "selection": rng.choice([first, second], n),
                          "line": rng.choice([220.5, 221., np.nan], n, p=[.5, .4, .1]),
                          "decimal_odds": rng.choice([1.8, 1.95, 2.1, 1.], n, p=[.4, .3, .2, .1])})
        got = PC._centre(d, first, second, 12.)
        assert got == _centre(d, first, second, 12.)
        seen.add(got is None)
    assert seen == {True, False} and PC._centre(d.head(0), "over", "under", 12.) is None
    now, k = pd.Timestamp.now(tz="UTC"), 400
    g = pd.DataFrame({"status": rng.choice(["scheduled", "final"], k),
                      "updated_at": rng.choice([now.isoformat(), (now - pd.Timedelta(days=9)).isoformat(), None], k),
                      "total_line": rng.choice([1.5, 2., 2.25, 2.5, 3.5, np.nan], k),
                      "total_over": rng.choice([1.5, 1.9, 2.4, 1., np.nan], k),
                      "total_under": rng.choice([1.6, 1.9, 2.2, np.nan], k)}, index=rng.permutation(k))
    old = [s != "final" and (pd.isna(u) or u < now.isoformat()) for s, u in zip(g["status"], g["updated_at"])]
    want = [None if o else PC.goals_mean(*x) for o, x in zip(old, zip(g["total_line"], g["total_over"], g["total_under"]))]
    got = B.goal_means(g, now)
    pd.testing.assert_series_equal(got, pd.Series(want, index=g.index, dtype=float), check_names=False)
    assert 0 < got.notna().sum() < k and len(B.goal_means(g.head(0), now)) == 0


def test_a_tap_on_best_markets_does_not_look_for_the_lines_again(db, monkeypatch):  # noqa: F811
    calls, real = [], B.football_picks
    monkeypatch.setattr(B, "football_picks", lambda *a, **k: calls.append(1) or real(*a, **k))
    at = _open("best_markets")
    at.button(key="bm_add_0_0").click().run()
    at.segmented_control(key="bm_when").set_value("3 days").run()
    assert len(calls) == 1 and not at.exception
    at.select_slider(key="bm_bar").set_value(.70).run()
    assert len(calls) == 2


def test_the_names_on_the_buttons_are_the_ones_on_sportybet(db):  # noqa: F811
    """The button, the card, the Builder and My Slips call a pick the same; what is stored keeps its own names."""
    at = _open("terminal_predictions")
    assert at.button(key="pc_fb_add_0_0").label == f"Add: {SPORTY} to win"
    leg = V.acc_pool(V.key(), 5).set_index("key").loc[f"{KEY}:home"]
    assert leg["market"] == f"{ESPN} to win" and M.describe(leg["sport"], leg["side"], leg["match"])[2] is None


def test_the_styles_for_the_phone_are_there():
    css = theme.css()
    for name in ("edge_grid_", "edge_pick_", "edge_tiles_", "st-key-edge_keep", "st-key-acc_fill"):
        assert name in css, name
