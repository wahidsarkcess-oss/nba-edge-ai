"""Accumulators of more than 20 and up to 50 picks: the Accumulator Builder, the picked legs on this device, the other pages that show a slip,
and the AI System Operator. Only the number of picks is another one than before: one pick per match, the chances, the prices and the order
stay as they are. A slip that long hardly ever wins, so its chance is said as "1 in 808", never as "0%". Booking codes with more than 20 picks
are in tests/test_booking_long_codes.py. Invented matches, chances and prices only."""

import math
import re
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from nba_edge import accumulator as A
from nba_edge import mixed_slip as M
from nba_edge.booking import client, workflow as W
from nba_edge.cloud import notify
from nba_edge.leagues import store
from nba_edge.system_operator import changes as CH
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import knowledge as K
from nba_edge.system_operator import parser as P
from nba_edge.ui import cards, slip
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_mixed_slip_page import _save, _slips_file  # noqa: F401 - the saved slips, in a file of the test
from tests.test_navigation import ANY, SOON, _app, _captions, _cookies, _fill, _go, _leg, _use
from tests.test_operator_changes import _Talk
from tests.test_operator_list import _rows, _table
from tests.test_operator_to_builder import _labels, _legs, _put, _tap
from tests.test_sportybet_names_shown import _open
from tests.test_system_operator import NOW, _no_fixture_twice, _page_env, _page_run, _page_text, _run, _seed_fixtures, db  # noqa: F401

# ruff: noqa: F811

MOST = 50
LONG = "check on SportyBet that it takes that many, and the most it pays out for one slip."


def _matches(n: int, prob: float = .80, side: str = "o15", **more) -> list[dict]:
    """``n`` football picks from as many matches, each as likely as ``prob``."""
    return [_leg(f"epl:{i}:{side}", prob, match=f"Home {i} vs Away {i}", **more) for i in range(n)]


def _keys(rows) -> list[str]:
    return [r["key"] for r in rows]


def _metrics(at) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


# ---------------------------------------------------------------- one limit, and how a small chance is said
def test_one_limit_for_the_whole_app():
    assert slip.MAX_LEGS == C.MAX_LEGS == W.MAX_LEGS == MOST
    assert C.FIRST == slip.LONG == client.LONG == 20


@pytest.mark.parametrize(("chance", "digits", "said"), [
    (.704, 0, "70%"), (.704, 1, "70.4%"), (.0123, 0, "1%"), (.0123, 1, "1.2%"), (.01, 0, "1%"), (.01, 1, "1.0%"),
    (.00999, 0, "1 in 100"), (.00999, 1, "1 in 100"), (.8 ** 30, 0, "1 in 808"), (1 / 999.4, 1, "1 in 999"), (1 / 999.6, 0, "1 in 1,000"),
    (.8 ** 50, 0, "1 in 70,100"), (1 / 12_345, 0, "1 in 12,300"), (1 / 999_400, 0, "1 in 999,000"), (1e-6, 0, "1 in 1,000,000"),
    (9.9e-7, 0, "under 1 in a million"), (1e-30, 1, "under 1 in a million"), (0.0, 0, "under 1 in a million"),
    (1.0, 0, "100%"), (None, 0, "-"), (float("nan"), 1, "-"), (np.float64(.8 ** 30), 1, "1 in 808")])
def test_a_small_chance_is_said_so_that_it_means_something(chance, digits, said):
    assert A.chance(chance, digits) == said


def test_a_small_chance_is_never_said_as_none():
    for legs in range(1, 51):
        for each in (.5, .62, .7, .8, .9, .97):
            said = A.chance(each ** legs, 1)
            assert not re.fullmatch(r"0(\.0)?%", said), (legs, each)
            if said.startswith("1 in "):
                told = int(said.removeprefix("1 in ").replace(",", ""))
                assert told * each ** legs == pytest.approx(1, abs=.006)                # three figures: half a percent off at most


# ---------------------------------------------------------------- the Builder
def test_fifty_legs_can_be_picked_and_no_more(monkeypatch):
    monkeypatch.setattr(slip.st, "session_state", {})
    for i in range(60):
        slip.toggle(f"epl:{i}:o15")
    assert slip.legs() == [f"epl:{i}:o15" for i in range(MOST)]
    slip.toggle("epl:7:o15")                                                               # a full slip can still lose one
    slip.toggle("epl:55:o15")
    slip.toggle("epl:56:o15")
    assert len(slip.legs()) == MOST and slip.legs()[-1] == "epl:55:o15" and "epl:7:o15" not in slip.legs()


def test_a_full_slip_on_the_page(db_path, monkeypatch):
    rows = _matches(52)
    _use(monkeypatch, *rows)
    at = _open("accumulator", acc_legs=_keys(rows[:49]), acc_show=60, **ANY)
    assert _metrics(at)["Legs"] == "49" and not at.button(key="acc_add_epl:49:o15").disabled
    at.button(key="acc_add_epl:49:o15").click().run()
    assert len(at.session_state["acc_legs"]) == MOST and "**50 legs picked**" in _captions(at)
    assert at.button(key="acc_add_epl:50:o15").disabled and not at.button(key="acc_add_epl:3:o15").disabled
    at.button(key="acc_add_epl:3:o15").click().run()
    assert len(at.session_state["acc_legs"]) == 49 and not at.button(key="acc_add_epl:50:o15").disabled
    at.session_state["acc_by_name"] = True                                                 # and by name
    at.run()
    for key in ("epl:50:o15", "epl:51:o15"):
        at.multiselect(key="acc_legs").select(key)
    assert at.multiselect(key="acc_legs").proto.max_selections == MOST


def test_filling_goes_up_to_fifty(db_path, monkeypatch):
    _use(monkeypatch, *_matches(60), _leg("epl:3:o05", .97, match="Home 3 vs Away 3"))
    at = _open("accumulator", **ANY)
    sizes = [b.key.removeprefix("acc_fill_") for b in at.button if (b.key or "").startswith("acc_fill_")]
    assert sizes == ["3", "5", "10", "20", "30", "50"]
    chances = {n: .97 * .8 ** (n - 1) for n in (3, 5, 10, 20, 30, 50)}
    labels = {n: _fill(at, n).label.replace("\u00a0", " ") for n in chances}
    assert labels == {3: "3 legs · 62% fair 1.61", 5: "5 legs · 40% fair 2.52", 10: "10 legs · 13% fair 7.68", 20: "20 legs · 1% fair 71.53",
                      30: "30 legs · 1 in 666", 50: "50 legs · 1 in 57,800"}
    assert all(labels[n].startswith(f"{n} legs · {A.chance(p)}") for n, p in chances.items())
    lines = {n: _fill(at, n).label.replace("\u00a0", "_").split(" ") for n in (10, 50)}     # a phone may begin a new line only here
    assert lines == {10: ["10_legs_·_13%", "fair_7.68"], 50: ["50_legs_·", "1_in_57,800"]}
    _fill(at, 30).click().run()
    assert len(at.session_state["acc_legs"]) == 30 and all(_fill(at, n).disabled for n in (3, 5, 10, 20, 30))
    _fill(at, 50).click().run()
    legs = at.session_state["acc_legs"]
    assert len(legs) == MOST == len({k.rpartition(":")[0] for k in legs}) and "epl:3:o05" in legs and "epl:3:o15" not in legs
    assert not at.exception and "Only" not in _captions(at)


def test_filling_says_when_there_are_not_enough_matches(db_path, monkeypatch):
    _use(monkeypatch, *_matches(37))
    at = _open("accumulator", **ANY)
    assert _fill(at, 50).label.replace("\u00a0", " ") == "50 legs"                         # no chance for what it can't be
    _fill(at, 50).click().run()
    assert len(at.session_state["acc_legs"]) == 37
    assert "Only 37 instead of 50: the list has no more selections from other matches." in _captions(at)


def test_the_builder_says_a_long_slips_chance_as_one_in_so_many(db_path, monkeypatch):
    rows = _matches(50, price=1.25)
    _use(monkeypatch, *rows)
    at = _open("accumulator", acc_legs=_keys(rows[:30]), **ANY)
    assert "**30 legs picked** · **1 in 808** chance that all of them win · [See them](#your-legs)" in _captions(at)
    assert "Fair odds 807.79 · the last game starts" in _captions(at)
    got = _metrics(at)
    assert (got["Combined probability"], got["Fair price"], got["Combined bookmaker price"]) == ("1 in 808", "807.79", "807.79")
    at = _open("accumulator", acc_legs=_keys(rows), **ANY)
    assert "**1 in 70,100** chance that all of them win" in _captions(at) and "Fair odds 70,064.92" in _captions(at)
    assert _metrics(at)["Fair price"] == _metrics(at)["Combined bookmaker price"] == "70,064.92"
    at = _open("accumulator", acc_legs=_keys(rows[:10]), **ANY)                            # a usual one: the words it had
    assert "**10 legs picked** · **11%** that all of them win · [See them](#your-legs)  \nFair odds 9.31 · " in _captions(at)


def test_no_expected_value_for_a_long_slip(db_path, monkeypatch):
    """0.80 x 1.30 is 4% more than 1, and 30 such legs "+224%": that is the small optimism of each leg, multiplied."""
    rows = _matches(30, price=1.30)
    _use(monkeypatch, *rows)

    def price(n):
        [m] = [m for m in _open("accumulator", acc_legs=_keys(rows[:n]), **ANY).metric if m.label == "Combined bookmaker price"]
        return m
    assert price(20).delta == "EV +119%"
    long = price(21)
    assert not long.delta and "EV" not in str(long.delta) and "No expected value" in long.help and long.value == f"{1.3 ** 21:,.2f}"


def test_a_long_slip_has_a_word_of_care_and_a_short_one_has_none(db_path, monkeypatch):
    rows = _matches(21)
    _use(monkeypatch, *rows)
    assert LONG not in _captions(_open("accumulator", acc_legs=_keys(rows[:20]), **ANY))
    assert f"A slip of 21 legs: {LONG}" in _captions(_open("accumulator", acc_legs=_keys(rows), **ANY))


def test_your_legs_are_twenty_at_first_and_all_of_them_with_a_tap(db_path, monkeypatch):
    rows = _matches(50)
    _use(monkeypatch, *rows)

    def mine(at):
        return [b.key.removeprefix("acc_drop_") for b in at.button if (b.key or "").startswith("acc_drop_")]
    at = _open("accumulator", acc_legs=_keys(rows[:20]), **ANY)
    assert mine(at) == _keys(rows[:20]) and "acc_mine_more" not in [b.key for b in at.button]
    at = _open("accumulator", acc_legs=_keys(rows[:33]), **ANY)
    assert mine(at) == _keys(rows[:20]) and at.button(key="acc_mine_more").label == "Show more (13 left)"
    assert _metrics(at)["Legs"] == "33"                                                    # the rest of the page is about all of them
    at.button(key="acc_mine_more").click().run()
    assert mine(at) == _keys(rows[:33]) and "acc_mine_more" not in [b.key for b in at.button]
    at.button(key="acc_drop_epl:32:o15").click().run()
    assert mine(at) == _keys(rows[:32])                                                    # and they stay open
    at.button(key="acc_clear").click().run()
    _fill(at, 30).click().run()
    assert len(mine(at)) == 20 and at.button(key="acc_mine_more").label == "Show more (10 left)"


def test_the_checks_and_the_record_of_a_long_slip_say_small_chances_as_well(db_path, monkeypatch):
    """Two legs of one match, which the score model links, and 28 more: both chances under the leg checks are small ones."""
    rows = [*_matches(29), _leg("epl:0:o05", .93, match="Home 0 vs Away 0")]
    _use(monkeypatch, *rows)
    monkeypatch.setattr(A, "history_check", lambda *a, **k: {"wins": 0, "days": 60, "win_rate": 0.0, "avg_estimate": .8 ** 29})
    from nba_edge import linked_legs
    monkeypatch.setattr(linked_legs.GridSource, "__call__", lambda self, key: _grid())
    monkeypatch.setenv("NBA_EDGE_ACC_CALIBRATED_ESTIMATE", "1")
    monkeypatch.setattr("nba_edge.acc_quality.combined_record_prob", lambda legs, table: (.9 * .8 ** 29, 25))
    at = _open("accumulator", acc_legs=_keys(rows), **ANY)
    said = _captions(at)
    assert "Record-adjusted combined chance: **1 in 718** (25 of 30 legs adjusted" in said
    assert not at.error and re.search(r"Combined chance if every leg were unrelated: 1 in \d+\. With same-match legs linked: 1 in \d+ \(x1\.\d+\)\.", said)
    assert "won **0 of 60 days (0%)**, against 1 in 646 estimated" in said and "0.0%" not in said


def _grid():
    """The chances of every score of a made-up match: 1.6 goals for the one side and 1.2 for the other, on average."""
    home, away = (np.array([math.exp(-m) * m ** k / math.factorial(k) for k in range(11)]) for m in (1.6, 1.2))
    grid = np.outer(home, away)
    return grid / grid.sum()


# ---------------------------------------------------------------- the legs on this device
def _cookie(legs: list[str], monkeypatch, minutes: int = 29_999_999) -> tuple[str, int]:
    monkeypatch.setattr(slip.st, "session_state", {"acc_legs": legs, slip.STARTS: dict.fromkeys(legs, minutes)})
    return slip._cookie(), slip.left_behind()


@pytest.mark.parametrize("side", ["o15", "h1o05", "dc1x", "corners-o105", "1x2-o25-home"])
def test_fifty_legs_come_back_on_the_next_visit(side, monkeypatch):
    legs = [f"national_league:{401_800_000 + i}:{side}" for i in range(MOST)]
    value, missing = _cookie(legs, monkeypatch)
    assert missing == 0 and len(value) <= 3000 and list(slip._read(value)) == legs


def test_a_browser_gets_no_cookie_that_it_would_refuse(monkeypatch):
    """About 4,096 signs is what a browser keeps for one cookie. Very long keys: as many legs as there is room for, the first ones."""
    legs = [f"national_league:{401_800_000 + i}:player-goal_{314_000 + i}_{'Maximilian-Alexander-Mustermann'}" for i in range(MOST)]
    value, missing = _cookie(legs, monkeypatch)
    kept = list(slip._read(value))
    assert kept == legs[:len(kept)] and 20 < len(kept) < MOST and missing == MOST - len(kept)
    assert len(value) <= 3000 < len(value) + len(legs[-1]) + 10                            # not one fewer than fit
    some = _cookie(legs[:len(kept)], monkeypatch)
    assert some == (value, 0)


def test_the_builder_says_when_this_device_cannot_keep_them_all(db_path, monkeypatch, mem_store):
    monkeypatch.setattr(slip, "ROOM", 300)                                                 # room for a few
    rows = _matches(30)
    _use(monkeypatch, *rows)
    at = _go(_app(acc_legs=_keys(rows), acc_odds=0), "accumulator").run()                   # with the kick-off times of all of them
    kept = _cookies(at)[0].partition(";")[0].split("~")
    assert 5 < len(kept) < 30 and [x.partition("@")[0] for x in kept] == _keys(rows[:len(kept)])
    assert (f"This device keeps the first {len(kept)} of your legs until your next visit. Save the accumulator to keep all of them."
            in _captions(at))
    assert len(at.session_state["acc_legs"]) == 30 and _metrics(at)["Legs"] == "30"        # on this visit all of them are there
    at = _go(_app(acc_legs=_keys(rows[:5]), acc_odds=0), "accumulator")
    assert "This device keeps" not in _captions(at)
    monkeypatch.setattr(A, "can_save", lambda: False)                                      # where nothing can be saved nobody is told to
    at = _go(_app(acc_legs=_keys(rows), acc_odds=0), "accumulator").run()
    assert "of your legs until your next visit." in _captions(at) and "to keep all of them" not in _captions(at)


# ---------------------------------------------------------------- saved, sent, and on the other pages
def test_a_long_slip_can_be_saved_and_says_its_chance_there(db_path, monkeypatch, mem_store):
    rows = _matches(50, price=1.25)
    _use(monkeypatch, *rows)
    st.cache_data.clear()
    saved = A.save_slip("Long one", pd.DataFrame(rows))
    short = A.save_slip("Short one", pd.DataFrame(rows[:3]))
    assert len(saved["legs"]) == MOST and saved["prob"] == pytest.approx(.8 ** 50) and len(short["legs"]) == 3
    at = _open("accumulator")
    titles = [e.label for e in at.expander]
    assert any("**Long one** - PENDING · 0/50 legs won · 1 in 70,100 combined @ 70,064.92" in x for x in titles)
    assert any("**Short one** - PENDING · 0/3 legs won · 51% combined @ 1.95" in x for x in titles)


def test_the_whatsapp_message_of_a_long_slip(db_path, monkeypatch):
    """Without the kick-offs (tests/test_booking_long_codes.py), and with the chance as the page says it."""
    rows = _matches(50)
    _use(monkeypatch, *rows)
    for n, said in ((50, "1 in 70,100"), (20, "1.2%")):
        at = _open("accumulator", acc_legs=_keys(rows[:n]), **ANY)
        [url] = [e.proto.url for e in at.get("link_button") if e.proto.label == "WhatsApp"]
        text = unquote(url.partition("?text=")[2])
        assert f"Chance that all of them win: {said}, by the app's own estimate." in text
        assert text.startswith(f"My {n} picks\n\n1. ") and text.count(" · Home ") == n and len(url) < 8_000


def test_my_slips_takes_a_long_slip_and_saves_it(db_path, monkeypatch):
    rows = _matches(50, price=1.25)
    _use(monkeypatch, *rows)
    at = _open("mixed_slip", acc_legs=_keys(rows))
    assert _metrics(at)["Picked legs"] == "50"
    at.button(key="mix_more").click().run()
    for key in _keys(rows):
        at.text_input(key=f"mix_odds_{key}").input("1.25")
    at.run()
    assert not at.exception and _metrics(at)["Ready legs"] == "50 of 50"
    assert _metrics(at)["Combined model probability"] == "1 in 70,100"
    assert _metrics(at)["Combined reference price (app)"] == _metrics(at)["Combined SportyBet odds (you entered)"] == "70,064.92"
    _save(at, "7B9A2F", 10)
    got = _metrics(at)                                                                     # its card among the saved slips
    assert got["Model probability"] == "1 in 70,100" and got["Reference price (app)"] == got["SportyBet odds (you entered)"] == "70,064.92"


@pytest.mark.parametrize(("odds", "said"), [(1.5, "1.50"), (999.994, "999.99"), (70064.923, "70,064.92"), (999_999.4, "999,999.40"),
                                            (1_000_000, "1,000,000"), (698_186_494.75, "698,186,495")])
def test_the_odds_of_a_whole_slip_stay_on_one_line(odds, said):
    assert A.total(odds) == said


def test_very_large_odds_on_the_pages(db_path, monkeypatch):
    rows = _matches(50, prob=.6, price=1.6)
    _use(monkeypatch, *rows)
    at = _open("accumulator", acc_legs=_keys(rows), acc_min=.5, acc_odds=0)
    assert _metrics(at)["Combined bookmaker price"] == "16,069,380,443" and "Fair odds 123,719,307,607 · the last" in _captions(at)
    at = _open("mixed_slip", acc_legs=_keys(rows), mix_saved_odds={k: {"side": "o15", "value": "1.60"} for k in _keys(rows)})
    assert _metrics(at)["Combined SportyBet odds (you entered)"] == "16,069,380,443"


def _fields(at) -> list[str]:
    return [t.key.removeprefix("mix_odds_") for t in at.text_input if (t.key or "").startswith("mix_odds_")]


def test_my_slips_shows_twenty_legs_of_a_long_slip_at_first(db_path, monkeypatch):
    """The others come with a tap. What was typed for one of them stays, and a blocked one is counted on the button."""
    rows = [*_matches(49), _leg("nhl:7:pick", .6, sport="NHL", match="Boston Bruins vs New York Rangers", price=1.7)]
    keys = _keys(rows)
    keys.insert(30, keys.pop())
    _use(monkeypatch, *rows)
    at = _open("mixed_slip", acc_legs=keys)
    assert _fields(at) == keys[:20] and at.button(key="mix_more").label == "Show more (30 left, 1 blocked)"
    at.button(key="mix_more").click().run()
    assert _fields(at) == keys and not [b for b in at.button if b.key == "mix_more"]
    at.text_input(key=f"mix_odds_{keys[-1]}").input("1.25").run()
    assert _metrics(at)["Ready legs"] == "1 of 50"
    at.session_state["acc_legs"] = keys[30:]                                               # a short slip shows all of its legs, as before
    at.run()
    assert _fields(at) == keys[30:] and _metrics(at)["Ready legs"] == "1 of 20" and not [b for b in at.button if b.key == "mix_more"]
    at.session_state["acc_legs"] = [*keys[:20], keys[-1]]                                  # and a long one again twenty at first
    at.run()
    assert _fields(at) == keys[:20] and at.button(key="mix_more").label == "Show more (1 left)" and _metrics(at)["Ready legs"] == "1 of 21"
    assert at.button(key="mix_more").click().run().text_input(key=f"mix_odds_{keys[-1]}").value == "1.25" and not at.exception


def test_large_odds_have_commas_in_messages_and_on_live_slips(db_path, monkeypatch):
    leg = {"key": "epl:1:o15", "sport": "Soccer", "market": "Over 1.5", "match": "A vs B", "side": "o15", "status": "lost", "t": SOON.isoformat()}
    done = {"id": "x", "name": "Long one", "status": "lost", "legs": [leg] * 50, "legs_won": 0, "price": 497929.22, "sportybet_odds": 497929.22,
            "created_at": "2026-12-26T10:00:00+00:00"}
    monkeypatch.setattr(A, "load_slips", lambda: [done])
    monkeypatch.setattr(A, "grade", lambda slips, path=None: slips)
    monkeypatch.setattr(M, "settle", lambda slips, path=None: slips)
    [(title, text, _)], [(other, more, _)] = A.settled_messages(db_path), M.settled_messages([done], db_path)
    assert title.endswith("LOST (0/50 legs) @ 497,929.22") and other.endswith("0/50 legs won @ 497,929.22")
    assert text.count("A vs B") == more.count("A vs B") == 50 and all(len(notify.parts(x)) < notify.MOST_PARTS for x in (text, more))
    shown = {"title": "Long one", "state": "open", "playing": False, "next": None, "odds": 497929.22, "counts": {}, "legs": []}
    assert "0 leg @ 497,929.22" in cards.live_slip(shown)


def test_the_older_page_takes_fifty_as_well(db_path, monkeypatch):
    rows = _matches(55, price=1.30)
    _use(monkeypatch, *rows)
    at = _open("terminal_accumulators", term_acc_legs=_keys(rows[:50]))
    assert at.multiselect(key="term_acc_legs").proto.max_selections == MOST
    got = _metrics(at)
    assert (got["Legs"], got["Combined chance"], got["Fair price"]) == ("50", "1 in 70,100", "70,064.92")


# ---------------------------------------------------------------- the operator: a list in one go
def _many(n: int, start: int = 4000, first: float = .79) -> list[tuple]:
    """Matches on the three days from NOW in four leagues. The home win is the pick of each, one less likely than the other, at 1.40."""
    return [(start + i, ("championship", "epl", "laliga", "serie_a")[i % 4], str(start + i), f"2026-12-{18 + i % 3}T{15 + i % 8}:00:00Z",
             f"Home {_word(i)}", f"Away {_word(i)}", first - i * .001, .12) for i in range(n)]


def _word(i: int) -> str:
    return f"{chr(65 + i // 26)}{chr(97 + i % 26)}"


@pytest.fixture
def season(db):
    _seed_fixtures(db, _many(70))
    return db


@pytest.mark.parametrize(("text", "count"), [
    ("Give me 21 football legs", 21), ("Give me 30 football legs", 30), ("Give me a 50-leg football accumulator", 50),
    ("Show me 35 football predictions", 35), ("30 fold football acca", 30), ("Give me 10 Premier League and 15 La Liga legs", 25)])
def test_the_operator_gives_as_many_as_asked_for(season, text, count):
    res = _run(season, text)
    p = res.proposal
    assert p is not None, res.clarification
    assert p.constraints.count == count == len(p.selected) and _no_fixture_twice(p.selected)
    assert list(p.selected["rank"]) == sorted(p.selected["rank"]) and p.status != "failed" and not p.unmet


@pytest.mark.parametrize("text", ["Give me 51 legs", "Show me 60 football predictions", "Give me 75 football legs today"])
def test_more_than_fifty_are_refused(season, text):
    res = _run(season, text)
    assert res.proposal is None and "1 to 50" in res.clarification


def test_what_is_missing_from_a_long_list_is_said(db):
    _seed_fixtures(db, _many(30))
    p = _run(db, "Give me 50 football legs").proposal
    assert 30 <= len(p.selected) < 50 and _no_fixture_twice(p.selected)
    assert any(f"You asked for 50 selections; only {len(p.selected)} qualify" in u for u in p.unmet)


def test_odds_that_take_more_than_twenty_picks(season):
    """Every match has a home win at 1.40: 21 of them are worth 1,171 together and 20 are worth 837."""
    p = _run(season, "1000 odds from football").proposal
    assert len(p.selected) == 21 and p.combined["worth"] == pytest.approx(1.4 ** 21) and _no_fixture_twice(p.selected) and not p.unmet
    far = _run(season, "90000000 odds from football").proposal                             # 1.40 ** 50 is 20 million
    assert len(far.selected) == MOST and any("50 is the most an accumulator can have." in u for u in far.unmet)
    assert any("(at most 50)" in x for x in C.describe(P.parse("10 odds today").constraints))


def test_an_open_search_starts_with_twenty_and_every_other_list_is_whole():
    for text, first in (("Show me football predictions", 20), ("NBA predictions today", 20), ("Show me 30 football predictions", 50),
                        ("Give me 30 legs", 50), ("10 odds today", 50)):
        assert C.listed(P.parse(text).constraints) == first, text


# ---------------------------------------------------------------- the operator: a long list is changed
def _names(t: _Talk) -> list[str]:
    return [m.split(" vs ")[0].removeprefix("Home ") for m in t.p.selected["match"]]


@pytest.mark.parametrize("text", ["remove number 25", "without the Premier League and remove number 25"])
def test_a_search_counts_only_the_picks_that_it_lists(season, text):
    """It has found more than 200 and lists twenty: what is further down has no number yet."""
    t = _Talk(season, "Show me football predictions")
    before = _names(t)
    t.say(text)
    assert t.ask == "The list has 20 picks, so there is no number 25." and _names(t) == before and len(before) > 200


@pytest.fixture
def thirty(season):
    t = _Talk(season, "Give me 30 football legs")
    assert len(_names(t)) == 30
    return t


@pytest.mark.parametrize(("text", "out"), [
    ("remove number 27", [27]), ("remove the 27th", [27]), ("remove number twenty seven", [27]), ("remove number twenty-seven", [27]),
    ("take the twenty-seventh out", [27]), ("number twenty seven out", [27]), ("remove the thirtieth", [30]), ("remove the twentieth", [20]),
    ("remove the eleventh", [11]), ("remove the twenty first one", [21]), ("remove 21 to 25", [21, 22, 23, 24, 25]),
    ("remove twenty-one to twenty five", [21, 22, 23, 24, 25]), ("remove numbers 3, 21 and 30", [3, 21, 30]),
    ("remove numbers twenty and five", [5, 20]), ("remove numbers twenty, five", [5, 20]), ("remove the last ten", list(range(21, 31))),
    ("remove the last twenty five", list(range(6, 31))), ("remove twenty-five picks", list(range(6, 31))),
    ("keep the first twenty-five", list(range(26, 31))), ("keep the first 25", list(range(26, 31))), ("make it twenty-two", list(range(23, 31))),
    ("make it twenty", list(range(21, 31)))])
def test_picks_taken_out_of_a_long_list(thirty, text, out):
    before = _names(thirty)
    thirty.say(text)
    assert thirty.ask is None, thirty.ask
    assert _names(thirty) == [x for i, x in enumerate(before, 1) if i not in out]


@pytest.mark.parametrize(("text", "size"), [
    ("make it 50", 50), ("make it fifty", 50), ("make it forty", 40), ("make it thirty five", 35), ("make it thirty-five legs", 35), ("20 more", 50),
    ("twenty more", 50), ("ten more", 40), ("thirteen more", 43)])
def test_picks_added_to_a_long_list(thirty, text, size):
    before = _names(thirty)
    thirty.say(text)
    assert thirty.ask is None, thirty.ask
    assert _names(thirty)[:30] == before and len(_names(thirty)) == size and _no_fixture_twice(thirty.p.selected)


@pytest.mark.parametrize("text", ["make it 51", "21 more", "twenty-one more", "twenty one more", "thirty more", "make it fifty five"])
def test_a_list_never_grows_over_fifty(thirty, text):
    before = _names(thirty)
    thirty.say(text)
    assert (thirty.ask, _names(thirty)) == ("An accumulator can have 1 to 50 selections.", before)


@pytest.mark.parametrize("text", ["remove number 31", "remove number thirty one", "replace the 40th", "keep 1 to forty"])
def test_a_number_that_the_list_does_not_have(thirty, text):
    before = _names(thirty)
    thirty.say(text)
    assert thirty.ask.startswith("The list has 30 picks, so there is no number ") and _names(thirty) == before


def test_a_pick_far_down_the_list_is_replaced(thirty):
    before = _names(thirty)
    thirty.say("replace number twenty-nine")
    now = _names(thirty)
    assert set(before) - set(now) == {before[28]} and len(now) == 30 and len(set(now) - set(before)) == 1
    thirty.say("undo")
    assert _names(thirty) == before


def test_many_picks_are_not_all_named_in_the_answer(thirty):
    before = _names(thirty)
    thirty.say("remove the last 10")
    assert thirty.said.startswith(f"Numbers 21 to 30 are out: Home {before[20]} vs Away {before[20]}; Home {before[21]} vs Away {before[21]}; "
                                  f"Home {before[22]} vs Away {before[22]} and 7 more.")
    thirty.say("undo", "remove 2 to 4")                                                    # a few are, as before
    assert thirty.said.startswith("Numbers 2, 3 and 4 are out: ") and "more" not in thirty.said.partition("Say")[0]
    thirty.say("undo", "remove numbers 1, 2, 3, 4, 5 and 9")                               # six, but not one after the other
    assert thirty.said.startswith("Numbers 1, 2, 3, 4, 5 and 9 are out: ")
    thirty.say("undo", "replace the last 10")
    assert "Say 'remove numbers 21 to 30' to only take them out." in thirty.said or "New: " in thirty.said
    thirty.say("undo", "keep 1 to 25")
    assert f"Kept: Home {before[0]} vs Away {before[0]}; " in thirty.said and "and 22 more." in thirty.said


def test_the_words_of_a_sentence_about_many_picks_can_be_said_back(thirty):
    """What the operator suggests has to be read as it is meant."""
    before = _names(thirty)
    thirty.say("remove numbers 21 to 30")
    assert thirty.ask is None and _names(thirty) == before[:20]


@pytest.mark.parametrize(("size", "buttons"), [(48, True), (49, False), (50, False)])
def test_two_more_is_offered_as_long_as_they_fit(season, size, buttons):
    t = _Talk(season, f"Give me {size} football legs")
    assert ("2 more" in CH.suggestions(t.c, size, None, t.kept["rows"])) is buttons
    t.say("2 more")
    assert (t.ask is None) is buttons and len(t.p.selected) == (50 if buttons else size)


@pytest.mark.parametrize(("text", "change"), [
    ("remove number twenty seven", True), ("make it thirty", True), ("twenty-five more", True), ("replace the thirtieth", True),
    ("only thirty legs", True), ("Give me 30 legs", False), ("Give me thirty legs", False), ("30 football legs", False)])
def test_what_is_typed_at_the_top_is_told_apart_as_before(text, change):
    assert CH.is_change(text) is change


@pytest.mark.parametrize("word", ["thirty", "forty", "fifty", "twenty"])
def test_a_saved_slip_named_with_a_number_word_is_asked_about(word):
    """It was answered with the latest slip for numbers above twenty, because no slip was that long."""
    got = P.parse(f"Walk me through my {word}-leg accumulator")
    assert got.constraints is None and f"Please write the number '{word}' in digits" in got.clarification


def test_a_lost_long_slip(db):
    """Graded by the app from the final scores: 29 matches ended 2-1, and one 0-0."""
    store.upsert_games([{"league": "epl", "game_id": str(i), "season": 2027, "game_date": "2026-12-12", "tipoff_utc": "2026-12-12T15:00Z",
                         "home_id": "H", "home_name": f"Home {i}", "home_abbr": "HOM", "away_id": "A", "away_name": f"Away {i}",
                         "away_abbr": "AWY", "neutral": 0, "status": "final", "home_score": 0 if i == 4 else 2,
                         "away_score": 0 if i == 4 else 1} for i in range(30)], db)
    legs = [{**r, "t": "2026-12-12T15:00:00+00:00", "market": "Over 1.5", "status": "pending"} for r in _matches(30)]
    slip_ = {"id": "a", "name": "Long one", "created_at": "2026-12-12T09:00:00+00:00", "legs": legs}
    for prob, chance in ((.8, "about a 1 in 808 chance"), (.6, "a chance of under 1 in a million")):
        slip_["legs"] = [{**x, "prob": prob} for x in legs]
        said = K.answer("Why did my last accumulator lose?", now=NOW, db_path=db,
                        saved_loaders={"load_accumulators": lambda: [slip_], "load_mixed": list})
        assert "29 of 30 legs won" in said.title
        assert (f"Before kick-off the system gave the whole slip {chance} (legs treated as independent), so a loss was the more likely "
                "outcome.") in " ".join(said.lines)


def test_the_operator_says_how_many_the_builder_takes(db):
    assert any("one tap under a list of up to 50 picks" in x for x in _run(db, "help").answer.lines)


# ---------------------------------------------------------------- the operator's page
def _soon(n: int) -> list[tuple]:
    """Matches of the next hours on the real clock, for the page."""
    first = pd.Timestamp.now(tz="UTC").floor("min") + pd.Timedelta(hours=5)
    return [(7000 + i, ("championship", "epl", "laliga", "serie_a")[i % 4], str(7000 + i), (first + pd.Timedelta(minutes=10 * i)).isoformat(),
             f"Home {_word(i)}", f"Away {_word(i)}", .79 - i * .001, .12) for i in range(n)]


def test_fifty_picks_on_the_page_and_in_the_builder_with_one_tap(_page_env):
    _seed_fixtures(_page_env, _soon(60))
    at = _page_run("Give me 50 football legs")
    rows = _rows(at)
    assert len(rows) == 50 and not any("Show more" in b.label for b in at.button) and not _table(at).proto.expanded
    got = _metrics(at)
    assert got["Selections"] == "50 / 50" and re.fullmatch(r"1 in [\d,]{6,7}", got["Combined system probability"])
    assert got["Combined reference odds"] == "20,248,916"
    assert _labels(at) == {"add": "Put these 50 picks in the Builder"}
    _tap(at, "op_put_add")
    assert len(_legs(at)) == 50 and [s.value for s in at.success][-1] == "These 50 picks are in the Builder."
    at.chat_input(key="op_change").set_value("remove number forty five").run()
    assert not at.exception and len(_rows(at)) == 49 and rows[44].split(" ·")[0] not in " ".join(_rows(at))


def test_an_open_search_on_the_page(_page_env):
    """Twenty at first, as before. The button for the Builder is there once all of them are on the screen."""
    _seed_fixtures(_page_env, _soon(33))
    ask = "Show me football home wins for the next 5 days"
    at = _page_run(ask)
    hint = "To put picks in the Accumulator Builder with one tap, ask for a number of them, up to 50."
    assert len(_rows(at)) == 20 and hint in _page_text(at) and _labels(at) == {} and _table(at).proto.expanded
    [more] = [b for b in at.button if b.label.startswith("Show more")]
    left = int(re.search(r"\d+", more.label)[0])
    more.click().run()
    assert not at.exception and len(_rows(at)) == 20 + left and hint not in _page_text(at)
    assert _labels(at) == {"add": f"Put these {20 + left} picks in the Builder"}


def test_the_one_tap_button_stops_at_fifty():
    full = _matches(MOST - 1, side="u45")
    rows = [_leg(f"laliga:{i}:home", .8, match=f"Club {i} vs Team {i}") for i in range(4)]
    at = _put(rows, full, acc_legs=_keys(full))
    assert _labels(at) == {"add": "Add 1 of these 4 picks to my 49 legs", "only": "Use only these 4 picks"}
    assert "Left out, because the Builder takes 50 legs at most: Club 1 vs Team 1, Club 2 vs Team 2, Club 3 vs Team 3." in _captions(at)
    assert len(_legs(_tap(at, "x_put_add"))) == MOST


def test_the_pages_of_a_long_slip_have_no_error(db_path, monkeypatch):
    """Every page that is about the picked legs, with 50 of them."""
    rows = _matches(50, price=1.25)
    _use(monkeypatch, *rows)
    st.cache_data.clear()
    for page in ("slip_check", "live_slips", "booking_codes", "today"):
        _open(page, acc_legs=_keys(rows))                                                  # it fails with any error on the page
    assert E.LONGEST >= 2000                                                               # and a long request can still be typed
