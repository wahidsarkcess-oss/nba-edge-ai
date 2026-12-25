"""Finding matches on the Booking Codes page (nba_edge/booking/browse.py and app_pages/booking_codes.py): search, sport, competition,
days in Ghana, pages, and the chosen picks, which stay through all of it. The provider is the mock of test_booking_codes; no test
uses the network. What the page did before is tested in test_booking_page.py."""
# ruff: noqa: F811 - the fixtures come from test_booking_page.py

from __future__ import annotations

import ast
import random
import re
from datetime import UTC, datetime
from html import unescape
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import ElementTree

from nba_edge import accumulator as A
from nba_edge.booking import browse as B
from nba_edge.booking import client as C
from nba_edge.booking import owner as O
from nba_edge.booking import workflow as W
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import cards, slip
from tests.test_booking_codes import BOOK, _row, new_desk, provider  # noqa: F401
from tests.test_booking_owner import HASH
from tests.test_booking_page import (  # noqa: F401
    ROOT,
    SECRETS,
    SOON,
    _button,
    _enter,
    _open,
    _session,
    _started_anew,
    _text,
    _tick,
    fixtures,
)

NOW = datetime(2026, 12, 25, 21, 30, tzinfo=UTC)              # in Ghana Friday, December 25, 21:30


@pytest.fixture(autouse=True)
def browser(monkeypatch) -> dict[str, list[str]]:
    """Only what a browser sends. That is a button only when it was tapped: the test tool sends all others as well, as not tapped, and
    Streamlit then calls what belongs to those that have gone from the page. And a browser knows what is chosen in a box by its words
    alone: it goes on sending the words it was first given, also if the app has other ones for the same choice by now. The fixture is
    {box: these words}."""
    everything, words = ElementTree.get_widget_states, {}

    def sent(self):
        states, boxes = everything(self), {b.id: b for b in self.multiselect}
        for gone in set(words) - set(boxes):
            del words[gone]
        for i, b in boxes.items():
            if b._value is not None or b.proto.set_value:
                words[i] = list(b.values if b._value is not None else b.proto.raw_values)
            words.setdefault(i, [b.options[n] for n in b.proto.default])
        for w in states.widgets:
            if w.id in words:
                w.string_array_value.data[:] = words[w.id]
        tapped = [w for w in states.widgets if w.WhichOneof("value") and (w.trigger_value or w.WhichOneof("value") != "trigger_value")]
        del states.widgets[:]
        states.widgets.extend(tapped)
        return states
    monkeypatch.setattr(ElementTree, "get_widget_states", sent)
    return words


def _pool(*rows) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=A.COLS)


def _keys(rows: pd.DataFrame) -> list[str]:
    return rows["match_key"].drop_duplicates().tolist()


ARSENAL = _row("epl:1:o25", "Soccer", "Arsenal vs Everton", "Over 2.5", "o25", .58, 1.8, pd.Timestamp("2026-12-26 15:00Z"), "Premier League")
POOL = _pool(
    ARSENAL, {**ARSENAL, "key": "epl:1:u45", "market": "Under 4.5", "side": "u45", "prob": .86, "price": float("nan")},
    _row("ligue1:2:o15", "Soccer", "Paris Saint-Germain vs Lyon", "Over 1.5", "o15", .81, t=pd.Timestamp("2026-12-27 20:00Z"),
         competition="Ligue 1"),
    _row("laliga:3:o15", "Soccer", "Atlético Madrid vs Real Betis", "Over 1.5", "o15", .77, t=pd.Timestamp("2027-01-09 20:00Z"),
         competition="La Liga"),
    _row("nba:4:pick", "NBA", "New York Knicks @ Boston Celtics", "Boston Celtics to win", "home", .71, t=pd.Timestamp("2026-12-26 01:00Z"),
         competition="NBA"),
    _row("ncaab:5:o", "NCAAB", "Duke Blue Devils @ Kansas Jayhawks", "Over 141.5", "over", .55, t=pd.Timestamp("2026-12-28 00:00Z"),
         competition="NCAAB"),
    _row("nhl:6:pick", "NHL", "New York Rangers @ Boston Bruins", "Boston Bruins to win", "home", .62, t=pd.Timestamp("2026-12-25 23:00Z"),
         competition="NHL"))
IN_ORDER = ["nhl:6", "nba:4", "epl:1", "ligue1:2", "ncaab:5", "laliga:3"]                      # by kick-off


# ---------------------------------------------------------------- the list
def test_the_list_holds_every_match_of_the_pool_the_soonest_first():
    rows = B.listed(POOL, slip.LOWEST)
    assert _keys(rows) == IN_ORDER and sorted(rows["key"]) == sorted(POOL["key"])
    assert rows.loc[rows["match_key"] == "epl:1", "key"].tolist() == ["epl:1:u45", "epl:1:o25"]           # the likeliest pick first
    big = _pool(*(_row(f"epl:{i}:o15", "Soccer", f"Home {i} vs Away {i}", "Over 1.5", "o15", .6, t=SOON) for i in range(500)))
    assert len(_keys(B.find(B.listed(big, slip.LOWEST), NOW))) == 500                          # not only the likeliest forty


def test_picks_under_the_lowest_chance_of_the_builder_are_not_offered():
    low = [{**ARSENAL, "key": f"epl:1:{i}", "prob": p} for i, p in enumerate((.4999, .5, float("nan")))]
    assert B.listed(_pool(*low), slip.LOWEST)["key"].tolist() == ["epl:1:1"] and slip.LOWEST == .5


def test_picks_keep_the_values_and_keys_of_the_pool():
    before = POOL.copy(deep=True)
    rows = B.listed(POOL, slip.LOWEST).set_index("key")
    pd.testing.assert_frame_equal(POOL, before)
    for r in POOL.to_dict("records"):
        assert rows.loc[r["key"], ["match_key", "sport", "side", "prob", "t"]].tolist() == [r[c] for c in ("match_key", "sport", "side", "prob", "t")]
        assert rows.at[r["key"], "price"] == r["price"] or pd.isna(r["price"]) and pd.isna(rows.at[r["key"], "price"])


def test_a_match_is_listed_once():
    twin = {**ARSENAL, "key": "other:9:o25", "match_key": "other:9"}                           # the same match under another key
    next_day = {**ARSENAL, "key": "epl:7:o25", "match_key": "epl:7", "t": ARSENAL["t"] + pd.Timedelta(days=1)}
    rows = B.listed(_pool(ARSENAL, ARSENAL, twin, next_day), slip.LOWEST)
    assert rows["key"].tolist() == ["epl:1:o25", "epl:7:o25"]
    here = B.page(B.listed(POOL, slip.LOWEST), 1, 40)
    assert list(here) == IN_ORDER and [r["key"] for r in here["epl:1"]] == ["epl:1:u45", "epl:1:o25"]


TWIN = {**ARSENAL, "key": "other:9:o25", "match_key": "other:9"}                               # Arsenal vs Everton under a second key


@pytest.mark.parametrize(("other", "one"), [
    ({}, True), ({"t": ARSENAL["t"] + pd.Timedelta(hours=11, minutes=59)}, True), ({"t": ARSENAL["t"] - pd.Timedelta(minutes=30)}, True),
    ({"match": "Everton vs Arsenal"}, True), ({"market": "Under 4.5", "side": "u45", "prob": .1}, True),
    ({"t": ARSENAL["t"] + pd.Timedelta(hours=12)}, False), ({"t": ARSENAL["t"] - pd.Timedelta(hours=12)}, False),              # they meet again
    ({"match": "Arsenal vs Fulham"}, False), ({"sport": "NHL"}, False), ({"match": None}, False)])
def test_a_match_that_the_pool_has_under_two_keys_is_one_match(other, one):
    of = B.same(_pool(*POOL.to_dict("records"), {**TWIN, **other}))
    assert sorted(of["epl:1"]) == (["epl:1", "other:9"] if one else ["epl:1"]) and of["other:9"] == (of["epl:1"] if one else ["other:9"])
    assert {k: v for k, v in of.items() if k not in ("epl:1", "other:9")} == {k: [k] for k in IN_ORDER if k != "epl:1"}


def test_a_match_is_known_by_the_names_the_app_shows_and_not_without_any():
    paris = POOL.iloc[2].to_dict()                                                             # "Paris Saint-Germain vs Lyon" in the pool
    assert sorted(B.same(_pool(paris, {**paris, "key": "other:9:o15", "match_key": "other:9", "match": "PSG vs Lyon"}))["other:9"]) == ["ligue1:2", "other:9"]
    for name in (None, "", "To be decided vs To be decided"):
        assert B.same(_pool({**ARSENAL, "match": name}, {**TWIN, "match": name})) == {"epl:1": ["epl:1"], "other:9": ["other:9"]}
    assert B.same(_pool()) == {}


def test_a_match_with_two_kick_offs_is_listed_with_both():
    """Nobody knows which one is right, so neither is hidden. The page still takes only one pick of it."""
    late = {**TWIN, "t": ARSENAL["t"] + pd.Timedelta(hours=2)}
    assert _keys(B.listed(_pool(ARSENAL, late), slip.LOWEST)) == ["epl:1", "other:9"]
    assert _keys(B.listed(_pool(ARSENAL, {**TWIN, "match": "Everton vs Arsenal"}), slip.LOWEST)) == ["epl:1"]


def test_missing_names_and_an_empty_pool_do_no_harm():
    rows = B.listed(_pool({**ARSENAL, "competition": None}, {**POOL.iloc[4], "match": float("nan")}), slip.LOWEST)
    assert _keys(B.find(rows, NOW)) == ["nba:4", "epl:1"] and _keys(B.find(rows, NOW, "everton")) == ["epl:1"]
    assert B.find(rows, NOW, "nan").empty and B.find(rows, NOW, "none").empty
    for empty in (_pool(), _pool({**ARSENAL, "prob": .2})):
        none = B.find(B.listed(empty, slip.LOWEST), NOW, "arsenal", ["Premier League"], 3)
        assert none.empty and B.pages(0, 40) == 1 and B.page(none, 1, 40) == {}


# ---------------------------------------------------------------- search and filters
@pytest.mark.parametrize(("words", "found"), [
    ("arsenal", ["epl:1"]), ("EVERTON", ["epl:1"]), ("rsena", ["epl:1"]),                      # home team, away team, a part of a name
    ("Arsenal vs Everton", ["epl:1"]), ("everton arsenal", ["epl:1"]), ("arsenal-everton", ["epl:1"]), ("Arsenal – Everton", ["epl:1"]),
    ("Celtics vs Knicks", ["nba:4"]), ("knicks @ celtics", ["nba:4"]), ("Knicks@Celtics", ["nba:4"]), ("new york", ["nhl:6", "nba:4"]),
    ("psg", ["ligue1:2"]), ("Paris Saint-Germain", ["ligue1:2"]),                              # the name shown, and the pool's own
    ("atletico", ["laliga:3"]), ("ATLÉTICO  madrid!", ["laliga:3"]),
    ("premier league", ["epl:1"]), ("ligue 1", ["ligue1:2"]), ("nba", ["nba:4"]),              # competitions
    ("spain", ["laliga:3"]), ("la liga", ["laliga:3"]),
    ("football", ["epl:1", "ligue1:2", "laliga:3"]), ("college basketball", ["ncaab:5"]), ("tennis", []),                    # sports
    ("over 1.5", ["ligue1:2", "laliga:3"]), ("over 2.5", ["epl:1"]), ("celtics to win", ["nba:4"]),           # not "Over 141.5"
    ("141.5", ["ncaab:5"]), ("over 14", ["ncaab:5"]),                                          # while it is being typed
    ("arsenal lyon", []), ("arsenal nba", []), ("zzz", []), ("", IN_ORDER), ("   ", IN_ORDER), (" - (", IN_ORDER)])
def test_search_finds_teams_matches_competitions_sports_and_picks(words, found):
    assert _keys(B.find(B.listed(POOL, slip.LOWEST), NOW, words)) == found


def test_a_competition_is_found_by_the_name_shown_and_by_the_one_stored():
    rows = B.listed(_pool({**ARSENAL, "key": "scot_prem:8:o25", "match_key": "scot_prem:8", "competition": "Scottish Premiership"}), slip.LOWEST)
    assert rows["competition"].tolist() == ["Scotland - Premiership"]
    assert all(len(B.find(rows, NOW, words)) == 1 for words in ("scottish premiership", "Scotland - Premiership"))


SIDES = _pool(*(
    _row(key, sport, match, market, "x", .6, t=pd.Timestamp("2026-12-26 15:00Z") + pd.Timedelta(hours=i), competition=competition)
    for i, (key, sport, competition, match, market) in enumerate((
        ("epl:1:x", "Soccer", "Premier League", "Sunderland vs Fulham", "Over 2.5"),
        ("championship:2:x", "Soccer", "Championship", "Blackburn Rovers vs Millwall", "Under 3.5"),
        ("ligue2:3:x", "Soccer", "Ligue 2", "Guingamp vs Troyes", "Over 1.5"), ("ligue1:4:x", "Soccer", "Ligue 1", "Lyon vs Nantes", "Under 4.5"),
        ("bundesliga2:5:x", "Soccer", "2. Bundesliga", "Hannover 96 vs 1. FC Nuremberg", "First-half Over 0.5"),
        ("nba:6:x", "NBA", "NBA", "Miami Heat @ Boston Celtics", "Boston Celtics to win"),
        ("nba:7:x", "NBA", "NBA", "Boston Celtics @ Miami Heat", "Miami Heat to win"),
        ("ncaab:8:x", "NCAAB", "College basketball", "Duke Blue Devils @ Kansas Jayhawks", "Over 141.5"),
        ("laliga:9:x", "Soccer", "La Liga", "Getafe vs Osasuna", "Getafe or draw (1X)"),
        ("epl:10:x", "Soccer", "Premier League", "Sunderland vs Brentford", "Sunderland or draw (1X)"),
        ("championship:11:x", "Soccer", "Championship", "Bristol Rovers vs Coventry", "Bristol Rovers to win")))))


@pytest.mark.parametrize(("words", "found"), [
    ("under 2.5", []), ("over 3.5", []), ("sunderland under", []), ("sunderland under 2.5", []), ("rovers over 3.5", []), ("hannover under 0.5", []),
    ("over 2.5", [1]), ("Under 3.5", [2]), ("sunderland over 2.5", [1]), ("under 3,5 ROVERS", [2]), ("3.5", [2]), ("3.5 under", [2]),
    ("over", [1, 3, 5, 8]), ("UNDER", [2, 4]), ("over/2.5", [1]), ("hannover over 0.5", [5]), ("first half over", [5]),
    ("over 14", [8]), ("over 141.5", [8]), ("under 14", []), ("under 141.5", []), ("over 1.5", [3]), ("over 1", [3, 8]), ("141", [8]), ("41", []),
    ("over 9", []), ("over 96", []),                                                           # which is a part of Hannover's name
    ("sunderland", [1, 10]), ("sunder", [1, 10]), ("rovers", [2, 11]), ("rover", [2, 11]), ("hannover", [5]), ("ove", [1, 2, 3, 5, 8, 11]),
    ("ligue 1", [4]), ("ligue 2", [3]), ("ligue 2 over 1.5", [3]), ("bundesliga 2", [5]), ("2. bundesliga", [5]),                  # not Over 1.5 and Over 2.5
    ("hannover 96", [5]), ("1. fc", [5]), ("1.FC Nuremberg", [5]),
    ("celtics to win", [6]), ("heat to win", [7]), ("celtics win", [6]), ("nba to win", [6, 7]), ("celtics", [6, 7]), ("to win", [6, 7, 11]),
    ("rovers to win", [11]), ("coventry to win", []), ("getafe or draw", [9]), ("osasuna or draw", []), ("la liga or draw", [9]),
    ("sunderland or draw", [10])])
def test_a_side_and_a_line_are_looked_for_in_the_pick_and_not_in_a_name(words, found):
    """"Under 2.5" finds no Over 2.5 of Sunderland, which is the opposite, and "Ligue 1" no Over 1.5 of Ligue 2."""
    assert [int(k.split(":")[1]) for k in _keys(B.find(B.listed(SIDES, slip.LOWEST), NOW, words))] == found


def test_both_sides_of_a_line_are_told_apart_for_teams_with_over_and_under_in_their_names():
    clubs = [("epl:1", "Sunderland vs Hannover 96"), ("epl:2", "Blackburn Rovers vs Seattle Sounders"), ("epl:3", "Arsenal vs Everton")]
    rows = B.listed(_pool(*(_row(f"{key}:{side[0]}{line}", "Soccer", match, f"{side} {line}.5", "x", .6, t=SOON) for key, match in clubs
                            for side in ("Over", "Under") for line in (1, 2, 3))), slip.LOWEST)
    for side in ("Over", "Under"):
        for line in (1, 2, 3):
            for words in (f"{side} {line}.5", f"{side.lower()} {line},5", f"{line}.5 {side.upper()}"):
                found = B.find(rows, NOW, words)
                assert set(found["market"]) == {f"{side} {line}.5"} and sorted(_keys(found)) == [key for key, _ in clubs], words
                for club, key in (("sunderland", "epl:1"), ("hannover 96", "epl:1"), ("rovers", "epl:2"), ("sounders", "epl:2")):
                    for both in (f"{club} {words}", f"{words} {club}"):
                        assert B.find(rows, NOW, both)["key"].tolist() == [f"{key}:{side[0]}{line}"], both
        assert set(B.find(rows, NOW, side)["market"]) == {f"{side} {line}.5" for line in (1, 2, 3)}
    both = B.listed(_pool({**ARSENAL, "market": "Over 1.5 and under 4.5", "side": "x"}), slip.LOWEST)                          # a side goes with its own line
    assert [len(B.find(both, NOW, x)) for x in ("over 1.5", "under 4.5", "under 4", "over 4.5", "under 1.5", "over 4")] == [1, 1, 1, 0, 0, 0]
    town = B.listed(_pool({**ARSENAL, "match": "Over Town vs Everton", "market": "Under 4.5", "side": "u45"}), slip.LOWEST)    # and not with a team
    assert [len(B.find(town, NOW, x)) for x in ("over town", "over 4.5", "over", "town under 4.5")] == [0, 0, 0, 1]


@pytest.mark.parametrize("words", ["(", "[a", "\\", ".*", "over (", "over .", "over ?", "+1", "~", "#", "$^", "²", "🏀", "(1X)", "x|y"])
def test_no_search_is_an_error(words):
    assert len(B.find(B.listed(POOL, slip.LOWEST), NOW, words)) in range(len(POOL) + 1)


def test_a_search_for_a_pick_leaves_out_the_other_picks_of_the_match():
    rows = B.listed(POOL, slip.LOWEST)
    assert B.find(rows, NOW, "arsenal over 2.5")["key"].tolist() == ["epl:1:o25"]
    assert B.find(rows, NOW, "arsenal")["key"].tolist() == ["epl:1:u45", "epl:1:o25"]


def test_competitions_and_all_filters_together():
    rows = B.listed(POOL, slip.LOWEST)
    france, england = (rows.loc[rows["match_key"] == k, "competition"].iloc[0] for k in ("ligue1:2", "epl:1"))
    assert _keys(B.find(rows, NOW, competitions=[france])) == ["ligue1:2"]
    assert _keys(B.find(rows, NOW, competitions=[france, england])) == ["epl:1", "ligue1:2"]
    assert _keys(B.find(rows, NOW, competitions=[])) == IN_ORDER and B.find(rows, NOW, competitions=["Serie A"]).empty
    assert _keys(B.find(rows, NOW, "over", [france, england], 2)) == ["epl:1"]
    assert B.find(rows, NOW, "lyon", [england], None).empty


# ---------------------------------------------------------------- days in Ghana
@pytest.mark.parametrize(("start", "listed_for"), [
    ("2026-12-25T21:29:59Z", []), ("2026-12-25T21:30:00Z", []),                                # started: in none of the lists
    ("2026-12-25T21:30:01Z", ["Today", "Next 3 days", "Next 7 days", "All available"]),
    ("2026-12-25T23:59:59.999999Z", ["Today", "Next 3 days", "Next 7 days", "All available"]),
    ("2026-12-26T00:00:00Z", ["Next 3 days", "Next 7 days", "All available"]),                 # midnight in Ghana is the next day
    ("2026-12-27T23:59:59.999999Z", ["Next 3 days", "Next 7 days", "All available"]),
    ("2026-12-28T00:00:00Z", ["Next 7 days", "All available"]),
    ("2026-12-31T23:59:59.999999Z", ["Next 7 days", "All available"]), ("2027-01-01T00:00:00Z", ["All available"]),
    ("2027-01-24T20:00:00Z", ["All available"]),
    ("2026-12-26T00:30:00+01:00", ["Today", "Next 3 days", "Next 7 days", "All available"]),   # 23:30 in Ghana, the 26th in Berlin
    ("2026-12-25T20:00:00-05:00", ["Next 3 days", "Next 7 days", "All available"])])           # 01:00 in Ghana, the 25th in New York
def test_days_end_at_midnight_in_ghana(start, listed_for):
    rows = B.listed(_pool({**ARSENAL, "t": pd.Timestamp(start)}), slip.LOWEST)
    assert [name for name, days in B.DAYS.items() if len(B.find(rows, NOW, days=days))] == listed_for


@pytest.mark.parametrize("zone", ["UTC", "Africa/Accra", "America/New_York", "Asia/Tokyo"])
def test_today_is_ghanas_day_wherever_the_clock_is(zone):
    now = datetime(2026, 12, 26, 1, 0, tzinfo=UTC).astimezone(ZoneInfo(zone))                  # in New York it is still the 25th
    assert B.until(1, now) == pd.Timestamp("2026-12-27T00:00Z") and B.until(None, now) is None
    assert [B.last_day(n, now) for n in (1, 3, 7)] == ["Sat Dec 26", "Mon Dec 28", "Fri Jan 1"]


def test_a_kick_off_is_shown_in_ghana_time():
    row = cards.match_row([{**ARSENAL, "t": pd.Timestamp("2026-12-26T20:00:00-05:00")}], [])
    assert "Sun Dec 27 1:00" in row and "Premier League" in row and "Arsenal vs Everton" in row and "Over 2.5 <b>58%</b>" in row


def test_a_match_shows_how_many_picks_it_has_or_the_chosen_one():
    both = [{**ARSENAL, "market": "Under 4.5", "prob": .86}, {**ARSENAL, "match": "<b>Arsenal</b> vs Everton"}]
    assert "2 picks, 58% to 86%" in cards.match_row(both, []) and "Under 4.5" not in cards.match_row(both, [])
    chosen = cards.match_row(both, both[1:], " · a note")
    assert "Over 2.5 <b>58%</b>" in chosen and "2 picks" not in chosen and "Premier League · a note" in chosen
    assert "&lt;b&gt;Arsenal&lt;/b&gt;" in cards.match_row(both[1:], [])


# ---------------------------------------------------------------- pages
@pytest.mark.parametrize("size", B.SIZES)
@pytest.mark.parametrize("n", [1, 39, 40, 41, 80, 81, 120, 121, 250])
def test_the_pages_hold_every_match_once(n, size):
    rows = B.listed(_pool(*({**ARSENAL, "key": f"epl:{i}:{side}", "match_key": f"epl:{i}", "match": f"Home {i} vs Away {i}"}
                            for i in range(n) for side in ("o15", "o25"))), slip.LOWEST)
    pages = [B.page(rows, i, size) for i in range(1, B.pages(n, size) + 1)]
    assert [k for p in pages for k in p] == _keys(rows) and len(_keys(rows)) == n
    assert all(len(p) == size for p in pages[:-1]) and 1 <= len(pages[-1]) <= size and B.page(rows, len(pages) + 1, size) == {}
    assert all(len(picks) == 2 for p in pages for picks in p.values())


# ---------------------------------------------------------------- on the page
def _football(n: int, t=SOON) -> list[dict]:
    """``n`` matches a minute apart, each with an Over 2.5 and an Under 4.5."""
    return [{**ARSENAL, "key": f"epl:{i}:{side}", "match_key": f"epl:{i}", "match": f"Home {i} vs Away {i}", "market": market, "side": side,
             "prob": p, "t": t + pd.Timedelta(minutes=i)} for i in range(n) for side, market, p in (("o25", "Over 2.5", .6), ("u45", "Under 4.5", .8))]


def _soon(r: dict) -> dict:
    return {**r, "t": SOON}


ADD = re.compile(r"bc_add(?:ed)?_(.+)")                                     # the button or menu of a match, "Add" or "Added"
MIXED = [_soon(r) for r in POOL.to_dict("records")]                        # the six matches above, all tomorrow or the day after


def _shown(at) -> list[str]:
    """The matches in the list, from the top."""
    return [m[1] for e in at.main if (m := ADD.match(getattr(e, "key", None) or ""))]


def _chosen(at) -> list[str]:
    """The chosen picks: the rows with a Remove button, which the box and the page's own record must agree with. Every answer of the
    app has them in it as what the box starts with: when two come at once, the browser may only use the second."""
    rows, box = [b.key.removeprefix("bc_drop_") for b in at.button if (b.key or "").startswith("bc_drop_")], at.multiselect[-1]
    assert rows == box.value == _session(at)["bc_kept_picks"]["picks"] and list(box.proto.default) == list(range(len(rows)))
    assert not box.proto.set_value                            # what is being chosen in the box is not overwritten by an older answer
    return rows


def _marked(at) -> dict[str, str]:
    """What the page says at the chosen picks that need a decision: {key: "Changed: It was Over 141.5"}."""
    out, html = {}, ""
    for e in at.main:
        html = e.value if getattr(e, "type", "") == "markdown" else html                       # the pick stands before its buttons
        if (getattr(e, "key", None) or "").startswith("bc_drop_") and (m := re.search(r'edge-chip \w+">([^<]+)</span> ([^<]+)<', html)):
            out[e.key.removeprefix("bc_drop_")] = f"{m[1]}: {unescape(m[2])}"
    return out


def _waits(at, n: int) -> bool:
    """The page says at its top that ``n`` picks are marked, and checks nothing before the owner has decided about them."""
    text = _text(at)
    assert ("marked below" in text) == (f"marked pick{'s' if n > 1 else ''} above" in text) == bool(n)
    assert at.button(key="bc_check").disabled == bool(n) and (_button(at, "bc_generate_") is None or not n)
    return bool(n)


def _data(monkeypatch, *rows) -> None:
    """The app's data have changed: with the next tap the page has this pool."""
    monkeypatch.setattr(A, "pool", lambda *a, **k: _pool(*rows))
    st.cache_data.clear()


def _with(key, **new) -> list[dict]:
    return [{**r, **new} if r["key"] == key else r for r in MIXED]


def _pick(at, match):
    """The button or menu of a match."""
    return next(e for e in [*at.button, *at.menu_button] if (m := ADD.match(e.key or "")) and m[1] == match)


def _pills(at, key, value):
    return at.pills(key=key).set_value(value).run()


def test_the_page_offers_only_what_the_pool_has(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=())
    assert at.pills(key="bc_sport").options == ["All sports", "College basketball", "Football", "NBA", "NHL"]                 # no NFL, no tennis
    assert at.pills(key="bc_when").options == ["Today", "Next 3 days", "Next 7 days", "All available"]
    assert at.selectbox(key="bc_size").options == ["40 per page", "80 per page", "120 per page"]
    assert at.multiselect(key="bc_leagues").options == ["England - Premier League", "France - Ligue 1", "NBA", "NCAAB", "NHL", "Spain - LaLiga"]
    assert (at.pills(key="bc_sport").value, at.pills(key="bc_when").value, at.selectbox(key="bc_size").value) == ("All sports", "All available", 40)
    assert sorted(_shown(at)) == sorted(IN_ORDER) and "**6 matches**" in _text(at) and not at.pagination
    _pills(at, "bc_sport", "Soccer")
    assert at.multiselect(key="bc_leagues").options == ["England - Premier League", "France - Ligue 1", "Spain - LaLiga"]


def test_a_match_without_a_competition_is_no_trouble(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=[*MIXED[:4], {**MIXED[4], "competition": None}], legs=())
    assert at.multiselect(key="bc_leagues").options == ["England - Premier League", "France - Ligue 1", "Spain - LaLiga"]
    assert "nba:4" in _shown(at)


def test_sport_competition_and_search_work_together(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=())
    assert set(_shown(_pills(at, "bc_sport", "Soccer"))) == {"epl:1", "ligue1:2", "laliga:3"}
    at.multiselect(key="bc_leagues").set_value(["France - Ligue 1", "England - Premier League"]).run()
    assert set(_shown(at)) == {"epl:1", "ligue1:2"}
    assert _shown(at.text_input(key="bc_find").set_value("psg").run()) == ["ligue1:2"] and "**1 match**" in _text(at)
    _pills(at, "bc_sport", "NBA")                                          # that sport has none of these competitions: they are let go
    assert _shown(at) == [] and _shown(at.text_input(key="bc_find").set_value("").run()) == ["nba:4"]


def test_days_on_the_page_are_days_in_ghana(monkeypatch, fixtures):
    for _ in range(2):
        day = pd.Timestamp.now(tz=A.GH).normalize()
        ends = {"a": day + pd.Timedelta(days=1), "b": day + pd.Timedelta(days=3), "c": day + pd.Timedelta(days=7)}
        rows = [{**ARSENAL, "key": f"epl:{k}{x}:o25", "match_key": f"epl:{k}{x}", "match": f"Home {k}{x} vs Away", "t": t - late}
                for k, t in ends.items() for x, late in (("1", pd.Timedelta(microseconds=1)), ("2", pd.Timedelta(0)))]
        at = _open(monkeypatch, rows=rows, legs=())
        seen = {name: _shown(_pills(at, "bc_when", name)) for name in B.DAYS}
        said = " | ".join(c.value for c in _pills(at, "bc_when", "Next 3 days").caption)
        if pd.Timestamp.now(tz=A.GH).normalize() == day:                   # else midnight came in between: once more
            break
    order = ["epl:a1", "epl:a2", "epl:b1", "epl:b2", "epl:c1", "epl:c2"]
    assert seen == {"Today": order[:1], "Next 3 days": order[:3], "Next 7 days": order[:5], "All available": order}
    last = day + pd.Timedelta(days=2)
    until = f"up to {last:%a}\u00a0{last:%b}\u00a0{last.day}"                                    # a phone breaks no line within the date
    assert f"**3 matches** {until}  \n1 to 3, soonest first" in said and "Kick-offs are in Ghana time" in said


@pytest.mark.parametrize(("size", "pages"), [(40, 4), (80, 2), (120, 2)])
def test_every_match_can_be_reached_page_by_page(monkeypatch, fixtures, size, pages):
    at = _open(monkeypatch, rows=_football(121), legs=())
    at.selectbox(key="bc_size").set_value(size).run()
    seen = []
    assert at.pagination[0].num_pages == pages
    for number in range(1, pages + 1):
        at.pagination[0].select(number).run()
        here = _shown(at)
        assert f"{len(seen) + 1:,} to {len(seen) + len(here):,}, soonest first" in _text(at) and "**121 matches**" in _text(at)
        seen += here
    assert seen == [f"epl:{i}" for i in range(121)]


def test_another_list_starts_at_its_first_page(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=[*_football(130), *MIXED[3:]], legs=())
    def turn():
        assert at.pagination[0].select(2).run().pagination[0].value == 2 and "epl:0" not in _shown(at)
    turn()
    for change in (lambda: at.text_input(key="bc_find").set_value("home").run(), lambda: _pills(at, "bc_when", "Next 7 days"),
                   lambda: _pills(at, "bc_sport", "Soccer"), lambda: at.selectbox(key="bc_size").set_value(80).run(),
                   lambda: at.multiselect(key="bc_leagues").set_value(["England - Premier League"]).run()):
        change()
        assert at.pagination[0].value == 1 and _shown(at)[0] == "epl:0"
        turn()


def test_a_list_that_has_become_shorter_shows_a_page_it_has(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=_football(130), legs=())
    at.pagination[0].select(4).run()
    monkeypatch.setattr(A, "pool", lambda *a, **k: _pool(*_football(50)))
    st.cache_data.clear()
    at.run()
    assert not at.exception and at.pagination[0].value == 1 and _shown(at) == [f"epl:{i}" for i in range(40)]


def test_nothing_found_is_said_and_all_filters_can_be_let_go(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25"])
    _pills(_pills(at, "bc_sport", "NHL"), "bc_when", "Next 7 days")
    at.text_input(key="bc_find").set_value("zzz").run()
    assert _shown(at) == [] and "No match fits these filters" in _text(at) and "**0 matches**" in _text(at) and not at.pagination
    assert _chosen(at) == ["epl:1:o25"] and not at.button(key="bc_check").disabled             # what was chosen stays
    old = {w.key for w in (at.text_input[0], *at.pills, at.multiselect[0])}
    at.button(key="bc_all").click().run()
    when, sport = at.pills
    assert (at.text_input[0].value, when.value, sport.value, at.multiselect[0].value) == ("", "All available", "All sports", [])
    assert not old & {w.key for w in (at.text_input[0], when, sport, at.multiselect[0])}       # new ones: a late phone can't send the old filters
    assert len(_shown(at)) == 6 and _chosen(at) == ["epl:1:o25"]


# ---------------------------------------------------------------- the chosen picks
def test_picks_stay_chosen_and_can_be_removed_whatever_is_filtered(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=[*_football(90), *MIXED[2:]], legs=())
    _pick(at, "epl:3").click("epl:3:o25").run()
    at.pagination[0].select(2).run()
    _pick(at, "epl:50").click("epl:50:u45").run()
    mine = ["epl:3:o25", "epl:50:u45"]
    assert _chosen(at) == mine and at.pagination[0].value == 2                                 # a pick doesn't turn the page
    for change in (lambda: at.pagination[0].select(3).run(), lambda: at.text_input(key="bc_find").set_value("celtics").run(),
                   lambda: _pills(at, "bc_sport", "NHL"), lambda: at.text_input(key="bc_find").set_value("").run(),
                   lambda: _pills(at, "bc_sport", "Soccer"), lambda: at.multiselect(key="bc_leagues").set_value(["Spain - LaLiga"]).run(),
                   lambda: at.selectbox(key="bc_size").set_value(120).run(), lambda: _pills(at, "bc_when", "Next 7 days"),
                   lambda: _pills(at, "bc_when", "Today")):
        change()
        assert not at.exception and _chosen(at) == mine and "**2 picks chosen**" in _text(at)
        assert "Home 3 vs Away 3" in _text(at) and "Home 50 vs Away 50" in _text(at)           # with their matches, also when not in the list
    assert "epl:3" not in _shown(at)
    at.button(key="bc_drop_epl:3:o25").click().run()
    assert _chosen(at) == ["epl:50:u45"] and "**1 pick chosen**" in _text(at)
    at.button(key="bc_drop_epl:50:u45").click().run()
    assert _chosen(at) == [] and "No picks chosen yet" in _text(at) and at.button(key="bc_check").disabled


def test_a_match_has_one_pick_and_another_takes_its_place(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=())
    menu = _pick(at, "epl:1")
    assert menu.label == "Add" and menu.options == ["Under 4.5 · 86%", "Over 2.5 · 58%"]
    menu.click("epl:1:o25").run()
    menu = _pick(at, "epl:1")
    assert _chosen(at) == ["epl:1:o25"] and menu.label == "Added" and menu.options == ["Remove Over 2.5", "Under 4.5 · 86%"]
    menu.click("epl:1:u45").run()
    assert _chosen(at) == ["epl:1:u45"]                                                        # not two of one match
    at.text_input(key="bc_find").set_value("arsenal over 2.5").run()                           # the chosen pick isn't among those found
    assert _pick(at, "epl:1").options == ["Remove Under 4.5", "Over 2.5 · 58%"]
    _pick(at, "epl:1").click("epl:1:u45").run()
    assert _chosen(at) == [] and _pick(at, "epl:1").label == "Add"


TWINS = [{**r, "key": f"other:9:{r['side']}", "match_key": "other:9"} for r in MIXED[:2]]                                      # the match epl:1 again


def test_a_match_under_two_keys_has_one_pick_too(monkeypatch, fixtures):
    """It is listed under the first. The Builder can have a pick of it under the second."""
    at = _open(monkeypatch, rows=[*MIXED, *TWINS], legs=["other:9:o25", "nba:4:pick"])
    assert sorted(_shown(at)) == sorted(IN_ORDER) and _chosen(at) == ["other:9:o25", "nba:4:pick"] and not _waits(at, 0)
    menu = _pick(at, "epl:1")
    assert menu.label == "Added" and menu.options == ["Remove Over 2.5", "Under 4.5 · 86%"]    # and not Over 2.5 once more
    menu.click("epl:1:u45").run()
    assert _chosen(at) == ["nba:4:pick", "epl:1:u45"] and _pick(at, "epl:1").options == ["Remove Under 4.5", "Over 2.5 · 58%"]
    _pick(at, "epl:1").click("epl:1:u45").run()
    assert _chosen(at) == ["nba:4:pick"] and _pick(at, "epl:1").label == "Add"


def test_a_match_with_two_kick_offs_has_one_pick_too(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=[*MIXED, *({**r, "t": SOON + pd.Timedelta(hours=2)} for r in TWINS)], legs=())
    _pick(at, "epl:1").click("epl:1:o25").run()
    assert _pick(at, "epl:1").label == _pick(at, "other:9").label == "Added" and _chosen(at) == ["epl:1:o25"]
    _pick(at, "other:9").click("other:9:u45").run()
    assert _chosen(at) == ["other:9:u45"] and _pick(at, "epl:1").options == ["Remove Under 4.5", "Over 2.5 · 58%"]
    _pick(at, "epl:1").click("other:9:u45").run()
    assert _chosen(at) == [] and _pick(at, "epl:1").label == _pick(at, "other:9").label == "Add"


ONE = "Same match: Another pick is from the same match. Keep only one."


@pytest.mark.parametrize("both", [["epl:1:o25", "epl:1:u45"], ["epl:1:o25", "other:9:u45"], ["epl:1:o25", "other:9:o25"], ["other:9:o25", "epl:1:o25"]])
def test_two_picks_of_one_match_from_the_builder_wait_until_one_is_removed(monkeypatch, fixtures, both):
    """The Builder allows two football legs of one match, and doesn't see that a match has two keys. The last two cases have one name."""
    at = _open(monkeypatch, rows=[*MIXED, *TWINS], legs=[both[0], "nba:4:pick", both[1]])
    for tap in (at.run, lambda: at.text_input(key="bc_find").set_value("rangers").run()):
        tap()
        assert _chosen(at) == [both[0], "nba:4:pick", both[1]] and _marked(at) == dict.fromkeys(both, ONE) and _waits(at, 2)
        assert "2 of your picks share a match. They are marked below." in _text(at)
        assert len(set(at.multiselect[-1].options)) == len(at.multiselect[-1].options)         # the browser sends names only, so each has its own
    at.button(key=f"bc_drop_{both[0]}").click().run()
    assert _chosen(at) == ["nba:4:pick", both[1]] and _marked(at) == {} and not _waits(at, 0)


def test_the_box_takes_one_pick_per_match_too(monkeypatch, fixtures):
    """Also if the match is chosen under one key and offered under another, and if taps are faster than the answers."""
    at = _open(monkeypatch, rows=[*MIXED, *TWINS], legs=["other:9:o25", "nba:4:pick"])
    assert [x.split(" · ")[0] for x in at.multiselect[-1].options if "Arsenal" in x] == ["Over 2.5", "Under 4.5"]              # each pick once
    old = at.multiselect[-1].select("epl:1:u45").run() and at.multiselect[-1]
    assert _chosen(at) == ["nba:4:pick", "epl:1:u45"] and _pick(at, "epl:1").options == ["Remove Under 4.5", "Over 2.5 · 58%"]
    old.select("epl:1:o25").select("nhl:6:pick").run()                                         # one of the match again, and one more with it
    assert _chosen(at) == ["nba:4:pick", "epl:1:o25", "nhl:6:pick"] and _marked(at) == {} and not _waits(at, 0)
    at.multiselect[-1].select("epl:1:u45").unselect("nba:4:pick").run()
    assert _chosen(at) == ["nhl:6:pick", "epl:1:u45"] and "One pick per match: another one takes its place." in _text(at)


def test_the_only_pick_of_a_match_needs_no_menu(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=())
    button = _pick(at, "nba:4")
    assert button.type == "button" and button.label == "Add"
    button.click().run()
    assert _chosen(at) == ["nba:4:pick"] and _pick(at, "nba:4").label == "Added"
    _pick(at, "nba:4").click().run()
    assert _chosen(at) == []


def test_picks_of_the_builder_are_there_and_the_builder_keeps_its_own(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25", "nba:4:pick"])
    assert _chosen(at) == ["epl:1:o25", "nba:4:pick"] and _pick(at, "epl:1").label == _pick(at, "nba:4").label == "Added"
    _pick(at, "ligue1:2").click().run()
    at.button(key="bc_drop_epl:1:o25").click().run()
    assert _chosen(at) == ["nba:4:pick", "ligue1:2:o15"] and _session(at)["acc_legs"] == ["epl:1:o25", "nba:4:pick"]


def test_a_code_has_twenty_picks_at_most(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=_football(25), legs=[f"epl:{i}:o25" for i in range(19)])
    _pick(at, "epl:20").click("epl:20:u45").run()
    assert len(_chosen(at)) == W.MAX_LEGS == 20 and "the most a code can have" in _text(at)
    assert _pick(at, "epl:21").disabled and not _pick(at, "epl:20").disabled
    _pick(at, "epl:20").click("epl:20:o25").run()                                              # another pick of a chosen match is no 21st
    assert len(_chosen(at)) == 20 and _chosen(at)[-1] == "epl:20:o25"
    _pick(at, "epl:0").click("epl:0:o25").run()
    assert len(_chosen(at)) == 19 and not _pick(at, "epl:21").disabled
    for i in (21, 22):                                                                         # two taps arrive at once, with room for one
        _pick(at, f"epl:{i}").click(f"epl:{i}:o25")
    assert not at.run().exception and len(_chosen(at)) == 20 and _chosen(at)[-1] == "epl:21:o25"


# ---------------------------------------------------------------- a chosen pick that has changed or is gone
THEN = kickoff_gh(SOON)
CHANGES = [pytest.param("ncaab:5:o", {"t": SOON + pd.Timedelta(minutes=45)}, f"It was {THEN}", id="kick-off"),
           pytest.param("ncaab:5:o", {"market": "Over 142.5", "side": "over142.5"}, "It was Over 141.5", id="line"),
           pytest.param("ncaab:5:o", {"market": "Under 141.5", "side": "under141.5"}, "It was Over 141.5", id="side"),
           pytest.param("nba:4:pick", {"market": "New York Knicks to win", "side": "away"}, "It was Boston Celtics to win", id="team"),
           pytest.param("ncaab:5:o", {"match": "Duke Blue Devils @ Kansas State Wildcats"}, "It was Kansas Jayhawks vs Duke Blue Devils", id="match"),
           pytest.param("ncaab:5:o", {"t": SOON + pd.Timedelta(hours=2), "market": "Over 142.5", "side": "over142.5"},
                        f"It was Over 141.5 · {THEN}", id="line and kick-off")]


@pytest.mark.parametrize(("key", "new", "was"), CHANGES)
def test_a_pick_that_has_changed_stays_chosen_and_waits_for_the_owner(monkeypatch, fixtures, key, new, was):
    """The pool is read again every ten minutes, and has another kick-off, line, side or team under the same key."""
    mine = [key, "epl:1:o25"]
    at = _open(monkeypatch, rows=MIXED, legs=mine)
    old, said, names, boxes = at.multiselect[-1].options[0], [], set(), [at.multiselect[-1].key]
    assert _marked(at) == {} and not _waits(at, 0)
    _data(monkeypatch, *_with(key, **new))
    for tap in (at.run, lambda: at.text_input(key="bc_find").set_value("rangers").run(), lambda: _pills(at, "bc_sport", "NHL"),
                lambda: _pick(at, "nhl:6").click().run(), lambda: at.button(key="bc_drop_nhl:6:pick").click().run()):
        tap()
        assert [k for k in _chosen(at) if k != "nhl:6:pick"] == mine                           # it used to be gone with the second tap
        said.append((_marked(at), "1 of your picks changed after you chose it. It is marked below." in _text(at), at.button(key="bc_check").disabled))
        names.add(at.multiselect[-1].options[0])
        boxes.append(at.multiselect[-1].key)
    assert said == [({key: f"Changed: {was}"}, True, True)] * 5 and _waits(at, 1)
    assert boxes[0] != boxes[1] == boxes[2] == boxes[3]                                        # a new one at once: only then a browser shows new names
    [now] = names                                                                              # the box says what it is now
    assert now != old and now.endswith(kickoff_gh(new.get("t", SOON))) and now.startswith(new.get("market", ""))
    _button(at, f"bc_keep_{key}").click().run()
    assert _chosen(at) == mine and _marked(at) == {} and not _waits(at, 0) and _button(at, "bc_keep_") is None
    at.button(key="bc_check").click().run()
    assert list(_session(at)["bc_prepared"]["picks"]) == mine and _chosen(at) == mine and "/book" not in fixtures.paths()


def test_a_pick_that_has_changed_can_be_removed_or_change_back(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["ncaab:5:o", "epl:1:o25"])
    new = _with("ncaab:5:o", market="Over 142.5", side="over142.5")
    _data(monkeypatch, *new)
    assert _waits(at.run(), 1)
    _data(monkeypatch, *MIXED)
    assert not _waits(at.run(), 0) and _marked(at) == {} and _chosen(at) == ["ncaab:5:o", "epl:1:o25"]                         # what was chosen is there again
    _data(monkeypatch, *new)
    at.run().button(key="bc_drop_ncaab:5:o").click().run()
    assert _chosen(at) == ["epl:1:o25"] and _marked(at) == {} and not _waits(at, 0)
    _pick(at, "ncaab:5").click().run()
    assert _chosen(at) == ["epl:1:o25", "ncaab:5:o"] and _marked(at) == {}                                                     # chosen anew, as it is now


@pytest.mark.parametrize("how", ["button", "menu", "box"])
def test_a_change_that_comes_with_the_tap_that_chooses_the_pick_is_marked(monkeypatch, fixtures, how):
    """The page showed Over 141.5. The tap itself makes the app read the pool again, which has Over 142.5 by now."""
    rows = [*MIXED, *([{**r, "key": "ncaab:5:pick", "market": "Kansas Jayhawks to win", "side": "home"} for r in MIXED if r["key"] == "ncaab:5:o"]
                      if how == "menu" else [])]
    at = _open(monkeypatch, rows=rows, legs=["epl:1:o25"])
    _data(monkeypatch, *({**r, "market": "Over 142.5", "side": "over142.5"} if r["key"] == "ncaab:5:o" else r for r in rows))
    if how == "box":
        at.multiselect[-1].select("ncaab:5:o").run()
    else:
        _pick(at, "ncaab:5").click(*(["ncaab:5:o"] if how == "menu" else [])).run()
    assert _chosen(at) == ["epl:1:o25", "ncaab:5:o"] and _marked(at) == {"ncaab:5:o": "Changed: It was Over 141.5"} and _waits(at, 1)


def test_keep_is_only_for_the_change_that_was_shown(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["ncaab:5:o"])
    _data(monkeypatch, *_with("ncaab:5:o", market="Over 142.5", side="over142.5"))
    keep = _button(at.run(), "bc_keep_")
    _data(monkeypatch, *_with("ncaab:5:o", market="Under 143.5", side="under143.5"))                                           # and again, with this very tap
    keep.click().run()
    assert _marked(at) == {"ncaab:5:o": "Changed: It was Over 142.5"} and _waits(at, 1) and _button(at, "bc_keep_").key != keep.key
    _button(at, "bc_keep_").click().run()
    assert _marked(at) == {} and _chosen(at) == ["ncaab:5:o"] and "Under 143.5" in at.multiselect[-1].options[0]


def test_another_side_is_a_change_even_if_the_words_are_the_same(monkeypatch, fixtures):
    """The bookmaker is asked for the side, not for the words."""
    at = _open(monkeypatch, rows=MIXED, legs=["nba:4:pick"])
    _data(monkeypatch, *_with("nba:4:pick", side="away"))
    assert list(_marked(at.run())) == ["nba:4:pick"] and _waits(at, 1) and "Changed" in _marked(at)["nba:4:pick"]
    _button(at, "bc_keep_").click().run()
    assert _marked(at) == {} and not _waits(at, 0)


def test_another_chance_or_price_is_no_change(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25"])
    box = at.multiselect[-1].key
    _data(monkeypatch, *_with("epl:1:o25", prob=.31, price=2.9, t=SOON + pd.Timedelta(seconds=20)))                            # nor is less than a minute
    assert _marked(at.run()) == {} and _chosen(at) == ["epl:1:o25"] and not _waits(at, 0) and at.multiselect[-1].key == box
    assert "31%" in _text(at) and "@ 2.90" in _text(at)


def test_a_change_closes_the_review_also_when_the_pick_is_kept(monkeypatch, fixtures):
    """The bookmaker's match was compared with the old kick-off."""
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25", "nba:4:pick"])
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    assert not _button(at, "bc_generate_").disabled
    _data(monkeypatch, *_with("nba:4:pick", t=SOON + pd.Timedelta(minutes=20)))
    _button(at, "bc_generate_").click().run()                                                  # the tap that would have paid
    assert "Your picks have changed" in _text(at) and _waits(at, 1) and "/book" not in fixtures.paths()
    _button(at, "bc_keep_").click().run()
    assert "Your picks have changed" in _text(at) and _button(at, "bc_generate_") is None and not _waits(at, 0)
    at.button(key="bc_check").click().run()
    assert _button(at, "bc_generate_").disabled and "Your picks have changed" not in _text(at)           # a new comparison, and a new tick


def test_the_review_closes_when_a_match_starts(monkeypatch, fixtures):
    """Nothing in the data changes then, only the time."""
    first = pd.Timedelta(hours=10)
    at = _open(monkeypatch, rows=_with("epl:1:o25", t=SOON - first), legs=["epl:1:o25", "nba:4:pick"])
    fixtures.event = lambda q, normal=fixtures.event, **k: normal(q, **{"kickoff": (SOON - (first if "Arsenal" in q["q"] else 0 * first)).isoformat(), **k})
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    generate = _button(at, "bc_generate_")
    assert not generate.disabled

    class Later(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + pd.Timedelta(hours=25).to_pytimedelta()
    with monkeypatch.context() as clock:
        clock.setattr("datetime.datetime", Later)
        generate.click().run()                                                                 # the tap that would have paid
    assert not at.exception and _marked(at) == {"epl:1:o25": "Not available: The match has started."} and _waits(at, 1)
    assert _button(at, "bc_generate_") is None and "Your picks have changed" in _text(at) and "/book" not in fixtures.paths()


def test_a_pick_that_is_gone_stays_until_the_owner_removes_it(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25", "nba:4:pick"])
    at.button(key="bc_check").click().run()
    assert _button(at, "bc_generate_") is not None
    _data(monkeypatch, *MIXED[2:])
    for tap in (at.run, lambda: at.text_input(key="bc_find").set_value("celtics").run(), lambda: at.text_input(key="bc_find").set_value("").run()):
        tap()
        assert _chosen(at) == ["epl:1:o25", "nba:4:pick"] and _waits(at, 1) and "Your picks have changed" in _text(at)
        assert _marked(at) == {"epl:1:o25": "Not available: The app's list doesn't have this pick right now."}
        assert "1 of your picks can't be used now: the match has started or is off the list. It is marked below." in _text(at)
    [row] = [m.value for m in at.markdown if "Not available" in m.value]
    assert "Over 2.5" in row and "Arsenal vs Everton" in row and THEN in row and "58%" not in row and "1.80" not in row        # what it was, no old numbers
    assert _button(at, "bc_keep_") is None and "epl:1" not in _shown(at) and _pick(at, "nba:4").label == "Added"
    assert _button(at, "bc_tidy") is None                                                      # that is for more than one
    _data(monkeypatch, *MIXED)
    assert _marked(at.run()) == {} and not _waits(at, 0) and _button(at, "bc_generate_") is not None                           # back again by itself
    _data(monkeypatch, *MIXED[2:])
    at.run().button(key="bc_drop_epl:1:o25").click().run()
    assert _chosen(at) == ["nba:4:pick"] and _marked(at) == {} and not _waits(at, 0) and _session(at)["acc_legs"] == ["epl:1:o25", "nba:4:pick"]


def test_a_match_that_has_started_is_said_to_have(monkeypatch, fixtures):
    """Also in the ten minutes in which the pool still has it."""
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25", "nba:4:pick"])
    _data(monkeypatch, *_with("epl:1:o25", t=pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=3)))
    for _ in range(2):
        assert _marked(at.run()) == {"epl:1:o25": "Not available: The match has started."} and _waits(at, 1)
        assert _chosen(at) == ["epl:1:o25", "nba:4:pick"]
        _session(at)["bc_kept_picks"]["seen"]["epl:1:o25"]["t"] = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=1)         # and when the pool has it no more
        _data(monkeypatch, *MIXED[2:])


def test_picks_of_the_builder_that_are_gone_already_are_there_too(monkeypatch, fixtures):
    """The page has never seen them, so it can't say which they are, but it says that they are missing, and what it knows."""
    legs = ["epl:1:o25", "nba:4:pick", "epl:7:u45", "epl:8:o15", "epl:9:o15"]
    at, past = _open(monkeypatch, rows=MIXED[2:], legs=legs, password=None), SOON - pd.Timedelta(hours=40)
    at.session_state[slip.STARTS] = {"epl:1:o25": int(past.timestamp()) // 60, "epl:7:u45": int(SOON.timestamp()) // 60}
    _enter(at)
    off, one = "Not available: The app's list doesn't have this pick right now.", "A pick from your Accumulator Builder · "
    assert _marked(at) == {"epl:1:o25": "Not available: The match has started.", "epl:7:u45": off, "epl:8:o15": off, "epl:9:o15": off}
    assert _chosen(at) == legs and _waits(at, 4) and "4 of your picks can't be used now" in _text(at) and "They are marked below." in _text(at)
    assert [x for x in at.multiselect[-1].options if x.startswith(one)] == [
        one + kickoff_gh(past), one + THEN, one + "Kick-off time unknown", one + "Kick-off time unknown (2)"]
    _data(monkeypatch, *_with("nba:4:pick", t=SOON + pd.Timedelta(hours=1))[2:])
    assert _waits(at.run(), 5)
    at.button(key="bc_tidy").click().run()                                                     # not a pick that has only changed
    assert _chosen(at) == ["nba:4:pick"] and _marked(at) == {"nba:4:pick": f"Changed: It was {THEN}"} and _button(at, "bc_tidy") is None
    assert _session(at)["acc_legs"] == legs                                                    # the Builder keeps its own
    at.session_state["bc_kept_picks"]["picks"] = ["epl:1:o25"]
    _data(monkeypatch, *MIXED)
    assert _marked(at.run()) == {} and "Arsenal vs Everton" in at.multiselect[-1].options[0]                                   # back on the list: no change


def test_the_top_of_the_page_says_how_many_picks_have_which_mark(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["laliga:3:o15", "ncaab:5:o", "epl:1:o25", "nba:4:pick", "epl:1:u45"])
    assert "2 of your picks share a match. They are marked below." in _text(at) and _waits(at, 2)
    _data(monkeypatch, *(r for r in _with("ncaab:5:o", market="Over 142.5", side="over142.5") if r["match_key"] != "laliga:3"))
    assert ("1 of your picks can't be used now: the match has started or is off the list. 1 of your picks changed after you chose it. "
            "2 of your picks share a match. They are marked below.") in _text(at.run()) and _waits(at, 4)
    assert list(_marked(at)) == ["laliga:3:o15", "ncaab:5:o", "epl:1:o25", "epl:1:u45"]


def test_another_pick_takes_the_place_of_one_that_is_gone_or_has_changed(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25", "nba:4:pick"])
    _data(monkeypatch, *MIXED[1:])                                                             # the match is there, but not this pick of it
    menu = _pick(at.run(), "epl:1")
    assert menu.label == "Add" and _waits(at, 1)
    menu.click().run()
    assert _chosen(at) == ["nba:4:pick", "epl:1:u45"] and _marked(at) == {}
    _data(monkeypatch, *MIXED[:1], {**MIXED[1], "t": SOON + pd.Timedelta(hours=1)}, *MIXED[2:])
    assert _marked(at.run()) == {"epl:1:u45": f"Changed: It was {THEN}"}
    _pick(at, "epl:1").click("epl:1:o25").run()
    assert _chosen(at) == ["nba:4:pick", "epl:1:o25"] and _marked(at) == {}


def test_a_name_that_the_box_does_not_know_any_more_changes_nothing(monkeypatch, fixtures, browser):
    """The line of a pick that is not chosen has changed, so the box is the same one. The phone still offers the old line."""
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25", "nba:4:pick"])
    old = next(x for x in at.multiselect[-1].options if x.startswith("Over 141.5"))
    _data(monkeypatch, *_with("ncaab:5:o", market="Over 142.5", side="over142.5"))
    box = at.run().multiselect[-1]
    for sent in ([*browser[box.id], old], [browser[box.id][0], old], [old]):
        browser[box.id] = sent
        assert not at.run().exception and _chosen(at) == ["epl:1:o25", "nba:4:pick"] and _marked(at) == {}
        box = at.multiselect[-1]


@pytest.mark.parametrize("seed", range(3))
def test_no_pick_ever_leaves_without_the_owner(monkeypatch, fixtures, seed):
    """Whatever the pool does, and whatever is tapped that is not about the picks."""
    r, mine = random.Random(seed), ["epl:1:o25", "nba:4:pick", "ncaab:5:o", "laliga:3:o15"]
    at, rows = _open(monkeypatch, rows=MIXED, legs=mine), {x["key"]: x for x in MIXED}
    chosen = {k: rows[k] for k in mine}
    taps = [at.run, lambda: at.text_input(key="bc_find").set_value(r.choice(["", "madrid", "over", "zzz"])).run(),
            lambda: _pills(at, "bc_sport", "All sports"), lambda: _pills(at, "bc_when", r.choice(list(B.DAYS))),
            lambda: at.selectbox(key="bc_size").set_value(r.choice(B.SIZES)).run()]
    for _ in range(12):
        pool = [{**x, **r.choice([{}, {}, {"t": SOON + pd.Timedelta(hours=r.randint(1, 3))}, {"market": f"Over {r.randint(1, 3)}.5"}, {"prob": .4}])}
                for x in MIXED if r.random() > .2]
        _data(monkeypatch, *pool)
        r.choice(taps)()
        now = {x["key"]: x for x in pool}
        gone = {k for k in mine if k not in now}
        changed = {k for k in mine if k in now and any(now[k][c] != chosen[k][c] for c in ("t", "market"))}
        assert not at.exception and _chosen(at) == mine and _waits(at, len(gone | changed)) == bool(gone | changed)
        assert {k: m.split(":")[0] for k, m in _marked(at).items()} == {**dict.fromkeys(gone, "Not available"), **dict.fromkeys(changed, "Changed")}
        if changed and r.random() < .5:                                                        # one of them is kept as it is now
            k = r.choice(sorted(changed))
            _button(at, f"bc_keep_{k}").click().run()
            chosen[k] = now[k]
            assert k not in _marked(at) and _chosen(at) == mine


# ---------------------------------------------------------------- quick taps
def _late(at):
    """The answers of the app are late: until one comes, the phone sends the box with every tap as it still shows it."""
    at.multiselect[-1].set_value(_chosen(at))
    return at


def _tap(button, *choice):
    button.click(*choice).run()
    button.set_value(None if choice else False)               # one tap, not a finger that stays on it


def test_taps_that_are_faster_than_the_answers_lose_nothing(monkeypatch, fixtures):
    at = _late(_open(monkeypatch, rows=_football(6), legs=()))
    box, menus = at.multiselect[-1], [_pick(at, f"epl:{i}") for i in (1, 3, 5)]
    for i, menu in zip((1, 3, 5), menus, strict=True):
        _tap(menu, f"epl:{i}:o25")
    assert _chosen(at) == ["epl:1:o25", "epl:3:o25", "epl:5:o25"]
    box.set_value(["epl:0:u45"]).run()                                                         # and one more, chosen in the box itself
    assert _chosen(at) == ["epl:1:o25", "epl:3:o25", "epl:5:o25", "epl:0:u45"]
    _late(at)
    for drop in [at.button(key=f"bc_drop_epl:{i}:o25") for i in (1, 5)]:
        _tap(drop)
    assert _chosen(at) == ["epl:3:o25", "epl:0:u45"]


def test_a_second_tap_on_the_same_button_changes_nothing(monkeypatch, fixtures):
    at = _late(_open(monkeypatch, rows=MIXED, legs=["epl:1:o25"]))
    add, drop = _pick(at, "nba:4"), at.button(key="bc_drop_epl:1:o25")
    for button, after in ((add, ["epl:1:o25", "nba:4:pick"]), (drop, ["nba:4:pick"])):
        for _ in range(2):
            _tap(button)
            assert _chosen(at) == after
    for after in (["nba:4:pick", "epl:1:u45"], ["nba:4:pick"]):                                # chosen in the menu, then "Remove" in it
        menu = _pick(_late(at), "epl:1")
        for _ in range(2):
            _tap(menu, "epl:1:u45")
            assert _chosen(at) == after


def test_the_box_itself_still_adds_and_removes(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25"])
    _pick(at, "nba:4").click().run()
    box = at.multiselect[-1].key
    at.multiselect[-1].select("nhl:6:pick").run()
    assert _chosen(at) == ["epl:1:o25", "nba:4:pick", "nhl:6:pick"]
    at.text_input[0].set_value("celtics").run()
    assert at.multiselect[-1].key == box                                                       # the same box: its open list stays open
    at.text_input[0].set_value("").run().multiselect[-1].unselect("epl:1:o25").run()
    assert _chosen(at) == ["nba:4:pick", "nhl:6:pick"] and _pick(at, "epl:1").label == "Add"
    at.multiselect[-1].set_value([]).run()
    assert _chosen(at) == [] and "No picks chosen yet" in _text(at)


def _place(at) -> int:
    """Where among the blocks of the page the list stands. If that changes, the browser shows the list from its top again."""
    [place] = [i for i, block in at.main.children.items()
               if hasattr(block, "children") and any(getattr(e, "key", None) == "bc_find" for e in block)]
    return place


def test_the_list_keeps_its_place_when_a_pick_comes_or_goes(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=())
    place, key = _place(at), at.main.children[_place(at)]
    for tap in (lambda: _pick(at, "epl:1").click("epl:1:o25"), lambda: _pick(at, "nba:4").click(), lambda: _pick(at, "epl:1").click("epl:1:u45"),
                lambda: at.button(key="bc_drop_nba:4:pick").click(), lambda: _pick(at, "epl:1").click("epl:1:u45")):
        tap().run()
        assert _place(at) == place and type(at.main.children[place]) is type(key)
        assert not [m.value for m in at.markdown if "None" in m.value]                         # nothing prints what a tap returns
    at.session_state["bc_notice"] = ("info", "Something was looked up.")
    assert "Something was looked up." in _text(at.run()) and _place(at) == place
    assert "Something was looked up." not in _text(at.run()) and _place(at) == place


def test_the_list_keeps_its_place_when_a_match_of_the_builder_starts(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25", "nba:4:pick"])
    place = _place(at)
    monkeypatch.setattr(A, "pool", lambda *a, **k: _pool(*MIXED[2:]))
    st.cache_data.clear()
    at.run()
    assert "1 of your picks can't be used now" in _text(at) and _chosen(at) == ["epl:1:o25", "nba:4:pick"] and _place(at) == place
    at.button(key="bc_drop_epl:1:o25").click().run()
    assert "marked below" not in _text(at) and _chosen(at) == ["nba:4:pick"] and _place(at) == place


def test_the_picks_are_still_there_after_a_visit_to_another_page(monkeypatch, db_path, fixtures):
    monkeypatch.setattr(A, "pool", lambda *a, **k: _pool(*MIXED))
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    for k, v in SECRETS.items():
        at.secrets[k] = v
    at.session_state["acc_legs"], at.session_state[O.SESSION] = ["epl:1:o25"], bytearray(O._stamp(HASH))              # signed in
    at.run().switch_page("app_pages/booking_codes.py").run()
    _pick(at, "nba:4").click().run()
    at.text_input(key="bc_find").set_value("arsenal").run()
    at.switch_page("app_pages/mixed_slip.py").run().switch_page("app_pages/booking_codes.py").run()
    assert not at.exception and _chosen(at) == ["epl:1:o25", "nba:4:pick"] and len(_shown(at)) == 6 and _marked(at) == {}
    at.switch_page("app_pages/mixed_slip.py").run()
    _data(monkeypatch, *(r for r in _with("nba:4:pick", market="New York Knicks to win", side="away") if r["match_key"] != "epl:1"))
    at.switch_page("app_pages/booking_codes.py").run()                                         # the pool has changed meanwhile
    assert _chosen(at) == ["epl:1:o25", "nba:4:pick"] and _waits(at, 2) and [m.split(":")[0] for m in _marked(at).values()] == ["Not available", "Changed"]
    at.button(key="bc_drop_epl:1:o25").click().run().switch_page("app_pages/mixed_slip.py").run()
    at.session_state["acc_legs"] = ["nba:4:pick", "epl:1:o25", "ncaab:5:o"]                    # and so have the picks of the Builder
    _data(monkeypatch, *({**r, "t": SOON + pd.Timedelta(hours=1)} for r in _with("nba:4:pick", market="New York Knicks to win", side="away")))
    at.switch_page("app_pages/booking_codes.py").run()                                         # only what was here all the time can have changed
    assert _chosen(at) == ["nba:4:pick", "epl:1:o25", "ncaab:5:o"] and _marked(at) == {"nba:4:pick": f"Changed: It was Boston Celtics to win · {THEN}"}
    at.session_state["acc_legs"] = ["nhl:6:pick"]
    at.switch_page("app_pages/mixed_slip.py").run().switch_page("app_pages/booking_codes.py").run()
    assert _chosen(at) == ["nhl:6:pick"] and fixtures.calls == []


def test_the_picks_outlast_a_moment_without_a_pool(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=())
    _pick(at, "nba:4").click().run()
    def broken(*a, **k):
        raise RuntimeError("no database")
    for pool, said in ((lambda *a, **k: _pool(), "has no upcoming picks right now"), (broken, "can't be read right now (RuntimeError)"),
                       (lambda *a, **k: _pool(*MIXED), "**1 pick chosen**")):
        monkeypatch.setattr(A, "pool", pool)
        st.cache_data.clear()
        assert said in _text(at.run()) and not at.exception and len(_shown(at)) == (6 if "chosen" in said else 0)
        assert ("The pick you chose is kept." in _text(at)) == ("chosen" not in said)
    assert _chosen(at) == ["nba:4:pick"]


def test_no_page_has_a_line_that_streamlit_would_print():
    """In a page file Streamlit writes the value of a bare expression on the page, also in a function: "None" above everything."""
    for path in [ROOT / "streamlit_app.py", *sorted((ROOT / "app_pages").glob("*.py"))]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        texts = [n.body[0] for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body]
        bare = [f"{path.name}:{n.lineno}" for n in ast.walk(tree) if isinstance(n, ast.Expr) and not isinstance(n.value, ast.Call) and n not in texts]
        assert not bare, bare


# ---------------------------------------------------------------- the bookmaker, the record and the door stay what they were
def test_looking_for_matches_asks_no_bookmaker_and_promises_nothing(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=[*_football(50), *MIXED[2:]], legs=())
    at.pagination[0].select(2).run()
    at.text_input(key="bc_find").set_value("new york").run()
    text = _text(at)
    assert fixtures.calls == [] and "whether the bookmaker has a match is only looked up when you check your picks" in text
    assert not any(w in text for w in ("Matched", "Verified", "verified", "confirmed fixture", "edge-chip green"))
    rows = {r: text[text.index(name):][:400] for r, name in (("nhl", "Boston Bruins vs New York Rangers"), ("nba", "Boston Celtics vs New York Knicks"))}
    assert "no booking codes for this sport" in rows["nhl"] and "no booking codes for this sport" not in rows["nba"].split("edge-leg-game")[0]


def test_picks_found_in_the_list_go_the_whole_way_to_one_code(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=[*_football(50), *MIXED[2:]], legs=())
    at.pagination[0].select(2).run()
    _pick(at, "epl:45").click("epl:45:o25").run()
    at.text_input(key="bc_find").set_value("celtics").run()
    _pick(at, "nba:4").click().run()
    fixtures.event = lambda q, normal=fixtures.event, **k: normal(q, **{
        "kickoff": (SOON + pd.Timedelta(minutes=45 if "Home 45" in q["q"] else 0)).isoformat(), **k})
    at.button(key="bc_check").click().run()
    assert "3. Compare with your picks" in _text(at) and "/book" not in fixtures.paths() and _button(at, "bc_generate_").disabled
    at.text_input(key="bc_find").set_value("zzz").run()                                        # looking further changes nothing in the review
    assert "3. Compare with your picks" in _text(at)
    _tick(at, "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()
    assert fixtures.paths().count("/book") == 1 and at.code[0].value == "TEST5" and _chosen(at) == ["epl:45:o25", "nba:4:pick"]
    at.text_input(key="bc_find").set_value("").run()
    _pick(at, "epl:0").click("epl:0:o25").run()
    assert _button(at, "bc_generate_") is None and fixtures.paths().count("/book") == 1        # other picks need another check


def test_a_pick_added_after_the_check_closes_the_review(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25", "nba:4:pick"])
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    for match in ("ligue1:2", "epl:1"):
        _pick(at, match).click(*(["epl:1:u45"] if match == "epl:1" else [])).run()
        assert "Your picks have changed" in _text(at) and _button(at, "bc_generate_") is None
    assert "/book" not in fixtures.paths()


def test_two_picks_of_one_match_never_reach_the_bookmaker(monkeypatch, fixtures):
    """The Builder allows them. The page checks nothing until one is removed, and the booking steps would refuse them as before."""
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25", "nba:4:pick", "epl:1:u45"])
    assert _pick(at, "epl:1").options == ["Remove Over 2.5", "Remove Under 4.5"] and at.button(key="bc_check").disabled
    assert "Another pick is from the same match. Keep only one." in _text(at) and fixtures.calls == []
    legs, problems = W.legs_from_pool(_chosen(at), _pool(*MIXED))
    assert [x.key for x in legs] == ["nba:4:pick"] and [(p.key, p.message) for p in problems] == [
        (k, "Another pick is from the same match. Keep only one.") for k in ("epl:1:o25", "epl:1:u45")]
    _pick(at, "epl:1").click("epl:1:u45").run()
    at.button(key="bc_check").click().run()
    assert _chosen(at) == ["epl:1:o25", "nba:4:pick"] and _button(at, "bc_generate_").disabled                              # until it is ticked
    assert "/book" not in fixtures.paths()


def test_a_match_under_two_keys_makes_no_code_in_the_booking_steps_either(provider):
    """The page never sends that. If it did: the bookmaker has the match once, and two picks in one of its matches are the end of it."""
    kick_off = pd.Timestamp("2030-01-05 20:00Z")                                               # when the stand-in bookmaker has every match
    twins = [{**ARSENAL, "t": kick_off}, {**TWIN, "key": "other:9:u45", "market": "Under 4.5", "side": "u45", "t": kick_off}]
    assert new_desk().prepare(["epl:1:o25"], _pool(*twins), BOOK).review
    with pytest.raises(C.ApiError, match="No code was requested"):
        new_desk().prepare(["epl:1:o25", "other:9:u45"], _pool(*twins), BOOK)
    assert "/events/search" in provider.paths() and "/book" not in provider.paths()


def test_signing_out_forgets_the_search_and_the_picks(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=[*_football(50), *MIXED], legs=["nba:4:pick"])
    at.pagination[0].select(2).run()
    at.text_input(key="bc_find").set_value("home").run()
    _pick(at, "epl:1").click("epl:1:u45").run()
    at.button(key="bc_logout").click().run()
    assert not [k for k in _session(at) if k.startswith("bc_")] and not _shown(at) and "Home 1 " not in _text(at)
    _enter(at)
    assert _chosen(at) == ["nba:4:pick"] and at.text_input(key="bc_find").value == "" and at.pagination[0].value == 1
