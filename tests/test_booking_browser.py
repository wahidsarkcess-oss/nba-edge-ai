"""Finding matches on the Booking Codes page (nba_edge/booking/browse.py and app_pages/booking_codes.py): search, sport, competition,
days in Ghana, pages, and the chosen picks, which stay through all of it. The provider is the mock of test_booking_codes; no test
uses the network. What the page did before is tested in test_booking_page.py."""
# ruff: noqa: F811 - the fixtures come from test_booking_page.py

from __future__ import annotations

import ast
import re
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import ElementTree

from nba_edge import accumulator as A
from nba_edge.booking import browse as B
from nba_edge.booking import owner as O
from nba_edge.booking import workflow as W
from nba_edge.ui import cards, slip
from tests.test_booking_codes import _row, provider  # noqa: F401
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
def _only_what_a_browser_sends(monkeypatch):
    """A browser sends a button only when it was tapped. The test tool sends all others as well, as not tapped, and Streamlit then
    calls what belongs to those that have gone from the page."""
    everything = ElementTree.get_widget_states

    def sent(self):
        states = everything(self)
        tapped = [w for w in states.widgets if w.WhichOneof("value") and (w.trigger_value or w.WhichOneof("value") != "trigger_value")]
        del states.widgets[:]
        states.widgets.extend(tapped)
        return states
    monkeypatch.setattr(ElementTree, "get_widget_states", sent)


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
    assert "1 of your Builder picks is not here" in _text(at) and _chosen(at) == ["nba:4:pick"] and _place(at) == place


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
    assert not at.exception and _chosen(at) == ["epl:1:o25", "nba:4:pick"] and len(_shown(at)) == 6
    at.session_state["acc_legs"] = ["nhl:6:pick"]                                              # changed in the Builder meanwhile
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


def test_two_picks_of_one_match_from_the_box_are_refused_as_before(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=MIXED, legs=["epl:1:o25", "nba:4:pick"])
    at.multiselect[-1].select("epl:1:u45").run()
    assert _chosen(at) == ["epl:1:o25", "nba:4:pick", "epl:1:u45"] and _pick(at, "epl:1").options == ["Remove Over 2.5", "Remove Under 4.5"]
    at.button(key="bc_check").click().run()
    assert "Another pick is from the same match. Keep only one." in _text(at)
    assert _button(at, "bc_generate_") is None and "/book" not in fixtures.paths()
    _pick(at, "epl:1").click("epl:1:u45").run()
    at.button(key="bc_check").click().run()
    assert _chosen(at) == ["epl:1:o25", "nba:4:pick"] and _button(at, "bc_generate_").disabled                              # until it is ticked


def test_signing_out_forgets_the_search_and_the_picks(monkeypatch, fixtures):
    at = _open(monkeypatch, rows=[*_football(50), *MIXED], legs=["nba:4:pick"])
    at.pagination[0].select(2).run()
    at.text_input(key="bc_find").set_value("home").run()
    _pick(at, "epl:1").click("epl:1:u45").run()
    at.button(key="bc_logout").click().run()
    assert not [k for k in _session(at) if k.startswith("bc_")] and not _shown(at) and "Home 1 " not in _text(at)
    _enter(at)
    assert _chosen(at) == ["nba:4:pick"] and at.text_input(key="bc_find").value == "" and at.pagination[0].value == 1
