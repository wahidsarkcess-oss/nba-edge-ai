"""Strong football favourites to win (stored odds 1.10 to 1.49) come first in the Accumulator Builder, in "Fill my slip" and in
the AI System Operator. Only the order changes. Invented matches, chances and prices only."""

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from nba_edge import accumulator as A
from nba_edge.db import get_connection
from nba_edge.system_operator import parser as P
from nba_edge.system_operator import retrieval as R
from tests.test_month_ahead import _listed, _pick, _said
from tests.test_operator_list import _rows
from tests.test_sportybet_names_shown import SPORTY, _open, _own_files  # noqa: F401 - no storage, no kept caches
from tests.test_sportybet_names_shown import db as match  # noqa: F401 - one stored match of today
from tests.test_system_operator import NOW, _page_run, _page_text, _pool_fn, _run, db  # noqa: F401

FIRST = "Strong football favourites to win (odds 1.10 to 1.49) come first, then the most likely."


def _table(*rows) -> pd.DataFrame:
    """Rows as the pool has them: most likely first."""
    return pd.DataFrame(rows).sort_values("prob", ascending=False, kind="stable", ignore_index=True)


# ---------------------------------------------------------------- what a strong favourite is
@pytest.mark.parametrize(("price", "strong"), [
    (1.09, False), (1.094, False), (1.095001, True), (1.10, True), (1.25, True), (1.49, True), (1.494, True), (1.4951, False),
    (1.50, False), (2.40, False), (1.0, False), (0, False), (-1.2, False), (np.nan, False), (None, False), (np.inf, False),
    ("1.30", True), ("no price", False)])
def test_the_stored_price_decides(price, strong):
    p = pd.DataFrame([_pick(1, "home", .80) | {"price": price}, _pick(2, "away", .80) | {"price": price}])
    assert A.strong(p).tolist() == [strong, strong]


@pytest.mark.parametrize("side", ["draw", "dc1x", "dc12", "dcx2", "o05", "o15", "o25", "u35", "u45", "u55", "btts", "h1o05", None])
def test_only_a_football_win_counts(side):
    assert not A.strong(pd.DataFrame([_pick(1, side, .80, price=1.30)])).any()


@pytest.mark.parametrize("sport", ["NBA", "NFL", "NHL", "NCAAB", "Tennis", None])
def test_other_sports_never_count(sport):
    assert not A.strong(pd.DataFrame([_pick(1, "home", .80, price=1.30, sport=sport)])).any()


def test_a_likely_win_without_a_price_does_not_count():
    """1 divided by the chance would be 1.25 here: it is never used in place of a price."""
    p = pd.DataFrame([_pick(1, "home", .80), _pick(2, "away", .75, price=1.40)])
    assert A.strong(p).tolist() == [False, True] and A.favourites_first(p)["key"].tolist() == ["epl:2:away", "epl:1:home"]


# ---------------------------------------------------------------- the order
MIXED = _table(
    _pick(1, "u55", .97), _pick(2, "o05", .95), _pick(3, "home", .93, "nba", price=1.12, sport="NBA"), _pick(4, "dc1x", .91),
    _pick(4, "home", .78, price=1.29), _pick(5, "away", .82, "laliga", price=1.20), _pick(6, "home", .66, price=1.49),
    _pick(7, "home", .64, price=1.50), _pick(8, "home", .90), _pick(9, "home", .92, price=1.09), _pick(10, "draw", .30, price=1.30),
    _pick(5, "home", .08, "laliga", price=9.0), _pick(11, "home", .85, "ncaab", price=1.15, sport="NCAAB"))


def test_favourites_come_first_and_the_rest_keeps_its_order():
    got = A.favourites_first(MIXED)["key"].tolist()
    assert got[:3] == ["laliga:5:away", "epl:4:home", "epl:6:home"]                        # the most likely first
    assert got[3:] == [k for k in MIXED["key"] if k not in got[:3]]


def test_the_same_rows_come_out_unchanged():
    before = MIXED.copy(deep=True)
    got = A.favourites_first(MIXED)
    pd.testing.assert_frame_equal(MIXED, before)                                           # the table itself is left alone
    pd.testing.assert_frame_equal(got.sort_index(), before)                                # every row, with its values and its index
    pd.testing.assert_frame_equal(A.favourites_first(got), got)                            # doing it twice changes nothing


def test_favourites_that_are_equally_likely_keep_their_order():
    p = _table(_pick(1, "home", .8, price=1.3), _pick(2, "home", .8, price=1.2), _pick(3, "o15", .9), _pick(4, "away", .8, price=1.4))
    assert A.favourites_first(p)["key"].tolist() == ["epl:1:home", "epl:2:home", "epl:4:away", "epl:3:o15"]


def test_lists_without_a_favourite_stay_as_they_are():
    none = MIXED[~A.strong(MIXED)]
    pd.testing.assert_frame_equal(A.favourites_first(none), none)
    for empty in (MIXED.iloc[:0], pd.DataFrame(columns=A.COLS), pd.DataFrame()):
        assert A.favourites_first(empty).empty and not A.strong(empty).any()
    old = MIXED.drop(columns="side")                                                       # a pool from before the sides
    pd.testing.assert_frame_equal(A.favourites_first(old), old)


def test_the_pool_keeps_its_order(db):  # noqa: F811
    """Home, Booking Codes and the other pages use the pool as it is."""
    p = A.pool(5, now=NOW, db_path=db)
    assert p["prob"].is_monotonic_decreasing and A.strong(p).any() and not A.strong(p).iloc[0]


# ---------------------------------------------------------------- the Builder
LIST = [_pick(1, "o15", .79), _pick(2, "home", .78, price=1.29), _pick(2, "dc1x", .77), _pick(2, "o15", .795),
        _pick(3, "away", .72, "laliga", price=1.35), _pick(4, "u35", .76, "laliga"), _pick(5, "home", .71, price=1.42),
        _pick(6, "o15", .75, "serie_a"), _pick(8, "home", .74, "nba", price=1.30, sport="NBA"),
        _pick(9, "home", .70, "ncaab", sport="NCAAB")]     # a college winner without a price: SportyBet probably locks it
WITHOUT = [r for r in LIST if r["key"] not in ("epl:2:home", "laliga:3:away", "epl:5:home")]


def _use(monkeypatch, rows):
    monkeypatch.setattr(A, "pool", lambda *a, **k: _table(*rows))


@pytest.fixture
def pool(db_path, monkeypatch):
    _use(monkeypatch, LIST)


def test_the_builder_lists_them_first(pool):
    at = _open("accumulator")
    assert _listed(at) == ["epl:2:home", "laliga:3:away", "epl:5:home", "epl:2:o15", "epl:1:o15", "epl:2:dc1x", "laliga:4:u35",
                           "serie_a:6:o15", "nba:8:home", "ncaab:9:home"]                  # the locked winner stays at the end
    assert f"10 selections. {FIRST}" in _said(at) and "selections, most likely first" not in _said(at)
    assert "College winners that SportyBet probably locks (1) are at the end." in _said(at)


def test_the_builder_filters_as_before(pool):
    at = _open("accumulator")
    assert at.slider(key="acc_min").value == .70 and at.pills(key="acc_odds").value == A.MIN_ODDS
    at.pills(key="acc_odds").set_value(1.40).run()
    assert _listed(at)[0] == "epl:5:home" and "epl:2:home" not in _listed(at)              # 1.29 is under 1.40
    at.pills(key="acc_odds").set_value(1.25).run()
    at.pills(key="acc_kind").set_value("Football goals").run()
    assert _listed(at) == ["epl:2:o15", "epl:1:o15", "laliga:4:u35", "serie_a:6:o15"]
    assert "4 selections, most likely first." in _said(at) and "favourites" not in _said(at)
    at.pills(key="acc_kind").set_value("Football results").run()
    assert _listed(at) == ["epl:2:home", "laliga:3:away", "epl:5:home", "epl:2:dc1x"] and FIRST in _said(at)


def test_without_a_favourite_the_builder_reads_as_before(db_path, monkeypatch):
    _use(monkeypatch, WITHOUT)
    at = _open("accumulator")
    assert _listed(at) == ["epl:2:o15", "epl:1:o15", "epl:2:dc1x", "laliga:4:u35", "serie_a:6:o15", "nba:8:home", "ncaab:9:home"]
    assert "7 selections, most likely first." in _said(at) and "favourites" not in _said(at)
    assert "**Fill my slip** with the most likely ones, one per match and from different leagues." in _said(at)


def test_filling_takes_the_favourites_first_and_the_leagues_in_turn(pool):
    at = _open("accumulator")
    assert "**Fill my slip** with strong football favourites first, then the most likely ones, one per match and from different " \
           "leagues." in _said(at)
    at.button(key="acc_fill_3").click().run()
    assert at.session_state["acc_legs"] == ["epl:2:home", "laliga:3:away", "epl:5:home"]   # its win before the o15 and 1X of match 2
    at.button(key="acc_fill_10").click().run()
    # England counts two and Spain one from the favourites, so Italy and the NBA are next
    assert at.session_state["acc_legs"][3:] == ["serie_a:6:o15", "nba:8:home", "laliga:4:u35", "epl:1:o15"]
    assert "Only 7 instead of 10" in _said(at) and "ncaab:9:home" not in at.session_state["acc_legs"]


def test_one_tap_counts_the_leagues_of_its_favourites(pool):
    """Into an empty slip: England has two favourites and Spain one, so Italy and the NBA come before their other picks."""
    at = _open("accumulator")
    at.button(key="acc_fill_5").click().run()
    assert at.session_state["acc_legs"] == ["epl:2:home", "laliga:3:away", "epl:5:home", "serie_a:6:o15", "nba:8:home"]


def test_filling_keeps_what_is_picked_and_adds_no_second_pick_of_a_match(pool):
    at = _open("accumulator", acc_legs=["epl:2:dc1x"])
    at.button(key="acc_fill_3").click().run()
    # match 2 is taken, and England has a leg already: Spain's favourite comes before England's other one
    assert at.session_state["acc_legs"] == ["epl:2:dc1x", "laliga:3:away", "epl:5:home"]
    at = _open("accumulator", acc_legs=["epl:2:home", "laliga:3:away", "epl:5:home"])      # every favourite is picked already
    at.button(key="acc_fill_5").click().run()
    assert at.session_state["acc_legs"] == ["epl:2:home", "laliga:3:away", "epl:5:home", "serie_a:6:o15", "nba:8:home"]


@pytest.mark.parametrize(("least", "new", "old"), [(0, (91, 92), (96, 97)), (1.10, (86, 86), (89, 90)), (1.25, (76, 78), (78, 80)),
                                                   (1.40, (69, 70), (73, 71))])
def test_the_figures_of_past_matches_fit_the_order(db_path, monkeypatch, least, new, old):
    for rows, (won, stated) in ((LIST, new), ([*WITHOUT, _pick(7, "o25", .66)], old)):
        _use(monkeypatch, rows)
        st.cache_data.clear()
        at = _open("accumulator")
        at.pills(key="acc_odds").set_value(least).run()
        assert f"On past matches such football picks won {won}% of the time (stated: {stated}%)." in _said(at), len(rows)


# ---------------------------------------------------------------- the AI System Operator
def _ranked(db, text="Show me football predictions"):  # noqa: F811
    return R.load_pool(R.window(P.parse(text).constraints, now=NOW), now=NOW, pool_fn=_pool_fn(db))


def test_the_rank_follows_the_new_order(db):  # noqa: F811
    p, whole = _ranked(db), _pool_fn(db)(5)
    assert list(p["rank"]) == list(range(1, len(p) + 1)) and list(p.index) == list(range(len(p)))
    assert p["key"].tolist() == A.favourites_first(whole)["key"].tolist() != whole["key"].tolist()
    assert p["key"].tolist()[:3] == ["epl:503:home", "epl:504:home", "epl:501:home"]       # 85%, 74% and 72%
    pd.testing.assert_frame_equal(p.drop(columns="rank").sort_values("key", ignore_index=True), whole.sort_values("key", ignore_index=True))


def test_the_operator_offers_the_win_before_other_picks_of_the_match(db):  # noqa: F811
    p = _run(db, "Show me 3 football selections at any odds").proposal
    assert p.selected["key"].tolist() == ["epl:503:home", "epl:504:home", "epl:501:home"] and p.status != "failed"
    assert {"epl:503:dc1x", "epl:504:dc1x", "epl:501:dc1x"} <= set(p.excluded.loc[p.excluded["reason_code"] == "same_match", "key"])


def test_an_ordinary_search_still_shows_every_match(db):  # noqa: F811
    p = _run(db, "Show me football predictions").proposal
    old = [k for k, prob in zip(*[_pool_fn(db)(5)[c] for c in ("key", "prob")]) if k.startswith("epl:") and prob >= p.constraints.min_prob]
    assert sorted(p.selected["key"]) == sorted(old) and p.selected["key"].tolist()[:3] == ["epl:503:home", "epl:504:home", "epl:501:home"]
    assert p.selected["prob"].tolist()[3:] == sorted(p.selected["prob"].tolist()[3:], reverse=True)


def test_one_market_gives_only_that_market(db):  # noqa: F811
    p = _run(db, "Show me 20 double chance picks at any odds").proposal
    assert set(p.selected["side"]) <= {"dc1x", "dc12", "dcx2"} and 0 < len(p.selected) < 20
    assert any(f"You asked for 20 selections; only {len(p.selected)} qualif" in u for u in p.unmet)


def _newer(path, **change):
    """A newer prediction of the stored match: the pool takes the latest one. A saved prediction is never changed."""
    with get_connection(path) as con:
        old = dict(con.execute("SELECT * FROM league_predictions WHERE game_id = 'up' ORDER BY prediction_id DESC").fetchone())
        new = {k: v for k, v in old.items() if k != "prediction_id"} | {"model_version": f"v{old['prediction_id'] + 1}"} | change
        con.execute(f"INSERT INTO league_predictions({', '.join(new)}) VALUES ({', '.join('?' * len(new))})", tuple(new.values()))
    st.cache_data.clear()


def test_the_operator_page_says_what_comes_first(match):  # noqa: F811
    _newer(match, ml_home=1.36)
    at = _page_run("Show me football predictions for the next 2 days")
    assert _rows(at)[0].startswith(f"{SPORTY} to win 72% @ 1.36") and "88%" in _rows(at)[1]
    assert "Strong football favourites to win come first, then the most likely. Start times are Ghana time." in _page_text(at)
    assert "(strong football favourites to win, then the highest system probability)" in _page_text(at)
    assert "most likely first" not in _page_text(at)
    _newer(match, ml_home=1.50)
    at = _page_run("Show me football predictions for the next 2 days")
    assert "88%" in _rows(at)[0] and "In the system's own order, most likely first." in _page_text(at)
    assert "favourites" not in _page_text(at)


def test_nothing_but_the_order_changes_in_the_operator(db, monkeypatch):  # noqa: F811
    text = "Show me football predictions"
    new = _run(db, text).proposal.selected
    monkeypatch.setattr(A, "favourites_first", lambda p: p)
    old = _run(db, text).proposal.selected
    same = [c for c in old if c not in ("rank", "why")]
    pd.testing.assert_frame_equal(new[same].sort_values("key", ignore_index=True), old[same].sort_values("key", ignore_index=True))
