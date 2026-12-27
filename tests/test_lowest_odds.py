"""The lowest odds to take for a football win or double chance: 1 / the chance that another bookmaker's stored prices stand for
without its cut, rounded up. The app's own chance has no part in it. Invented matches, chances and prices only."""

import json
import re
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from nba_edge import accumulator as A
from nba_edge import mixed_slip as M
from nba_edge import price_check as C
from nba_edge import slip_check as K
from nba_edge import slip_text as T
from nba_edge.db import get_connection
from nba_edge.leagues import store
from nba_edge.market_intel import fair
from nba_edge.ui import cards
from tests import test_booking_page as BP
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_booking_page import fixtures, new_ledger, provider  # noqa: F401 - a stand-in for the code service
from tests.test_favourites_first import _newer
from tests.test_month_ahead import _listed, _pick, _said
from tests.test_navigation import _app, _go
from tests.test_sportybet_names_shown import (  # noqa: F401
    KEY,
    SPORTY,
    _open,
    _own_files,
    db,
)
from tests.test_system_operator import NOW, _pool_fn, _run
from tests.test_system_operator import db as seeded  # noqa: F401 - the operator's database

PRICES = (1.36, 5.00, 9.00)


# ---------------------------------------------------------------- the number
@pytest.mark.parametrize(("prices", "want"), [
    (PRICES, {"home": 1.39, "away": 10.30, "dc1x": 1.11, "dc12": 1.23, "dcx2": 3.60}),
    ((1.80, 3.60, 4.75), {"home": 1.85, "away": 5.10, "dc1x": 1.25, "dc12": 1.36, "dcx2": 2.18})])
def test_the_two_examples(prices, want):
    assert C.least_odds(*prices) == want


@pytest.mark.parametrize("prices", [
    (None, 5.0, 9.0), (1.36, None, 9.0), (1.36, 5.0, np.nan), (0, 5.0, 9.0), (1.36, 0, 9.0), (1.36, 5.0, 1.0), (1.36, -5.0, 9.0),
    ("no price", 5.0, 9.0), (1.36, "", 9.0), (1.36, 5.0, np.inf), (None, None, None)])
def test_every_price_must_be_there_and_above_one(prices):
    assert C.least_odds(*prices) == {}


def test_a_price_stored_as_text_is_read_as_a_number():
    assert C.least_odds("1.36", "5.00", 9) == C.least_odds(*PRICES)


@pytest.mark.parametrize(("chances", "home", "dc1x"), [
    ((.80, .10, .10), 1.25, 1.12), ((.50, .30, .20), 2.00, 1.25), ((.40, .40, .20), 2.50, 1.25),
    ((.7999, .1001, .1), 1.26, 1.12), ((.8000000000001, .1, .0999999999999), 1.25, 1.12),
    ((.7999999999999, .1, .1000000000001), 1.25, 1.12)])
def test_rounding_goes_up_but_not_for_a_tiny_error(monkeypatch, chances, home, dc1x):
    monkeypatch.setattr(fair, "market_fair", lambda q, s, method: {"fair": dict(zip(s, chances))})
    got = C.least_odds(*PRICES)
    assert (got["home"], got["dc1x"]) == (home, dc1x)


def test_taking_the_cut_out_never_gives_less_than_the_price():
    for prices in (PRICES, (1.80, 3.60, 4.75), (2.6, 3.1, 2.9), (1.05, 15.0, 41.0), (13.0, 7.0, 1.20)):
        got = C.least_odds(*prices)
        assert got["home"] >= prices[0] and got["away"] >= prices[2]


# ---------------------------------------------------------------- the pool's column
def _prices(path, home, draw, away, gid="up"):
    with get_connection(path) as con:
        con.execute("UPDATE league_games SET ml_home = ?, ml_draw = ?, ml_away = ? WHERE game_id = ?", (home, draw, away, gid))


def _column(path) -> dict[str, float]:
    p = A.pool(2, db_path=path)
    return {k.rpartition(":")[2]: x for k, x in zip(p["key"], p[A.LOWEST]) if k.startswith(KEY) and pd.notna(x)}


def test_the_pool_has_it_for_wins_and_double_chance_only(db):  # noqa: F811
    _prices(db, *PRICES)
    p = A.pool(2, db_path=db)
    assert _column(db) == {"home": 1.39, "away": 10.30, "dc1x": 1.11, "dc12": 1.23, "dcx2": 3.60}
    assert {"draw", "o15", "u35"} <= set(p.loc[p[A.LOWEST].isna(), "side"]) and p[A.LOWEST].dtype == float


def test_a_newer_price_replaces_the_older_one(db):  # noqa: F811
    _prices(db, 1.80, 3.60, 4.75)
    assert _column(db)["home"] == 1.85
    with get_connection(db) as con:
        cols = [c[1] for c in con.execute("PRAGMA table_info(league_games)")]
        game = dict(zip(cols, tuple(con.execute("SELECT * FROM league_games WHERE game_id = 'up'").fetchone())))
    store.upsert_games([game | dict(zip(("ml_home", "ml_draw", "ml_away"), PRICES))], db)
    assert _column(db)["home"] == 1.39                                                     # the price saved with the prediction is older
    p = A.pool(2, db_path=db).set_index("key")
    assert p.at[f"{KEY}:home", "price"] == 1.5                                             # and stays the stored price of the pick


@pytest.mark.parametrize("prices", [(None, 5.0, 9.0), (1.36, None, 9.0), (1.36, 5.0, 0), ("no price", 5.0, 9.0), (1.0, 5.0, 9.0)])
def test_nothing_is_shown_without_all_three(db, prices):  # noqa: F811
    _prices(db, *prices)
    p = A.pool(2, db_path=db)
    assert _column(db) == {} and p[A.LOWEST].isna().all() and f"{KEY}:home" in set(p["key"])


def test_the_apps_own_chance_changes_nothing(db):  # noqa: F811
    _prices(db, *PRICES)
    before = _column(db)
    _newer(db, home_win_prob=.41, draw_prob=.33)
    assert A.pool(2, db_path=db).set_index("key").at[f"{KEY}:home", "prob"] == .41 and _column(db) == before


def test_the_same_game_number_in_another_league_is_another_match(db):  # noqa: F811
    _prices(db, *PRICES)
    p = pd.DataFrame([_pick("up", "home", .7, "laliga"), _pick("up", "home", .7, "epl"), _pick("up", "home", .7, "laliga", sport="NHL"),
                      _pick("up", "draw", .2, "laliga"), _pick("gone", "away", .5, "laliga")], index=list("vwxyz"))
    got = A.lowest_odds(p, db)
    assert got["v"] == 1.39 and got.drop("v").isna().all() and list(got.index) == list("vwxyz")
    assert A.lowest_odds(p.iloc[:0], db).empty


def test_one_question_for_all_matches(seeded, monkeypatch):  # noqa: F811
    asked, real = [], A.read_sql
    monkeypatch.setattr(A, "read_sql", lambda sql, *a, **k: (asked.append(sql) if "FROM league_games" in sql else None) or real(sql, *a, **k))
    with get_connection(seeded) as con:
        con.execute("UPDATE league_games SET ml_home = 1.36, ml_draw = 5, ml_away = 9")
    p = A.pool(5, now=NOW, db_path=seeded)
    assert len(asked) == 1 and p.loc[p["side"].eq("home") & p["sport"].eq("Soccer"), A.LOWEST].tolist() == [1.39] * 4


def test_the_rest_of_the_pool_is_as_before(db):  # noqa: F811
    _prices(db, None, None, None)
    without = A.pool(2, db_path=db)
    _prices(db, *PRICES)
    pd.testing.assert_frame_equal(A.pool(2, db_path=db).drop(columns=A.LOWEST), without.drop(columns=A.LOWEST))


def test_prices_that_cannot_be_read_stop_nothing(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no such table")
    monkeypatch.setattr(A, "read_sql", broken)
    assert A.lowest_odds(pd.DataFrame([_pick(1, "home", .7)])).isna().all()


# ---------------------------------------------------------------- where it is shown
def _plain(html: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())


ROW = _pick(1, "home", .72, price=1.36) | {A.LOWEST: 1.39}


@pytest.mark.parametrize(("change", "unpriced", "said"), [
    ({}, "", "72% @ 1.36 · lowest odds to take 1.39"), ({"price": np.nan}, "", "72% lowest odds to take 1.39"),
    ({"price": np.nan}, "no stored price", "72% no stored price · lowest odds to take 1.39"),
    ({}, "no stored price", "72% @ 1.36 · lowest odds to take 1.39"), ({A.LOWEST: 10.3}, "", "72% @ 1.36 · lowest odds to take 10.30")])
def test_the_row_of_a_pick(change, unpriced, said):
    text = _plain(cards.leg_row(ROW | change, unpriced=unpriced))
    assert f"Market home {said} Reds 1 vs Blues" in text and "fair" not in text


@pytest.mark.parametrize("empty", [{A.LOWEST: np.nan}, {A.LOWEST: None}, None])
@pytest.mark.parametrize(("price", "unpriced", "said"), [(1.36, "", "72% @ 1.36"), (np.nan, "", "72% fair 1.39"),
                                                         (np.nan, "no stored price", "72% no stored price")])
def test_a_row_without_it_stays_as_it_was(empty, price, unpriced, said):
    row = {k: v for k, v in ROW.items() if k != A.LOWEST} | {"price": price} | (empty or {})
    assert f"Market home {said} Reds 1 vs Blues" in _plain(cards.leg_row(row, unpriced=unpriced))


def test_check_a_slip_shows_it_beside_what_the_slip_pays():
    game = K.Game("epl", "1", "Arsenal", "Everton", pd.Timestamp("2030-12-30T15:00:00Z"))

    def card(odds, row, prob=.72):
        return cards.checked_leg(1, K.Checked(T.Leg("Arsenal", "Everton", "home", "1", odds=odds), K.OPEN, game, "home", prob, K.APP, row=row))
    assert "Pays 1.36, fair odds 1.39, lowest odds to take 1.41<" in card(1.36, ROW | {A.LOWEST: 1.41})
    assert ">Lowest odds to take 1.41<" in card(None, ROW | {A.LOWEST: 1.41})
    for row in (None, ROW | {A.LOWEST: np.nan}, {k: v for k, v in ROW.items() if k != A.LOWEST}):
        assert "Pays 1.36, fair odds 1.39<" in card(1.36, row) and "owest odds" not in card(1.36, row)
    assert all(">Good<" in card(odds, ROW) for odds in (1.01, 1.36, 5.0, None))            # how a pick is judged does not depend on it


def test_a_checked_slip_gets_it_from_the_pool(db):  # noqa: F811
    _prices(db, *PRICES)
    at = _go(_app(), "slip_check")
    at.text_area(key="sc_text").set_value("Bilbao vs Barca - 1 @1.30\nBilbao vs Barca - Over 2.5 @1.50")
    next(b for b in at.button if b.label == "Check this slip").click().run()
    body = "\n".join(h.proto.body for h in at.main.get("html"))
    assert not at.exception and "Pays 1.30, fair odds 1.39, lowest odds to take 1.39" in body and body.count("Pays 1.50") == 1
    assert "lowest odds" not in body.split("Pays 1.50")[1].split("</div>")[0]


def test_the_builder_shows_and_explains_it(db):  # noqa: F811
    _prices(db, *PRICES)
    at = _open("accumulator", acc_legs=[f"{KEY}:dc1x"])
    rows = [_plain(m.value) for m in at.markdown if 'class="edge-leg"' in m.value]
    assert any(f"{SPORTY} to win 72% @ 1.50 · lowest odds to take 1.39" in x for x in rows)
    assert any("(1X) 88% lowest odds to take 1.11" in x for x in rows)                     # among the picked legs, instead of "fair"
    assert "Where a pick shows its lowest odds to take, leave it if SportyBet pays less." in _said(at)
    assert "pays more than its fair odds" not in _said(at)
    about = next(m.value for m in at.markdown if "The lowest odds to take" in m.value)
    for words in ("another bookmaker's stored prices", "without its cut", "some hours old", "Most prices that you find will be lower"):
        assert words in about, words


def test_home_and_the_operator_show_it(db):  # noqa: F811
    _prices(db, *PRICES)
    _newer(db, home_win_prob=.94, draw_prob=.04)                                           # the strongest pick of the day
    rows = [_plain(m.value) for m in _app().markdown if 'class="edge-leg"' in m.value]
    assert any(f"{SPORTY} to win 94% @ 1.50 · lowest odds to take 1.39" in x for x in rows)
    at = _open("ai_operator")
    at.text_area(key="op_text").input("Show me football predictions for the next 2 days")
    at.button[0].click().run()
    body = _plain("".join(h.proto.body for h in at.get("html") if "edge-legs" in h.proto.body))
    assert not at.exception and f"{SPORTY} to win 94% @ 1.50 · lowest odds to take 1.39" in body
    assert "no stored price · lowest odds to take 1.11" in body


def test_booking_codes_shows_it_in_the_pick_row_only(monkeypatch, fixtures):  # noqa: F811
    win = BP.EPL | {"key": "epl:2:home", "side": "home", "market": "Arsenal to win", "price": 1.36}
    double = win | {"key": "epl:3:dc1x", "match_key": "epl:3", "match": "Leeds United vs Fulham", "side": "dc1x",
                    "market": "Leeds United or draw (1X)", "price": np.nan}
    at = BP._open(monkeypatch, rows=(win, double), legs=(win["key"], double["key"]))

    def seen():
        rows = [_plain(m.value) for m in at.markdown if 'class="edge-leg"' in m.value]
        return [x for x in rows if " @ " in x or "no stored price" in x], [(b.key, b.label, b.disabled) for b in at.button]
    before, buttons = seen()
    assert len(before) == 2 and not any("lowest odds" in x for x in before)
    monkeypatch.setattr(A, "pool", lambda *a, **k: pd.DataFrame([win | {A.LOWEST: 1.39}, double | {A.LOWEST: 1.11}]))
    st.cache_data.clear()
    at.run()
    after, same = seen()
    assert not at.exception and same == buttons and "@ 1.36 · lowest odds to take 1.39" in after[0]
    assert "no stored price · lowest odds to take 1.11" in after[1]
    assert [x.replace(" · lowest odds to take 1.39", "").replace(" · lowest odds to take 1.11", "") for x in after] == before
    assert fixtures.calls == []                                                            # nobody was asked for anything


def test_it_hides_blocks_and_sorts_nothing(db_path, monkeypatch):
    rows = [_pick(1, "home", .80, price=1.60), _pick(2, "away", .78, price=1.55), _pick(3, "dc1x", .75)]
    seen = []
    for least in ((np.nan,) * 3, (1.10, 9.99, 1.01), (50.0, 1.02, 7.0)):
        monkeypatch.setattr(A, "pool", lambda *a, least=least, **k: pd.DataFrame([r | {A.LOWEST: x} for r, x in zip(rows, least)]))
        at = _open("accumulator")
        seen.append((_listed(at), [b.disabled for b in at.button if (b.key or "").startswith("acc_")]))
    assert seen[0] == seen[1] == seen[2] and seen[0][0] == ["epl:1:home", "epl:2:away", "epl:3:dc1x"]


# ---------------------------------------------------------------- the Operator's rows, and what is saved
def test_it_reaches_the_operators_rows_and_decides_nothing(seeded):  # noqa: F811
    text = "Show me 4 football selections at any odds"
    before = _run(seeded, text).proposal
    with get_connection(seeded) as con:
        con.execute("UPDATE league_games SET ml_home = 1.36, ml_draw = 5, ml_away = 9 WHERE game_id != '502'")
    after = _run(seeded, text).proposal
    assert before.selected[A.LOWEST].isna().all() and before.selected["key"].tolist() == after.selected["key"].tolist()
    got = after.selected.set_index("key")[A.LOWEST]
    assert (got[[k for k in got.index if k.endswith(":home")]] == 1.39).all() and got.filter(like="epl:502").isna().all()
    pd.testing.assert_frame_equal(before.selected.drop(columns=A.LOWEST), after.selected.drop(columns=A.LOWEST))
    old = _run(seeded, text, pool_fn=lambda d: _pool_fn(seeded)(d).drop(columns=A.LOWEST)).proposal        # a pool from before this column
    assert old.selected["key"].tolist() == after.selected["key"].tolist() and old.selected[A.LOWEST].isna().all()


def test_it_is_not_saved_in_a_slip(db, mem_store):  # noqa: F811
    _prices(db, *PRICES)
    pool = A.pool(2, db_path=db)
    slip = A.save_slip("x", pool[pool["key"].eq(f"{KEY}:home")], now=datetime(2026, 12, 20, tzinfo=UTC))
    assert A.LOWEST not in json.dumps(slip) and A.LOWEST not in json.dumps(A.load_slips())
    mixed, missing = M.build([f"{KEY}:home"], pool)
    assert not missing and A.LOWEST not in mixed
    from nba_edge.booking import workflow as W
    legs, _ = W.legs_from_pool([f"{KEY}:home"], pool)
    assert legs and A.LOWEST not in repr(legs)
