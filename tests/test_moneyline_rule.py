"""The moneyline price rule: a winner bet only when a bookmaker's price beats the market's fair price."""

from datetime import date, timedelta

import pandas as pd
import pytest

from nba_edge import edge_today as et
from nba_edge.cloud import notify
from nba_edge.markets import moneyline_rule as ML
from nba_edge.markets.ingest import ingest
from nba_edge.performance import build_ledger
from tests.test_market_evidence import BOS, LAL, TIP, Book, _final, _fixture, _predict
from tests.test_market_evidence import edb as _edb_fixture

edb = _edb_fixture
CREATED = TIP - timedelta(hours=3)


def _nv(h, a):
    return (1 / h) / (1 / h + 1 / a)


# ---------------------------------------------------------------- pure rule

def test_fair_needs_three_books_or_pinnacle():
    two = {"A": (1.80, 2.10), "B": (1.85, 2.05)}
    assert ML.fair_home(two)["fair_home"] is None
    three = {**two, "C": (1.90, 2.00)}
    f = ML.fair_home(three)
    assert f["fair_home"] == pytest.approx(sorted(_nv(*o) for o in three.values())[1])
    assert f["fair_source"] == "3 bookmakers"
    p = ML.fair_home(two, pinnacle=(1.95, 1.95))
    assert p == {"fair_home": pytest.approx(0.5), "fair_source": "Pinnacle"}


def test_assess_finds_the_price_above_fair():
    # market about 50/50; book D offers the away side at 2.15 -> 7.5% above fair
    books = {"A": (1.90, 1.90), "B": (1.91, 1.91), "C": (1.92, 1.92), "D": (1.75, 2.15)}
    a = ML.assess(books)
    assert a["side"] == "away" and a["bookmaker"] == "D" and a["odds"] == 2.15
    assert a["value"] == pytest.approx(2.15 * a["fair"] - 1) and a["is_value"]


def test_no_value_when_every_price_carries_the_margin():
    a = ML.assess({"A": (1.90, 1.90), "B": (1.91, 1.91), "C": (1.92, 1.92)})
    assert a is not None and not a["is_value"] and a["value"] < 0


def test_too_far_above_fair_is_treated_as_stale(monkeypatch):
    books = {"A": (1.90, 1.90), "B": (1.91, 1.91), "C": (1.92, 1.92), "D": (1.40, 3.00)}
    assert not ML.assess(books)["is_value"]                       # 50% x 3.00 = +50%: a stale quote
    monkeypatch.setenv("NBA_EDGE_ML_MAX_VALUE", "0")             # 0 = no cap
    assert ML.assess(books)["is_value"]


def test_threshold_setting(monkeypatch):
    books = {"A": (1.90, 1.90), "B": (1.91, 1.91), "C": (1.92, 1.92), "D": (1.95, 1.95)}
    assert not ML.assess(books)["is_value"]                      # fair 50% x 1.95 = -2.5%
    monkeypatch.setenv("NBA_EDGE_ML_MIN_VALUE", "0.0")
    books["D"] = (2.00, 1.85)
    assert ML.assess(books)["is_value"]                          # 0.5 x 2.00 = 0%, threshold 0


def test_pinnacle_is_not_a_bettable_price():
    a = ML.assess({"pinnacle": (2.20, 1.70), "A": (1.90, 1.90)}, pinnacle=(1.95, 1.95))
    assert a["bookmaker"] == "A"


# ---------------------------------------------------------------- ledger and the app

def _game(db, gid, p, books, home_won=True):
    _fixture(db, gid, BOS, LAL)
    for i, (book, h, a) in enumerate(books):
        ingest(Book(gid, BOS, LAL, CREATED - timedelta(minutes=30 - i), h, a, book), db)
    pid = _predict(db, gid, BOS, LAL, CREATED, p)
    _final(db, gid, BOS, LAL, 110 if home_won else 100, 100 if home_won else 110)
    return pid


def test_ledger_tracks_rule_bets_apart_from_the_lean(edb):
    # model likes BOS (65%) but the value is LAL at 2.15 with book D; LAL wins
    pid = _game(edb, "0022500601", 0.65, [("A", "1.90", "1.90"), ("B", "1.91", "1.91"), ("C", "1.92", "1.92"),
                                          ("D", "1.75", "2.15")], home_won=False)
    _game(edb, "0022500602", 0.70, [("A", "1.90", "1.90"), ("B", "1.91", "1.91"), ("C", "1.92", "1.92")])
    lg = build_ledger(edb, now=TIP + timedelta(days=1))
    v = lg[lg["source"] == "ml_value"]
    assert len(v) == 1                                            # the second game has no value price: no bet
    r = v.iloc[0]
    assert r["prediction_ref"] == f"V{pid}" and r["selection"] == "away" and r["bookmaker"] == "D"
    assert r["decimal_odds"] == 2.15 and r["result"] == "win" and r["units"] == pytest.approx(1.15)
    assert r["model_prob"] == pytest.approx(0.35) and r["tier"] == "VALUE PRICE"
    legacy = lg[(lg["source"] == "legacy") & (lg["market"] == "moneyline")]
    assert len(legacy) == 2                                      # the leans stay in the ledger
    assert set(build_ledger(edb, now=TIP + timedelta(days=1), sources=("legacy", "v2"))["source"]) == {"legacy"}


def test_staked_rows_leave_out_legacy_moneyline():
    lg = pd.DataFrame([
        {"source": "legacy", "tier": "LEGACY (every game)", "market": "moneyline", "active_for_market": True},
        {"source": "legacy", "tier": "LEGACY (every game)", "market": "spread", "active_for_market": True},
        {"source": "ml_value", "tier": "VALUE PRICE", "market": "moneyline", "active_for_market": True},
        {"source": "v2", "tier": "LOW", "market": "total", "active_for_market": True}])
    rows = et.staked_rows(lg)
    assert list(zip(rows["source"], rows["market"])) == [("legacy", "spread"), ("ml_value", "moneyline")]


def test_message_marks_value_only_by_price(edb, monkeypatch):
    monkeypatch.delenv("NBA_EDGE_NTFY_MIN_EDGE_PP", raising=False)
    _fixture(edb, "0022500603", BOS, LAL)
    for i, (book, h, a) in enumerate([("A", "1.90", "1.90"), ("B", "1.91", "1.91"), ("C", "1.92", "1.92"),
                                      ("D", "1.75", "2.15")]):
        ingest(Book("0022500603", BOS, LAL, CREATED - timedelta(minutes=10 - i), h, a, book), edb)
    pid = _predict(edb, "0022500603", BOS, LAL, CREATED, 0.65)
    e = notify.moneyline_edges(notify.read_sql("SELECT * FROM predictions", path=edb), edb)[pid]
    assert e["team"] == "BOS" and e["edge_pp"] > 10                # model's lean: BOS, a big disagreement
    assert e["is_value"] and e["value_team"] == "LAL" and e["value_book"] == "D" and e["value_odds"] == 2.15
    since = (CREATED - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    _, body = notify.predictions_message(since, edb)
    assert "🔥 Value price: Los Angeles Lakers to win at 2.15 (D)" in body
    assert "🔥 Value: " not in body and "(lean, not a bet)" in body


def test_todays_moneyline_value(edb):
    _fixture(edb, "0022500604", BOS, LAL)
    for i, (book, h, a) in enumerate([("A", "1.90", "1.90"), ("B", "1.91", "1.91"), ("C", "1.92", "1.92"),
                                      ("D", "1.75", "2.15")]):
        ingest(Book("0022500604", BOS, LAL, CREATED - timedelta(minutes=10 - i), h, a, book), edb)
    _predict(edb, "0022500604", BOS, LAL, CREATED, 0.65)
    day = date.fromisoformat((TIP - timedelta(hours=5)).strftime("%Y-%m-%d"))
    t = et.todays_moneyline_value(day, edb)
    assert len(t) == 1 and t.iloc[0]["team"] == "Los Angeles Lakers" and t.iloc[0]["odds"] == 2.15
    assert t.iloc[0]["model_chance"] == pytest.approx(0.35)
    assert et.todays_moneyline_value(day + timedelta(days=3), edb).empty


def test_spotlight_features_a_value_price_not_the_biggest_disagreement(edb):
    from nba_edge.ui import spotlight
    _fixture(edb, "0022500605", BOS, LAL)
    for i, (book, h, a) in enumerate([("A", "1.90", "1.90"), ("B", "1.91", "1.91"), ("C", "1.92", "1.92"),
                                      ("D", "1.75", "2.15")]):
        ingest(Book("0022500605", BOS, LAL, CREATED - timedelta(minutes=10 - i), h, a, book), edb)
    _predict(edb, "0022500605", BOS, LAL, CREATED, 0.65)
    d = spotlight.build(edb, now=CREATED)
    top = d["picks"][0]
    assert top["spotlight"] == "Value price" and top["value_team"] == "LAL" and top["value_odds"] == 2.15
    assert "Value: Lakers @ 2.15" in spotlight.html_for(d)
