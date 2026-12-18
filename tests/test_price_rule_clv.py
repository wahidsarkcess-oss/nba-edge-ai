"""Price-rule CLV uses the same yardstick as the entry (selection audit, Dec 18 2026).

A price-rule ("ml_value") bet is chosen because its price beats the market's fair chance (median no-vig of 3+
bookmakers). Its CLV used to compare the price with the betting bookmaker's own closing no-vig chance, so a price
that never moved scored about minus that bookmaker's margin. CLV now uses the market's closing fair chance. Only the
CLV of price-rule bets changes: which bets are made, their prices, results and units, and every other source's CLV
stay as they were.
"""

from __future__ import annotations

import pandas as pd
import pytest

from nba_edge import performance as P
from nba_edge.markets import moneyline_rule as ML


def _snap(home, away):
    return {"quotes": {"home": {"decimal_odds": home}, "away": {"decimal_odds": away}}}


def _book(name, dec, close=None):
    return {"bookmaker": name, "decision": _snap(*dec), "decision_observed": "2026-11-18T16:00:00Z",
            "closing": None if close is None else _snap(*close)}


# like the Nov 18 GSW-DAL bet: FanDuel's home price beats the market's fair chance and never moves
BOOKS = [_book("FanDuel (US)", (1.515, 2.62), (1.51, 2.64)),
         _book("Book B", (1.40, 2.95), (1.40, 2.95)),
         _book("Book C", (1.40, 2.95), (1.40, 2.95))]


def _run(monkeypatch, aligned, finals=None, home_win_prob=0.56):
    preds = pd.DataFrame([{"prediction_id": 45, "game_id": "G1", "game_date": "2026-11-18",
                           "created_at": "2026-11-18T16:05:00Z", "model_version": "v004", "home_team": "DAL",
                           "away_team": "GSW", "home_win_prob": home_win_prob,
                           "tipoff_utc": "2026-11-19T01:00:00Z"}])
    monkeypatch.setattr(P, "read_sql", lambda *a, **k: preds)
    monkeypatch.setattr(P, "load_quotes", lambda *a, **k: pd.DataFrame({"sid": [1]}))
    monkeypatch.setattr(P, "load_observations", lambda *a, **k: {})
    monkeypatch.setattr(P, "_aligned", lambda *a, **k: aligned)
    rows = P.ml_value_rows(None, {"G1": (110.0, 100.0)} if finals is None else finals, now=None)
    assert len(rows) == 1
    return rows[0]


def test_precondition_this_is_a_price_rule_bet():
    a = ML.assess({x["bookmaker"]: tuple(x["decision"]["quotes"][s]["decimal_odds"] for s in ("home", "away"))
                   for x in BOOKS})
    assert a["is_value"] and a["side"] == "home" and a["bookmaker"] == "FanDuel (US)"


def test_market_closing_fair_is_the_median_of_three_closing_books():
    nv = sorted(ML.no_vig_home(*c) for c in ((1.51, 2.64), (1.40, 2.95), (1.40, 2.95)))
    assert P.market_closing_fair(BOOKS, "home") == pytest.approx(nv[1])
    assert P.market_closing_fair(BOOKS, "away") == pytest.approx(1 - nv[1])


def test_market_closing_fair_needs_three_closing_books():
    two = [BOOKS[0], BOOKS[1], {**BOOKS[2], "closing": None}]
    assert P.market_closing_fair(two, "home") is None


def test_unmoved_price_no_longer_scores_minus_the_margin(monkeypatch):
    r = _run(monkeypatch, BOOKS)
    old = P.clv(1.515, 1.51, 2.64, True)                    # the bookmaker's own close
    assert old < -0.03
    assert r["closing_fair_prob"] == pytest.approx(P.market_closing_fair(BOOKS, "home"))
    assert r["clv"] == pytest.approx(1.515 * r["closing_fair_prob"] - 1)
    assert r["clv"] > 0                                     # the market's close still rates the price above fair


def test_bet_price_result_and_units_unchanged(monkeypatch):
    r = _run(monkeypatch, BOOKS)
    assert (r["source"], r["selection"], r["bookmaker"], r["decimal_odds"]) == ("ml_value", "home", "FanDuel (US)",
                                                                                1.515)
    assert (r["status"], r["result"], r["units"], r["staked"]) == ("settled", "win", pytest.approx(0.515), 1.0)
    assert r["closing_odds"] == 1.51                         # the bookmaker's own close is still shown
    a = ML.assess({x["bookmaker"]: tuple(x["decision"]["quotes"][s]["decimal_odds"] for s in ("home", "away"))
                   for x in BOOKS})
    assert r["fair_prob"] == a["fair"] and r["expected_value"] == a["value"]


def test_loss_keeps_its_units(monkeypatch):
    r = _run(monkeypatch, BOOKS, finals={"G1": (95.0, 100.0)})
    assert (r["result"], r["units"]) == ("loss", -1.0)
    assert r["clv"] == pytest.approx(1.515 * P.market_closing_fair(BOOKS, "home") - 1)


def test_no_clv_when_fewer_than_three_books_closed(monkeypatch):
    aligned = [BOOKS[0], {**BOOKS[1], "closing": None}, {**BOOKS[2], "closing": None}]
    r = _run(monkeypatch, aligned)
    assert r["closing_odds"] == 1.51 and r["closing_fair_prob"] is None
    assert r["clv"] is None
    assert (r["status"], r["units"]) == ("settled", pytest.approx(0.515))


def test_pending_bet_has_no_clv(monkeypatch):
    r = _run(monkeypatch, BOOKS, finals={})
    assert r["status"] == "pending" and r.get("clv") is None


def test_other_sources_keep_the_same_bookmaker_clv():
    row = {"source": "v2", "game_id": "G1", "market": "moneyline", "selection": "home", "line": None,
           "decimal_odds": 1.515, "other_odds": 2.62, "closing_odds": 1.51, "closing_other_odds": 2.64}
    out = P._finish(row, {"G1": (110.0, 100.0)})
    assert out["clv"] == pytest.approx(P.clv(1.515, 1.51, 2.64, True))
    assert "closing_fair_prob" not in out


def test_ledger_has_the_closing_fair_column():
    assert "closing_fair_prob" in P.LEDGER_COLS
    assert P.LEDGER_COLS[:len(P.LEDGER_COLS) - 1][-1] == "away_pts"   # appended at the end, nothing reordered
