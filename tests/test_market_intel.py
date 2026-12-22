"""Part 4 market intelligence layer: fair odds, settlement-correct EV, quality gates, history and the backtest
(synthetic data only)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.market_intel import backtest, board, calibration, catalog, fair, history
from nba_edge.market_intel.distributions import discrete_normal, football_grid, grid_stats
from nba_edge.market_intel.evaluate import assess, conditional_win, model_shares, uncertainty_width
from nba_edge.market_intel.settlement import Shares, binary_shares, dnb_shares, settle, spread_shares, total_shares

OK = {"status": "ok", "n": 500, "ece": 0.02, "beats_market": True}


# ---------------------------------------------------------------- fair odds

def test_raw_and_fair_probability():
    raw = [fair.implied(1.9), fair.implied(1.9)]
    assert raw[0] == pytest.approx(0.5263, abs=1e-4)
    assert fair.overround([1.9, 1.9]) == pytest.approx(1.0526, abs=1e-4)
    for method in ("proportional", "power", "additive"):
        p = fair.fair_probabilities([1.9, 1.9], method)
        assert sum(p) == pytest.approx(1) and p[0] == pytest.approx(0.5)
    p = fair.fair_probabilities([2.5, 3.3, 3.0])
    assert sum(p) == pytest.approx(1) and p[0] > p[2] > p[1]
    assert fair.fair_odds(0.5) == 2.0 and fair.fair_odds(None) is None


def test_market_fair_needs_the_full_market():
    part = fair.market_fair({"home": 2.5, "away": 3.0}, ("home", "draw", "away"))
    assert part["complete"] is False and part["fair"] is None and part["missing"] == ["draw"]
    assert part["raw"]["home"] == pytest.approx(0.4)          # raw implied is still shown
    full = fair.market_fair({"home": 2.5, "draw": 3.3, "away": 3.0}, ("home", "draw", "away"))
    assert full["complete"] and sum(full["fair"].values()) == pytest.approx(1)


# ---------------------------------------------------------------- settlement

@pytest.mark.parametrize("market,sel,line,h,a,result,profit", [
    ("moneyline", "home", None, 101, 99, "won", 1.0),
    ("h2h3", "draw", None, 1, 1, "won", 1.0),
    ("double_chance", "1X", None, 1, 1, "won", 1.0),
    ("double_chance", "12", None, 1, 1, "lost", -1.0),
    ("dnb", "home", None, 2, 2, "push", 0.0),
    ("spread", "home", -3.0, 103, 100, "push", 0.0),
    ("spread", "home", -2.5, 103, 100, "won", 1.0),
    ("asian_handicap", "home", -0.25, 1, 1, "half lost", -0.5),
    ("asian_handicap", "home", -0.75, 2, 1, "half won", 0.5),
    ("goals_total", "over", 2.25, 1, 1, "half lost", -0.5),
    ("goals_total", "under", 2.0, 1, 1, "push", 0.0),
    ("team_total_home", "over", 110.5, 111, 90, "won", 1.0),
    ("btts", "yes", None, 1, 0, "lost", -1.0),
])
def test_settlement_rules(market, sel, line, h, a, result, profit):
    s = settle(market, sel, line, 2.0, h, a)
    assert s["result"] == result and s["profit"] == pytest.approx(profit)


def test_two_way_moneyline_cannot_tie():
    with pytest.raises(ValueError):
        settle("moneyline", "home", None, 2.0, 100, 100)


def test_ev_and_fair_odds_use_pushes():
    sh = Shares(0.45, 0.10, 0.45)
    assert sh.ev(2.0) == pytest.approx(0.0)
    assert sh.fair_odds() == pytest.approx(2.0)                 # (1 - push) / win
    assert binary_shares(0.55).ev(2.0) == pytest.approx(0.10)
    d = dnb_shares(0.4, 0.3, 0.3, "home")
    assert d.push == pytest.approx(0.3) and d.fair_odds() == pytest.approx(0.7 / 0.4)


def test_spread_and_total_shares_from_a_distribution():
    v, p = discrete_normal(-5.0, 12.0, exclude_zero=True)
    assert p[v == 0].sum() == 0 and p.sum() == pytest.approx(1)
    home = spread_shares(v, p, "home", 4.5)                    # home +4.5 when expected to lose by 5
    away = spread_shares(v, p, "away", -4.5)
    assert home.win + away.win == pytest.approx(1) and home.push == 0
    whole = spread_shares(v, p, "home", 5.0)
    assert whole.push > 0
    tv, tp = discrete_normal(220.0, 18.0)
    over, under = total_shares(tv, tp, "over", 220.5), total_shares(tv, tp, "under", 220.5)
    assert over.win == pytest.approx(under.lose) and over.win == pytest.approx(0.5, abs=0.03)


def test_football_grid_matches_the_stored_1x2():
    g = football_grid(1.6, 1.1, 0.48, 0.27, 0.25)
    s = grid_stats(g)
    assert (s["home"], s["draw"], s["away"]) == pytest.approx((0.48, 0.27, 0.25), abs=1e-6)
    assert 0 < s["btts_yes"] < 1
    m = {"stats": s}
    dc = model_shares("football", "double_chance", "1X", None, m)
    assert dc.win == pytest.approx(0.75, abs=1e-6)
    assert conditional_win(model_shares("football", "dnb", "home", None, m)) == pytest.approx(0.48 / 0.73, abs=1e-6)


# ---------------------------------------------------------------- quality gates

def _assess(**kw):
    base = {"odds": 2.1, "model": binary_shares(0.55), "market_prob": 0.50, "calibration": OK,
            "odds_age_minutes": 10, "mapping_ok": True}
    return assess(**(base | kw))


def test_value_when_every_check_passes():
    a = _assess()
    assert a["status"] == "value" and a["edge_pp"] == pytest.approx(5.0)
    assert a["ev"] == pytest.approx(0.55 * 2.1 - 1) and a["raw_implied"] == pytest.approx(1 / 2.1)
    assert a["ev_cautious"] < a["ev"] and a["model_fair_odds"] == pytest.approx(1 / 0.55)


@pytest.mark.parametrize("kw,reason", [
    ({"odds": None}, "no_price"),
    ({"odds_age_minutes": 500}, "stale"),
    ({"mapping_ok": False}, "mapping"),
    ({"model": None}, "no_model"),
    ({"calibration": {"status": "poor", "ece": 0.12}}, "calibration"),
    ({"calibration": {"status": "unknown", "n": 10, "ece": None}}, "calibration"),
    ({"calibration": OK | {"beats_market": False}}, "market"),
    ({"odds": 2.4, "market_prob": 0.50}, "implausible"),
])
def test_never_value_when_a_check_fails(kw, reason):
    a = _assess(**kw)
    assert a["status"] == "blocked" and reason in a["reasons"] and a["reason_text"]


def test_market_check_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("NBA_EDGE_MI_REQUIRE_MARKET_EVIDENCE", "0")
    assert _assess(calibration=OK | {"beats_market": False})["status"] == "value"


def test_edge_inside_uncertainty_is_not_value():
    a = _assess(odds=1.86, model=binary_shares(0.55), calibration=OK | {"ece": 0.04})
    assert a["ev"] > 0 and a["status"] == "edge within noise" and "uncertainty" in a["reasons"]
    assert _assess(odds=1.7)["status"] == "no edge"
    assert uncertainty_width({"ece": 0.01}, 0.10) == pytest.approx(0.05)


def test_calibration_status_and_market_comparison():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, 400)
    y = (rng.uniform(size=400) < p).astype(float)
    good = calibration.status_of(p, y, q=np.full(400, 0.5))
    assert good["status"] == "ok" and good["beats_market"] is True
    bad = calibration.status_of(np.clip(p + 0.2, 0, 1), y)
    assert bad["status"] == "poor"
    few = calibration.status_of(p[:20], y[:20])
    assert few["status"] == "unknown"
    assert calibration.for_market({("football", "h2h3"): good}, "football", "dnb") is good


def test_catalog_says_which_markets_have_free_prices():
    rows = {(r["sport"], r["market"]): r for r in catalog.availability()}
    assert any(r["free_price"] == "no" for r in rows.values())
    free = [r for r in rows.values() if r["free_price"] == "yes"]
    assert {r["sport"] for r in free} == {"NBA", "Football"}


# ---------------------------------------------------------------- football odds history

def _soccer_row(gid="g1", ml=(2.1, 3.4, 3.6), status="scheduled"):
    return {"game_id": gid, "status": status, "odds_provider": "DraftKings", "ml_home": ml[0], "ml_draw": ml[1],
            "ml_away": ml[2], "total_line": 2.5, "total_over": 1.9, "total_under": 1.95, "open_ml_home": 2.2,
            "open_ml_draw": 3.3, "open_ml_away": 3.5, "open_total_line": 2.5, "open_total_over": 1.92,
            "open_total_under": 1.92}


def test_odds_history_records_open_once_and_changes_only(db_path):
    from nba_edge.leagues import LEAGUES
    lg = next(k for k, v in LEAGUES.items() if v.get("three_way"))
    t = datetime(2026, 12, 1, tzinfo=UTC)
    assert history.record(lg, [_soccer_row()], db_path, t) == 2
    assert history.record(lg, [_soccer_row()], db_path, t.replace(hour=2)) == 0          # unchanged
    assert history.record(lg, [_soccer_row(ml=(2.0, 3.4, 3.8))], db_path, t.replace(hour=4)) == 1
    assert history.record(lg, [_soccer_row(status="final")], db_path, t.replace(hour=9)) == 0
    h = history.load(db_path, lg, "g1")
    assert list(h["kind"]) == ["open", "current", "current"] and h.iloc[0]["ml_home"] == 2.2
    assert history.record("ncaab", [_soccer_row()], db_path, t) == 0                      # soccer only


def test_odds_history_switch(db_path, monkeypatch):
    from nba_edge.leagues import LEAGUES
    lg = next(k for k, v in LEAGUES.items() if v.get("three_way"))
    monkeypatch.setenv("NBA_EDGE_FOOTBALL_ODDS_HISTORY", "0")
    assert history.record(lg, [_soccer_row()], db_path) == 0


def test_espn_soccer_opening_prices_are_parsed():
    from nba_edge.leagues import LEAGUES, espn
    lg = next(k for k, v in LEAGUES.items() if v.get("three_way"))
    comp = {"status": {"type": {"name": "STATUS_SCHEDULED"}},
            "competitors": [{"homeAway": "home", "team": {"id": "1", "abbreviation": "H"}},
                            {"homeAway": "away", "team": {"id": "2", "abbreviation": "A"}}],
            "odds": [{"provider": {"name": "DraftKings"}, "overUnder": 2.5,
                      "moneyline": {"home": {"open": {"odds": "+120"}, "close": {"odds": "+110"}},
                                    "away": {"open": {"odds": "+250"}, "close": {"odds": "+260"}},
                                    "draw": {"open": {"odds": "+230"}, "close": {"odds": "+240"}}},
                      "total": {"over": {"open": {"line": "o2.5", "odds": "-110"}, "close": {"odds": "-120"}},
                                "under": {"open": {"line": "u2.5", "odds": "-110"}, "close": {"odds": "+100"}}}}]}
    r = espn.parse_event(lg, {"id": "9", "date": "2026-12-01T18:00Z", "competitions": [comp]})
    assert r["ml_home"] == pytest.approx(2.1) and r["open_ml_home"] == pytest.approx(2.2)
    assert r["open_ml_draw"] == pytest.approx(3.3) and r["open_total_line"] == 2.5


def test_feed_opening_reads_espn_payloads(db_path):
    from nba_edge.markets.movement import _espn_opening
    payload = {"moneyline": {"home": {"open": {"odds": "-212"}}, "away": {"open": {"odds": "+177"}}},
               "pointSpread": {"home": {"open": {"line": "-5.5", "odds": "-110"}}},
               "total": {"over": {"open": {"line": "o218.5", "odds": "-106"}}}}
    o = _espn_opening(json.loads(json.dumps(payload)))
    assert o[("moneyline", "away")] == (2.77, None)
    assert o[("spread", "home")][1] == -5.5 and o[("total", "over")][1] == 218.5


# ---------------------------------------------------------------- backtest and board on an empty database

def test_backtest_and_board_on_an_empty_database(db_path):
    r = backtest.run(db_path, now=datetime(2026, 12, 1, tzinfo=UTC))
    assert r["coverage"]["nba_settled_games"] == 0 and r["coverage"]["football_settled_games"] == 0
    assert all(s["bets"] == 0 for s in r["strategies"])
    b = board.build(db_path, now=datetime(2026, 12, 1, tzinfo=UTC))
    assert b["nba_games"] == 0 and b["rows"].empty


def test_backtest_strategy_selection_and_summary():
    import pandas as pd
    rows = pd.DataFrame([
        {"sport": "nba", "game_id": "1", "market": "moneyline", "selection": "home", "odds": 2.1, "ev": 0.05,
         "ev_cautious": 0.02, "status": "value", "reasons": [], "market_prob_source": "Pinnacle",
         "ev_vs_market": 0.04, "profit": 1.1, "result": "won", "clv_price": 0.02, "sharp_clv": None,
         "strategy_source": None},
        {"sport": "nba", "game_id": "1", "market": "moneyline", "selection": "home", "odds": 2.0, "ev": 0.04,
         "ev_cautious": 0.01, "status": "value", "reasons": [], "market_prob_source": "Pinnacle",
         "ev_vs_market": 0.03, "profit": 1.0, "result": "won", "clv_price": None, "sharp_clv": None,
         "strategy_source": None},
        {"sport": "nba", "game_id": "2", "market": "spread", "selection": "away", "odds": 1.9, "ev": 0.02,
         "ev_cautious": -0.01, "status": "blocked", "reasons": ["calibration"], "market_prob_source": "one book",
         "ev_vs_market": 0.01, "profit": -1.0, "result": "lost", "clv_price": -0.01, "sharp_clv": None,
         "strategy_source": None},
    ])
    gated = backtest.select(rows, "model_value_gated")
    assert len(gated) == 1 and gated.iloc[0]["odds"] == 2.1                  # one bet per game and market
    assert len(backtest.select(rows, "model_ev_raw")) == 2
    assert len(backtest.select(rows, "beats_market_price")) == 1           # independent market only
    s = backtest.summarize(backtest.select(rows, "model_ev_raw"))
    assert s["bets"] == 2 and s["won"] == 1 and s["lost"] == 1 and s["units"] == pytest.approx(0.1)
    assert s["clv_n"] == 2 and s["roi_lo"] <= s["roi"] <= s["roi_hi"]


def test_nothing_else_reads_the_value_labels():
    """The research labels must not feed alerts, picks, the ledger or accumulator legs."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    users = [p for p in (root / "nba_edge").rglob("*.py")
             if "market_intel" not in p.parts and "market_intel" in p.read_text(encoding="utf-8")]
    part5 = {"acc_quality.py", "acc_eval.py", "market_eval.py"}           # read-only evaluation (upgrade part 5)
    maths = {"best_markets.py", "price_check.py"}      # Best Markets, Price Check: score distributions only, never the labels
    display = {"terminal_view.py"}                     # the prediction terminal only shows them (upgrade part 6)
    assert {p.name for p in users} <= {"daily.py", *part5, *maths, *display}      # plus the football odds history hook
    for p in users:
        if p.name in part5 | maths:                                       # probability maths and results only
            src = p.read_text(encoding="utf-8")
            assert not any(w in src for w in ("board", "backtest", "assess(", "ev_cautious")), p.name
    txt = (root / "nba_edge/leagues/daily.py").read_text(encoding="utf-8")
    assert "market_intel import history" in txt and "market_intel import board" not in txt
