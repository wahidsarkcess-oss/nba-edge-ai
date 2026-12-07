"""CLV and bankroll simulation on synthetic games in a temporary database."""

from datetime import timedelta

import pandas as pd
import pytest

from nba_edge.markets import bankroll as B
from nba_edge.markets import evidence as E
from nba_edge.markets.ingest import ingest
from tests.test_market_evidence import (
    BOS,
    LAL,
    MIA,
    NYK,
    TIP,
    Book,
    _eligible_game,
    _fixture,
    _predict,
)
from tests.test_market_evidence import edb as _edb_fixture

edb = _edb_fixture  # reuse the evidence tests' database fixture


def test_lean_bet_clv_and_flat_profit(edb):
    # decision 1.80 / 2.10 -> closing 1.70 / 2.25: home shortened, so a home bet beat the close
    _eligible_game(edb, p=0.6, home_won=True)
    r = B.run(edb)
    bets, s = r["bets"], r["summary"]
    assert len(bets) == 1
    b = bets.iloc[0]
    assert b["side"] == "home" and b["decision_odds"] == pytest.approx(1.80)
    assert b["clv_price_pct"] == pytest.approx((1.80 / 1.70 - 1) * 100)
    nv_dec = (1 / 1.80) / (1 / 1.80 + 1 / 2.10)
    nv_clo = (1 / 1.70) / (1 / 1.70 + 1 / 2.25)
    assert b["clv_no_vig_pp"] == pytest.approx((nv_clo - nv_dec) * 100)
    assert bool(b["beat_close"]) is True
    assert s["wins"] == 1 and s["profit"] == pytest.approx(0.80) and s["roi_pct"] == pytest.approx(80.0)
    assert s["final_bankroll"] == pytest.approx(100.80)


def test_losing_bet_and_drawdown(edb):
    _eligible_game(edb, p=0.6, home_won=False)
    s = B.run(edb)["summary"]
    assert s["losses"] == 1 and s["profit"] == pytest.approx(-1.0) and s["roi_pct"] == pytest.approx(-100.0)
    assert s["max_drawdown"] == pytest.approx(1.0) and s["max_drawdown_pct"] == pytest.approx(1.0)


def test_value_strategy_respects_min_ev(edb):
    # model 0.6 at 1.80: EV 0.08 on home; away 0.4 at 2.10: EV -0.16
    _eligible_game(edb, p=0.6, home_won=True)
    ev = E.build_evidence(edb)
    assert B.select_bets(ev, "value", min_ev=0.05)["side"].tolist() == ["home"]
    assert B.select_bets(ev, "value", min_ev=0.10).empty
    # an underdog with positive EV is taken by "value" but not by "lean"
    ev2 = E.build_evidence(edb)
    ev2["predictions"].loc[:, "home_win_prob"] = 0.52  # away EV = 0.48 * 2.10 - 1 = 0.008
    v = B.select_bets(ev2, "value", min_ev=0.0)
    assert v["side"].tolist() == ["away"]
    assert B.select_bets(ev2, "lean")["side"].tolist() == ["home"]


def test_best_price_across_bookmakers(edb):
    gid = "0022500009"
    _fixture(edb, gid, NYK, MIA)
    created = TIP - timedelta(hours=3)
    for book, home in (("Book A", "1.80"), ("Book B", "1.90")):
        ingest(Book(gid, NYK, MIA, created - timedelta(minutes=30), home, "2.00", book), edb)
        ingest(Book(gid, NYK, MIA, TIP - timedelta(minutes=20), "1.75", "2.10", book), edb)
    _predict(edb, gid, NYK, MIA, created, 0.6)
    ev = E.build_evidence(edb)
    assert B.select_bets(ev)["bookmaker"].tolist() == ["Book B"]
    assert B.select_bets(ev, bookmaker="Book A")["decision_odds"].tolist() == [pytest.approx(1.80)]


def test_one_bet_per_game_earliest_prediction(edb):
    _eligible_game(edb, p=0.6, home_won=True, version="v1")
    created = TIP - timedelta(hours=2, minutes=50)
    _predict(edb, "0022500001", BOS, LAL, created, 0.3, "v2")
    bets = B.select_bets(E.build_evidence(edb))
    assert len(bets) == 1 and bets.iloc[0]["model_version"] == "v1"
    assert B.select_bets(E.build_evidence(edb), model_version="v2")["side"].tolist() == ["away"]


def test_unsettled_game_is_bet_but_not_simulated(edb):
    gid = "0022500002"
    _fixture(edb, gid, BOS, LAL)
    created = TIP - timedelta(hours=3)
    ingest(Book(gid, BOS, LAL, created - timedelta(minutes=30)), edb)
    ingest(Book(gid, BOS, LAL, TIP - timedelta(minutes=20), "1.70", "2.25"), edb)
    _predict(edb, gid, BOS, LAL, created, 0.6)
    r = B.run(edb)
    assert r["summary"]["bets"] == 1 and r["summary"]["settled"] == 0
    assert r["summary"]["clv_bets"] == 1  # CLV is known once the game has started


def test_kelly_staking():
    assert B.kelly_fraction(0.6, 2.0) == pytest.approx(0.2)
    assert B.kelly_fraction(0.4, 2.0) == 0.0
    bets = pd.DataFrame([
        {"prediction_id": 1, "game_date": "2026-01-01", "tipoff_utc": "a", "model_prob": 0.6, "decision_odds": 2.0,
         "won": 1, "settled": True},
        {"prediction_id": 2, "game_date": "2026-01-01", "tipoff_utc": "b", "model_prob": 0.6, "decision_odds": 2.0,
         "won": 0, "settled": True},
        {"prediction_id": 3, "game_date": "2026-01-02", "tipoff_utc": "a", "model_prob": 0.4, "decision_odds": 2.0,
         "won": 1, "settled": True},
    ])
    sim = B.simulate(bets, "kelly", 100, kelly_mult=0.5, max_stake_pct=50)
    # same-day bets both sized from the day's opening bankroll: 100 * 0.5 * 0.2 = 10
    assert sim["stake"].tolist()[:2] == [pytest.approx(10), pytest.approx(10)]
    assert sim["bankroll"].tolist()[1] == pytest.approx(100)
    assert sim["stake"].iloc[2] == 0  # no edge -> no stake
    s = B.summarize(bets.assign(clv_price_pct=None, clv_no_vig_pp=None, beat_close=None), sim)
    assert s["placed"] == 2 and s["roi_pct"] == pytest.approx(0.0)
    capped = B.simulate(bets, "kelly", 100, kelly_mult=1.0, max_stake_pct=5)
    assert capped["stake"].iloc[0] == pytest.approx(5)


def test_empty_database(edb):
    r = B.run(edb)
    assert r["bets"].empty and r["simulation"].empty and r["summary"]["bets"] == 0


def test_page_shows_matching_metrics(edb):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    _eligible_game(edb, p=0.6, home_won=True)
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app_pages" / "roi_clv.py"), default_timeout=60).run()
    assert not at.exception
    m = {x.label: x.value for x in at.metric}
    assert m["Record"] == "1-0" and m["Profit (units)"] == "+0.80" and m["ROI"] == "+80.0%"
    assert m["Beat the close"] == "100%"
    assert m["Top-edge record"] == "1-0" and m["Top-edge units"] == "+0.80" and m["Top-edge beat close"] == "1 / 1"
    assert any("experiment" in c.value for c in at.caption)               # labelled, never a recommendation
    assert not any(b.label.lower().startswith(("bet", "place")) for b in at.button)


def test_results_message_includes_running_record(edb):
    from datetime import date

    from nba_edge.cloud.notify import results_message
    _eligible_game(edb, p=0.6, home_won=True)
    _, body = results_message(edb, today=date(2026, 1, 10))
    assert "ROI +80.0%" in body and "beat the closing price 1 of 1 times" in body


# ------------------------------------------------------------------ morning briefing (one message each morning)

def test_morning_briefing_yesterday_and_today(edb, monkeypatch):
    from datetime import UTC, datetime

    from nba_edge.cloud import notify
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "none")
    _eligible_game(edb, p=0.6, home_won=True)                                   # LAL @ BOS, Fri Jan 9, BOS won
    later = TIP + timedelta(days=1, minutes=30)                                 # Sat Jan 10, 7:30 PM ET
    _fixture(edb, "0022500701", NYK, MIA, tip=later)
    _predict(edb, "0022500701", NYK, MIA, TIP, 0.70, tip=later)
    _predict(edb, "0022500701", NYK, MIA, TIP + timedelta(hours=1), 0.40, "v_newer", tip=later)  # later: not the record
    tomorrow = TIP + timedelta(days=2)
    _fixture(edb, "0022500702", BOS, LAL, tip=tomorrow)
    _predict(edb, "0022500702", BOS, LAL, TIP, 0.90, tip=tomorrow)               # Sunday: not today
    now = datetime(2026, 1, 10, 13, 7, tzinfo=UTC)                              # 8:07 AM ET report
    title, body = notify.morning_message(edb, now=now)
    assert title == "Morning briefing · Sat Jan 10: NBA 1 of 1 right yesterday"
    assert "**Yesterday (Fri Jan 9)**" in body and "🏀 **NBA: 1 of 1 picks right**  \n✅ LAL" in body
    assert "picked BOS" in body and "📈 **Moneyline so far**" in body and "ROI +80.0%" in body
    assert "**Today's most likely pick**" in body
    assert "1. 🏀 **New York Knicks to win** · 70% likely  \nMIA @ NYK · 7:30 PM ET" in body   # earliest = record
    assert "90%" not in body and "Boston Celtics to win" not in body          # tomorrow's game is not today's
    assert body.index("**Yesterday") < body.index("**Today's") and "not betting advice" in body
    # nothing settled and nothing upcoming: no message
    assert notify.morning_message(edb, now=datetime(2026, 3, 1, 13, 0, tzinfo=UTC)) is None


def test_morning_briefing_switch_and_report_job(edb, monkeypatch):
    from nba_edge import scheduler_job
    from nba_edge.cloud import job as cloud_job
    from nba_edge.cloud import notify, storage
    for v, on in (("", True), ("off", False), ("OFF", False), ("0", False), ("on", True)):
        monkeypatch.setenv("NBA_EDGE_NTFY_BRIEFING", v)
        assert notify.briefing_enabled() is on
    sent = []
    monkeypatch.setenv("NBA_EDGE_NTFY_TOPIC", "t")
    monkeypatch.setattr(notify, "send", lambda title, msg, **k: sent.append((title, k.get("page"))) or True)
    monkeypatch.setattr(notify, "morning_message", lambda *a, **k: ("briefing", "b"))
    monkeypatch.setattr(notify, "results_message", lambda *a, **k: ("results", "r"))
    monkeypatch.setattr(notify, "weekly_message", lambda *a, **k: None)
    monkeypatch.setattr(storage, "pull", lambda *a, **k: {})
    monkeypatch.setattr(storage, "push", lambda *a, **k: {})
    monkeypatch.setattr(scheduler_job, "main", lambda argv: 0)
    monkeypatch.setenv("NBA_EDGE_NTFY_BRIEFING", "")
    cloud_job.main(["report"])
    assert ("briefing", "performance_record") in sent and not any(t == "results" for t, _ in sent)
    sent.clear()
    monkeypatch.setenv("NBA_EDGE_NTFY_BRIEFING", "off")
    cloud_job.main(["report"])
    assert ("results", "performance_record") in sent and not any(t == "briefing" for t, _ in sent)


# ------------------------------------------------------------------ top-edge tracker (experiment, personal only)

def test_top_edge_is_one_pick_per_day_by_rule(edb, monkeypatch):
    from nba_edge.markets import edge_tracker as T
    monkeypatch.delenv("NBA_EDGE_TOP_EDGE_PP", raising=False)
    _eligible_game(edb, "0022500801", p=0.60, home_won=True)               # edge ~ +6.2 pts, won
    _eligible_game(edb, "0022500802", p=0.70, home_won=False)              # edge ~ +16.2 pts, lost
    nv = (1 / 1.80) / (1 / 1.80 + 1 / 2.10)
    top = T.top_edges(db_path=edb)
    assert len(top) == 1 and top.iloc[0]["game_id"] == "0022500802"         # the day's largest edge only
    assert top.iloc[0]["edge_pp"] == pytest.approx((0.70 - nv) * 100)
    assert top.iloc[0]["profit"] == pytest.approx(-1.0)
    s = T.summary(top)
    assert (s["settled"], s["wins"], s["losses"], s["units"]) == (1, 0, 1, pytest.approx(-1.0))
    assert s["beat_close"] == 1 and s["clv_n"] == 1 and s["promoted"] is False   # 1 day is far from 100
    assert T.top_edges(db_path=edb, min_edge=20).empty                       # no pick reaches the bar: no top edge
    monkeypatch.setenv("NBA_EDGE_TOP_EDGE_PP", "abc")
    assert T.min_edge_pp() == 3.0


def test_top_edge_phone_line_and_picks_message(edb, monkeypatch):
    from nba_edge.cloud import notify
    from nba_edge.markets import edge_tracker as T
    monkeypatch.delenv("NBA_EDGE_TOP_EDGE_PP", raising=False)
    monkeypatch.delenv("NBA_EDGE_NTFY_MIN_EDGE_PP", raising=False)
    _eligible_game(edb, "0022500803", p=0.60, home_won=True)
    day = T.top_edges(db_path=edb).iloc[0]["game_date"]
    line = T.phone_line(day, edb)
    assert line.startswith("_🧪 Top edge today (tracked experiment, not a recommendation): **BOS** +6.2 pts at 1.80")
    assert "top-edge picks so far 1-0, +0.80 units" in line
    assert T.phone_line("2030-01-01", edb) is None
    _, body = notify.predictions_message("2000-01-01T00:00:00+00:00", edb)
    assert line in body and body.index(line) < body.index("Informational only")
