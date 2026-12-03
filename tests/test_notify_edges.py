"""Moneyline edge in the predictions notification and the NBA_EDGE_NTFY_MIN_EDGE_PP filter."""

from datetime import timedelta

import pytest

from nba_edge.cloud import notify
from nba_edge.markets.ingest import ingest
from tests.test_market_evidence import BOS, LAL, MIA, NYK, TIP, Book, _fixture, _predict
from tests.test_market_evidence import edb as _edb_fixture

edb = _edb_fixture

CREATED = TIP - timedelta(hours=3)
SINCE = (CREATED - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _game(db, gid, home, away, p, books):
    _fixture(db, gid, home, away)
    for i, (book, h, a) in enumerate(books):
        ingest(Book(gid, home, away, CREATED - timedelta(minutes=30), "3.00", "1.40", book), db)  # older, ignored
        ingest(Book(gid, home, away, CREATED - timedelta(minutes=10 - i), h, a, book), db)
    return _predict(db, gid, home, away, CREATED, p)


def _nv(h, a):
    return (1 / h) / (1 / h + 1 / a)


def test_edges_use_latest_snapshot_median_no_vig_and_best_price(edb):
    pid = _game(edb, "0022500101", BOS, LAL, 0.60, [("A", "1.80", "2.10"), ("B", "1.90", "2.00"),
                                                    ("C", "1.85", "2.05")])
    p = notify.read_sql("SELECT * FROM predictions", path=edb)
    e = notify.moneyline_edges(p, edb)[pid]
    mid = sorted([_nv(1.80, 2.10), _nv(1.90, 2.00), _nv(1.85, 2.05)])[1]
    assert e["side"] == "home" and e["books"] == 3
    assert e["edge_pp"] == pytest.approx((0.60 - mid) * 100)
    assert e["odds"] == pytest.approx(1.90) and e["ev"] == pytest.approx(0.6 * 1.9 - 1)


def test_underdog_edge_is_reported(edb):
    # model 55% home, market has home ~67%: the edge is on the away side
    pid = _game(edb, "0022500102", BOS, LAL, 0.55, [("A", "1.45", "2.90")])
    e = notify.moneyline_edges(notify.read_sql("SELECT * FROM predictions", path=edb), edb)[pid]
    assert e["team"] == "LAL" and e["edge_pp"] > 10


def test_message_annotates_edge_without_filter(edb, monkeypatch):
    monkeypatch.delenv("NBA_EDGE_NTFY_MIN_EDGE_PP", raising=False)
    _game(edb, "0022500103", BOS, LAL, 0.60, [("A", "1.90", "2.00")])
    _predict(edb, "0022500104", NYK, MIA, CREATED, 0.70)  # no odds
    title, body = notify.predictions_message(SINCE, edb)
    assert title.startswith("NBA EDGE: 2 prediction(s)")
    assert "ML BOS +" in body and "@ 1.90" in body
    assert body.count("ML ") == 1


def test_filter_keeps_only_value_picks(edb, monkeypatch):
    _game(edb, "0022500105", BOS, LAL, 0.60, [("A", "1.90", "2.00")])   # edge ~ +8.7 pp
    _game(edb, "0022500106", NYK, MIA, 0.50, [("A", "1.95", "1.95")])   # edge 0
    _predict(edb, "0022500107", MIA, BOS, CREATED, 0.80)               # no odds -> never a value pick
    monkeypatch.setenv("NBA_EDGE_NTFY_MIN_EDGE_PP", "3")
    title, body = notify.predictions_message(SINCE, edb)
    assert title == "NBA EDGE: 1 value pick(s) in 1 of 3 games for 2026-01-09"
    assert "Los Angeles Lakers @ Boston Celtics" in body and "Miami Heat @ New York Knicks" not in body and "🔥" in body
    monkeypatch.setenv("NBA_EDGE_NTFY_MIN_EDGE_PP", "20")
    title, body = notify.predictions_message(SINCE, edb)
    assert title == "NBA EDGE: no value picks for 2026-01-09" and "3 game(s) predicted" in body


def test_bad_threshold_means_no_filter(monkeypatch):
    monkeypatch.setenv("NBA_EDGE_NTFY_MIN_EDGE_PP", "abc")
    assert notify.min_edge_pp() == 0.0


def test_weekly_summary(edb):
    from datetime import date

    from tests.test_market_evidence import _eligible_game
    _eligible_game(edb, "0022500201", p=0.6, home_won=True)    # game date Fri 2026-01-09
    _eligible_game(edb, "0022500202", p=0.7, home_won=False)
    title, body = notify.weekly_message(edb, today=date(2026, 1, 12))  # Monday -> week Jan 05-11
    assert title == "NBA EDGE week Jan 05-Jan 11: 1/2 correct"
    assert "**Straight up:** 1-1 (50%)" in body
    assert "**Moneyline (flat 1u):** 1-1, -0.20u" in body
    assert "**Closing line:** beat it 2/2" in body
    assert "**Best call:** BOS 60%" in body and "**Worst miss:** BOS 70%" in body
    assert notify.weekly_message(edb, today=date(2026, 1, 19)) is None   # nothing settled that week


def test_weekly_counts_each_game_once(edb):
    from datetime import date

    from tests.test_market_evidence import _eligible_game
    _eligible_game(edb, "0022500203", p=0.6, home_won=True, version="v1")
    _predict(edb, "0022500203", BOS, LAL, CREATED + timedelta(minutes=5), 0.4, "v2")
    from nba_edge.tracker import settle
    settle(edb)
    title, _ = notify.weekly_message(edb, today=date(2026, 1, 12))
    assert title.endswith("1/1 correct")



def _lines_rows(pid_home_cover=0.62, pid_over=0.40, result_spread=None, result_total=None, pid=None):
    import pandas as pd
    base = {"game": "LAL @ BOS", "game_date": "2026-01-09", "bookmaker": "DK", "odds_basis": "decision-time"}
    return pd.DataFrame([
        base | {"prediction_id": pid, "market": "spread", "line": -5.5, "p_model_home": pid_home_cover,
                "p_novig_home": 0.5, "odds_home": 1.91, "odds_away": 1.91, "result": result_spread},
        base | {"prediction_id": pid, "market": "total", "line": 221.5, "p_model_over": pid_over,
                "p_novig_over": 0.5, "odds_over": 1.91, "odds_under": 1.91, "result": result_total},
    ])


def test_message_adds_spread_and_total_picks(edb, monkeypatch):
    from nba_edge.markets import lines
    pid = _game(edb, "0022500110", BOS, LAL, 0.52, [("A", "1.95", "1.95")])   # ML edge ~+3 pp
    monkeypatch.setattr(lines, "lines_vs_model", lambda db_path=None: _lines_rows(pid=pid))
    monkeypatch.delenv("NBA_EDGE_NTFY_MIN_EDGE_PP", raising=False)
    monkeypatch.delenv("NBA_EDGE_NTFY_SPREAD_TOTAL", raising=False)
    # default 'track': listed, never flagged, never counted
    _, body = notify.predictions_message(SINCE, edb)
    assert "spread BOS -5.5 @ 1.91 _(tracking)_" in body
    games, ou = body.split("\n\n**🎯 Over / Under**\n")
    assert "Under 221.5" not in games and ou.startswith("**Los Angeles Lakers @ Boston Celtics** Under 221.5 @ 1.91 _(tracking)_")
    assert "🔥 spread" not in body and "tracked, not rated" in body
    monkeypatch.setenv("NBA_EDGE_NTFY_MIN_EDGE_PP", "8")
    title, _ = notify.predictions_message(SINCE, edb)
    assert title == "NBA EDGE: no value picks for 2026-01-09"              # spread/total edges do not count
    # 'value': flagged and counted like moneyline picks
    monkeypatch.setenv("NBA_EDGE_NTFY_SPREAD_TOTAL", "value")
    title, body = notify.predictions_message(SINCE, edb)
    assert title == "NBA EDGE: 2 value pick(s) in 1 of 1 games for 2026-01-09"
    assert "🔥 spread BOS -5.5: 62% (+12.0 pp @ 1.91)" in body and "🔥 **Los Angeles Lakers @ Boston Celtics** Under 221.5: 60%" in body
    assert "ML BOS" in body and "🔥 ML" not in body
    # 'off': not listed
    monkeypatch.setenv("NBA_EDGE_NTFY_SPREAD_TOTAL", "off")
    monkeypatch.delenv("NBA_EDGE_NTFY_MIN_EDGE_PP")
    _, body = notify.predictions_message(SINCE, edb)
    assert "spread" not in body.split("_")[0] and "Under 221.5" not in body


def test_results_message_spread_total_record(edb, monkeypatch):
    from datetime import date

    from nba_edge.markets import lines
    from tests.test_market_evidence import _eligible_game
    pid = _eligible_game(edb, "0022500111", p=0.6, home_won=True)
    monkeypatch.setattr(lines, "lines_vs_model",
                        lambda db_path=None: _lines_rows(result_spread="home", result_total="over", pid=pid))
    _, body = notify.results_message(edb, today=date(2026, 1, 10))
    assert "_Spread 1-0 · Totals 0-1._" in body
