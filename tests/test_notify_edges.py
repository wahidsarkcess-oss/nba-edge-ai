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
    assert title == "NBA picks · Fri Jan 9: 2 games"
    assert "Celtics to win at 1.90 · edge +" in body
    assert body.count(" to win at ") == 1                                  # only the game with odds has a price


def test_filter_keeps_only_value_picks(edb, monkeypatch):
    # model edge ~ +8.7 pp with one bookmaker: a lean, never a value bet (the moneyline price rule)
    _game(edb, "0022500105", BOS, LAL, 0.60, [("A", "1.90", "2.00")])
    # four bookmakers, D prices LAL 7.5% above the market's fair odds: the one value bet
    _game(edb, "0022500106", NYK, MIA, 0.50, [("A", "1.90", "1.90"), ("B", "1.91", "1.91"), ("C", "1.92", "1.92"),
                                              ("D", "1.75", "2.15")])
    _predict(edb, "0022500107", MIA, BOS, CREATED, 0.80)               # no odds -> never a value pick
    monkeypatch.setenv("NBA_EDGE_NTFY_MIN_EDGE_PP", "3")
    title, body = notify.predictions_message(SINCE, edb)
    assert title == "NBA picks · Fri Jan 9: 1 value bet in 1 of 3 games"
    assert "New York Knicks vs Miami Heat" in body and "Los Angeles Lakers" not in body
    assert "🔥 Value price: Miami Heat to win at 2.15 (D)" in body
    monkeypatch.setenv("NBA_EDGE_ML_MIN_VALUE", "0.2")
    title, body = notify.predictions_message(SINCE, edb)
    assert title == "NBA picks · Fri Jan 9: no value bets" and "3 games predicted" in body


def test_bad_threshold_means_no_filter(monkeypatch):
    monkeypatch.setenv("NBA_EDGE_NTFY_MIN_EDGE_PP", "abc")
    assert notify.min_edge_pp() == 0.0


def test_weekly_summary(edb):
    from datetime import date

    from tests.test_market_evidence import _eligible_game
    _eligible_game(edb, "0022500201", p=0.6, home_won=True)    # game date Fri 2026-01-09
    _eligible_game(edb, "0022500202", p=0.7, home_won=False)
    title, body = notify.weekly_message(edb, today=date(2026, 1, 12))  # Monday -> week Jan 05-11
    assert title == "NBA week Jan 5 – Jan 11: 1 of 2 picks right"
    assert "**Winners picked:** 1 of 2 (50%)" in body
    assert "**Moneyline, 1 unit per pick:** 1 won, 1 lost · -0.20 units" in body
    assert "**Beat the closing price:** 2 of 2 picks" in body
    assert "**⭐ Best call:** Boston Celtics at 60% · Boston Celtics 110-100 Los Angeles Lakers" in body
    assert "**💥 Worst miss:** Boston Celtics at 70% · Boston Celtics 100-110 Los Angeles Lakers" in body
    assert notify.weekly_message(edb, today=date(2026, 1, 19)) is None   # nothing settled that week


def test_weekly_counts_each_game_once(edb):
    from datetime import date

    from tests.test_market_evidence import _eligible_game
    _eligible_game(edb, "0022500203", p=0.6, home_won=True, version="v1")
    _predict(edb, "0022500203", BOS, LAL, CREATED + timedelta(minutes=5), 0.4, "v2")
    from nba_edge.tracker import settle
    settle(edb)
    title, _ = notify.weekly_message(edb, today=date(2026, 1, 12))
    assert title.endswith("1 of 1 picks right")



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
    assert "Spread: **Celtics -5.5** at 1.91 _(tracking only)_" in body
    games, ou = body.split("\n\n**🎯 Over / Under** _(tracking only)_\n\n")
    assert "Under 221.5" not in games
    assert ou.startswith("Celtics vs Lakers: **Under 221.5** at 1.91 _(tracking only)_")
    assert "🔥 Spread" not in body and "Tracking only = shown to build a record, not rated yet." in body
    monkeypatch.setenv("NBA_EDGE_NTFY_MIN_EDGE_PP", "8")
    title, _ = notify.predictions_message(SINCE, edb)
    assert title == "NBA picks · Fri Jan 9: no value bets"                 # spread/total edges do not count
    # 'value': flagged and counted like moneyline picks
    monkeypatch.setenv("NBA_EDGE_NTFY_SPREAD_TOTAL", "value")
    monkeypatch.delenv("NBA_EDGE_NTFY_MAX_EDGE_PP", raising=False)
    title, body = notify.predictions_message(SINCE, edb)
    # +12 pts is above the 10-pt cap: a big disagreement, not value; +10 is still value
    assert title == "NBA picks · Fri Jan 9: 1 value bet in 1 of 1 game"
    assert "⚠️ Spread: **Celtics -5.5** at 1.91 · 62% likely, edge +12.0%" in body and "🔥 Spread" not in body
    assert "🔥 Celtics vs Lakers: **Under 221.5** at 1.91 · 60% likely" in body
    assert "Model vs market: Celtics to win" in body and "🔥 Value price:" not in body
    assert "⚠️ Big disagreement = our chance and the bookmakers' differ by more than 10 points" in body
    monkeypatch.setenv("NBA_EDGE_NTFY_MAX_EDGE_PP", "0")                   # 0 = no cap: as before
    title, body = notify.predictions_message(SINCE, edb)
    assert title == "NBA picks · Fri Jan 9: 2 value bets in 1 of 1 game"
    assert "🔥 Spread: **Celtics -5.5** at 1.91 · 62% likely, edge +12.0%" in body and "⚠️" not in body
    monkeypatch.delenv("NBA_EDGE_NTFY_MAX_EDGE_PP")
    # 'off': not listed
    monkeypatch.setenv("NBA_EDGE_NTFY_SPREAD_TOTAL", "off")
    monkeypatch.delenv("NBA_EDGE_NTFY_MIN_EDGE_PP")
    _, body = notify.predictions_message(SINCE, edb)
    assert "Spread:" not in body and "Under 221.5" not in body


def test_results_message_spread_total_record(edb, monkeypatch):
    from datetime import date

    from nba_edge.markets import lines
    from tests.test_market_evidence import _eligible_game
    pid = _eligible_game(edb, "0022500111", p=0.6, home_won=True)
    monkeypatch.setattr(lines, "lines_vs_model",
                        lambda db_path=None: _lines_rows(result_spread="home", result_total="over", pid=pid))
    _, body = notify.results_message(edb, today=date(2026, 1, 10))
    assert "_Tracking: Spread picks 1-0 · Over/under picks 0-1._" in body


def test_big_moneyline_disagreement_is_not_value(edb, monkeypatch):
    monkeypatch.delenv("NBA_EDGE_NTFY_MIN_EDGE_PP", raising=False)
    monkeypatch.delenv("NBA_EDGE_NTFY_MAX_EDGE_PP", raising=False)
    _game(edb, "0022500120", BOS, LAL, 0.75, [("A", "1.90", "2.00")])   # model 75% vs market ~51%: +24 pts
    _game(edb, "0022500121", NYK, MIA, 0.60, [("A", "1.90", "2.00")])   # +8.7 pts: once value, now a lean
    title, body = notify.predictions_message(SINCE, edb)
    assert "⚠️ Big disagreement: Celtics to win at 1.90 · edge +" in body
    assert "Model vs market: Knicks to win at 1.90" in body and "🔥 Value price:" not in body  # the model alone is never a bet
    assert "so far the model has mostly been wrong in these games" in body
    monkeypatch.setenv("NBA_EDGE_NTFY_MIN_EDGE_PP", "3")                 # value-only filter: no price beats fair
    title, body = notify.predictions_message(SINCE, edb)
    assert title == "NBA picks · Fri Jan 9: no value bets"
    monkeypatch.setenv("NBA_EDGE_NTFY_MAX_EDGE_PP", "junk")
    assert notify.max_edge_pp() == 10.0
