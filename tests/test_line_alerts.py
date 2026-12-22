"""Pre-tipoff line-move alerts."""

from datetime import timedelta

import pytest

from nba_edge.cloud import line_alerts as L
from nba_edge.markets.ingest import ingest
from tests.test_market_evidence import BOS, LAL, MIA, NYK, TIP, Book, _fixture, _predict
from tests.test_market_evidence import edb as _edb_fixture

edb = _edb_fixture
CREATED = TIP - timedelta(hours=3)
NOW = TIP - timedelta(hours=1)


def _nv(h, a):
    return (1 / h) / (1 / h + 1 / a)


def _game(db, gid, home, away, p, before, after, book="A"):
    _fixture(db, gid, home, away)
    ingest(Book(gid, home, away, CREATED - timedelta(minutes=30), *before, book), db)
    ingest(Book(gid, home, away, TIP - timedelta(minutes=90), *after, book), db)
    return _predict(db, gid, home, away, CREATED, p)


def test_move_toward_pick_alerts_once(edb, monkeypatch):
    monkeypatch.delenv("NBA_EDGE_NTFY_LINE_MOVE_PP", raising=False)
    pid = _game(edb, "0022500301", BOS, LAL, 0.6, ("1.80", "2.10"), ("1.55", "2.50"))
    moves = L.find_moves(edb, NOW)
    assert len(moves) == 1
    m = moves[0]
    assert m["prediction_id"] == pid and m["direction"] == "toward" and m["pick"] == "BOS"
    assert m["move_pp"] == pytest.approx((_nv(1.55, 2.50) - _nv(1.80, 2.10)) * 100)
    title, body, keys = L.line_move_message(edb, NOW)
    assert title == "NBA EDGE: line move on 1 game(s)"
    assert "📈 **Boston Celtics vs Los Angeles Lakers** Sat 00:00 Ghana time - pick Boston Celtics 60%" in body
    assert "1.80 → 1.55" in body and "toward the pick" in body
    L.mark_sent(keys, edb)
    assert L.line_move_message(edb, NOW) is None


def test_move_against_away_pick(edb):
    _game(edb, "0022500302", NYK, MIA, 0.4, ("2.00", "1.90"), ("1.60", "2.40"))  # pick MIA, market drifts away
    (m,) = L.find_moves(edb, NOW)
    assert m["pick"] == "MIA" and m["direction"] == "against" and m["move_pp"] < -4


def test_small_move_started_game_and_disabled(edb, monkeypatch):
    _game(edb, "0022500303", BOS, LAL, 0.6, ("1.80", "2.10"), ("1.75", "2.15"))   # ~1.3 pp: below 4
    assert L.find_moves(edb, NOW) == []
    _game(edb, "0022500304", NYK, MIA, 0.6, ("1.80", "2.10"), ("1.50", "2.60"))
    assert len(L.find_moves(edb, NOW)) == 1
    assert L.find_moves(edb, TIP + timedelta(minutes=5)) == []                    # started: no alert
    assert L.find_moves(edb, TIP - timedelta(hours=13)) == []                     # outside the 12 h window
    monkeypatch.setenv("NBA_EDGE_NTFY_LINE_MOVE_PP", "0")
    assert L.find_moves(edb, NOW) == []
    monkeypatch.setenv("NBA_EDGE_NTFY_LINE_MOVE_PP", "1")
    assert len(L.find_moves(edb, NOW)) == 2


def test_reversal_alerts_again(edb):
    _game(edb, "0022500305", BOS, LAL, 0.6, ("1.80", "2.10"), ("1.55", "2.50"))
    *_, keys = L.line_move_message(edb, NOW)
    L.mark_sent(keys, edb)
    ingest(Book("0022500305", BOS, LAL, TIP - timedelta(minutes=70), "2.20", "1.70", "A"), edb)
    _, body, keys2 = L.line_move_message(edb, NOW)
    assert keys2 == [keys[0].replace("toward", "against")] and "📉" in body


def test_cycle_sends_and_records(edb, monkeypatch):
    from nba_edge import scheduler_job
    from nba_edge.cloud import job as cloud_job
    from nba_edge.cloud import notify, storage
    _game(edb, "0022500306", BOS, LAL, 0.6, ("1.80", "2.10"), ("1.55", "2.50"))
    monkeypatch.setenv("NBA_EDGE_NTFY_TOPIC", "t")
    sent, pushes = [], []
    monkeypatch.setattr(notify, "send", lambda title, msg, **k: sent.append(title) or True)
    monkeypatch.setattr(storage, "pull", lambda *a, **k: {})
    monkeypatch.setattr(storage, "push", lambda *a, **k: pushes.append(a) or {})
    monkeypatch.setattr(scheduler_job, "main", lambda argv: 0)
    real, real_mark = L.line_move_message, L.mark_sent
    monkeypatch.setattr(L, "line_move_message", lambda db_path=None, now=None: real(edb, NOW))
    monkeypatch.setattr(L, "mark_sent", lambda keys, db_path=None: real_mark(keys, edb))
    assert cloud_job.main(["cycle"]) == 0
    assert sent == ["NBA EDGE: line move on 1 game(s)"] and pushes[-1] == (("db",),)
    assert real(edb, NOW) is None



def test_threshold_parsing(monkeypatch):
    for raw, want in (("", 4.0), ("  ", 4.0), ("abc", 4.0), ("6", 6.0), ("0", 0.0), ("-2", 0.0)):
        monkeypatch.setenv("NBA_EDGE_NTFY_LINE_MOVE_PP", raw)
        assert L.threshold_pp() == want
