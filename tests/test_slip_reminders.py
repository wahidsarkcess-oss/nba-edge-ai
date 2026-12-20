"""Close-to-winning reminders for saved slips (no leg lost, at least one won, one or two legs left): which slips
qualify, the phone message (once per stage), and the same slips in the daily briefing. Synthetic data only."""

from datetime import timedelta

import pytest

from nba_edge import slip_reminders as SRM
from nba_edge.leagues import health
from nba_edge.system_operator import knowledge as K
from tests.test_operator_knowledge import NOW, _goals_db, _leg


def _slip(*statuses):
    return {"id": "s", "name": "T", "legs": [{"match": f"M{i}", "market": "x", "status": st,
                                              "t": f"2026-12-1{i}T10:00:00+00:00"} for i, st in enumerate(statuses)]}


@pytest.mark.parametrize("statuses, close", [
    (("won", "won", "won", "won", "pending"), (4, 5, 1)),
    (("won", "won", "won", "pending", "pending"), (3, 5, 2)),
    (("won", "void", "pending"), (1, 3, 1)),                        # a void leg is neither won nor still to play
    (("won", "pending"), (1, 2, 1)),
    (("won", "won", "pending", "pending", "pending"), None),       # three legs left
    (("won", "won", "lost", "pending"), None),                     # a leg lost: the slip is lost
    (("won", "pending", "pending"), None),                         # more left than won
    (("pending",), None), (("won", "won"), None), (("void", "pending"), None),
])
def test_which_slips_are_close_to_winning(statuses, close):
    c = SRM.close(_slip(*statuses))
    assert (c if c is None else (c["won"], c["total"], len(c["left"]))) == close


def test_legs_left_are_listed_earliest_first():
    s = _slip("won", "won", "pending", "pending")
    s["legs"][2]["t"], s["legs"][3]["t"] = "2026-12-20T19:45:00+00:00", "2026-12-20T15:00:00+00:00"
    assert [leg["match"] for leg in SRM.close(s)["left"]] == ["M3", "M2"]


def _loaders(db_path):
    kick = _goals_db(db_path)                       # A v B and C v D finals (3-2 and 0-0); g999 is not played yet
    future = (NOW + timedelta(hours=9)).isoformat()
    acca = {"id": "a1", "name": "Weekend acca", "created_at": (kick - timedelta(hours=8)).isoformat(),
            "legs": [_leg("g0", "o25", .6), _leg("g1", "u35", .7),
                     {**_leg("g999", "o15", .8), "match": "X vs Y", "market": "Over 1.5 goals", "t": future}]}
    far = {"id": "a2", "name": "Long shot", "created_at": kick.isoformat(),
           "legs": [_leg("g0", "o25", .6), {**_leg("g998", "o15", .8), "t": future},
                    {**_leg("g997", "o15", .8), "t": future}]}                      # 1 won, 2 left: not yet
    mixed = [{"id": "m1", "booking_code": "BC123", "created_at": "2026-12-17T09:00:00+00:00", "stake": 5,
              "legs": [_leg("g1", "u35", .7), {**_leg("g996", "o15", .8), "match": "P vs Q", "t": future}]},
             {"id": "m2", "booking_code": "GONE", "created_at": "2026-12-17T09:00:00+00:00", "stake": 5,
              "removed_at": "2026-12-17T10:00:00+00:00",
              "legs": [_leg("g1", "u35", .7), {**_leg("g995", "o15", .8), "t": future}]}]
    return {"load_accumulators": lambda: [acca, far], "load_mixed": lambda: mixed}


def test_one_phone_message_per_slip_per_stage(db_path):
    msgs = SRM.messages(db_path, now=NOW, **_loaders(db_path))
    by_key = {k: (t, b) for t, b, k in msgs}
    assert set(by_key) == {"slip_close:accumulator:a1:1", "slip_close:mixed:m1:1"}      # removed m2 is left out
    title, body = by_key["slip_close:accumulator:a1:1"]
    assert title == "⏳ Accumulator 'Weekend acca': 2/3 legs won, 1 left"
    assert "✅ 2 legs won, no leg lost" in body
    assert "⏳ X vs Y - Over 1.5 goals: kicks off Fri Dec 18 19:00 (Ghana time)" in body
    assert "check the offer in your bookmaker" in body and "_Informational only._" in body
    title, body = by_key["slip_close:mixed:m1:1"]
    assert title.startswith("⏳ Mixed SportyBet slip saved") and "BC123" not in title + body   # no booking code
    health.mark_sent(list(by_key), db_path)
    assert SRM.messages(db_path, now=NOW, **_loaders(db_path)) == []                     # sent once


def test_a_leg_already_kicked_off_is_said_plainly(db_path):
    loaders = _loaders(db_path)
    later = NOW + timedelta(hours=10)               # after the last legs' kick-off, no result stored yet
    body = {k: b for _t, b, k in SRM.messages(db_path, now=later, **loaders)}["slip_close:accumulator:a1:1"]
    assert "X vs Y - Over 1.5 goals: in play or awaiting the result" in body


def test_nothing_to_remind_sends_nothing(db_path):
    assert SRM.messages(db_path, now=NOW, load_accumulators=list, load_mixed=list) == []


def test_the_briefing_lists_slips_close_to_winning(db_path, monkeypatch):
    from nba_edge import terminal as T
    from tests.test_operator_knowledge import _fresh, _today_pool
    monkeypatch.setattr(T, "freshness", lambda db=None, now=None: _fresh(stale=False))
    a = K.briefing(now=NOW, db_path=db_path, saved_loaders=_loaders(db_path), pool_fn=_today_pool)
    i = a.lines.index("Close to winning: Accumulator 'Weekend acca', 2 of 3 legs won, 1 left:")
    assert a.lines[i + 1] == "  X vs Y - Over 1.5 goals: kicks off Fri Dec 18 19:00 (Ghana time)"
    assert any(x.startswith("Close to winning: Mixed SportyBet slip saved") for x in a.lines)
    assert not any("Long shot" in x for x in a.lines if x.startswith("Close to winning"))
