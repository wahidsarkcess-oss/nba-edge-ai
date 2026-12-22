"""Late-run watch: starts a skipped daily run once, never doubles a running one, and says each thing once a day."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from nba_edge.cloud import notify, storage
from nba_edge.cloud import run_watch as W
from nba_edge.db import get_connection, init_db

NOW = datetime(2026, 12, 21, 17, 23, tzinfo=UTC)          # 12:23 in New York: the daily run is late
EARLY = {"status": "completed", "created_at": "2026-12-21T13:28:40Z"}     # the morning report, before the due time


def _run(status="completed", at="2026-12-21T16:00:00Z"):
    return {"status": status, "created_at": at}


def test_a_skipped_run_is_started_and_reported_once():
    assert W.decide(NOW, True, [EARLY], set()) | {"why": ""} == {"kind": "late", "start": True, "why": ""}
    again = W.decide(NOW, True, [EARLY], {"late"})
    assert again["kind"] == "stuck" and again["start"]                       # the started run never appeared
    assert W.decide(NOW, True, [EARLY], {"late", "stuck"}) | {"why": ""} == {"kind": None, "start": False, "why": ""}


def test_nothing_happens_while_a_run_is_active_or_before_it_is_late():
    for status in ("queued", "in_progress"):
        d = W.decide(NOW, True, [EARLY, _run(status)], {"late"})
        assert d["kind"] is None and not d["start"]
    d = W.decide(datetime(2026, 12, 21, 15, 30, tzinfo=UTC), True, [], set())
    assert d["kind"] is None and not d["start"]


def test_a_failed_run_gets_one_retry_and_recovery_is_reported_once():
    d = W.decide(NOW, True, [_run()], {"late"})
    assert d["kind"] == "failed" and d["start"]
    assert not W.decide(NOW, True, [_run()], {"late", "failed"})["start"]
    assert W.decide(NOW, False, [_run()], {"late"})["kind"] == "recovered"
    assert W.decide(NOW, False, [_run()], {"late", "recovered"})["kind"] is None
    assert W.decide(NOW, False, [_run()], set())["kind"] is None               # a normal day is silent


@pytest.fixture
def world(db_path, tmp_path, monkeypatch):
    """A day whose daily run was skipped: two games tonight, one already predicted. No network."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        for gid, tip in (("1", "2026-12-22T00:00:00Z"), ("2", "2026-12-22T03:30:00Z"), ("3", "2026-12-23T00:00:00Z")):
            conn.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, "
                         "home_team, away_team, status, source, updated_at) VALUES (?, '2026-27', '2026-12-21', ?, "
                         "1610612738, 1610612752, 'BOS', 'NYK', 'scheduled', 't', 't')", (gid, tip))
    w = {"runs": [EARLY], "sent": [], "starts": 0, "start_ok": True, "phone_ok": True}
    monkeypatch.setenv("NBA_EDGE_STORAGE_REPO", "me/app")
    monkeypatch.setenv("NBA_EDGE_WATCH_STATE", str(tmp_path / "state.json"))
    monkeypatch.setattr(storage, "pull", lambda what: {})
    monkeypatch.setattr(W, "todays_runs", lambda now: w["runs"])

    def start():
        w["starts"] += 1
        return w["start_ok"]

    def send(title, body, **kw):
        w["sent"].append((title, body, kw["priority"]))
        return w["phone_ok"]
    monkeypatch.setattr(W, "start_run", start)
    monkeypatch.setattr(notify, "send", send)
    return w


def test_main_starts_the_run_and_stays_quiet_afterwards(world, db_path):
    assert W.main(NOW) == 0
    title, body, priority = world["sent"][0]
    assert "late" in title and "2 of 2 NBA games tonight have no prediction yet, the first at 00:00 Ghana time" in body
    assert "started for you" in body and priority == "default" and world["starts"] == 1
    world["runs"] = [EARLY, _run("in_progress", "2026-12-21T17:24:00Z")]
    W.main(NOW)
    assert len(world["sent"]) == 1 and world["starts"] == 1
    with get_connection(db_path) as conn:
        conn.execute("INSERT INTO pipeline_runs(job, trigger, started_at_utc, status) VALUES "
                     "('run', 'manual', '2026-12-21T17:25:00Z', 'success')")
    world["runs"] = [EARLY, _run("completed", "2026-12-21T17:24:00Z")]
    W.main(NOW)
    W.main(NOW)
    assert [t for t, *_ in world["sent"]][1:] == ["✅ Daily run finished"] and world["starts"] == 1


def test_when_it_cannot_start_the_run_it_says_how_and_tries_again(world):
    world["start_ok"] = world["phone_ok"] = False
    W.main(NOW)
    assert "could not be started" in world["sent"][0][1] and "me/app/actions/workflows/pipeline.yml" in world["sent"][0][1]
    assert world["sent"][0][2] == "high"
    W.main(NOW)                                             # nothing got through: the same alert again
    assert [t for t, *_ in world["sent"]] == ["⏰ Daily run is late"] * 2


def test_yesterdays_state_and_a_damaged_file_are_ignored(tmp_path, monkeypatch):
    p = tmp_path / "s.json"
    monkeypatch.setenv("NBA_EDGE_WATCH_STATE", str(p))
    assert W.read_sent("2026-12-21") == set()
    p.write_text('{"day": "2026-12-20", "sent": ["late"]}')
    assert W.read_sent("2026-12-21") == set() and W.read_sent("2026-12-20") == {"late"}
    for bad in ("{", "[]", '{"day": "2026-12-21"}'):
        p.write_text(bad)
        assert W.read_sent("2026-12-21") == set()


def test_workflow_can_start_the_pipeline_but_not_write_the_repository():
    text = (Path(__file__).resolve().parent.parent / ".github" / "workflows" / "run-watch.yml").read_text()
    assert "contents: read" in text and "actions: write" in text and "contents: write" not in text
    assert "python -m nba_edge.cloud.run_watch" in text
