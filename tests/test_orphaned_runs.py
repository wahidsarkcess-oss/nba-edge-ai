"""Orphaned pipeline-run recovery when an expired lock is taken over (temporary databases only)."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from nba_edge import daily_orchestrator as orch
from nba_edge.db import get_connection, read_sql


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


NOW = datetime.now(UTC)


def _run(db, started, summary=None, status="running"):
    with get_connection(db) as conn:
        return int(conn.execute("INSERT INTO pipeline_runs(job, trigger, started_at_utc, status, summary_json) "
                                "VALUES ('monitor','test',?,?,?)", (_iso(started), status, summary)).lastrowid)


def _op(db, run_id, completed):
    with get_connection(db) as conn:
        conn.execute("INSERT INTO pipeline_operations(run_id, seq, operation, source, started_at_utc, completed_at_utc, "
                     "status) VALUES (?,1,'odds','odds',?,?,'success')", (run_id, _iso(completed), _iso(completed)))


def _lock(db, holder, acquired, expires):
    with get_connection(db) as conn:
        conn.execute("INSERT OR REPLACE INTO pipeline_locks(name, holder, job, acquired_at_utc, expires_at_utc) "
                     "VALUES ('daily',?,'monitor',?,?)", (holder, _iso(acquired), _iso(expires)))


def _row(db, run_id):
    return read_sql("SELECT status, completed_at_utc, summary_json FROM pipeline_runs WHERE run_id=?",
                    (run_id,), path=db).iloc[0]


def test_active_run_with_valid_lock_is_untouched(db_path):
    with orch.job_lock("monitor", db_path) as token:
        run = orch.Run("monitor", "test", db_path, lock_token=token)
        with pytest.raises(orch.JobLocked):
            with orch.job_lock("postgame", db_path):
                pass
        r = _row(db_path, run.run_id)
        assert r["status"] == "running" and json.loads(r["summary_json"]) == {"lock_holder": token}
        run.finish()
    assert _row(db_path, run.run_id)["status"] in ("success", "skipped")


def test_orphan_of_expired_lock_is_marked_failed_on_takeover(db_path):
    rid = _run(db_path, NOW - timedelta(hours=3), json.dumps({"lock_holder": "dead"}))
    _lock(db_path, "dead", NOW - timedelta(hours=3), NOW - timedelta(hours=1, minutes=30))
    with orch.job_lock("monitor", db_path):
        pass
    r = _row(db_path, rid)
    s = json.loads(r["summary_json"])
    assert r["status"] == "failed" and r["completed_at_utc"] is None
    assert s["orphaned"] is True and s["lock_holder"] == "dead" and s["recovered_by_job"] == "monitor"
    assert read_sql("SELECT COUNT(*) n FROM pipeline_locks", path=db_path)["n"].iloc[0] == 0  # released


def test_run_still_recording_operations_is_not_orphaned(db_path):
    """Lock expired, but the run completed an operation a few minutes ago: it may still be alive."""
    rid = _run(db_path, NOW - timedelta(hours=3), json.dumps({"lock_holder": "slow"}))
    _op(db_path, rid, NOW - timedelta(minutes=5))
    _lock(db_path, "slow", NOW - timedelta(hours=3), NOW - timedelta(minutes=1))
    with orch.job_lock("monitor", db_path):
        pass
    assert _row(db_path, rid)["status"] == "running"


def test_legacy_run_without_lock_record(db_path):
    """Runs written before lock tokens were recorded (e.g. run #69): orphaned only when inactive beyond the TTL."""
    old = _run(db_path, NOW - timedelta(days=1))
    recent = _run(db_path, NOW - timedelta(minutes=10))
    finished = _run(db_path, NOW - timedelta(days=2), json.dumps({"odds": {}}), status="success")
    with orch.job_lock("monitor", db_path):
        pass
    assert _row(db_path, old)["status"] == "failed" and _row(db_path, old)["completed_at_utc"] is None
    assert _row(db_path, recent)["status"] == "running"
    assert _row(db_path, finished)["status"] == "success"


def test_refused_lock_recovers_nothing(db_path):
    rid = _run(db_path, NOW - timedelta(days=1))
    _lock(db_path, "alive", NOW - timedelta(minutes=5), NOW + timedelta(minutes=60))
    with pytest.raises(orch.JobLocked):
        with orch.job_lock("monitor", db_path):
            pass
    assert _row(db_path, rid)["status"] == "running"


def test_full_job_records_and_clears_lock_holder(db_path):
    res = orch._job("monitor", "test", db_path, lambda r: r.op("noop", "database", lambda: {}))
    r = _row(db_path, res["run_id"])
    assert r["status"] == "success" and "lock_holder" not in json.loads(r["summary_json"])
