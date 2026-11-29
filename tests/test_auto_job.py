"""'auto' pipeline runs: once-a-day jobs catch up whenever a scheduled run starts."""

from datetime import UTC, datetime

from nba_edge.cloud import job as J
from nba_edge.db import get_connection, read_sql

CYCLE = ("monitor", "postgame", "status")


def _run(db, started, status="success", job="run"):
    with get_connection(db) as conn:
        conn.execute("INSERT INTO pipeline_runs(job, trigger, started_at_utc, status) VALUES (?,?,?,?)",
                     (job, "scheduler", started, status))


def test_before_cutoffs_only_cycle(db_path, monkeypatch):
    monkeypatch.delenv("NBA_EDGE_DAILY_RUN_AFTER_ET", raising=False)
    monkeypatch.delenv("NBA_EDGE_REPORT_AFTER_ET", raising=False)
    # 07:30 ET (12:30 UTC in winter): before the report (08:00) and the daily run (10:00)
    assert J.due_jobs(db_path, datetime(2026, 11, 29, 12, 30, tzinfo=UTC)) == CYCLE


def test_report_then_run_catch_up_once_per_day(db_path):
    morning = datetime(2026, 11, 29, 13, 10, tzinfo=UTC)   # 08:10 ET
    assert J.due_jobs(db_path, morning) == ("report",) + CYCLE
    J._mark_report(db_path, morning)
    assert J.due_jobs(db_path, morning) == CYCLE
    late = datetime(2026, 11, 29, 21, 40, tzinfo=UTC)      # 16:40 ET: the delayed slot still catches up
    assert J.due_jobs(db_path, late) == ("run", "monitor", "status")
    _run(db_path, "2026-11-29T21:41:00Z")
    assert J.due_jobs(db_path, late) == CYCLE


def test_failed_run_is_retried_and_eastern_day_boundary(db_path):
    J._mark_report(db_path, datetime(2026, 11, 29, 14, 0, tzinfo=UTC))
    _run(db_path, "2026-11-29T16:00:00Z", status="failed")
    at = datetime(2026, 11, 29, 17, 0, tzinfo=UTC)
    assert J.due_jobs(db_path, at)[0] == "run"                 # failed: not done
    # a run at 02:00 UTC on Nov 30 is still Nov 29 in US Eastern time -> counts for Nov 29
    _run(db_path, "2026-11-30T02:00:00Z")
    assert J.due_jobs(db_path, datetime(2026, 11, 30, 3, 0, tzinfo=UTC)) == CYCLE
    # next Eastern day after 10:00: due again
    assert J.due_jobs(db_path, datetime(2026, 11, 30, 15, 30, tzinfo=UTC))[:2] == ("run", "report")


def test_custom_cutoffs(db_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_DAILY_RUN_AFTER_ET", "07:00")
    monkeypatch.setenv("NBA_EDGE_REPORT_AFTER_ET", "bad")      # invalid -> default 08:00
    assert J.due_jobs(db_path, datetime(2026, 11, 29, 12, 30, tzinfo=UTC)) == ("run", "monitor", "status")


def test_auto_main_runs_due_jobs_and_records_report(db_path, monkeypatch):
    from nba_edge import scheduler_job
    from nba_edge.cloud import notify, storage
    calls = []
    monkeypatch.setattr(storage, "pull", lambda *a, **k: {})
    monkeypatch.setattr(storage, "push", lambda *a, **k: {})
    monkeypatch.setattr(notify, "configured", lambda: False)
    monkeypatch.setattr(scheduler_job, "main", lambda argv: calls.append(argv[0]) or 0)
    real = J.due_jobs
    monkeypatch.setattr(J, "due_jobs", lambda db_path=None, now=None: real(db_path, datetime(2026, 11, 29, 13, 10, tzinfo=UTC)))
    mark = J._mark_report
    monkeypatch.setattr(J, "_mark_report", lambda db_path=None, now=None: mark(db_path, datetime(2026, 11, 29, 13, 10,
                                                                                            tzinfo=UTC)))
    assert J.main(["auto"]) == 0
    assert calls == ["report", "monitor", "postgame", "status"]
    assert len(read_sql("SELECT key FROM notification_log WHERE key='job:report:2026-11-29'")) == 1
    calls.clear()
    assert J.main(["auto"]) == 0 and calls == list(CYCLE)          # report not repeated
