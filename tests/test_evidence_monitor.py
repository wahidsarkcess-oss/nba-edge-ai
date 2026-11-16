"""Phase 5: evidence quality control - alerts, suppression, audit history, scheduler monitoring, report.

Synthetic data in a temporary database; scheduler logs in a temporary folder; Task Scheduler state is
passed explicitly (conftest disables real schtasks queries). The real application database is never used.
"""

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge import evidence_monitor as M
from nba_edge.db import get_connection, read_sql
from nba_edge.markets import evidence as E
from nba_edge.markets.ingest import ingest
from tests.test_market_evidence import (BOS, LAL, MIA, NYK, TIP, Book, _eligible_game, _final, _fixture, _iso,
                                        _predict, edb)  # noqa: F401  (edb is a fixture)

TASKS = {t: {"status": "Ready", "last_result": 0} for t, _, _ in M.JOBS.values()}


def _alerts(db, now=None, **kw):
    alerts, _ = M.detect(db, now=now or datetime.now(UTC), task_info=kw.pop("task_info", None), **kw)
    return alerts


def _by_cat(alerts, cat):
    return [a for a in alerts if a.category == cat]


def _write_log(dirpath, lines, day=None):
    dirpath.mkdir(parents=True, exist_ok=True)
    day = day or datetime.now(UTC)
    with open(dirpath / f"{day:%Y-%m-%d}.log", "a", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(ln + "\n")


def _ln(t, kind, job, code=None):
    return f"[{_iso(t)}] {kind} daily {job}" + (f" exit={code}" if code is not None else "")


# ================================================================ 1. alert conditions

def test_missing_decision_incomplete_and_missing_closing_are_permanent_warnings(edb):
    created = TIP - timedelta(hours=3)
    _fixture(edb, "0022500101", BOS, LAL)                                     # no odds at all
    _predict(edb, "0022500101", BOS, LAL, created)
    _fixture(edb, "0022500102", BOS, LAL)                                     # one-sided decision prices
    ingest(Book("0022500102", BOS, LAL, created - timedelta(minutes=10), "1.8", None), edb)
    _predict(edb, "0022500102", BOS, LAL, created)
    _fixture(edb, "0022500103", BOS, LAL)                                     # no closing price
    ingest(Book("0022500103", BOS, LAL, created - timedelta(minutes=10)), edb)
    _predict(edb, "0022500103", BOS, LAL, created)
    a = _alerts(edb)
    for cat in ("missing_decision_odds", "incomplete_prices", "missing_closing_odds"):
        hits = _by_cat(a, cat)
        assert len(hits) == 1 and hits[0].severity == M.WARNING and hits[0].permanent, cat
    M.persist_alerts(a, edb)
    st = read_sql("SELECT category, status FROM evidence_alerts WHERE severity='warning'", path=edb)
    assert set(st.loc[st["category"].isin(["missing_decision_odds", "incomplete_prices", "missing_closing_odds"]),
                      "status"]) == {"recorded"}


def test_stale_upcoming_feed_opens_then_resolves(edb):
    now = datetime.now(UTC)
    gid = "0022500110"
    _fixture(edb, gid, BOS, LAL, tip=now + timedelta(hours=5))
    ingest(Book(gid, BOS, LAL, now - timedelta(minutes=150)), edb)
    a = _by_cat(_alerts(edb, now), "stale_feed")
    assert len(a) == 1 and a[0].severity == M.WARNING and a[0].fingerprint == f"stale:{gid}:Book A"
    M.persist_alerts(_alerts(edb, now), edb, now)
    ingest(Book(gid, BOS, LAL, now - timedelta(minutes=1)), edb)               # same price re-confirmed
    assert not _by_cat(_alerts(edb, now), "stale_feed")
    M.persist_alerts(_alerts(edb, now), edb, now)
    row = read_sql("SELECT status, resolved_at_utc FROM evidence_alerts WHERE category='stale_feed'", path=edb)
    assert row["status"].iloc[0] == "resolved" and row["resolved_at_utc"].iloc[0]


def test_missing_result_warning(edb):
    _fixture(edb, "0022500111", BOS, LAL)                                     # tipoff long past, not final
    _predict(edb, "0022500111", BOS, LAL, TIP - timedelta(hours=3))
    hits = _by_cat(_alerts(edb), "missing_result")
    assert len(hits) == 1 and hits[0].severity == M.WARNING


def test_conflicting_final_result_is_critical(edb):
    gid = "0022500112"
    _fixture(edb, gid, BOS, LAL, status="final", hs=110, as_=100)
    with get_connection(edb) as conn:   # imported results disagree with the official final score
        for tid, ab, pts, wl in ((BOS, "BOS", 95, "L"), (LAL, "LAL", 101, "W")):
            conn.execute("INSERT INTO team_games(game_id, team_id, season, team_abbreviation, team_name, game_date, "
                         "pts, wl, row_hash) VALUES (?,?,?,?,?,?,?,?,?)",
                         (gid, tid, "2025-26", ab, ab, "2026-01-09", pts, wl, f"h{tid}"))
    _predict(edb, gid, BOS, LAL, TIP - timedelta(hours=3))
    hits = _by_cat(_alerts(edb), "result_conflict")
    assert len(hits) == 1 and hits[0].severity == M.CRITICAL
    assert read_sql("SELECT settled_at FROM predictions", path=edb)["settled_at"].isna().all()   # not settled


@pytest.mark.parametrize("status", ["postponed", "cancelled"])
def test_postponed_cancelled_warning(edb, status):
    _fixture(edb, "0022500113", BOS, LAL, status=status)
    _predict(edb, "0022500113", BOS, LAL, TIP - timedelta(hours=3))
    hits = _by_cat(_alerts(edb), "postponed_cancelled")
    assert len(hits) == 1 and hits[0].severity == M.WARNING and status in hits[0].message


def test_duplicate_evidence_same_instant_is_critical(edb):
    gid = "0022500114"
    _fixture(edb, gid, BOS, LAL)
    t = TIP - timedelta(hours=4)
    ingest(Book(gid, BOS, LAL, t, "1.80", "2.10"), edb)
    ingest(Book(gid, BOS, LAL, t, "1.85", "2.05"), edb)     # different payload, identical capture instant
    hits = _by_cat(_alerts(edb), "duplicate_evidence")
    assert len(hits) == 1 and hits[0].severity == M.CRITICAL


def test_inconsistent_timestamps_are_critical(edb):
    _fixture(edb, "0022500115", BOS, LAL)
    _predict(edb, "0022500115", BOS, LAL, TIP + timedelta(minutes=5))       # created after tipoff
    hits = _by_cat(_alerts(edb), "inconsistent_timestamp")
    assert any("after tipoff" in h.message for h in hits) and all(h.severity == M.CRITICAL for h in hits)


def test_database_integrity_error_is_critical(edb):
    with get_connection(edb) as conn:
        conn.execute("DROP TRIGGER trg_evidence_audit_no_delete")
    hits = M._integrity_alerts(edb)
    assert len(hits) == 1 and hits[0].severity == M.CRITICAL and "trg_evidence_audit_no_delete" in hits[0].message
    assert hits[0].category == "database_integrity"
    M.run(edb, task_info=TASKS)               # schema initialisation restores the trigger; check passes again
    assert M._integrity_alerts(edb) == []


def test_informational_alerts(edb):
    pid = _eligible_game(edb)
    r = M.run(edb, task_info=TASKS)
    hist = M.alert_history(edb)
    info = hist[hist["severity"] == "info"]
    assert {"new_eligible", "settlement"} <= set(info["category"])
    assert set(info["status"]) == {"recorded"}
    assert r["eligibility_transitions"][0]["to"] == "Eligible" and r["eligibility_transitions"][0]["prediction_id"] == pid


def test_eligibility_regression_is_critical(edb, monkeypatch):
    pid = _eligible_game(edb)
    M.run(edb, task_info=TASKS)
    monkeypatch.setenv("NBA_EDGE_CLOSING_MAX_GAP_MINUTES", "5")   # closing (20 min before tipoff) now out of window
    r = M.run(edb, task_info=TASKS)
    hist = M.alert_history(edb)
    crit = hist[(hist["severity"] == "critical") & (hist["status"] == "open")]
    assert {"eligibility_lost", "audit_mismatch"} <= set(crit["category"])
    assert r["eligibility_transitions"][0]["from"] == "Eligible"
    # the original eligible audit row is preserved; a new row records the change
    rows = read_sql("SELECT evidence_status FROM evidence_audit WHERE prediction_id=? ORDER BY audit_id", (pid,),
                    path=edb)
    assert rows["evidence_status"].tolist() == ["Eligible", "Excluded"]


# ================================================================ 2. duplicate alert suppression

def test_duplicate_alerts_suppressed_and_recurrence_creates_new_alert(edb):
    now = datetime.now(UTC)
    gid = "0022500120"
    _fixture(edb, gid, BOS, LAL, tip=now + timedelta(hours=5))
    ingest(Book(gid, BOS, LAL, now - timedelta(minutes=150)), edb)
    _fixture(edb, "0022500121", BOS, LAL)
    _predict(edb, "0022500121", BOS, LAL, TIP - timedelta(hours=3))             # permanent warning
    for _ in range(3):
        M.persist_alerts(_alerts(edb, now), edb, now)
    h = M.alert_history(edb)
    stale = h[h["category"] == "stale_feed"]
    assert len(stale) == 1 and stale["occurrences"].iloc[0] == 3 and stale["status"].iloc[0] == "open"
    perm = h[h["category"] == "missing_decision_odds"]
    assert len(perm) == 1 and perm["occurrences"].iloc[0] == 1                  # recorded once, never repeated
    ingest(Book(gid, BOS, LAL, now - timedelta(minutes=1)), edb)                 # resolves
    M.persist_alerts(_alerts(edb, now), edb, now)
    later = now + timedelta(hours=2)                                              # stale again later
    M.persist_alerts(_alerts(edb, later), edb, later)
    stale = M.alert_history(edb).query("category == 'stale_feed'").sort_values("alert_id")
    assert stale["status"].tolist() == ["resolved", "open"]


def test_concurrent_identical_insert_is_ignored(edb):
    a = [M.Alert("x:1", M.WARNING, "stale_feed", "m")]
    M.persist_alerts(a, edb)
    with get_connection(edb) as conn:   # unique partial index rejects a second active row for the fingerprint
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO evidence_alerts(fingerprint, severity, category, message, status, "
                         "first_seen_utc, last_seen_utc) VALUES ('x:1','warning','stale_feed','m','open','t','t')")


# ================================================================ 3. audit reproducibility

def test_audit_record_reproducible_and_complete(edb):
    pid = _eligible_game(edb, books=("Book A", "Book B"))
    M.run(edb, task_info=TASKS)
    row = M.latest_audit(edb).set_index("prediction_id").loc[pid]
    for col in ("game_id", "prediction_created_utc", "model_version", "decision_bookmaker", "decision_home_odds",
                "decision_away_odds", "closing_home_odds", "closing_away_odds", "closing_observed_utc",
                "result_home_pts", "result_away_pts", "evidence_status", "evaluated_at_utc"):
        assert pd.notna(row[col]), col
    assert row["decision_bookmaker"] == "Book A" and row["decision_home_odds"] == 1.80
    assert row["closing_home_odds"] == 1.70 and row["closing_observed_utc"] == _iso(TIP - timedelta(minutes=20))
    assert len(json.loads(row["pairs_json"])) == 2
    rec = {r["prediction_id"]: r for r in M.audit_records(E.build_evidence(edb))}[pid]
    assert M.record_hash(rec) == row["record_hash"]                               # recomputes identically
    assert M.verify_audit(E.build_evidence(edb), edb) == []
    assert M.run(edb, task_info=TASKS)["audit_rows_inserted"] == 0                # unchanged -> no new row


def test_audit_detects_stored_price_mismatch(edb):
    pid = _eligible_game(edb)
    M.run(edb, task_info=TASKS)
    row = M.latest_audit(edb).iloc[0].to_dict()
    pairs = json.loads(row["pairs_json"])
    pairs[0]["decision_home_odds"] = 9.99                                        # a corrupted audit record
    vals = {k: row[k] for k in M.AUDIT_FIELDS} | {"pairs_json": json.dumps(pairs), "record_hash": row["record_hash"],
                                                 "evaluated_at_utc": row["evaluated_at_utc"],
                                                 "method_version": M.METHOD_VERSION,
                                                 "previous_audit_id": int(row["audit_id"])}
    with get_connection(edb) as conn:
        conn.execute(f"INSERT INTO evidence_audit({','.join(vals)}) VALUES ({','.join('?' * len(vals))})",
                     tuple(vals.values()))
    hits = M.verify_audit(E.build_evidence(edb), edb)
    assert len(hits) == 1 and hits[0].severity == M.CRITICAL and "price differs" in hits[0].message
    assert hits[0].fingerprint == f"audit_mismatch:{pid}"


# ================================================================ 4. one game, one comparison

def test_one_game_counts_once_in_audit(edb):
    pid = _eligible_game(edb)
    with get_connection(edb) as conn:
        conn.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
                        home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob)
                        SELECT game_id, created_at, 'v_other', model_kind, game_date, tipoff_utc, home_team_id,
                        away_team_id, home_team, away_team, 0.55, 0.45 FROM predictions WHERE prediction_id=?""", (pid,))
    from nba_edge.tracker import settle_detailed
    settle_detailed(edb)
    M.run(edb, task_info=TASKS)
    lat = M.latest_audit(edb)
    assert (lat["evidence_status"] == "Eligible").sum() == 2
    assert lat["counts_toward_target"].sum() == 1
    assert lat.loc[lat["counts_toward_target"] == 1, "prediction_id"].iloc[0] == pid
    assert not _by_cat(_alerts(edb), "duplicate_evidence")
    hist = M.alert_history(edb)
    new = hist[hist["category"] == "new_eligible"]
    assert len(new) == 2 and new["message"].str.contains("already counted once").sum() == 1


def test_game_counted_twice_detected(edb):
    pid = _eligible_game(edb)
    M.run(edb, task_info=TASKS)
    row = M.latest_audit(edb).iloc[0].to_dict()
    with get_connection(edb) as conn:   # simulate a corrupted second counted row for the same game
        conn.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
                        home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob)
                        SELECT game_id, created_at, 'v_x', model_kind, game_date, tipoff_utc, home_team_id,
                        away_team_id, home_team, away_team, 0.5, 0.5 FROM predictions WHERE prediction_id=?""", (pid,))
        new_pid = conn.execute("SELECT MAX(prediction_id) FROM predictions").fetchone()[0]
        vals = {k: row[k] for k in M.AUDIT_FIELDS} | {"prediction_id": new_pid, "record_hash": "x",
                                                     "evaluated_at_utc": row["evaluated_at_utc"],
                                                     "method_version": M.METHOD_VERSION}
        conn.execute(f"INSERT INTO evidence_audit({','.join(vals)}) VALUES ({','.join('?' * len(vals))})",
                     tuple(vals.values()))
    hits = [a for a in _alerts(edb) if a.fingerprint.startswith("dup_target:")]
    assert len(hits) == 1 and hits[0].severity == M.CRITICAL


# ================================================================ 5. scheduler monitoring

def test_scheduler_healthy_and_interleaved_logs(tmp_path, db_path):
    now = datetime.now(UTC).replace(microsecond=0)
    d = tmp_path / "logs"
    lines = [_ln(now - timedelta(minutes=50), "START", "status"), _ln(now - timedelta(minutes=50), "START", "monitor"),
             _ln(now - timedelta(minutes=49), "END", "monitor", 0), _ln(now - timedelta(minutes=49), "END", "status", 0),
             _ln(now - timedelta(minutes=10), "START", "monitor"), _ln(now - timedelta(minutes=10), "END", "monitor", 0),
             _ln(now - timedelta(hours=2), "START", "postgame"), _ln(now - timedelta(hours=2), "END", "postgame", 0),
             _ln(now - timedelta(hours=5), "START", "run"), _ln(now - timedelta(hours=5), "END", "run", 0),
             _ln(now - timedelta(hours=6), "START", "report"), _ln(now - timedelta(hours=6), "END", "report", 0)]
    _write_log(d, lines)
    runs = M.parse_scheduler_logs(d, now)
    assert runs["ended_utc"].notna().all() and len(runs) == 6
    tbl, alerts = M.scheduler_health(d, now, TASKS, db_path=db_path)
    assert alerts == [] and set(tbl["health"]) == {"healthy"}


def test_scheduler_failure_missed_and_long_running(tmp_path):
    now = datetime.now(UTC).replace(microsecond=0)
    d = tmp_path / "logs"
    _write_log(d, [_ln(now - timedelta(hours=2), "START", "postgame"), _ln(now - timedelta(hours=2), "END", "postgame", 3),
                   _ln(now - timedelta(hours=3), "START", "monitor"), _ln(now - timedelta(hours=3), "END", "monitor", 0),
                   _ln(now - timedelta(minutes=40), "START", "status"),            # never finished
                   _ln(now - timedelta(hours=1), "START", "run"), _ln(now - timedelta(hours=1), "END", "run", 0),
                   _ln(now - timedelta(hours=1), "START", "report"), _ln(now - timedelta(hours=1), "END", "report", 0)])
    tbl, alerts = M.scheduler_health(d, now, TASKS)
    cats = {(a.category, a.subject) for a in alerts}
    assert ("scheduler_failed", "Postgame results") in cats
    assert ("scheduler_missed", "Pregame monitor") in cats
    assert ("scheduler_long_running", "Health status") in cats
    assert all(a.severity == M.WARNING for a in alerts)
    assert tbl.set_index("job").loc["postgame", "last_exit_code"] == 3


def test_missing_logs_missing_task_and_not_configured(tmp_path, db_path):
    now = datetime.now(UTC).replace(hour=12, minute=0, second=0, microsecond=0)
    d = tmp_path / "logs"
    _, alerts = M.scheduler_health(d, now, {k: v for k, v in TASKS.items() if k != "Daily report"}, db_path=db_path)
    cats = {a.category for a in alerts}
    assert {"scheduler_logs_missing", "scheduler_task_missing", "scheduler_missed"} <= cats
    _, alerts = M.scheduler_health(tmp_path / "none", now, None, db_path=db_path)
    assert [a.category for a in alerts] == ["scheduler_not_configured"] and alerts[0].severity == M.INFO


def test_lock_conflict_detection(tmp_path):
    now = datetime.now(UTC).replace(microsecond=0)
    d = tmp_path / "logs"
    one = [_ln(now - timedelta(minutes=20), "START", "postgame"), _ln(now - timedelta(minutes=20), "END", "postgame", 6)]
    _write_log(d, one)
    _, alerts = M.scheduler_health(d, now, None)
    assert not [a for a in alerts if a.category == "scheduler_lock_conflicts"]       # a single conflict is normal
    _write_log(d, [_ln(now - timedelta(minutes=5), "START", "postgame"), _ln(now - timedelta(minutes=5), "END", "postgame", 6)])
    _, alerts = M.scheduler_health(d, now, None)
    hits = [a for a in alerts if a.category == "scheduler_lock_conflicts"]
    assert len(hits) == 1 and hits[0].subject == "Postgame results" and hits[0].details["consecutive"] == 2


def test_status_exit_1_is_source_warning(tmp_path):
    now = datetime.now(UTC).replace(microsecond=0)
    d = tmp_path / "logs"
    _write_log(d, [_ln(now - timedelta(minutes=5), "START", "status"), _ln(now - timedelta(minutes=5), "END", "status", 1)])
    _, alerts = M.scheduler_health(d, now, None)
    assert "source_unavailable" in {a.category for a in alerts}
    assert "scheduler_failed" not in {a.category for a in alerts}


# ================================================================ 6. daily report

def test_daily_report_evidence_intelligence(edb):
    _eligible_game(edb, "0022500150")
    _fixture(edb, "0022500151", NYK, MIA)
    _predict(edb, "0022500151", NYK, MIA, TIP - timedelta(hours=3))           # missing decision odds
    from nba_edge.collection import daily_report
    rep = daily_report("2026-01-09", edb, task_info=TASKS)
    ei = rep["evidence_intelligence (quality control and scheduler health)"]
    assert ei["total_predictions"] == 2 and ei["cumulative_eligible_comparisons"] == 1
    assert ei["newly_eligible_comparisons_24h"] == 1 and ei["newly_eligible_games_24h"] == ["0022500150"]
    assert ei["remaining"] == 199 and ei["progress_pct"] == 0.5
    assert ei["missing_decision_time_odds"] == 1 and ei["missing_closing_odds"] == 0
    assert ei["verified_settlements"] == 1 and ei["pending_results"] == 0
    assert len(ei["scheduler_health"]) == 5
    # missing result for the unsettled game is an outstanding (fixable) warning; permanent gaps are not
    assert [w["category"] for w in ei["outstanding_warnings"]].count("missing_result") == 1
    assert not any(w["category"] == "missing_decision_odds" for w in ei["outstanding_warnings"])
    assert read_sql("SELECT COUNT(*) n FROM evidence_alerts", path=edb)["n"][0] == 0   # report writes nothing


def test_daily_report_newly_eligible_excludes_old(edb):
    _eligible_game(edb, "0022500160")
    M.run(edb, now=datetime.now(UTC) - timedelta(days=2), task_info=TASKS)     # first eligible two days ago
    from nba_edge.collection import evidence_intelligence
    ei = evidence_intelligence(edb, task_info=TASKS)
    assert ei["cumulative_eligible_comparisons"] == 1 and ei["newly_eligible_comparisons_24h"] == 0


# ================================================================ 7. immutability and integration

def test_audit_and_alert_records_are_protected(edb):
    _eligible_game(edb)
    M.run(edb, task_info=TASKS)
    M.persist_alerts([M.Alert("o:1", M.WARNING, "stale_feed", "open one")], edb)
    for sql in ("UPDATE evidence_audit SET evidence_status='Excluded'", "DELETE FROM evidence_audit",
                "DELETE FROM evidence_alerts", "UPDATE evidence_alerts SET message='changed'",
                "UPDATE evidence_alerts SET severity='info' WHERE fingerprint='o:1'",
                "UPDATE evidence_alerts SET last_seen_utc='x' WHERE status='recorded'"):
        with pytest.raises(sqlite3.IntegrityError):
            with get_connection(edb) as conn:
                conn.execute(sql)


def test_monitor_never_modifies_historical_records(edb):
    _eligible_game(edb, "0022500170")
    _fixture(edb, "0022500171", BOS, LAL, status="postponed")
    _predict(edb, "0022500171", BOS, LAL, TIP - timedelta(hours=3))
    tables = ("predictions", "fixtures", "odds_snapshots", "market_quotes", "odds_observations", "market_assessments",
              "team_games")
    before = {t: read_sql(f"SELECT * FROM {t}", path=edb) for t in tables}
    M.run(edb, task_info=TASKS)
    M.run(edb, task_info=TASKS)
    for t in tables:
        pd.testing.assert_frame_equal(before[t], read_sql(f"SELECT * FROM {t}", path=edb), obj=t)


def test_orchestrator_and_cli_integration(edb, capsys):
    from nba_edge import daily_orchestrator as orch
    from nba_edge.ml.cli import main
    _eligible_game(edb)
    res = orch.quality("test", edb)
    assert res["status"] == "success" and [o.operation for o in res["operations"]] == ["evidence_quality"]
    assert main(["daily", "quality"]) == 0
    out = capsys.readouterr().out
    assert "evidence_quality" in out
    runs = read_sql("SELECT job, status FROM pipeline_runs", path=edb)
    assert (runs["job"] == "quality").sum() == 2
    import inspect
    assert "op_quality" in inspect.getsource(orch.stage_postgame)


def test_quality_respects_job_lock(edb):
    from nba_edge import daily_orchestrator as orch
    with orch.job_lock("run", edb):
        with pytest.raises(orch.JobLocked):
            orch.quality("test", edb)
