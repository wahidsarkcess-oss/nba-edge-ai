"""Evidence quality control: auditable eligibility history, alerts and scheduler monitoring.

The Market Evidence engine (``nba_edge.markets.evidence``) is authoritative; this module never changes its
eligibility definition and never repairs or modifies historical records. It only

* appends an ``evidence_audit`` row when a prediction's evidence record changes (immutable, chained),
* raises / refreshes / resolves rows in ``evidence_alerts`` (one active row per issue fingerprint), and
* reads the Windows Task Scheduler state (schtasks.exe, never PowerShell) and the scheduler log files.

Severity
  critical  database integrity errors, conflicting final results, corrupted / duplicated evidence,
            inconsistent timestamps, an eligible comparison losing eligibility
  warning   missing decision-time odds, incomplete prices, missed closing odds, stale feeds, missing results,
            postponed / cancelled fixtures, scheduler problems
  info      new eligible comparison, successful settlement, completed collection run

Status
  open      a condition that can still change (stale feed, missing result, scheduler fault, ...); refreshed
            while it persists (occurrences / last_seen) and resolved when it is no longer detected
  recorded  a permanent fact that can never be fixed (e.g. a prediction made without decision-time odds) or
            an informational event; written once, never repeated
  resolved  a formerly open condition that is no longer detected (final)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from nba_edge.config import PROJECT_ROOT, get_db_path
from nba_edge.db import get_connection, init_db, read_sql

METHOD_VERSION = "ea-1.0"
CRITICAL, WARNING, INFO = "critical", "warning", "info"
OPEN, RESOLVED, RECORDED = "open", "resolved", "recorded"
LOG_DIR = PROJECT_ROOT / "logs" / "scheduler"


def scheduler_log_dir() -> Path:
    """Where scheduler_job writes its logs (NBA_EDGE_SCHEDULER_LOG_DIR overrides, e.g. in tests)."""
    return Path(os.environ.get("NBA_EDGE_SCHEDULER_LOG_DIR") or LOG_DIR)


TASK_FOLDER = "\\NBA EDGE AI\\"
LOCKED_EXIT = 6
# job -> (task name, expected interval minutes, expected max duration minutes)
JOBS = {
    "run": ("Daily run", 24 * 60, 45),
    "monitor": ("Pregame monitor", 15, 15),
    "postgame": ("Postgame results", 180, 30),
    "status": ("Health status", 60, 10),
    "report": ("Daily report", 24 * 60, 15),
}


def job_intervals() -> dict[str, int]:
    """Expected minutes between runs per job. ``NBA_EDGE_SCHED_INTERVALS`` ("monitor=150,status=150") overrides
    the Windows Task Scheduler defaults, e.g. for the GitHub Actions schedule (cron runs can be delayed)."""
    out = {job: spec[1] for job, spec in JOBS.items()}
    for part in os.environ.get("NBA_EDGE_SCHED_INTERVALS", "").split(","):
        name, _, val = part.partition("=")
        if name.strip() in out and val.strip().isdigit():
            out[name.strip()] = int(val)
    return out


RESULT_OVERDUE_HOURS = 6.0       # after tipoff: game (~2.5 h) + import delay; then a missing result is a warning
SETTLED_INFO_DAYS = 7
REQUIRED_TRIGGERS = {
    "trg_predictions_immutable", "trg_predictions_no_delete", "trg_predictions_settle_once",
    "trg_odds_snapshots_immutable", "trg_odds_snapshots_no_delete", "trg_market_quotes_immutable",
    "trg_market_quotes_no_delete", "trg_market_assessments_immutable", "trg_odds_observations_immutable",
    "trg_odds_observations_no_delete", "trg_evidence_audit_immutable", "trg_evidence_audit_no_delete",
}

EXPLAIN = {
    "database_integrity": "SQLite integrity check failed or a protective trigger is missing. Nothing is repaired "
                          "automatically; investigate before trusting new evidence.",
    "result_conflict": "The official fixture and the imported results disagree (or the game ID does not match the "
                       "teams). The prediction is not settled until the conflict is resolved at the source.",
    "duplicate_evidence": "More than one record claims the same evidence (e.g. two snapshots from one bookmaker for "
                          "one game at the same instant, or one game counted twice). Comparisons may be ambiguous.",
    "inconsistent_timestamp": "Timestamps contradict each other (e.g. a prediction created after tipoff, a "
                              "settlement before tipoff, an observation before its capture).",
    "audit_mismatch": "An eligible comparison no longer reproduces from the stored records - evidence may have been "
                      "altered. Eligible records are expected to be final.",
    "eligibility_lost": "A comparison that was eligible is no longer eligible. Eligible comparisons should never "
                        "regress.",
    "missing_decision_odds": "The prediction was saved without bookmaker odds confirmed at or before its creation. "
                             "It can never become an eligible comparison (permanent).",
    "incomplete_prices": "Decision-time odds were captured but one side of the moneyline is missing, so no no-vig "
                         "probability exists (permanent).",
    "missing_closing_odds": "No bookmaker with complete decision-time odds had a complete closing price before "
                            "tipoff. Keep the pregame monitor running in the hour before tipoff (permanent).",
    "stale_feed": "An upcoming game's bookmaker price has not been confirmed within the freshness window. The next "
                  "monitor run should refresh it.",
    "missing_result": "The game should have finished, but no verified final score has been imported yet.",
    "incomplete_result": "The fixture is marked final but the score is missing.",
    "postponed_cancelled": "The fixture is postponed or cancelled. It is never settled and never counted as a loss.",
    "scheduler_missed": "A scheduled job has not started within its expected interval.",
    "scheduler_failed": "The most recent run of a scheduled job ended with a failure exit code.",
    "scheduler_lock_conflicts": "A scheduled job was repeatedly refused because another pipeline job held the lock.",
    "scheduler_long_running": "A job started but has not finished within its expected duration.",
    "scheduler_logs_missing": "No scheduler log has been written today although the scheduler is configured.",
    "scheduler_task_missing": "An expected Windows Task Scheduler task was not found.",
    "scheduler_not_configured": "No scheduled tasks or scheduler logs were found; automation is not active.",
    "source_unavailable": "The hourly health check reported at least one unavailable data source.",
    "pipeline_stuck": "A pipeline run is still marked running long after its lock would have expired.",
    "new_eligible": "A new eligible comparison was added to the research sample.",
    "settlement": "A prediction was settled from a verified final score.",
    "collection_complete": "A daily or postgame collection run completed successfully.",
}


@dataclass
class Alert:
    fingerprint: str
    severity: str
    category: str
    message: str
    subject: str | None = None
    permanent: bool = False                     # recorded once, never resolved / repeated
    details: dict = field(default_factory=dict)


def _now():
    return pd.Timestamp(datetime.now(UTC))


def _ts(x):
    if x is None or (not isinstance(x, pd.Timestamp) and pd.isna(x)):
        return None
    try:
        t = pd.Timestamp(x)
    except (ValueError, TypeError):
        return None
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _iso(t) -> str:
    return _ts(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(v):
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else float(v)


# ================================================================ audit history

AUDIT_FIELDS = ("prediction_id", "game_id", "prediction_created_utc", "model_version", "model_home_prob",
                "decision_bookmaker", "decision_snapshot_id", "decision_observed_utc", "decision_home_odds",
                "decision_away_odds", "closing_snapshot_id", "closing_observed_utc", "closing_home_odds",
                "closing_away_odds", "market_home_prob", "eligible_bookmakers", "pairs_json", "result_home_pts",
                "result_away_pts", "evidence_status", "category", "exclusion_reason", "counts_toward_target")


def audit_records(ev: dict) -> list[dict]:
    """One reproducible record per prediction from the authoritative evidence result."""
    from nba_edge.markets.evidence import target_rows
    P = ev["predictions"]
    if P.empty:
        return []
    counted = set(target_rows(ev)["prediction_id"])
    out = []
    for r in P.to_dict(orient="records"):
        books = ev.get("book_detail", {}).get(int(r["prediction_id"]), [])
        ok = sorted((b for b in books if b["pair_ok"]), key=lambda b: b["bookmaker"])
        cdec = sorted((b for b in books if b["dec"] and b["dec"]["complete"]), key=lambda b: b["bookmaker"])
        anyd = sorted((b for b in books if b["dec"]), key=lambda b: b["bookmaker"])
        main = (ok or cdec or anyd or [None])[0]
        dec, clo = (main or {}).get("dec"), (main or {}).get("clo")
        pairs = [{"bookmaker": b["bookmaker"], "decision_snapshot_id": b["dec"]["snapshot_id"],
                  "decision_observed_utc": b["dec_observed"], "decision_home_odds": b["dec"]["home_odds"],
                  "decision_away_odds": b["dec"]["away_odds"], "closing_snapshot_id": b["clo"]["snapshot_id"],
                  "closing_observed_utc": b["clo_observed"], "closing_home_odds": b["clo"]["home_odds"],
                  "closing_away_odds": b["clo"]["away_odds"]} for b in ok]
        out.append({
            "prediction_id": int(r["prediction_id"]), "game_id": r["game_id"],
            "prediction_created_utc": str(r["created_at"]), "model_version": r["model_version"],
            "model_home_prob": float(r["home_win_prob"]),
            "decision_bookmaker": (main or {}).get("bookmaker") if dec else None,
            "decision_snapshot_id": dec["snapshot_id"] if dec else None,
            "decision_observed_utc": main["dec_observed"] if dec else None,
            "decision_home_odds": _num(dec["home_odds"]) if dec else None,
            "decision_away_odds": _num(dec["away_odds"]) if dec else None,
            "closing_snapshot_id": clo["snapshot_id"] if clo else None,
            "closing_observed_utc": main["clo_observed"] if clo else None,
            "closing_home_odds": _num(clo["home_odds"]) if clo else None,
            "closing_away_odds": _num(clo["away_odds"]) if clo else None,
            "market_home_prob": _num(r.get("market_home_prob")),
            "eligible_bookmakers": int(r.get("eligible_bookmakers") or 0),
            "pairs_json": json.dumps(pairs, sort_keys=True, default=str),
            "result_home_pts": _num(r["actual_home_pts"]) if r["settled"] else None,
            "result_away_pts": _num(r["actual_away_pts"]) if r["settled"] else None,
            "evidence_status": r["evidence_status"], "category": r["category"],
            "exclusion_reason": r["exclusion_reason"],
            "counts_toward_target": int(r["prediction_id"] in counted),
        })
    return out


def record_hash(rec: dict) -> str:
    payload = {k: rec.get(k) for k in AUDIT_FIELDS}
    payload = {k: (round(v, 10) if isinstance(v, float) else v) for k, v in payload.items()}
    payload["method_version"] = METHOD_VERSION
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def latest_audit(db_path: Path | None = None) -> pd.DataFrame:
    return read_sql("""SELECT a.* FROM evidence_audit a
                       JOIN (SELECT prediction_id, MAX(audit_id) m FROM evidence_audit GROUP BY prediction_id) l
                         ON l.m = a.audit_id ORDER BY a.prediction_id""", path=db_path)


def write_audit(ev: dict, db_path: Path | None = None, now=None) -> dict:
    """Append a row for every prediction whose evidence record changed. Returns inserted rows + transitions."""
    now = _ts(now or _now())
    latest = latest_audit(db_path).set_index("prediction_id")
    inserted, transitions = 0, []
    with get_connection(db_path) as conn:
        for rec in audit_records(ev):
            h = record_hash(rec)
            prev = latest.loc[rec["prediction_id"]] if rec["prediction_id"] in latest.index else None
            if prev is not None and prev["record_hash"] == h:
                continue
            vals = dict(rec, record_hash=h, evaluated_at_utc=_iso(now), method_version=METHOD_VERSION,
                        previous_audit_id=int(prev["audit_id"]) if prev is not None else None)
            cur = conn.execute(f"INSERT OR IGNORE INTO evidence_audit({','.join(vals)}) "
                               f"VALUES ({','.join('?' * len(vals))})", tuple(vals.values()))
            if cur.rowcount:
                inserted += 1
                old = None if prev is None else prev["evidence_status"]
                if old != rec["evidence_status"]:
                    transitions.append({"prediction_id": rec["prediction_id"], "game_id": rec["game_id"],
                                        "from": old, "to": rec["evidence_status"], "category": rec["category"],
                                        "counts_toward_target": rec["counts_toward_target"]})
    return {"inserted": inserted, "transitions": transitions}


def verify_audit(ev: dict, db_path: Path | None = None) -> list[Alert]:
    """Eligible audit records must reproduce: (1) from the evidence engine, (2) from the raw stored quotes."""
    lat = latest_audit(db_path)
    if lat.empty:
        return []
    cur = {r["prediction_id"]: r for r in audit_records(ev)}
    alerts = []
    quotes = read_sql("SELECT snapshot_id, selection, decimal_odds FROM market_quotes WHERE market_key='moneyline'",
                      path=db_path)
    q = {(int(r.snapshot_id), r.selection): float(r.decimal_odds) for r in quotes.itertuples()}
    for r in lat[lat["evidence_status"] == "Eligible"].to_dict(orient="records"):
        pid = int(r["prediction_id"])
        problems = []
        now_rec = cur.get(pid)
        if now_rec is None:
            problems.append("prediction no longer present")
        elif record_hash(now_rec) != r["record_hash"]:
            diff = [k for k in AUDIT_FIELDS if str(now_rec.get(k)) != str(r.get(k))
                    and not (isinstance(now_rec.get(k), float) and r.get(k) is not None
                             and abs(now_rec[k] - float(r[k])) < 1e-9)]
            if diff:
                problems.append("recomputed record differs in: " + ", ".join(diff))
        for b in json.loads(r["pairs_json"] or "[]"):
            for t in ("decision", "closing"):
                for sel in ("home", "away"):
                    stored = q.get((int(b[f"{t}_snapshot_id"]), sel))
                    if stored is None or abs(stored - float(b[f"{t}_{sel}_odds"])) > 1e-9:
                        problems.append(f"{b['bookmaker']} {t} {sel} price differs from stored quote")
        if problems:
            alerts.append(Alert(f"audit_mismatch:{pid}", CRITICAL, "audit_mismatch",
                                f"Eligible comparison #{pid} ({r['game_id']}) does not reproduce: "
                                + "; ".join(problems[:3]), subject=r["game_id"], details={"problems": problems}))
    return alerts


# ================================================================ scheduler monitoring

LOG_RE = re.compile(r"^\W*\[(?P<ts>[^\]]+)\] (?P<kind>START|END) daily (?P<job>\w+)(?: exit=(?P<code>-?\d+))?")


def parse_scheduler_logs(log_dir: Path | None = None, now=None, days: int = 3) -> pd.DataFrame:
    """Runs reconstructed from START/END lines (pairs matched per job in order, robust to interleaving)."""
    log_dir = Path(log_dir or scheduler_log_dir())
    now = _ts(now or _now())
    events = []
    for d in range(days - 1, -1, -1):
        f = log_dir / f"{(now - timedelta(days=d)):%Y-%m-%d}.log"
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = LOG_RE.match(line.lstrip("﻿"))
            if m:
                events.append((_ts(m["ts"]), m["kind"], m["job"], int(m["code"]) if m["code"] else None))
    events.sort(key=lambda e: (e[0], e[1] != "START"))
    runs, open_ = [], {}
    for t, kind, job, code in events:
        if kind == "START":
            open_.setdefault(job, []).append(len(runs))
            runs.append({"job": job, "started_utc": t, "ended_utc": None, "exit_code": None})
        else:
            if open_.get(job):
                runs[open_[job].pop(0)].update(ended_utc=t, exit_code=code)
            else:  # END whose START is outside the window
                runs.append({"job": job, "started_utc": None, "ended_utc": t, "exit_code": code})
    return pd.DataFrame(runs, columns=["job", "started_utc", "ended_utc", "exit_code"])


def query_tasks(timeout: int = 20) -> dict | None:
    """Windows Task Scheduler state via schtasks.exe (PowerShell hangs under Task Scheduler on this machine).
    Returns {task name: {"status", "last_result"}} or None when unavailable (non-Windows / error)."""
    if sys.platform != "win32" or os.environ.get("NBA_EDGE_QUERY_TASKS", "1") == "0":
        return None
    try:
        out = subprocess.run(["schtasks", "/query", "/fo", "CSV", "/v"], capture_output=True, text=True,
                             timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    tasks = {}
    for row in csv.DictReader(io.StringIO(out.stdout)):
        name = row.get("TaskName") or ""
        if not name.startswith(TASK_FOLDER):
            continue
        try:
            last = int(row.get("Last Result") or 0)
        except ValueError:
            last = None
        tasks[name[len(TASK_FOLDER):]] = {"status": row.get("Status"), "last_result": last}
    return tasks


def scheduler_health(log_dir: Path | None = None, now=None, task_info: dict | None = None,
                     db_path: Path | None = None) -> tuple[pd.DataFrame, list[Alert]]:
    """Per scheduled job: last start/exit, problems, and the alerts they raise."""
    now = _ts(now or _now())
    log_dir = Path(log_dir or scheduler_log_dir())
    runs = parse_scheduler_logs(log_dir, now)
    configured = bool(task_info) or not runs.empty
    alerts: list[Alert] = []
    rows = []
    if not configured:
        alerts.append(Alert("scheduler_not_configured", INFO, "scheduler_not_configured",
                            "No scheduled tasks or scheduler logs found - automatic operation is not active."))
    intervals = job_intervals()
    for job, (task, _default_interval, max_dur) in JOBS.items():
        interval = intervals[job]
        jr = runs[runs["job"] == job].sort_values("started_utc", na_position="first") if len(runs) else runs
        started = jr.dropna(subset=["started_utc"]) if len(jr) else jr
        done = jr.dropna(subset=["ended_utc"]).sort_values("ended_utc") if len(jr) else jr
        last_start = started["started_utc"].max() if len(started) else None
        last_done = done.iloc[-1] if len(done) else None
        problems, level = [], "healthy"
        ti = (task_info or {}).get(task) if task_info is not None else None
        if task_info is not None and configured and ti is None:
            problems.append("task not found in Task Scheduler")
            alerts.append(Alert(f"sched_task_missing:{job}", WARNING, "scheduler_task_missing",
                                f"Scheduled task '{task}' was not found.", subject=task))
        if configured:
            grace = max(10.0, interval * 0.25)
            ref = last_start
            if ref is None or (now - ref) > pd.Timedelta(minutes=interval + grace):
                age = "never ran in the last 3 days" if ref is None else \
                    f"last started {(now - ref).total_seconds() / 3600:.1f} h ago"
                problems.append(f"missed execution ({age}; expected every {interval} min)")
                alerts.append(Alert(f"sched_missed:{job}", WARNING, "scheduler_missed",
                                    f"{task}: missed execution - {age}.", subject=task,
                                    details={"expected_interval_min": interval,
                                             "last_start_utc": _iso(ref) if ref is not None else None}))
        if last_done is not None and last_done["exit_code"] not in (0, LOCKED_EXIT, None):
            code = int(last_done["exit_code"])
            if job == "status" and code == 1:
                problems.append("health check reports an unavailable source")
                alerts.append(Alert("source_unavailable", WARNING, "source_unavailable",
                                    "Hourly health check: at least one data source is unavailable.", subject=task))
            else:
                problems.append(f"last run failed (exit {code})")
                alerts.append(Alert(f"sched_failed:{job}", WARNING, "scheduler_failed",
                                    f"{task}: last run ended with exit code {code}.", subject=task,
                                    details={"exit_code": code, "ended_utc": _iso(last_done["ended_utc"])}))
        if len(done):
            codes = done["exit_code"].tolist()
            recent24 = done[done["ended_utc"] > now - pd.Timedelta(hours=24)]
            n24 = int((recent24["exit_code"] == LOCKED_EXIT).sum())
            consecutive = 0
            for c in reversed(codes):
                if c != LOCKED_EXIT:
                    break
                consecutive += 1
            if consecutive >= 2 or n24 >= 3:
                problems.append(f"repeated lock conflicts ({n24} in 24 h, {consecutive} consecutive)")
                alerts.append(Alert(f"sched_locks:{job}", WARNING, "scheduler_lock_conflicts",
                                    f"{task}: refused {n24} time(s) in 24 h because another job held the lock "
                                    f"({consecutive} consecutive).", subject=task,
                                    details={"locked_24h": n24, "consecutive": consecutive}))
        if len(jr):
            running = jr[jr["started_utc"].notna() & jr["ended_utc"].isna()]
            for r in running.itertuples():
                mins = (now - r.started_utc).total_seconds() / 60
                if mins > max_dur:
                    problems.append(f"running for {mins:.0f} min (expected < {max_dur})")
                    alerts.append(Alert(f"sched_long:{job}:{_iso(r.started_utc)}", WARNING, "scheduler_long_running",
                                        f"{task}: started {_iso(r.started_utc)} and has not finished after "
                                        f"{mins:.0f} min (expected < {max_dur}).", subject=task))
        if problems:
            level = "attention"
        rows.append({"job": job, "task": task, "expected_every_min": interval,
                     "last_start_utc": _iso(last_start) if last_start is not None else None,
                     "last_exit_code": None if last_done is None or last_done["exit_code"] is None
                     else int(last_done["exit_code"]),
                     "task_scheduler_last_result": ti.get("last_result") if ti else None,
                     "task_scheduler_status": ti.get("status") if ti else None,
                     "runs_logged_72h": int(len(started)),
                     "lock_conflicts_24h": int(((done["exit_code"] == LOCKED_EXIT) &
                                                (done["ended_utc"] > now - pd.Timedelta(hours=24))).sum())
                     if len(done) else 0,
                     "health": level if configured else "not configured",
                     "problems": "; ".join(problems) or None})
    if configured and not (log_dir / f"{now:%Y-%m-%d}.log").exists() and now.hour * 60 + now.minute > 30:
        alerts.append(Alert(f"sched_logs_missing:{now:%Y-%m-%d}", WARNING, "scheduler_logs_missing",
                            f"No scheduler log for {now:%Y-%m-%d} (UTC) although the scheduler is configured.",
                            details={"log_dir": str(log_dir)}))
    # pipeline runs left 'running' beyond the lock lifetime (crashed job)
    if db_path is not None:
        from nba_edge.daily_orchestrator import lock_ttl_minutes
        pr = read_sql("SELECT run_id, job, started_at_utc FROM pipeline_runs WHERE status='running'", path=db_path)
        for r in pr.itertuples():
            st = _ts(r.started_at_utc)
            if st is not None and now - st > pd.Timedelta(minutes=lock_ttl_minutes()):
                alerts.append(Alert(f"pipeline_stuck:{r.run_id}", WARNING, "pipeline_stuck",
                                    f"Pipeline run #{r.run_id} ({r.job}) has been 'running' since {r.started_at_utc}.",
                                    subject=r.job))
    return pd.DataFrame(rows), alerts


# ================================================================ data / evidence checks

def _integrity_alerts(db_path) -> list[Alert]:
    with get_connection(db_path) as conn:
        check = conn.execute("PRAGMA quick_check").fetchone()[0]
        trig = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
    missing = sorted(REQUIRED_TRIGGERS - trig)
    if check != "ok" or missing:
        return [Alert("database_integrity", CRITICAL, "database_integrity",
                      f"Database integrity problem: quick_check={check}; missing triggers={missing or 'none'}.",
                      details={"quick_check": check, "missing_triggers": missing})]
    return []


def _duplicate_alerts(db_path) -> list[Alert]:
    out = []
    d = read_sql("""SELECT game_id, model_version, COUNT(*) n FROM predictions WHERE game_id IS NOT NULL
                    GROUP BY 1, 2 HAVING n > 1""", path=db_path)
    for r in d.itertuples():
        out.append(Alert(f"dup_prediction:{r.game_id}:{r.model_version}", CRITICAL, "duplicate_evidence",
                         f"{r.n} predictions for game {r.game_id} by {r.model_version}.", subject=r.game_id))
    d = read_sql("""SELECT q.game_id, q.bookmaker, q.captured_at_utc, COUNT(DISTINCT q.snapshot_id) n
                    FROM market_quotes q WHERE q.market_key='moneyline' AND q.game_id IS NOT NULL
                    GROUP BY 1, 2, 3 HAVING n > 1""", path=db_path)
    for r in d.itertuples():
        out.append(Alert(f"dup_snapshot:{r.game_id}:{r.bookmaker}:{r.captured_at_utc}", CRITICAL, "duplicate_evidence",
                         f"{r.n} different moneyline snapshots from {r.bookmaker} for {r.game_id} captured at the "
                         f"same instant {r.captured_at_utc}.", subject=r.game_id))
    lat = latest_audit(db_path)
    if len(lat):
        c = lat[lat["counts_toward_target"] == 1].groupby("game_id").size()
        for gid, n in c[c > 1].items():
            out.append(Alert(f"dup_target:{gid}", CRITICAL, "duplicate_evidence",
                             f"Game {gid} is counted {n} times toward the 200-comparison target.", subject=gid))
    return out


def _timestamp_alerts(db_path, now) -> list[Alert]:
    out = []
    p = read_sql("""SELECT p.prediction_id, p.game_id, p.created_at, p.settled_at,
                           COALESCE(f.tipoff_utc, p.tipoff_utc) tip FROM predictions p
                    LEFT JOIN fixtures f ON f.game_id = p.game_id""", path=db_path)
    for r in p.itertuples():
        c, tip, s = _ts(r.created_at), _ts(r.tip), _ts(r.settled_at)
        if c is None:
            out.append(Alert(f"ts_bad_created:{r.prediction_id}", CRITICAL, "inconsistent_timestamp",
                             f"Prediction #{r.prediction_id} has an unreadable creation time.", subject=r.game_id))
            continue
        if c > now + pd.Timedelta(minutes=5):
            out.append(Alert(f"ts_future_prediction:{r.prediction_id}", CRITICAL, "inconsistent_timestamp",
                             f"Prediction #{r.prediction_id} is dated in the future ({r.created_at}).",
                             subject=r.game_id))
        if tip is not None and c >= tip:
            out.append(Alert(f"ts_after_tipoff:{r.prediction_id}", CRITICAL, "inconsistent_timestamp",
                             f"Prediction #{r.prediction_id} was created at {r.created_at}, at or after tipoff "
                             f"{r.tip}.", subject=r.game_id))
        if s is not None and tip is not None and s < tip:
            out.append(Alert(f"ts_settled_before_tip:{r.prediction_id}", CRITICAL, "inconsistent_timestamp",
                             f"Prediction #{r.prediction_id} was settled ({r.settled_at}) before tipoff ({r.tip}).",
                             subject=r.game_id))
    o = read_sql("""SELECT o.observation_id, o.snapshot_id, o.observed_at_utc, s.captured_at_utc
                    FROM odds_observations o JOIN odds_snapshots s ON s.snapshot_id = o.snapshot_id
                    WHERE o.observed_at_utc < s.captured_at_utc""", path=db_path)
    for r in o.itertuples():
        out.append(Alert(f"ts_obs_before_capture:{r.observation_id}", CRITICAL, "inconsistent_timestamp",
                         f"Observation #{r.observation_id} ({r.observed_at_utc}) precedes the first capture of "
                         f"snapshot #{r.snapshot_id} ({r.captured_at_utc}).", subject=str(r.snapshot_id)))
    s = read_sql("SELECT snapshot_id, captured_at_utc, created_at_utc FROM odds_snapshots", path=db_path)
    for r in s.itertuples():
        cap, cre = _ts(r.captured_at_utc), _ts(r.created_at_utc)
        if cap is None or (cre is not None and cap > cre + pd.Timedelta(minutes=5)):
            out.append(Alert(f"ts_snapshot_future:{r.snapshot_id}", CRITICAL, "inconsistent_timestamp",
                             f"Snapshot #{r.snapshot_id} capture time {r.captured_at_utc} is unreadable or later than "
                             f"when it was stored ({r.created_at_utc}).", subject=str(r.snapshot_id)))
    return out


def _evidence_alerts(ev: dict, db_path, now) -> list[Alert]:
    from nba_edge.tracker import evaluate_settlement
    out = []
    P = ev["predictions"]
    reasons = evaluate_settlement(db_path)
    reasons = reasons.set_index("prediction_id")["reason"].to_dict() if len(reasons) else {}
    for r in (P.to_dict(orient="records") if len(P) else []):
        pid, gid, cat = int(r["prediction_id"]), r["game_id"], r["category"]
        label = f"#{pid} {r['matchup']} ({gid})"
        if cat == "missing_decision_odds":
            out.append(Alert(f"missing_decision:{pid}", WARNING, cat, f"{label}: no decision-time odds - "
                             f"{r['exclusion_reason']}", subject=gid, permanent=True))
        elif cat == "incomplete_prices":
            out.append(Alert(f"incomplete:{pid}", WARNING, cat, f"{label}: incomplete two-sided decision-time "
                             "prices.", subject=gid, permanent=True))
        elif cat == "missing_closing_odds":
            out.append(Alert(f"missing_closing:{pid}", WARNING, cat, f"{label}: no same-bookmaker closing odds - "
                             f"{r['exclusion_reason']}", subject=gid, permanent=True))
        reason = reasons.get(pid)
        if not r["settled"]:
            if reason in ("result conflict", "game id mismatch"):
                out.append(Alert(f"result_conflict:{pid}", CRITICAL, "result_conflict",
                                 f"{label}: {reason} - not settled.", subject=gid))
            elif reason == "incomplete result":
                out.append(Alert(f"incomplete_result:{pid}", WARNING, "incomplete_result",
                                 f"{label}: fixture final but score missing.", subject=gid))
            elif reason in ("postponed", "cancelled"):
                out.append(Alert(f"postponed:{gid}", WARNING, "postponed_cancelled",
                                 f"{label}: game {reason}; never settled or counted as a loss.", subject=gid))
            else:
                tip = _ts(r["tipoff_utc"])
                if tip is not None and now - tip > pd.Timedelta(hours=RESULT_OVERDUE_HOURS):
                    out.append(Alert(f"missing_result:{pid}", WARNING, "missing_result",
                                     f"{label}: tipoff {r['tipoff_utc']} was {(now - tip).total_seconds() / 3600:.1f} h "
                                     f"ago and no verified final score is available ({reason or 'pending'}).",
                                     subject=gid))
        else:
            st = _ts(read_sql("SELECT settled_at FROM predictions WHERE prediction_id=?", (pid,),
                              path=db_path)["settled_at"].iloc[0])
            if st is not None and now - st <= pd.Timedelta(days=SETTLED_INFO_DAYS):
                out.append(Alert(f"settled:{pid}", INFO, "settlement",
                                 f"{label}: settled from a verified final score.", subject=gid, permanent=True))
    return out


def _stale_alerts(fresh: dict) -> list[Alert]:
    return [Alert(f"stale:{s['game_id']}:{s['bookmaker']}", WARNING, "stale_feed",
                  f"{s['bookmaker']} price for {s['game_id']} last confirmed {s['last_confirmed_utc']} "
                  f"(> {fresh['stale_minutes']} min; tipoff {s['tipoff_utc']}).", subject=s["game_id"],
                  details=s) for s in fresh.get("stale", [])]


def _collection_alerts(db_path, now) -> list[Alert]:
    r = read_sql("""SELECT run_id, job, completed_at_utc FROM pipeline_runs WHERE status='success'
                    AND job IN ('run','postgame') AND completed_at_utc >= ?""",
                 (_iso(now - pd.Timedelta(hours=48)),), path=db_path)
    return [Alert(f"run_ok:{x.run_id}", INFO, "collection_complete",
                  f"Pipeline run #{x.run_id} ({x.job}) completed successfully at {x.completed_at_utc}.",
                  subject=x.job, permanent=True) for x in r.itertuples()]


def _transition_alerts(transitions: list[dict]) -> list[Alert]:
    out = []
    for t in transitions:
        if t["to"] == "Eligible":
            out.append(Alert(f"eligible:{t['game_id']}:{t['prediction_id']}", INFO, "new_eligible",
                             f"New eligible comparison: prediction #{t['prediction_id']} ({t['game_id']})"
                             + ("" if t["counts_toward_target"] else " - game already counted once"),
                             subject=t["game_id"], permanent=True, details=t))
        elif t["from"] == "Eligible":
            out.append(Alert(f"eligibility_lost:{t['prediction_id']}", CRITICAL, "eligibility_lost",
                             f"Prediction #{t['prediction_id']} ({t['game_id']}) was eligible and is now "
                             f"{t['to']} ({t['category']}).", subject=t["game_id"], details=t))
    return out


def detect(db_path: Path | None = None, now=None, ev: dict | None = None, log_dir: Path | None = None,
           task_info: dict | None = None, transitions: list[dict] | None = None,
           pre_alerts: list[Alert] | None = None) -> tuple[list[Alert], pd.DataFrame]:
    """All current alerts (nothing is written). Returns (alerts, scheduler table)."""
    from nba_edge.markets import evidence as E
    db_path = db_path or get_db_path()
    now = _ts(now or _now())
    ev = ev or E.build_evidence(db_path, now=now)
    alerts = list(pre_alerts or [])
    alerts += _integrity_alerts(db_path)
    alerts += _duplicate_alerts(db_path)
    alerts += _timestamp_alerts(db_path, now)
    alerts += _evidence_alerts(ev, db_path, now)
    alerts += _stale_alerts(E.feed_freshness(db_path, now=now))
    alerts += _collection_alerts(db_path, now)
    alerts += _transition_alerts(transitions or [])
    sched, sa = scheduler_health(log_dir, now, task_info, db_path)
    alerts += sa
    seen, uniq = set(), []
    for a in alerts:  # one alert per fingerprint per check
        if a.fingerprint not in seen:
            seen.add(a.fingerprint)
            uniq.append(a)
    return uniq, sched


def persist_alerts(alerts: list[Alert], db_path: Path | None = None, now=None) -> dict:
    """Insert new issues, refresh repeated open ones, resolve open ones no longer detected. Never deletes."""
    now = _iso(now or _now())
    new = repeated = resolved = 0
    detected = {a.fingerprint for a in alerts}
    with get_connection(db_path) as conn:
        active = {r["fingerprint"]: (r["alert_id"], r["status"]) for r in conn.execute(
            "SELECT alert_id, fingerprint, status FROM evidence_alerts WHERE status IN ('open','recorded')")}
        for a in alerts:
            if a.fingerprint in active:
                aid, status = active[a.fingerprint]
                if status == OPEN:
                    conn.execute("UPDATE evidence_alerts SET last_seen_utc=?, occurrences=occurrences+1, "
                                 "details_json=? WHERE alert_id=?", (now, json.dumps(a.details, default=str), aid))
                    repeated += 1
                continue
            status = RECORDED if (a.permanent or a.severity == INFO) else OPEN
            cur = conn.execute(
                """INSERT OR IGNORE INTO evidence_alerts(fingerprint, severity, category, subject, message,
                   details_json, status, first_seen_utc, last_seen_utc, occurrences) VALUES (?,?,?,?,?,?,?,?,?,1)""",
                (a.fingerprint, a.severity, a.category, a.subject, a.message, json.dumps(a.details, default=str),
                 status, now, now))
            new += cur.rowcount
        for fp, (aid, status) in active.items():
            if status == OPEN and fp not in detected:
                conn.execute("UPDATE evidence_alerts SET status='resolved', resolved_at_utc=? WHERE alert_id=?",
                             (now, aid))
                resolved += 1
    return {"new": new, "repeated": repeated, "resolved": resolved}


def run(db_path: Path | None = None, now=None, persist: bool = True, log_dir: Path | None = None,
        task_info: dict | None | bool = True) -> dict:
    """One quality-control pass: verify audit -> append audit -> detect -> persist alerts."""
    from nba_edge.markets import evidence as E
    init_db(db_path)
    now = _ts(now or _now())
    if task_info is True:
        task_info = query_tasks()
    ev = E.build_evidence(db_path, now=now)
    pre = verify_audit(ev, db_path)
    audit = write_audit(ev, db_path, now) if persist else {"inserted": 0, "transitions": []}
    alerts, sched = detect(db_path, now, ev, log_dir, task_info or None, audit["transitions"], pre)
    stored = persist_alerts(alerts, db_path, now) if persist else {"new": 0, "repeated": 0, "resolved": 0}
    counts = {s: sum(1 for a in alerts if a.severity == s) for s in (CRITICAL, WARNING, INFO)}
    return {"evaluated_at_utc": _iso(now), "audit_rows_inserted": audit["inserted"],
            "eligibility_transitions": audit["transitions"], "alerts_detected": counts, "alerts": stored,
            "evidence": E.summary(ev), "scheduler": sched.to_dict(orient="records"),
            "task_scheduler_available": task_info is not None and task_info is not False}


# ================================================================ read-side helpers (dashboard / report)

def alert_history(db_path: Path | None = None) -> pd.DataFrame:
    return read_sql("SELECT * FROM evidence_alerts ORDER BY last_seen_utc DESC, alert_id DESC", path=db_path)


def health_summary(db_path: Path | None = None, now=None) -> dict:
    now = _ts(now or _now())
    a = alert_history(db_path)
    since = _iso(now - pd.Timedelta(hours=24))
    open_ = a[a["status"] == OPEN] if len(a) else a
    rec24 = a[(a["status"] == RECORDED) & (a["first_seen_utc"] >= since)] if len(a) else a
    oc = int((open_["severity"] == CRITICAL).sum()) if len(a) else 0
    ow = int((open_["severity"] == WARNING).sum()) if len(a) else 0
    nw24 = int((rec24["severity"] == WARNING).sum()) if len(a) else 0
    last = read_sql("SELECT MAX(evaluated_at_utc) t FROM evidence_audit", path=db_path)["t"].iloc[0]
    last_alert = a["last_seen_utc"].max() if len(a) else None
    level = "critical" if oc else "attention" if (ow or nw24) else "healthy" if len(a) or last else "unknown"
    return {"level": level, "open_critical": oc, "open_warning": ow, "recorded_warnings_24h": nw24,
            "info_24h": int((rec24["severity"] == INFO).sum()) if len(a) else 0,
            "last_check_utc": max(x for x in (last, last_alert) if isinstance(x, str)) if any(
                isinstance(x, str) for x in (last, last_alert)) else None,
            "total_alerts": int(len(a))}


def newly_eligible(db_path: Path | None = None, since=None) -> pd.DataFrame:
    """Audit rows where a prediction first became eligible at/after ``since`` and counts toward the target."""
    a = read_sql("""SELECT a.* FROM evidence_audit a WHERE a.evidence_status='Eligible' AND NOT EXISTS (
                      SELECT 1 FROM evidence_audit b WHERE b.prediction_id=a.prediction_id AND b.audit_id<a.audit_id
                      AND b.evidence_status='Eligible')""", path=db_path)
    if since is not None and len(a):
        a = a[a["evaluated_at_utc"] >= _iso(since)]
    return a
