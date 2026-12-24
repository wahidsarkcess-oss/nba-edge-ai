"""Daily intelligence orchestrator.

Order (the key rule: odds are captured BEFORE predictions are created):

  A  prepare    fixtures -> results -> players -> injuries -> odds -> odds validation
  B  predict    production model, only for fixtures that are scheduled, not yet predicted by this model
                version, have fresh complete moneyline odds (captured within the decision window) and
                up-to-date results for both teams; saved through the immutable tracker
  C  assess     time-aligned market assessments (decision-time odds selected <= prediction time)
  D  monitor    pregame odds refreshes within rate limits (self-gating: no API call when nothing is due)
  E  closing    odds refresh when a tipoff is inside the closing-capture window
  F  postgame   live scores + verified results -> settlement -> assessments -> monitoring

Every operation is recorded in pipeline_operations (start/end UTC, status, counts, error). A failed
operation never silently stops unrelated safe operations, and a single DB lock prevents overlapping jobs.
Nothing here places bets, accesses bookmaker accounts, alters saved predictions or settles without
verified final scores (settlement rules live in tracker.py and are reused unchanged).
"""

from __future__ import annotations

import json
import os
import time
import traceback
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql


# ---------------------------------------------------------------- configuration

def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def prediction_horizon_hours() -> int:
    """Predict fixtures tipping off within this many hours (NBA_EDGE_PREDICTION_HORIZON_HOURS, default 24)."""
    return _env_int("NBA_EDGE_PREDICTION_HORIZON_HOURS", 24)


def pregame_horizon_hours() -> int:
    """Monitor odds for fixtures tipping off within this many hours (NBA_EDGE_PREGAME_HORIZON_HOURS, default 18)."""
    return _env_int("NBA_EDGE_PREGAME_HORIZON_HOURS", 18)


def pregame_refresh_minutes() -> int:
    """Minimum minutes between routine pregame odds refreshes (NBA_EDGE_PREGAME_REFRESH_MINUTES, default 60)."""
    return _env_int("NBA_EDGE_PREGAME_REFRESH_MINUTES", 60)


def closing_capture_minutes() -> int:
    """Refresh odds when a tipoff is within this many minutes (NBA_EDGE_CLOSING_CAPTURE_MINUTES, default 45).
    Must be <= the closing window used to accept closing odds."""
    from nba_edge.markets import config as mc
    return min(_env_int("NBA_EDGE_CLOSING_CAPTURE_MINUTES", 45), mc.closing_max_gap_minutes())


def closing_min_interval_minutes() -> int:
    return _env_int("NBA_EDGE_CLOSING_MIN_INTERVAL_MINUTES", 10)


def results_delay_hours() -> float:
    """A game is considered possibly finished this long after tipoff (NBA_EDGE_RESULTS_DELAY_HOURS, default 2.5)."""
    return float(os.environ.get("NBA_EDGE_RESULTS_DELAY_HOURS", "2.5"))


def require_odds_for_prediction() -> bool:
    return os.environ.get("NBA_EDGE_REQUIRE_ODDS_FOR_PREDICTION", "1") not in ("0", "false", "False")


def retries() -> int:
    return _env_int("NBA_EDGE_PIPELINE_RETRIES", 2)


def retry_delay_seconds() -> float:
    return float(os.environ.get("NBA_EDGE_PIPELINE_RETRY_DELAY", "5"))


def lock_ttl_minutes() -> int:
    return _env_int("NBA_EDGE_PIPELINE_LOCK_MINUTES", 90)


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(t: datetime | pd.Timestamp) -> str:
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ") if pd.Timestamp(t).tzinfo else \
        pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def eastern_today(now: datetime | None = None) -> str:
    return pd.Timestamp(now or _now()).tz_convert("America/New_York").strftime("%Y-%m-%d")


# ---------------------------------------------------------------- locking & recording

class JobLocked(RuntimeError):
    pass


@contextmanager
def job_lock(job: str, db_path: Path | None = None, name: str = "daily"):
    """Exclusive lock for pipeline jobs. An expired lock (crashed job) is taken over."""
    init_db(db_path)
    token = uuid.uuid4().hex
    now = _now()
    with get_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT holder, job, acquired_at_utc, expires_at_utc FROM pipeline_locks WHERE name=?",
                           (name,)).fetchone()
        if row and pd.Timestamp(row["expires_at_utc"]) > pd.Timestamp(now):
            raise JobLocked(f"Another pipeline job ('{row['job']}', started {row['acquired_at_utc']}) is running; "
                            "not starting an overlapping job.")
        conn.execute("INSERT OR REPLACE INTO pipeline_locks(name, holder, job, acquired_at_utc, expires_at_utc) "
                     "VALUES (?,?,?,?,?)", (name, token, job, _iso(now),
                                            _iso(now + timedelta(minutes=lock_ttl_minutes()))))
    try:
        yield token
    finally:
        with get_connection(db_path) as conn:
            conn.execute("DELETE FROM pipeline_locks WHERE name=? AND holder=?", (name, token))


@dataclass
class OpResult:
    operation: str
    source: str
    status: str
    received: int | None = None
    processed: int | None = None
    rejected: int | None = None
    error: str | None = None
    details: dict = field(default_factory=dict)
    attempts: int = 1
    started_at_utc: str | None = None
    completed_at_utc: str | None = None
    duration_ms: int | None = None


class Skip(Exception):
    """Raised by an operation that intentionally did nothing (e.g. nothing due, rate limited)."""


class Run:
    def __init__(self, job: str, trigger: str, db_path: Path | None = None):
        self.job, self.trigger, self.db_path = job, trigger, db_path
        self.ops: list[OpResult] = []
        with get_connection(db_path) as conn:
            self.run_id = int(conn.execute("INSERT INTO pipeline_runs(job, trigger, started_at_utc, status) "
                                           "VALUES (?,?,?, 'running')", (job, trigger, _iso(_now()))).lastrowid)

    def op(self, operation: str, source: str, fn: Callable[[], dict], network: bool = False) -> OpResult:
        start = _now()
        attempts, max_attempts = 0, (1 + retries()) if network else 1
        res = OpResult(operation, source, "running", started_at_utc=_iso(start))
        while True:
            attempts += 1
            try:
                out = fn() or {}
                res.status = "success"
                res.received, res.processed, res.rejected = out.get("received"), out.get("processed"), out.get("rejected")
                res.details = out.get("details", {})
                res.error = None
                break
            except Skip as exc:
                res.status, res.details = "skipped", {"reason": str(exc)}
                break
            except Exception as exc:  # recorded, never silently swallowed
                res.status, res.error = "failed", f"{type(exc).__name__}: {exc}"
                res.details = {"trace": traceback.format_exc(limit=3)[-1500:]}
                if attempts >= max_attempts:
                    break
                time.sleep(retry_delay_seconds())
        end = _now()
        res.attempts, res.completed_at_utc = attempts, _iso(end)
        res.duration_ms = int((end - start).total_seconds() * 1000)
        with get_connection(self.db_path) as conn:
            conn.execute("""INSERT INTO pipeline_operations(run_id, seq, operation, source, started_at_utc,
                                completed_at_utc, duration_ms, status, attempts, records_received, records_processed,
                                records_rejected, error, details_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                         (self.run_id, len(self.ops) + 1, operation, source, res.started_at_utc, res.completed_at_utc,
                          res.duration_ms, res.status, attempts, res.received, res.processed, res.rejected, res.error,
                          json.dumps(res.details, default=str)))
        self.ops.append(res)
        return res

    def finish(self) -> dict:
        statuses = {o.status for o in self.ops}
        status = ("failed" if statuses == {"failed"} else "partial" if "failed" in statuses
                  else "skipped" if statuses and statuses <= {"skipped"} else "success")
        summary = {o.operation: {"status": o.status, "received": o.received, "processed": o.processed,
                                 "rejected": o.rejected, "error": o.error} for o in self.ops}
        with get_connection(self.db_path) as conn:
            conn.execute("UPDATE pipeline_runs SET completed_at_utc=?, status=?, summary_json=? WHERE run_id=?",
                         (_iso(_now()), status, json.dumps(summary, default=str), self.run_id))
        return {"run_id": self.run_id, "job": self.job, "status": status, "operations": self.ops}


# ---------------------------------------------------------------- operations (reuse existing services)

def _season():
    from nba_edge.fixtures import current_season_label
    return current_season_label()


def op_fixtures(db_path=None) -> dict:
    from nba_edge.fixtures import refresh_live, refresh_schedule
    s = refresh_schedule(_season(), db_path)
    live = refresh_live(db_path)
    return {"received": s["games"] + live["games"], "processed": s["inserted"] + s["updated"] + live["updated"],
            "rejected": 0, "details": {"schedule": s, "live": live}}


def op_live_scores(db_path=None) -> dict:
    from nba_edge.fixtures import refresh_live
    live = refresh_live(db_path)
    return {"received": live["games"], "processed": live["updated"] + live["inserted"], "rejected": 0, "details": live}


def op_results(db_path=None) -> dict:
    from nba_edge.ingestion.cdn_source import data_source
    from nba_edge.ingestion.nba_api_fetcher import fetch_and_import
    from nba_edge.ingestion.result_repair import repair_stale_results
    _, rep = fetch_and_import(_season(), "Regular Season", db_path=db_path)
    if rep.status == "rejected":
        raise RuntimeError(f"results import rejected: {rep.message}")
    details = {"status": rep.status, "message": rep.message, "duplicates": rep.rows_duplicate_db}
    if data_source() != "stats":   # a box score read at the buzzer can miss the last basket
        try:
            details["score_repair"] = repair_stale_results(db_path)
        except Exception as exc:   # a repair problem must never block the results import
            details["score_repair"] = {"error": f"{type(exc).__name__}: {exc}"}
    return {"received": rep.rows_total, "processed": rep.rows_inserted, "rejected": rep.rows_invalid,
            "details": details}


def op_players(db_path=None) -> dict:
    from nba_edge.players.ingest import fetch_player_season
    _, rep = fetch_player_season(_season(), db_path=db_path)
    return {"received": rep.rows_total, "processed": rep.inserted, "rejected": rep.invalid,
            "details": {"message": rep.message, "duplicates": rep.duplicates}}


def op_injuries(db_path=None) -> dict:
    from nba_edge.players.availability import fetch_espn_injuries
    r = fetch_espn_injuries(db_path)
    return {"received": r["matched"] + len(r["unmatched"]) + r["skipped"], "processed": r["matched"],
            "rejected": len(r["unmatched"]) + r["skipped"],
            "details": {"unmatched": r["unmatched"], "delisted": r["delisted"]}}


def op_pregame(db_path=None, now=None) -> dict:
    """Re-check saved predictions shortly before tipoff with a fresh injury report (see nba_edge.pregame)."""
    from nba_edge.pregame import run_updates, window_minutes
    r = run_updates(db_path, now)
    if r["due"] == 0:
        raise Skip(f"no saved prediction within {window_minutes()} min of tipoff awaiting a re-check")
    return {"received": r["due"], "processed": r["updated"], "rejected": len(r["errors"]), "details": r}


def lineup_feed_enabled() -> bool:
    """NBA_EDGE_LINEUP_FEED: read nba.com's free daily lineups before revisions (on unless set to off)."""
    return os.environ.get("NBA_EDGE_LINEUP_FEED", "on").strip().lower() not in ("off", "0", "false", "no")


def op_revisions(db_path=None, now=None) -> dict:
    """Part 3: store confirmed lineups (when the free feed can be read) and append a prediction revision for games
    whose player availability changed. Originals and the 90-minute re-check are never changed."""
    from zoneinfo import ZoneInfo

    from nba_edge.revisions import due_games, revision_hours, run_revisions
    if due_games(db_path, now).empty:
        raise Skip(f"no saved prediction within {revision_hours():g} h of tipoff")
    feed = None
    if lineup_feed_enabled():
        from nba_edge.players.lineups import collect
        t = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
        day = (t.tz_localize("UTC") if t.tzinfo is None else t).tz_convert(ZoneInfo("America/New_York"))
        feed = collect(day, db_path)
    r = run_revisions(db_path, now)
    return {"received": r["due"], "processed": r["revised"], "rejected": len(r["errors"]),
            "details": {**r, "lineup_feed": feed}}


def op_odds(db_path=None, enforce_rate_limit: bool = True) -> dict:
    """Refresh every automatic odds provider (NBA CDN: moneyline/spread; ESPN: also game totals).

    Fails only when every provider failed; a single failing provider is reported in the details."""
    from nba_edge.markets.ingest import RateLimited, refresh_provider
    from nba_edge.markets.providers import AUTO_PROVIDERS
    out = {"received": 0, "processed": 0, "rejected": 0, "details": {}}
    errors, limited = {}, {}
    for name in AUTO_PROVIDERS:
        try:
            r = refresh_provider(name, db_path, enforce_rate_limit=enforce_rate_limit)
        except RateLimited as exc:
            limited[name] = str(exc)
            continue
        if r["status"] != "success":
            errors[name] = r["error"] or "odds refresh failed"
            continue
        out["received"] += r["events_received"]
        out["processed"] += r["snapshots_inserted"]
        out["rejected"] += r["quotes_rejected"] + r["events_unmapped"]
        out["details"][name] = {k: r[k] for k in ("refresh_id", "events_mapped", "events_unmapped",
                                                  "duplicates_skipped", "quotes_inserted")}
    if limited and not out["details"] and not errors:
        raise Skip("; ".join(limited.values()))
    if errors and not out["details"]:
        raise RuntimeError("; ".join(f"{k}: {v}" for k, v in errors.items()))
    if errors:
        out["details"]["failed"] = errors
    if limited:
        out["details"]["rate_limited"] = limited
    return out


def op_database(db_path=None) -> dict:
    from nba_edge.db import get_connection as gc
    required = {"trg_predictions_immutable", "trg_predictions_no_delete", "trg_predictions_settle_once",
                "trg_odds_snapshots_immutable", "trg_market_quotes_immutable", "trg_market_assessments_immutable"}
    with gc(db_path) as conn:
        check = conn.execute("PRAGMA quick_check").fetchone()[0]
        triggers = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
    missing = sorted(required - triggers)
    if check != "ok" or missing:
        raise RuntimeError(f"database integrity problem: quick_check={check}; missing triggers={missing}")
    return {"received": 1, "processed": 1, "rejected": 0, "details": {"quick_check": check}}


def upcoming_fixtures(db_path=None, hours: float = 24, now: datetime | None = None) -> pd.DataFrame:
    now = pd.Timestamp(now or _now())
    fx = read_sql("SELECT * FROM fixtures WHERE status='scheduled'", path=db_path)
    if fx.empty:
        return fx
    # the column is added before the filter: added to an empty table, it would bring back every game as an empty row
    fx = fx.assign(tip=pd.to_datetime(fx["tipoff_utc"], utc=True, errors="coerce"))
    return fx[(fx["tip"] > now) & (fx["tip"] <= now + pd.Timedelta(hours=hours))].sort_values("tip")


def odds_readiness(db_path=None, hours: float | None = None, now: datetime | None = None) -> pd.DataFrame:
    """Per upcoming fixture: is there a fresh, complete, mapped moneyline snapshot right now?"""
    from nba_edge.markets import config as mc
    from nba_edge.markets.ingest import load_quotes
    from nba_edge.markets.intelligence import load_observations, snapshots_by_bookmaker
    now = pd.Timestamp(now or _now())
    fx = upcoming_fixtures(db_path, hours if hours is not None else prediction_horizon_hours(), now)
    rows = []
    max_age = pd.Timedelta(minutes=mc.decision_max_age_minutes())
    for f in fx.itertuples():
        q = load_quotes(db_path, f.game_id)
        books = snapshots_by_bookmaker(q, observations=load_observations(q["sid"], db_path)) if not q.empty else {}
        fresh_complete, latest = [], None
        for book, snaps in books.items():
            # the bookmaker's current price = the snapshot observed most recently (unchanged prices are re-confirmed)
            ts, s = max(((pd.Timestamp(o), s) for s in snaps for o in s["observed"]),
                        key=lambda x: (x[0], x[1]["captured_at_utc"], x[1]["snapshot_id"]))
            latest = max(latest, ts) if latest is not None else ts
            if now - ts <= max_age and s["summary"]["status"] == "complete":
                fresh_complete.append(book)
        if not books:
            reason = "no mapped pregame moneyline odds"
        elif not fresh_complete:
            reason = (f"odds stale (latest capture {_iso(latest)}; limit {mc.decision_max_age_minutes()} min) "
                      "or incomplete")
        else:
            reason = None
        rows.append({"game_id": f.game_id, "game_date": f.game_date, "tipoff_utc": f.tipoff_utc,
                     "matchup": f"{f.away_team} @ {f.home_team}", "home_team_id": f.home_team_id,
                     "away_team_id": f.away_team_id, "bookmakers_ready": len(fresh_complete),
                     "latest_capture_utc": _iso(latest) if latest is not None else None,
                     "odds_ready": reason is None, "odds_reason": reason})
    return pd.DataFrame(rows)


def op_validate_odds(db_path=None, now=None) -> dict:
    r = odds_readiness(db_path, now=now)
    if r.empty:
        return {"received": 0, "processed": 0, "rejected": 0, "details": {"fixtures": []}}
    return {"received": int(len(r)), "processed": int(r["odds_ready"].sum()), "rejected": int((~r["odds_ready"]).sum()),
            "details": {"fixtures": r[["game_id", "matchup", "odds_ready", "odds_reason", "latest_capture_utc"]]
                        .to_dict(orient="records")}}


def op_predict(db_path=None, now=None) -> dict:
    """Stage B. Predict eligible fixtures; every skip carries its reason."""
    from nba_edge.daily import input_readiness, predict_fixture
    from nba_edge.features import load_team_games
    from nba_edge.ml import registry
    from nba_edge.tracker import existing_prediction
    version, kind = registry.deployment_version()
    if not version:
        raise RuntimeError("no trained model available")
    ready = odds_readiness(db_path, now=now)
    if ready.empty:
        return {"received": 0, "processed": 0, "rejected": 0, "details": {"model": version, "fixtures": []}}
    tg = load_team_games(db_path)
    out, made, skipped = [], 0, 0
    fx = read_sql("SELECT * FROM fixtures", path=db_path).set_index("game_id")
    for r in ready.itertuples():
        reason = None
        if existing_prediction(r.game_id, version, db_path) is not None:
            reason = f"already predicted by {version}"
        elif require_odds_for_prediction() and not r.odds_ready:
            reason = f"odds not ready: {r.odds_reason}"
        else:
            ready_inputs = input_readiness(fx.loc[r.game_id].to_dict() | {"game_id": r.game_id}, db_path)
            if not ready_inputs["ready"]:
                reason = "results not up to date: " + "; ".join(ready_inputs["reasons"])
        if reason:
            skipped += 1
            out.append({"game_id": r.game_id, "matchup": r.matchup, "status": "skipped", "reason": reason})
            continue
        res = predict_fixture(fx.loc[r.game_id].to_dict() | {"game_id": r.game_id}, db_path, tg=tg, now=now)
        if "error" in res:
            skipped += 1
            out.append({"game_id": r.game_id, "matchup": r.matchup, "status": "skipped", "reason": res["error"]})
        else:
            made += 1
            out.append({"game_id": r.game_id, "matchup": r.matchup, "status": "predicted",
                        "prediction_id": res["prediction_id"], "home_win_prob": res["home_win_prob"]})
    details = {"model": version, "kind": kind, "fixtures": out}
    try:  # engine v2 (three markets + selection filter): only with a promoted champion; never blocks legacy
        details["markets_v2"] = predict_markets_batch([r.game_id for r in ready.itertuples()], fx, tg, db_path, now)
    except Exception as exc:
        details["markets_v2"] = {"error": f"{type(exc).__name__}: {exc}"}
    return {"received": int(len(ready)), "processed": made, "rejected": skipped, "details": details}


def predict_markets_batch(game_ids, fx: pd.DataFrame, tg, db_path=None, now=None) -> dict:
    """Three-market predictions for eligible fixtures with the champion market model (if one exists)."""
    from nba_edge.market_predict import market_assignments, predict_markets
    if not market_assignments():
        return {"skipped": "no champion market model (train one and pass the acceptance gate)"}
    from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
    from nba_edge.performance import build_ledger, track_record
    pg = load_player_rows(db_path)
    lt = compute_lineup_table(tg, pg)
    ledger = build_ledger(db_path, now=now, sources=("v2",))
    records = {mk: track_record(ledger, mk) for mk in ("moneyline", "spread", "total")} if len(ledger) else {}
    out = []
    for gid in game_ids:
        f = fx.loc[gid].to_dict() | {"game_id": gid}
        try:
            r = predict_markets(f, db_path, tg=tg, lineup_table=lt, pg=pg, now=now, track_records=records)
            out.append({"game_id": gid, "error": r.get("error"),
                        "tiers": {m["market"]: m["tier"] for m in r.get("markets", [])}})
        except Exception as exc:
            out.append({"game_id": gid, "error": f"{type(exc).__name__}: {exc}"})
    return {"fixtures": out}


def op_assess(db_path=None, now=None) -> dict:
    from nba_edge.markets.intelligence import build_alignment, summary_counts
    res = build_alignment(db_path, now=now, persist=True)
    c = summary_counts(res)
    av = res["availability"]
    reasons = []
    if len(av):
        miss = av[(av["comparison_type"] == "decision") & ~av["available"]]
        reasons = miss.groupby("prediction_id")["reason"].first().reset_index().to_dict(orient="records")
    return {"received": c["predictions"], "processed": c["assessments"], "rejected": c["missing_decision_odds"],
            "details": {**c, "decision_missing_reasons": reasons[-50:]}}


def op_settle(db_path=None, now=None) -> dict:
    from nba_edge.tracker import settle_detailed
    r = settle_detailed(db_path)
    details = {"eligible": r["eligible"], "pending_by_reason": r["pending_by_reason"]}
    try:  # live monitoring: freeze moneyline / spread / total outcomes per prediction (idempotent, append-only)
        from nba_edge.market_settlement import settle_markets
        details["markets"] = settle_markets(db_path, now)
    except Exception as exc:  # never blocks the winner settlement above; reported in the run log
        details["markets"] = {"error": f"{type(exc).__name__}: {exc}"}
    return {"received": r["evaluated"], "processed": r["settled"], "rejected": r["pending"], "details": details}


def op_monitoring(db_path=None, now=None) -> dict:
    from nba_edge.collection import coverage
    c = coverage(db_path, now=now)
    return {"received": c["predictions"], "processed": c["eligible_observations"], "rejected": 0, "details": c}


def op_quality(db_path=None, now=None) -> dict:
    """Evidence quality control: append audit rows for changed evidence, detect and persist alerts (local only)."""
    from nba_edge import evidence_monitor
    r = evidence_monitor.run(db_path, now=now)
    det = r["alerts_detected"]
    return {"received": sum(det.values()), "processed": r["alerts"]["new"], "rejected": 0,
            "details": {k: v for k, v in r.items() if k != "scheduler"}}


def _last_success(db_path, source: str):
    r = read_sql("SELECT MAX(completed_at_utc) t FROM pipeline_operations WHERE source=? AND status='success'",
                 (source,), path=db_path)["t"].iloc[0]
    o = read_sql("SELECT MAX(finished_at_utc) t FROM odds_refresh_log WHERE status='success'", path=db_path)["t"].iloc[0] \
        if source == "odds" else None
    ts = [pd.Timestamp(x) for x in (r, o) if x]
    return max(ts) if ts else None


def monitor_due(db_path=None, now=None) -> tuple[bool, str]:
    """Self-gating for scheduled monitor runs: only call the odds API when something is due."""
    now = pd.Timestamp(now or _now())
    up = upcoming_fixtures(db_path, pregame_horizon_hours(), now)
    if up.empty:
        return False, f"no scheduled fixture within {pregame_horizon_hours()} h"
    last = _last_success(db_path, "odds")
    age = (now - last).total_seconds() / 60 if last is not None else None
    soon = up[up["tip"] - now <= pd.Timedelta(minutes=closing_capture_minutes())]
    if len(soon):
        if age is None or age >= closing_min_interval_minutes():
            return True, f"closing capture: {len(soon)} tipoff(s) within {closing_capture_minutes()} min"
        return False, f"closing window but odds refreshed {age:.0f} min ago (< {closing_min_interval_minutes()})"
    if age is None or age >= pregame_refresh_minutes():
        return True, f"pregame refresh ({len(up)} fixture(s) within {pregame_horizon_hours()} h)"
    return False, f"odds refreshed {age:.0f} min ago (< {pregame_refresh_minutes()} min)"


def postgame_due(db_path=None, now=None) -> tuple[bool, str]:
    now = pd.Timestamp(now or _now())
    p = read_sql("""SELECT p.prediction_id, COALESCE(f.tipoff_utc, p.tipoff_utc) tip FROM predictions p
                    LEFT JOIN fixtures f ON f.game_id = p.game_id WHERE p.settled_at IS NULL""", path=db_path)
    if p.empty:
        return False, "no pending predictions"
    tip = pd.to_datetime(p["tip"], utc=True, errors="coerce")
    due = p[tip <= now - pd.Timedelta(hours=results_delay_hours())]
    if due.empty:
        return False, f"no pending prediction's game has been underway for {results_delay_hours()} h"
    return True, f"{len(due)} pending prediction(s) may have final results"


# ---------------------------------------------------------------- jobs

def _job(job: str, trigger: str, db_path, steps: Callable[[Run], None]) -> dict:
    init_db(db_path)
    with job_lock(job, db_path):
        run = Run(job, trigger, db_path)
        try:
            steps(run)
        finally:
            result = run.finish()
    return result


def stage_prepare(run: Run, now=None) -> None:
    db = run.db_path
    run.op("database_check", "database", lambda: op_database(db))
    run.op("fixtures", "fixtures", lambda: op_fixtures(db), network=True)
    run.op("results", "results", lambda: op_results(db), network=True)
    run.op("players", "players", lambda: op_players(db), network=True)
    run.op("injuries", "injuries", lambda: op_injuries(db), network=True)
    run.op("odds", "odds", lambda: op_odds(db), network=True)
    run.op("odds_validation", "odds", lambda: op_validate_odds(db, now))


def stage_predict(run: Run, now=None) -> None:
    db = run.db_path
    if any(o.source == "database" and o.status == "failed" for o in run.ops):
        run.op("predict", "prediction", lambda: (_ for _ in ()).throw(RuntimeError("database integrity check failed")))
        return
    run.op("predict", "prediction", lambda: op_predict(db, now))
    run.op("assess_decision_time", "prediction", lambda: op_assess(db, now))


def stage_postgame(run: Run, now=None, gate: bool = False) -> None:
    db = run.db_path
    if gate:
        due, why = postgame_due(db, now)
        if not due:
            run.op("postgame_gate", "settlement", lambda: (_ for _ in ()).throw(Skip(why)))
            return
    run.op("live_scores", "live_scores", lambda: op_live_scores(db), network=True)
    run.op("results", "results", lambda: op_results(db), network=True)
    run.op("settle", "settlement", lambda: op_settle(db, now))
    run.op("assess", "prediction", lambda: op_assess(db, now))
    run.op("monitoring", "monitoring", lambda: op_monitoring(db, now))
    run.op("evidence_quality", "monitoring", lambda: op_quality(db, now))


def prepare(trigger="cli", db_path=None, now=None) -> dict:
    return _job("prepare", trigger, db_path, lambda r: stage_prepare(r, now))


def predict(trigger="cli", db_path=None, now=None) -> dict:
    def steps(r):
        r.op("database_check", "database", lambda: op_database(db_path))
        r.op("odds_validation", "odds", lambda: op_validate_odds(db_path, now))
        stage_predict(r, now)
    return _job("predict", trigger, db_path, steps)


def run_daily(trigger="cli", db_path=None, now=None) -> dict:
    def steps(r):
        stage_prepare(r, now)
        stage_predict(r, now)
        stage_postgame(r, now)
    return _job("run", trigger, db_path, steps)


def monitor(trigger="cli", db_path=None, now=None, force: bool = False) -> dict:
    def steps(r):
        r.op("pregame_update", "prediction", lambda: op_pregame(db_path, now))
        r.op("prediction_revisions", "prediction", lambda: op_revisions(db_path, now))
        due, why = (True, "manual refresh") if force else monitor_due(db_path, now)
        if not due:
            r.op("odds", "odds", lambda: (_ for _ in ()).throw(Skip(why)))
            return
        r.op("odds", "odds", lambda: op_odds(db_path, enforce_rate_limit=True), network=True)
        r.op("assess", "prediction", lambda: op_assess(db_path, now))
    return _job("monitor", trigger, db_path, steps)


def postgame(trigger="cli", db_path=None, now=None, gate: bool = False) -> dict:
    return _job("postgame", trigger, db_path, lambda r: stage_postgame(r, now, gate=gate))


def refresh_monitoring(trigger="cli", db_path=None, now=None) -> dict:
    def steps(r):
        r.op("assess", "prediction", lambda: op_assess(db_path, now))
        r.op("monitoring", "monitoring", lambda: op_monitoring(db_path, now))
        r.op("evidence_quality", "monitoring", lambda: op_quality(db_path, now))
    return _job("monitoring", trigger, db_path, steps)


def quality(trigger="cli", db_path=None, now=None) -> dict:
    """Evidence quality check only (no API calls)."""
    return _job("quality", trigger, db_path, lambda r: r.op("evidence_quality", "monitoring",
                                                            lambda: op_quality(db_path, now)))


def format_result(res: dict) -> str:
    lines = [f"run #{res['run_id']} {res['job']}: {res['status'].upper()}"]
    for o in res["operations"]:
        counts = f"recv={o.received} proc={o.processed} rej={o.rejected}" if o.received is not None else ""
        extra = o.error or o.details.get("reason", "") if isinstance(o.details, dict) else ""
        lines.append(f"  {o.operation:22s} {o.status:8s} {o.duration_ms or 0:>6} ms  attempts={o.attempts} {counts} "
                     f"{extra or ''}".rstrip())
        if o.operation == "predict" and o.details.get("fixtures"):
            for f in o.details["fixtures"]:
                lines.append(f"      {f['game_id']} {f['matchup']}: {f['status']}"
                             + (f" #{f['prediction_id']} P(home)={f['home_win_prob']:.3f}" if f["status"] == "predicted"
                                else f" - {f['reason']}"))
    return "\n".join(lines)


def exit_code(res: dict) -> int:
    return {"success": 0, "skipped": 0, "partial": 4, "failed": 3}.get(res["status"], 1)
