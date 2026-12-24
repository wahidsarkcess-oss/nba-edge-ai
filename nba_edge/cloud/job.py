"""GitHub Actions entry point: pull state -> run the existing scheduler jobs -> push state.

    python -m nba_edge.cloud.job run       daily pipeline (prepare -> predict -> assess -> results/settle)
    python -m nba_edge.cloud.job cycle     monitor + postgame + status (all self-gating; run every 30-120 min)
    python -m nba_edge.cloud.job report    daily report
    python -m nba_edge.cloud.job auto      what is due now: the daily run and the daily report once per US Eastern
                                           day (after NBA_EDGE_DAILY_RUN_AFTER_ET, default 10:00, and
                                           NBA_EDGE_REPORT_AFTER_ET, default 08:00), then the cycle jobs.
                                           Scheduled runs use it, so a dropped or delayed GitHub schedule never
                                           skips the daily run: the first run that does start catches up.

The jobs themselves are unchanged (``nba_edge.scheduler_job``, same logs and exit codes). The workflow's
concurrency group guarantees one job at a time, and the database lock still refuses overlaps.

Safety: nothing runs unless the database was downloaded, so an empty database can never be uploaded over
the stored one. State is uploaded after the jobs even when a job failed (failures are recorded in the DB).
Exit code: 0 when every job ended 0 (success/skipped), 4 (partial) or 6 (refused: another job held the lock);
1 for storage problems or a failed job (exit 1/3), so the workflow run is marked failed.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

from nba_edge.cloud import notify, storage

ET = ZoneInfo("America/New_York")
GROUPS = {"auto": (), "run": ("run",), "cycle": ("monitor", "postgame", "status"), "report": ("report",),
          "prepare": ("prepare",), "predict": ("predict",), "monitor": ("monitor",), "postgame": ("postgame",),
          "status": ("status",)}
NEEDS_MODELS = {"run", "predict", "auto"}
OK_CODES = {0, 4, 6}


def _annotate(level: str, msg: str) -> None:
    print(f"::{level}::{msg}", flush=True)  # GitHub Actions annotation; plain text elsewhere


def _clock(name: str, default: str) -> time:
    raw = os.environ.get(name, "").strip() or default
    try:
        hh, mm = (int(x) for x in raw.split(":"))
        return time(hh, mm)
    except ValueError:
        hh, mm = (int(x) for x in default.split(":"))
        return time(hh, mm)


def report_key(day) -> str:
    return f"job:report:{day:%Y-%m-%d}"


def due_jobs(db_path=None, now=None) -> tuple[str, ...]:
    """Jobs for an ``auto`` run: the once-a-day jobs that have not happened yet today (US Eastern), then the
    self-gating cycle jobs. A daily run counts as done only when it succeeded (fully or partly)."""
    from nba_edge.db import init_db, read_sql
    init_db(db_path)
    now = now or datetime.now(UTC)
    now_et = now.astimezone(ET)
    today = now_et.date()
    jobs: list[str] = []
    if now_et.time() >= _clock("NBA_EDGE_DAILY_RUN_AFTER_ET", "10:00"):
        runs = read_sql("SELECT started_at_utc FROM pipeline_runs WHERE job='run' AND status IN ('success','partial')",
                        path=db_path)
        done = any(datetime.fromisoformat(str(t).replace("Z", "+00:00")).astimezone(ET).date() == today
                   for t in runs["started_at_utc"])
        if not done:
            jobs.append("run")
    if now_et.time() >= _clock("NBA_EDGE_REPORT_AFTER_ET", "08:00"):
        sent = read_sql("SELECT 1 FROM notification_log WHERE key = ?", (report_key(today),), path=db_path)
        if sent.empty:
            jobs.append("report")
    # the daily run already includes the postgame stage
    jobs += ["monitor"] + ([] if "run" in jobs else ["postgame"]) + ["status"]
    return tuple(jobs)


def _mark_report(db_path=None, now=None) -> None:
    from nba_edge.db import get_connection
    day = (now or datetime.now(UTC)).astimezone(ET).date()
    with get_connection(db_path) as conn:
        conn.execute("INSERT OR IGNORE INTO notification_log(key, sent_at_utc) VALUES (?, ?)",
                     (report_key(day), datetime.now(UTC).isoformat(timespec="seconds")))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] not in GROUPS:
        print(f"usage: python -m nba_edge.cloud.job {{{'|'.join(GROUPS)}}}", file=sys.stderr)
        return 2
    jobs = GROUPS[argv[0]]
    required = ("db", "models") if NEEDS_MODELS & set(jobs) else ("db",)
    try:
        print("pull:", storage.pull(("db", "models", "market_models", "logs"), required=required), flush=True)
    except storage.StorageError as exc:
        _annotate("error", f"state download failed - nothing was run: {exc}")
        notify.send(*notify.failure_message(argv[0], {}, f"State download failed - nothing was run: {exc}"),
                    priority="high", tags="warning")
        return 1
    started = datetime.now(UTC).isoformat(timespec="seconds")
    if argv[0] == "auto":
        jobs = due_jobs()
        print("auto: due jobs ->", ", ".join(jobs), flush=True)

    from nba_edge import scheduler_job
    codes = {}
    for job in jobs:
        codes[job] = scheduler_job.main([job])
        print(f"job {job}: exit {codes[job]}", flush=True)
        if job == "status" and codes[job] == 1:  # health check: a data source is unavailable (not a crash)
            _annotate("warning", "status: at least one data source is unavailable")
            codes[job] = 0
        elif codes[job] == 4:
            _annotate("warning", f"{job}: partial - some operations failed (see logs/scheduler)")
        elif codes[job] == 6:
            _annotate("notice", f"{job}: refused - another job held the database lock")
        elif codes[job] not in OK_CODES:
            _annotate("error", f"{job}: failed with exit code {codes[job]}")
        if job == "report" and codes[job] == 0:
            _mark_report()

    if argv[0] in ("auto", "cycle", "run"):
        _leagues_cycle()
        _nba_gap_check()
        _nba_shadow()
    if "run" in jobs:                 # once a day, with the daily run
        _free_data_extras()

    try:
        print("push:", storage.push(("db", "logs")), flush=True)
    except storage.StorageError as exc:
        _annotate("error", f"state upload failed - this run's data is lost: {exc}")
        notify.send(*notify.failure_message(argv[0], codes, f"State upload failed - this run's data is lost: {exc}"),
                    priority="high", tags="warning")
        return 1
    ok = all(c in OK_CODES for c in codes.values())
    _notify(argv[0], jobs, codes, ok, started)
    return 0 if ok else 1


def _leagues_cycle() -> None:
    """Other leagues (NBA_EDGE_LEAGUES; the workflow default is all): refresh, settle, predict. A failure here is reported as a
    warning and never fails the NBA pipeline."""
    from nba_edge.leagues import daily
    failures = {}
    for league in daily.enabled_leagues():
        try:
            print(f"league {league}:", daily.cycle(league), flush=True)
        except Exception as exc:  # noqa: BLE001 - isolate other leagues from the NBA pipeline
            _annotate("warning", f"league {league}: {type(exc).__name__}: {exc}")
            failures[league] = f"{type(exc).__name__}: {exc}"
    _football_lineups(daily.enabled_leagues())
    try:   # data health: overdue games or failed refreshes -> one phone alert per league per day
        from nba_edge.leagues import health
        msg = health.alert_message(daily.enabled_leagues(), failures)
        # quiet hours: held, not marked sent, so the first run after quiet hours sends it
        if msg and not notify.quiet_now() and notify.send(msg[0], msg[1], priority="high", tags="warning",
                                                          page="data_collection"):
            health.mark_sent(msg[2])
    except Exception as exc:  # noqa: BLE001 - monitoring never breaks the pipeline
        _annotate("warning", f"league health check: {type(exc).__name__}: {exc}")


def _football_lineups(enabled) -> None:
    """Part 3: store football line-ups (ESPN match summaries, free) for matches about to start or just played.
    Collection only; no football probability uses them yet. NBA_EDGE_FOOTBALL_LINEUPS=off turns it off."""
    if os.environ.get("NBA_EDGE_FOOTBALL_LINEUPS", "on").strip().lower() in ("off", "0", "false", "no"):
        return
    try:
        from nba_edge.leagues import lineups
        for league in [lg for lg in enabled if lg in set(lineups.football_leagues())]:
            r = lineups.collect(league, max_games=15)
            if r.get("games"):
                print(f"football line-ups {league}:", r, flush=True)
    except Exception as exc:  # noqa: BLE001 - never breaks the pipeline
        _annotate("warning", f"football line-ups: {type(exc).__name__}: {exc}")


def _nba_gap_check() -> None:
    """NBA games that started with no prediction, or start soon without one -> a workflow warning every run and one
    phone alert per game (held in quiet hours, not marked sent, so the first run after quiet hours sends it)."""
    try:
        from nba_edge import missed_games
        msg = missed_games.gap_alert()
        if not msg:
            return
        _annotate("warning", f"NBA predictions missing: {msg[0]}")
        if notify.configured() and not notify.quiet_now() and notify.send(msg[0], msg[1], priority="high",
                                                                           tags="warning", page="prediction_tracker"):
            missed_games.mark_sent(msg[2])
    except Exception as exc:  # noqa: BLE001 - monitoring never breaks the pipeline
        _annotate("warning", f"NBA gap check: {type(exc).__name__}: {exc}")


def _nba_shadow() -> None:
    """Side-by-side check: when a challenger model is registered, it predicts every upcoming game the live model
    predicted (stored apart, never shown as a pick). Does nothing when no challenger is set."""
    try:
        from nba_edge import shadow
        res = shadow.predict_shadows()
        if res["challenger"]:
            print("challenger side-by-side:", {k: res[k] for k in ("challenger", "due", "saved")}, flush=True)
            for e in res["errors"][:3]:
                _annotate("warning", f"challenger {res['challenger']} {e['game_id']}: {e['error']}")
    except Exception as exc:  # noqa: BLE001 - monitoring never breaks the pipeline
        _annotate("warning", f"challenger side-by-side: {type(exc).__name__}: {exc}")


def _free_data_extras() -> None:
    """Free data that sharpens the evidence; a failure is a warning and never fails the NBA pipeline.
    * official NBA injury report as it stood before yesterday's games (US Eastern);
    * Pinnacle closing lines and today's prices from OddsPapi's free plan, only when NBA_EDGE_ODDSPAPI_KEY is set;
    * phone alerts for prices above Pinnacle's fair odds (NBA_EDGE_VALUE_ALERTS=off turns them off);
    * a few days of older injury reports per run (NBA_EDGE_INJURY_BACKFILL_SINCE, default 2025-10-21).
    NBA_EDGE_FREE_EXTRAS=off turns both off (the tests do, so they never touch the network)."""
    if os.environ.get("NBA_EDGE_FREE_EXTRAS", "on").strip().lower() in ("off", "0", "false", "no"):
        return
    try:
        from nba_edge.players import injury_reports
        day = datetime.now(UTC).astimezone(ET).date() - timedelta(days=1)
        print("injury reports:", injury_reports.collect_day(day), flush=True)
    except Exception as exc:  # noqa: BLE001 - optional data, isolated from the NBA pipeline
        _annotate("warning", f"injury reports: {type(exc).__name__}: {exc}")
    try:
        from nba_edge.markets import oddspapi
        print("pinnacle closes:", oddspapi.refresh(days=3), flush=True)
    except Exception as exc:  # noqa: BLE001
        _annotate("warning", f"pinnacle closes: {type(exc).__name__}: {exc}")
    try:   # today's prices at Pinnacle and your bookmakers: the value finder (budget-guarded)
        print("pinnacle today:", oddspapi.pregame(), flush=True)
    except Exception as exc:  # noqa: BLE001
        _annotate("warning", f"pinnacle today: {type(exc).__name__}: {exc}")
    try:   # value bets vs Pinnacle -> one phone message, each bet once; held in quiet hours
        if notify.configured() and not notify.quiet_now():
            from nba_edge.markets import value
            today = datetime.now(UTC).astimezone(ET).date()
            print("value alerts:", value.send_alerts(today), flush=True)
    except Exception as exc:  # noqa: BLE001
        _annotate("warning", f"value alerts: {type(exc).__name__}: {exc}")
    try:   # older injury reports, a few days per run, so injury impact can be tested
        from nba_edge.players import injury_impact
        print("injury backfill:", injury_impact.backfill(), flush=True)
    except Exception as exc:  # noqa: BLE001
        _annotate("warning", f"injury backfill: {type(exc).__name__}: {exc}")
    try:   # research log: football score model vs the current model on unseen games, every four weeks
        from nba_edge.leagues import score_experiment
        if score_experiment.due():
            res = score_experiment.run(progress=lambda m: None)
            print("score model experiments:", {k: (v[0], v[1]["verdict"]) for k, v in res.items()}, flush=True)
    except Exception as exc:  # noqa: BLE001 - research never breaks the pipeline
        _annotate("warning", f"score model experiment: {type(exc).__name__}: {exc}")
    try:   # research log: linked same-match legs vs multiplying them, every four weeks
        from nba_edge.leagues import linked_experiment
        if linked_experiment.due():
            res = linked_experiment.run(progress=lambda m: None)
            print("linked-leg experiments:", {k: (v[0], v[1]["verdict"]) for k, v in res.items()}, flush=True)
    except Exception as exc:  # noqa: BLE001 - research never breaks the pipeline
        _annotate("warning", f"linked-leg experiment: {type(exc).__name__}: {exc}")
    try:   # research log: NBA team and player points projections vs season averages, every four weeks
        from nba_edge import points
        if points.due():
            from nba_edge.players import projections
            res = {**points.run_experiment(), **projections.run_experiment()}
            print("points experiments:", {k: (v[0], v[1]["verdict"]) for k, v in res.items()}, flush=True)
    except Exception as exc:  # noqa: BLE001 - research never breaks the pipeline
        _annotate("warning", f"points experiment: {type(exc).__name__}: {exc}")
    try:   # research log: live football chances from half-time vs the half-time score table, every four weeks
        from nba_edge.leagues import live_experiment
        if live_experiment.due():
            res = live_experiment.run(progress=lambda m: None)
            print("live experiments:", {k: (v[0], v[1]["verdict"]) for k, v in res.items()}, flush=True)
    except Exception as exc:  # noqa: BLE001 - research never breaks the pipeline
        _annotate("warning", f"live experiment: {type(exc).__name__}: {exc}")


def _notify(group: str, jobs: tuple, codes: dict, ok: bool, started: str) -> None:
    if not notify.configured():
        return
    try:
        if not ok:
            notify.send(*notify.failure_message(group, codes), priority="high", tags="warning",
                        page="data_collection")
        if "run" in jobs or "predict" in jobs:
            msg = notify.predictions_message(started)
            if msg:
                notify.send(*msg, page="match_centre")
        quiet = notify.quiet_now()   # late night: skip alerts that are stale by morning, hold the rest
        if "monitor" in jobs and not quiet:
            msg = notify.pregame_message(started)
            if msg:
                notify.send(*msg, tags="hourglass", page="match_centre")
            from nba_edge.cloud import line_alerts
            msg = line_alerts.line_move_message()
            if msg and notify.send(*msg[:2], tags="chart_with_upwards_trend", page="market_movement"):
                line_alerts.mark_sent(msg[2])
                storage.push(("db",))  # keep the sent-alert record so the next cycle does not repeat it
        try:   # saved accumulators that have settled since the last run -> one message each (held in quiet hours)
            from nba_edge import accumulator
            from nba_edge.leagues import health
            sent = [] if quiet else [key for title, body, key in accumulator.settled_messages()
                                     if notify.send(title, body, tags="receipt", page="accumulator")]
            if sent:
                health.mark_sent(sent)
                storage.push(("db",))   # keep the sent record so the next run does not repeat it
        except Exception as exc:  # noqa: BLE001 - never break the pipeline over a notification
            print(f"accumulator results: {type(exc).__name__}: {exc}", flush=True)
        try:   # saved mixed SportyBet slips whose result came in -> one message each (held in quiet hours).
            # Reads mixed_slips.json only; the pipeline never writes it. The sent record lives in the database.
            if not quiet:
                from nba_edge import mixed_slip, mixed_slip_store
                from nba_edge.leagues import health
                sent = [key for title, body, key in mixed_slip.settled_messages(mixed_slip_store.load())
                        if notify.send(title, body, tags="receipt", page="mixed_slip")]
                if sent:
                    health.mark_sent(sent)
                    storage.push(("db",))   # keep the sent record so the next run does not repeat it
        except Exception as exc:  # noqa: BLE001 - never break the pipeline over a notification
            print(f"mixed slip results: {type(exc).__name__}: {exc}", flush=True)
        try:   # saved slips close to winning (no leg lost, one or two legs left) -> one message per stage (held in
            # quiet hours). Reads the saved slips only; the sent record lives in the database.
            if not quiet:
                from nba_edge import slip_reminders
                from nba_edge.leagues import health
                sent = [key for title, body, key in slip_reminders.messages()
                        if notify.send(title, body, tags="hourglass_flowing_sand", page="live_slips")]
                if sent:
                    health.mark_sent(sent)
                    storage.push(("db",))   # keep the sent record so the next run does not repeat it
        except Exception as exc:  # noqa: BLE001 - never break the pipeline over a notification
            print(f"slip reminders: {type(exc).__name__}: {exc}", flush=True)
        try:   # the day's risky football picks -> one message a day, from the first run after 6:00 in Ghana. The quiet
            # hours don't hold it: they follow US Eastern time and end at 13:00 in Ghana.
            from nba_edge import risky_picks
            from nba_edge.leagues import LEAGUES, daily, health
            football = any(LEAGUES[lg].get("three_way") for lg in daily.enabled_leagues())
            msg = risky_picks.phone_message() if football else None
            if msg and notify.send(*msg[:2], tags="soccer", page="risky_picks"):
                health.mark_sent([msg[2]])
                storage.push(("db",))   # keep the sent record so the next run does not repeat it
        except Exception as exc:  # noqa: BLE001 - never break the pipeline over a notification
            print(f"risky picks: {type(exc).__name__}: {exc}", flush=True)
        try:   # the surest tennis picks -> a message from the first run after 6:00 in Ghana, and one from 15:00 for the
            # matches that got their start time since then. As above, the quiet hours don't hold them.
            from nba_edge.leagues import TENNIS, daily, health, tennis
            msg = tennis.phone_message() if set(TENNIS) & set(daily.enabled_leagues()) else None
            if msg and notify.send(*msg[:2], tags="tennis", page="tennis"):
                health.mark_sent(msg[2])
                storage.push(("db",))   # keep the sent record so the next run does not repeat it
        except Exception as exc:  # noqa: BLE001 - never break the pipeline over a notification
            print(f"tennis picks: {type(exc).__name__}: {exc}", flush=True)
        if "run" in jobs:   # once a day: other leagues' picks for today
            from nba_edge.leagues import LEAGUES, TENNIS, daily, goals, messages
            enabled = daily.enabled_leagues()
            for league in enabled:
                if LEAGUES[league].get("three_way") or league in TENNIS:
                    continue   # soccer: one goals-screener message below instead of one per competition; tennis: above
                msg = messages.picks_message(league)
                if msg:
                    notify.send(*msg, tags="mortar_board", page="leagues")
            if any(LEAGUES[lg].get("three_way") for lg in enabled):
                msg = goals.goals_message()
                if msg:
                    notify.send(*msg, tags="soccer", page="goals_screener")
        if "report" in jobs:   # one morning briefing (yesterday + today's best); NBA_EDGE_NTFY_BRIEFING=off: results
            msg = notify.morning_message() if notify.briefing_enabled() else notify.results_message()
            if msg:
                notify.send(*msg, tags="bar_chart", page="performance_record")
            if datetime.now(notify.ET).weekday() == 0:  # Monday: last week's summary
                msg = notify.weekly_message()
                if msg:
                    notify.send(*msg, tags="calendar", page="performance_record")
    except Exception as exc:  # notifications never fail the job
        print(f"notification failed: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
