"""GitHub Actions entry point: pull state -> run the existing scheduler jobs -> push state.

    python -m nba_edge.cloud.job run       daily pipeline (prepare -> predict -> assess -> results/settle)
    python -m nba_edge.cloud.job cycle     monitor + postgame + status (all self-gating; run every 30-120 min)
    python -m nba_edge.cloud.job report    daily report

The jobs themselves are unchanged (``nba_edge.scheduler_job``, same logs and exit codes). The workflow's
concurrency group guarantees one job at a time, and the database lock still refuses overlaps.

Safety: nothing runs unless the database was downloaded, so an empty database can never be uploaded over
the stored one. State is uploaded after the jobs even when a job failed (failures are recorded in the DB).
Exit code: 0 when every job ended 0 (success/skipped), 4 (partial) or 6 (refused: another job held the lock);
1 for storage problems or a failed job (exit 1/3), so the workflow run is marked failed.
"""

from __future__ import annotations

import sys

from datetime import UTC, datetime

from nba_edge.cloud import notify, storage

GROUPS = {"run": ("run",), "cycle": ("monitor", "postgame", "status"), "report": ("report",),
          "prepare": ("prepare",), "predict": ("predict",), "monitor": ("monitor",), "postgame": ("postgame",),
          "status": ("status",)}
NEEDS_MODELS = {"run", "predict"}
OK_CODES = {0, 4, 6}


def _annotate(level: str, msg: str) -> None:
    print(f"::{level}::{msg}", flush=True)  # GitHub Actions annotation; plain text elsewhere


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] not in GROUPS:
        print(f"usage: python -m nba_edge.cloud.job {{{'|'.join(GROUPS)}}}", file=sys.stderr)
        return 2
    jobs = GROUPS[argv[0]]
    required = ("db", "models") if NEEDS_MODELS & set(jobs) else ("db",)
    try:
        print("pull:", storage.pull(("db", "models", "logs"), required=required), flush=True)
    except storage.StorageError as exc:
        _annotate("error", f"state download failed - nothing was run: {exc}")
        notify.send(*notify.failure_message(argv[0], {}, f"State download failed - nothing was run: {exc}"),
                    priority="high", tags="warning")
        return 1
    started = datetime.now(UTC).isoformat(timespec="seconds")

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


def _notify(group: str, jobs: tuple, codes: dict, ok: bool, started: str) -> None:
    if not notify.configured():
        return
    try:
        if not ok:
            notify.send(*notify.failure_message(group, codes), priority="high", tags="warning")
        if "run" in jobs or "predict" in jobs:
            msg = notify.predictions_message(started)
            if msg:
                notify.send(*msg)
        if "monitor" in jobs:
            msg = notify.pregame_message(started)
            if msg:
                notify.send(*msg, tags="hourglass")
            from nba_edge.cloud import line_alerts
            msg = line_alerts.line_move_message()
            if msg and notify.send(*msg[:2], tags="chart_with_upwards_trend"):
                line_alerts.mark_sent(msg[2])
                storage.push(("db",))  # keep the sent-alert record so the next cycle does not repeat it
        if "report" in jobs:
            msg = notify.results_message()
            if msg:
                notify.send(*msg, tags="bar_chart")
            if datetime.now(notify.ET).weekday() == 0:  # Monday: last week's summary
                msg = notify.weekly_message()
                if msg:
                    notify.send(*msg, tags="calendar")
    except Exception as exc:  # notifications never fail the job
        print(f"notification failed: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
