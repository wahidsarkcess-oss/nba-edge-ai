"""Late-run watch: notices when today's daily pipeline run has not happened, starts it and tells the phone.

    python -m nba_edge.cloud.run_watch          (.github/workflows/run-watch.yml, several times every afternoon)

Why: every other alert is sent by the pipeline itself, so when GitHub never starts the pipeline nothing says so. On
Dec 21 2026 the 15:07 UTC slot was skipped and tonight's ten games had no predictions until the run was started by hand
at 20:40. This check runs in its own workflow and only reads the database: it changes no prediction and uploads nothing.

What it does once the daily run is overdue (``LATE_AFTER_ET``):
  * a pipeline run is queued or running     nothing: wait for it
  * no run has started since the due time   start one ("late"); if a later check finds that one still has not
                                            started, say so once more ("stuck")
  * runs ended but the daily run did not    start one more, once ("failed")
  * the daily run is done                   nothing, or "all good now" if an alert went out earlier today
Each message is sent at most once a day. The state file is carried between checks by the workflow's cache; if it is
lost, the worst case is a repeated message.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from nba_edge.cloud import notify, storage
from nba_edge.cloud.job import ET, due_jobs
from nba_edge.db import read_sql

GHANA = ZoneInfo("Africa/Accra")
WORKFLOW = "pipeline.yml"
DUE_ET = time(10, 0)             # the daily run is due from here (job.due_jobs)
LATE_AFTER_ET = time(11, 15)     # and late from here: GitHub often starts a slot an hour or two late
ACTIVE = {"queued", "in_progress", "waiting", "requested", "pending"}


# ---------------------------------------------------------------- the decision (pure)
def decide(now: datetime, daily_due: bool, runs: list[dict], sent: set[str]) -> dict:
    """{"kind": what to report or None, "start": start a pipeline run, "why": for the log}.

    ``runs``: today's pipeline runs from GitHub ({"status", "created_at"}); ``sent``: kinds reported today."""
    et = now.astimezone(ET)
    if not daily_due:
        back = bool(sent & {"late", "stuck", "failed"}) and "recovered" not in sent
        return {"kind": "recovered" if back else None, "start": False, "why": "the daily run is done or not due yet"}
    if et.time() < LATE_AFTER_ET:
        return {"kind": None, "start": False, "why": "the daily run is due but not late yet"}
    due = datetime.combine(et.date(), DUE_ET, ET)
    since = [r for r in runs if _ts(r["created_at"]) >= due]
    if any(r["status"] in ACTIVE for r in runs):
        return {"kind": None, "start": False, "why": "a pipeline run is queued or running"}
    if since:
        first = "failed" not in sent
        return {"kind": "failed" if first else None, "start": first, "why": "runs ended without a finished daily run"}
    if "late" not in sent:
        return {"kind": "late", "start": True, "why": "no pipeline run has started since the daily run was due"}
    first = "stuck" not in sent
    return {"kind": "stuck" if first else None, "start": first, "why": "the run started by the last check never appeared"}


def _ts(x: str) -> datetime:
    return datetime.fromisoformat(str(x))


# ---------------------------------------------------------------- the message
def tonight(now: datetime, db_path=None) -> dict:
    """NBA games starting in the next 16 hours: {"games", "missing", "first"} (first start time)."""
    f = read_sql("SELECT tipoff_utc, game_id IN (SELECT game_id FROM predictions WHERE game_id IS NOT NULL) AS has "
                 "FROM fixtures WHERE status = 'scheduled' AND tipoff_utc IS NOT NULL", path=db_path)
    f["t"] = pd.to_datetime(f["tipoff_utc"], utc=True, errors="coerce")
    f = f[(f["t"] > now) & (f["t"] <= now + timedelta(hours=16))]
    return {"games": len(f), "missing": int((f["has"] == 0).sum()), "first": f["t"].min() if len(f) else None}


def message(kind: str, games: dict, started: bool) -> tuple[str, str]:
    link = f"[Open the Data pipeline page](https://github.com/{storage._repo()}/actions/workflows/{WORKFLOW})"
    n, miss = games["games"], games["missing"]
    first = f", the first at {games['first'].astimezone(GHANA):%H:%M} Ghana time" if games["first"] is not None else ""
    if kind == "recovered":
        body = "Today's daily run has finished." + (f" NBA games tonight with predictions: {n - miss} of {n}." if n else "")
        return "✅ Daily run finished", body
    state = (f"{miss} of {n} NBA games tonight have no prediction yet{first}." if miss else
             f"All {n} NBA games tonight already have predictions." if n else "There are no NBA games tonight.")
    if kind == "late":
        title, what = "⏰ Daily run is late", "Today's data update never started."
    elif kind == "stuck":
        title, what = "🚨 Daily run still not started", "The run that was started for you has not appeared on GitHub."
    else:
        title, what = "🚨 Daily run did not finish", "The pipeline ran today, but the daily run failed."
    done = f"It has been started for you{'' if kind == 'late' else ' again'}, so there is nothing to do unless another message comes." if started else (
        f"It could not be started automatically. {link}, tap Run workflow, keep `auto` and run it.")
    return title, f"{what} {state}\n\n{done}" + (f"\n\n{link}" if started and kind != "late" else "")


# ---------------------------------------------------------------- GitHub
def todays_runs(now: datetime) -> list[dict]:
    since = datetime.combine(now.astimezone(ET).date(), time(0), ET).astimezone(UTC)
    r = requests.get(f"{storage.API}/repos/{storage._repo()}/actions/workflows/{WORKFLOW}/runs",
                     params={"per_page": 100, "created": f">={since:%Y-%m-%dT%H:%M:%SZ}"}, headers=storage._headers(),
                     timeout=30)
    r.raise_for_status()
    return [{"status": x["status"], "created_at": x["created_at"]} for x in r.json()["workflow_runs"]]


def start_run() -> bool:
    try:
        r = requests.post(f"{storage.API}/repos/{storage._repo()}/actions/workflows/{WORKFLOW}/dispatches",
                          json={"ref": "main", "inputs": {"job": "auto"}}, headers=storage._headers(), timeout=30)
    except requests.RequestException as exc:
        print(f"start failed: {type(exc).__name__}", flush=True)
        return False
    print(f"start: HTTP {r.status_code}", flush=True)
    return r.status_code < 300


# ---------------------------------------------------------------- state between checks
def _state_path() -> Path:
    return Path(os.environ.get("NBA_EDGE_WATCH_STATE") or "run_watch_state.json")


def read_sent(day: str) -> set[str]:
    try:
        d = json.loads(_state_path().read_text(encoding="utf-8"))
        return {str(k) for k in d["sent"]} if d.get("day") == day else set()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return set()


def main(now: datetime | None = None) -> int:
    now = now or datetime.now(UTC)
    day = now.astimezone(ET).date().isoformat()
    sent = read_sent(day)
    storage.pull(("db",))
    plan = decide(now, "run" in due_jobs(now=now), todays_runs(now), sent)
    print(f"{now:%Y-%m-%d %H:%M} UTC: {plan['why']} -> {plan['kind'] or 'no message'}", flush=True)
    started = start_run() if plan["start"] else False
    if plan["kind"]:
        ok = notify.send(*message(plan["kind"], tonight(now), started), page="terminal_overview",
                         priority="default" if plan["kind"] == "recovered" or started and plan["kind"] == "late" else "high",
                         tags="white_check_mark" if plan["kind"] == "recovered" else "warning")
        print(f"phone message: {'sent' if ok else 'NOT sent'}", flush=True)
        if ok or started:   # an unsent message with nothing started is tried again at the next check
            _state_path().write_text(json.dumps({"day": day, "sent": sorted(sent | {plan["kind"]})}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
