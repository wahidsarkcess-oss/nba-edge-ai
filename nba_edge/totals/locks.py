"""Pipeline lock for totals maintenance operations (migration, manual odds import).

Same table and semantics as scheduled jobs (``pipeline_locks``, name 'daily'): refused while an unexpired lock is
held; an expired lock is taken over; released on exit (also on error). Implemented here rather than through the
orchestrator so these operations never execute other, newer orchestrator code against the live database.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

LOCK_NAME = "daily"
LOCK_MINUTES = 30


class LockHeld(RuntimeError):
    pass


def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def lock_status(db: Path) -> dict:
    with sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True) as conn:
        row = conn.execute("SELECT job, expires_at_utc FROM pipeline_locks WHERE name=?", (LOCK_NAME,)).fetchone()
    held = bool(row and row[1] > _iso(datetime.now(UTC)))
    return {"held": held, "job": row[0] if row else None, "expires_at_utc": row[1] if row else None}


@contextmanager
def pipeline_lock(db: Path, job: str, log=print):
    token = uuid.uuid4().hex
    conn = sqlite3.connect(Path(db), timeout=30, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT job, expires_at_utc FROM pipeline_locks WHERE name=?", (LOCK_NAME,)).fetchone()
        now = datetime.now(UTC)
        if row and row[1] > _iso(now):
            conn.execute("ROLLBACK")
            raise LockHeld(f"pipeline job '{row[0]}' holds the lock until {row[1]}; {job} not started")
        conn.execute("INSERT OR REPLACE INTO pipeline_locks(name, holder, job, acquired_at_utc, expires_at_utc) "
                     "VALUES (?,?,?,?,?)", (LOCK_NAME, token, job, _iso(now), _iso(now + timedelta(minutes=LOCK_MINUTES))))
        conn.execute("COMMIT")
        log(f"[lock] pipeline lock held by {job} ({token[:8]})")
        try:
            yield token
        finally:
            conn.execute("DELETE FROM pipeline_locks WHERE name=? AND holder=?", (LOCK_NAME, token))
            log("[lock] released")
    finally:
        conn.close()
