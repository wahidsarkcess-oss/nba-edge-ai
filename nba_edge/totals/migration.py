"""Explicit, additive migration that installs a totals schema unit.

Units: ``schema`` (Phase D tracking tables, the default) and ``comparison_schema`` (Phase E4 market comparisons,
requires the Phase D unit). A unit is a module with SCHEMA_KEY, TABLES, VIEWS, TRIGGERS, DDL_STATEMENTS, apply(),
is_applied() and optionally REQUIRES (prerequisite units) and BACKUP_LABEL.

    plan(db)    read-only: path, size, integrity, pipeline lock state, running jobs, objects to create, conflicts
    apply(db)   1. take the pipeline lock (same table and semantics as scheduled jobs; refused if a job holds it)
                2. fresh SQLite backup (online backup API) -> integrity_check + identical row counts
                3. CREATE ... IF NOT EXISTS for the totals objects only, in ONE transaction
                4. verify: integrity_check, every pre-existing table's row count unchanged, winner predictions and
                   market assessments byte-identical (digest), totals objects present
                5. release the lock

The lock is implemented here (not via the orchestrator) so applying the migration never runs other new code
against the live database.
"""

from __future__ import annotations

import hashlib
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from nba_edge.config import DATA_DIR, get_db_path
from nba_edge.totals import comparison_schema, schema

UNITS = {"tracking": schema, "comparisons": comparison_schema}

LOCK_NAME = "daily"
LOCK_MINUTES = 30


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _counts(conn) -> dict:
    names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    return {n: conn.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] for n in sorted(names)}


def _digest(conn, table: str, key: str) -> str | None:
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
        return None
    h = hashlib.sha256()
    for row in conn.execute(f'SELECT * FROM "{table}" ORDER BY {key}'):
        h.update(repr(tuple(row)).encode())
    return h.hexdigest()


def _missing_prerequisites(conn, unit) -> list[str]:
    return [r.SCHEMA_KEY for r in getattr(unit, "REQUIRES", ()) if not r.is_applied(conn)]


def plan(db_path: Path | None = None, now: datetime | None = None, unit=schema) -> dict:
    db = Path(db_path or get_db_path()).resolve()
    now = now or _now()
    with sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True) as conn:
        names = {r[0]: r[1] for r in conn.execute("SELECT name, type FROM sqlite_master")}
        lock = conn.execute("SELECT holder, job, acquired_at_utc, expires_at_utc FROM pipeline_locks WHERE name=?",
                            (LOCK_NAME,)).fetchone() if "pipeline_locks" in names else None
        running = conn.execute("SELECT run_id, job, started_at_utc FROM pipeline_runs WHERE status='running'") \
            .fetchall() if "pipeline_runs" in names else []
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        counts = _counts(conn)
        missing = _missing_prerequisites(conn, unit)
    wanted = list(unit.TABLES) + list(unit.VIEWS) + list(unit.TRIGGERS)
    lock_active = bool(lock and lock[3] > _iso(now))
    return {"unit": unit.SCHEMA_KEY, "missing_prerequisites": missing, "database": str(db), "size_bytes": db.stat().st_size, "integrity": integrity, "tables": len(counts),
            "lock": {"held": lock_active, "holder_job": lock[1] if lock else None,
                     "expires_at_utc": lock[3] if lock else None},
            "runs_marked_running": [tuple(r) for r in running],
            "already_present": [n for n in wanted if n in names], "to_create": [n for n in wanted if n not in names],
            "name_conflicts": [n for n in wanted if n in names and names[n] not in ("table", "view", "trigger")],
            "additive_only": True, "statements": len(unit.DDL_STATEMENTS)}


def apply(db_path: Path | None = None, backup_dir: Path | None = None, log=print, unit=schema) -> dict:
    db = Path(db_path or get_db_path()).resolve()
    stamp = _now()
    token = uuid.uuid4().hex
    conn = sqlite3.connect(db, timeout=30, isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        # 1. pipeline lock
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT job, expires_at_utc FROM pipeline_locks WHERE name=?", (LOCK_NAME,)).fetchone()
        if row and row[1] > _iso(_now()):
            conn.execute("ROLLBACK")
            raise RuntimeError(f"pipeline job '{row[0]}' holds the lock until {row[1]}; migration not started")
        conn.execute("INSERT OR REPLACE INTO pipeline_locks(name, holder, job, acquired_at_utc, expires_at_utc) "
                     "VALUES (?,?,?,?,?)", (LOCK_NAME, token, "totals_migration", _iso(_now()),
                                             _iso(_now() + timedelta(minutes=LOCK_MINUTES))))
        conn.execute("COMMIT")
        log(f"[lock] pipeline lock held by totals_migration ({token[:8]})")
        try:
            missing = _missing_prerequisites(conn, unit)
            if missing:
                raise RuntimeError(f"prerequisite schema not installed: {missing}; migration not started")
            # 2. backup + integrity
            label = getattr(unit, "BACKUP_LABEL", "totals_migration")
            bdir = backup_dir or (DATA_DIR / "backups" / f"{label}_{stamp:%Y%m%d-%H%M%S}Z")
            bdir.mkdir(parents=True, exist_ok=False)
            bpath = bdir / f"nba_edge_pre_{label}.db"
            with sqlite3.connect(bpath) as dst:
                conn.backup(dst)
            with sqlite3.connect(f"{bpath.resolve().as_uri()}?mode=ro", uri=True) as b:
                ib, cb = b.execute("PRAGMA integrity_check").fetchone()[0], _counts(b)
            il, before = conn.execute("PRAGMA integrity_check").fetchone()[0], _counts(conn)
            if ib != "ok" or il != "ok" or cb != before:
                raise RuntimeError(f"backup verification failed (backup {ib}, live {il}, counts equal {cb == before})")
            bsha = hashlib.sha256(bpath.read_bytes()).hexdigest()
            log(f"[backup] {bpath} sha256 {bsha}; integrity ok; {len(cb)} tables, identical row counts")
            dig = {t: _digest(conn, t, k) for t, k in (("predictions", "prediction_id"),
                                                        ("market_assessments", "assessment_id"),
                                                        ("team_games", "game_id, team_id"))}
            # 3. additive DDL in one transaction
            conn.execute("BEGIN IMMEDIATE")
            try:
                unit.apply(conn, _iso(_now()))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            # 4. verification
            after = _counts(conn)
            changed = {t: (before[t], after.get(t)) for t in before if after.get(t) != before[t]}
            # the only expected change to an existing table: the migration marker in schema_meta
            marker = conn.execute("SELECT 1 FROM schema_meta WHERE key=?", (unit.SCHEMA_KEY,)).fetchone()
            if changed.get("schema_meta") == (before["schema_meta"], before["schema_meta"] + 1) and marker:
                changed.pop("schema_meta")
            dig2 = {t: _digest(conn, t, k) for t, k in (("predictions", "prediction_id"),
                                                         ("market_assessments", "assessment_id"),
                                                         ("team_games", "game_id, team_id"))}
            ic = conn.execute("PRAGMA integrity_check").fetchone()[0]
            if changed or dig != dig2 or ic != "ok" or not unit.is_applied(conn):
                raise RuntimeError(f"post-migration verification failed: changed={changed} digests_equal="
                                   f"{dig == dig2} integrity={ic}")
            new = sorted(set(after) - set(before))
            log(f"[verify] integrity ok; existing tables unchanged; new tables {new}")
            return {"backup": str(bpath), "backup_sha256": bsha, "integrity": ic, "new_tables": new,
                    "existing_tables_unchanged": True, "digests_unchanged": True}
        finally:
            conn.execute("DELETE FROM pipeline_locks WHERE name=? AND holder=?", (LOCK_NAME, token))
            log("[lock] released")
    finally:
        conn.close()
