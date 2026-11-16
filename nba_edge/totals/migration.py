"""Explicit, additive migration that installs a totals schema unit.

Units: ``schema`` (Phase D tracking tables, the default) and ``comparison_schema`` (Phase E4 market comparisons,
requires the Phase D unit). A unit is a module with SCHEMA_KEY, TABLES, VIEWS, TRIGGERS, DDL_STATEMENTS, apply(),
is_applied() and optionally REQUIRES (prerequisite units) and BACKUP_LABEL.

    plan(db)    read-only: path, size, integrity, pipeline lock state, running jobs, objects to create, conflicts
    apply(db)   1. take the pipeline lock (same table and semantics as scheduled jobs; refused if a job holds it)
                2. fresh SQLite backup while the lock is held (online backup API) -> integrity_check + identical
                   row counts; then ``sanitise_backup``: on a separate COPY of that snapshot remove exactly this
                   migration's own lock row (all five lock columns must match), verify the copy differs from the
                   snapshot only by that row, and certify that clean copy (sha256 + size) as the backup. On failure
                   the migration aborts; the snapshot stays as ``*.unsanitised.db`` and any partial copy is renamed
                   ``*.FAILED-not-a-backup.db`` - neither is reported as a backup
                3. CREATE ... IF NOT EXISTS for the totals objects only, in ONE transaction
                4. verify: integrity_check, every pre-existing table's row count unchanged, winner predictions and
                   market assessments byte-identical (digest), totals objects present
                5. release the lock

The lock is implemented here (not via the orchestrator) so applying the migration never runs other new code
against the live database.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import uuid
from contextlib import closing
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


class BackupSanitisationError(RuntimeError):
    pass


def _ro(path: Path) -> sqlite3.Connection:
    """Read-only view of a closed BACKUP file (immutable: no -wal/-shm side files; never used for the live DB)."""
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro&immutable=1", uri=True)


def _schema_rows(conn) -> list[tuple]:
    return conn.execute("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name").fetchall()


def _table_digests(conn) -> dict[str, str]:
    """Content digest of every table, rows ordered by all columns (independent of rowid / physical order)."""
    out = {}
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' "
                                         "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    for t in tables:
        cols = ", ".join(f'"{r[1]}"' for r in conn.execute(f'PRAGMA table_info("{t}")'))
        h = hashlib.sha256()
        for row in conn.execute(f'SELECT * FROM "{t}" ORDER BY {cols}'):
            h.update(repr(tuple(row)).encode())
        out[t] = h.hexdigest()
    return out


LOCK_COLUMNS = ("name", "holder", "job", "acquired_at_utc", "expires_at_utc")


def _lock_rows(conn) -> list[tuple]:
    return sorted(conn.execute(f"SELECT {', '.join(LOCK_COLUMNS)} FROM pipeline_locks").fetchall())


def sanitise_backup(snapshot: Path, target: Path, lock: dict, live_db: Path) -> dict:
    """Copy ``snapshot`` (a backup taken while ``lock`` was held) to ``target`` and remove exactly that lock row from
    the COPY. ``snapshot`` is opened read-only and never changed; the live database is never opened here.

    Refuses (BackupSanitisationError) if a path is the live database, ``target`` already exists, the exact lock row
    (name, holder, job, acquired_at_utc AND expires_at_utc) is not in the snapshot, the delete does not remove exactly
    one row, or the cleaned copy differs from the snapshot by anything other than that one row."""
    snapshot, target, live = Path(snapshot).resolve(), Path(target).resolve(), Path(live_db).resolve()
    if live in (snapshot, target) or (live.exists() and snapshot.exists() and os.path.samefile(live, snapshot)):
        raise BackupSanitisationError("refused: sanitisation must never operate on the live database")
    if target.exists():
        raise BackupSanitisationError(f"refused: {target} already exists")
    ident = tuple(lock[c] for c in LOCK_COLUMNS)
    with closing(_ro(snapshot)) as src:
        src_schema, src_digests, src_locks = _schema_rows(src), _table_digests(src), _lock_rows(src)
        if ident not in src_locks:
            raise BackupSanitisationError("refused: this migration's exact lock row is not in the backup snapshot")
        with closing(sqlite3.connect(target)) as dst:
            src.backup(dst)
    with closing(sqlite3.connect(target, isolation_level=None)) as b:
        b.execute("BEGIN IMMEDIATE")
        n = b.execute(f"DELETE FROM pipeline_locks WHERE {' AND '.join(c + ' = ?' for c in LOCK_COLUMNS)}",
                      ident).rowcount
        if n != 1:
            b.execute("ROLLBACK")
            raise BackupSanitisationError(f"refused: lock delete on the backup copy affected {n} rows, expected 1")
        b.execute("COMMIT")
    with closing(_ro(target)) as c:
        schema_ok = _schema_rows(c) == src_schema
        digests = _table_digests(c)
        locks = _lock_rows(c)
        integrity = c.execute("PRAGMA integrity_check").fetchone()[0]
    expected_locks = [r for r in src_locks if r != ident]
    others_equal = ({t: d for t, d in digests.items() if t != "pipeline_locks"}
                    == {t: d for t, d in src_digests.items() if t != "pipeline_locks"})
    leftovers = [s for s in ("-wal", "-shm") if Path(str(target) + s).exists()]
    if not (schema_ok and others_equal and locks == expected_locks and integrity == "ok") or leftovers:
        raise BackupSanitisationError(
            f"sanitised backup verification failed: schema_equal={schema_ok} other_tables_equal={others_equal} "
            f"lock_rows_ok={locks == expected_locks} integrity={integrity} leftover_files={leftovers}")
    return {"removed_lock": dict(zip(LOCK_COLUMNS, ident)), "other_lock_rows_kept": len(expected_locks),
            "tables_compared": len(digests), "integrity": integrity}


def _raw_backup(conn: sqlite3.Connection, path: Path) -> None:
    with closing(sqlite3.connect(path)) as dst:
        conn.backup(dst)


def _expected_objects(unit) -> dict[str, tuple]:
    return {"table": tuple(unit.TABLES), "view": tuple(unit.VIEWS), "index": tuple(getattr(unit, "INDEXES", ())),
            "trigger": tuple(unit.TRIGGERS)}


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
        marker = bool("schema_meta" in names and conn.execute("SELECT 1 FROM schema_meta WHERE key = ?",
                                                              (unit.SCHEMA_KEY,)).fetchone())
    objects = {kind: [{"name": n, "exists": names.get(n) == kind, "found_type": names.get(n)} for n in ns]
               for kind, ns in _expected_objects(unit).items() if ns}
    objects["schema_marker"] = [{"name": f"schema_meta:{unit.SCHEMA_KEY}", "exists": marker, "found_type": None}]
    flat = [(kind, o) for kind, objs in objects.items() for o in objs]
    lock_active = bool(lock and lock[3] > _iso(now))
    return {"unit": unit.SCHEMA_KEY, "missing_prerequisites": missing, "database": str(db), "size_bytes": db.stat().st_size, "integrity": integrity, "tables": len(counts),
            "lock": {"held": lock_active, "holder_job": lock[1] if lock else None,
                     "expires_at_utc": lock[3] if lock else None},
            "runs_marked_running": [tuple(r) for r in running],
            "objects": objects,
            "already_present": [o["name"] for _, o in flat if o["exists"]],
            "to_create": [o["name"] for _, o in flat if not o["exists"] and not o["found_type"]],
            "name_conflicts": [o["name"] for k, o in flat if o["found_type"] and o["found_type"] != k],
            "additive_only": True, "statements": len(unit.DDL_STATEMENTS)}


def apply(db_path: Path | None = None, backup_dir: Path | None = None, log=print, unit=schema) -> dict:
    db = Path(db_path or get_db_path()).resolve()
    stamp = _now()
    token = uuid.uuid4().hex
    t_lock = _now()
    lock = {"name": LOCK_NAME, "holder": token, "job": "totals_migration", "acquired_at_utc": _iso(t_lock),
            "expires_at_utc": _iso(t_lock + timedelta(minutes=LOCK_MINUTES))}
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
                     "VALUES (?,?,?,?,?)", tuple(lock[c] for c in LOCK_COLUMNS))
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
            raw = bdir / f"nba_edge_pre_{label}.unsanitised.db"     # snapshot incl. this lock row; NOT a restore point
            work = bdir / f"nba_edge_pre_{label}.sanitising.db"
            _raw_backup(conn, raw)
            with closing(_ro(raw)) as b:
                ib, cb = b.execute("PRAGMA integrity_check").fetchone()[0], _counts(b)
            il, before = conn.execute("PRAGMA integrity_check").fetchone()[0], _counts(conn)
            if ib != "ok" or il != "ok" or cb != before:
                raise RuntimeError(f"backup verification failed (backup {ib}, live {il}, counts equal {cb == before})")
            try:
                san = sanitise_backup(raw, work, lock, db)
            except Exception:
                if work.exists():
                    work.rename(work.with_name(f"nba_edge_pre_{label}.FAILED-not-a-backup.db"))
                raise
            work.rename(bpath)
            raw.unlink()
            bsha, bsize = hashlib.sha256(bpath.read_bytes()).hexdigest(), bpath.stat().st_size
            log(f"[backup] {bpath} sha256 {bsha} size {bsize}; integrity ok; {len(cb)} tables; this migration's "
                f"lock row removed from the backup copy only")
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
            return {"backup": str(bpath), "backup_sha256": bsha, "backup_size_bytes": bsize,
                    "backup_sanitisation": san, "integrity": ic, "new_tables": new,
                    "existing_tables_unchanged": True, "digests_unchanged": True}
        finally:
            conn.execute("DELETE FROM pipeline_locks WHERE name=? AND holder=?", (LOCK_NAME, token))
            log("[lock] released")
    finally:
        conn.close()
