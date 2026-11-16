"""Migration backup safety: the backup is taken while the pipeline lock is held, and the certified backup is a
clean restore point without this migration's own lock row. Temporary databases only."""

import hashlib
import re
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nba_edge.config import DEFAULT_DB_PATH
from nba_edge.totals import comparison_schema, migration, schema

COMP = migration.UNITS["comparisons"]


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _q(db, sql, args=()):
    with closing(sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True)) as c:
        return c.execute(sql, args).fetchall()


def _qb(path, sql, args=()):
    """Read a closed BACKUP file without creating -wal/-shm side files."""
    with closing(migration._ro(path)) as c:
        return c.execute(sql, args).fetchall()


def _objects(db):
    return {r[0] for r in _q(db, "SELECT name FROM sqlite_master")}


@pytest.fixture
def tracked(league_db, tmp_path):
    """Temporary database with the Phase D tracking unit installed (the E4 prerequisite)."""
    migration.apply(league_db, backup_dir=tmp_path / "phase_d", log=lambda m: None)
    return league_db


def _lock(holder="h" * 32, name="daily", job="totals_migration"):
    t = datetime.now(UTC)
    return {"name": name, "holder": holder, "job": job, "acquired_at_utc": _iso(t),
            "expires_at_utc": _iso(t + timedelta(minutes=30))}


def _snapshot_with_locks(src_db, path, locks):
    shutil.copyfile(src_db, path)
    with closing(sqlite3.connect(path)) as c:
        c.execute("DELETE FROM pipeline_locks")
        for lk in locks:
            c.execute("INSERT INTO pipeline_locks(name, holder, job, acquired_at_utc, expires_at_utc) VALUES "
                      "(?,?,?,?,?)", tuple(lk[k] for k in migration.LOCK_COLUMNS))
        c.commit()
    return path


# ---------------------------------------------------------------- apply(): lock held, clean certified backup

def test_backup_is_taken_under_the_lock_and_the_live_lock_stays_until_release(tracked, tmp_path, monkeypatch):
    seen = {}
    real_raw, real_san = migration._raw_backup, migration.sanitise_backup

    def raw_backup(conn, path):
        seen["live_lock_at_backup"] = _q(tracked, "SELECT holder, job FROM pipeline_locks")
        real_raw(conn, path)

    def sanitise(snapshot, target, lock, live_db):
        seen["lock"] = lock
        seen["snapshot_locks"] = _qb(snapshot, "SELECT holder FROM pipeline_locks")
        with closing(migration._ro(snapshot)) as c:
            seen["snapshot_digests"] = migration._table_digests(c)
        out = real_san(snapshot, target, lock, live_db)
        seen["live_lock_after_sanitising"] = _q(tracked, "SELECT holder FROM pipeline_locks")
        return out

    def log(msg):
        if msg.startswith("[verify]"):                       # after the DDL, before release
            seen["live_lock_at_verify"] = _q(tracked, "SELECT holder FROM pipeline_locks")

    monkeypatch.setattr(migration, "_raw_backup", raw_backup)
    monkeypatch.setattr(migration, "sanitise_backup", sanitise)
    r = migration.apply(tracked, backup_dir=tmp_path / "c", log=log, unit=COMP)
    holder = seen["lock"]["holder"]
    assert re.fullmatch(r"[0-9a-f]{32}", holder)
    assert seen["live_lock_at_backup"] == [(holder, "totals_migration")]          # 1. lock held during backup
    assert seen["snapshot_locks"] == [(holder,)]                                   # snapshot contains it
    assert seen["live_lock_after_sanitising"] == [(holder,)]                       # live lock untouched
    assert seen["live_lock_at_verify"] == [(holder,)]                              # held through the migration
    assert _q(tracked, "SELECT * FROM pipeline_locks") == []                       # released normally
    assert r["backup_sanitisation"]["removed_lock"] == seen["lock"]
    # backup = snapshot minus exactly that row
    bk = Path(r["backup"])
    with closing(migration._ro(bk)) as c:
        dig = migration._table_digests(c)
    assert {t: d for t, d in dig.items() if t != "pipeline_locks"} == \
        {t: d for t, d in seen["snapshot_digests"].items() if t != "pipeline_locks"}
    assert _qb(bk, "SELECT * FROM pipeline_locks") == []
    assert _qb(bk, "PRAGMA integrity_check") == [("ok",)]
    # hash and size describe the final file; no intermediate or side files remain
    assert r["backup_sha256"] == hashlib.sha256(bk.read_bytes()).hexdigest()
    assert r["backup_size_bytes"] == bk.stat().st_size
    assert sorted(p.name for p in bk.parent.iterdir()) == [bk.name]
    assert "totals_market_comparisons" not in {r[0] for r in _qb(bk, "SELECT name FROM sqlite_master")}
    assert "totals_market_comparisons" in _objects(tracked)


def test_phase_d_backup_naming_and_result_remain_compatible(league_db, tmp_path, monkeypatch):
    monkeypatch.setattr(migration, "DATA_DIR", tmp_path / "data")       # default location, inside the test folder
    r = migration.apply(league_db, log=lambda m: None)
    bk = Path(r["backup"])
    assert bk.name == "nba_edge_pre_totals_migration.db"
    assert re.fullmatch(r"totals_migration_\d{8}-\d{6}Z", bk.parent.name) and bk.parent.parent == tmp_path / "data" / "backups"
    assert {"backup", "backup_sha256", "integrity", "new_tables", "existing_tables_unchanged",
            "digests_unchanged"} <= set(r)
    assert set(r["new_tables"]) == set(schema.TABLES) and _qb(bk, "SELECT * FROM pipeline_locks") == []
    r2 = migration.apply(league_db, log=lambda m: None, unit=COMP)
    assert Path(r2["backup"]).name == "nba_edge_pre_totals_comparisons_migration.db"
    assert re.fullmatch(r"totals_comparisons_migration_\d{8}-\d{6}Z", Path(r2["backup"]).parent.name)


# ---------------------------------------------------------------- sanitise_backup(): exact identity only

def test_only_the_exact_lock_row_is_removed_and_other_rows_are_kept(league_db, tmp_path):
    mine, other = _lock(), _lock(holder="o" * 32, name="other_lock", job="monitor")
    snap = _snapshot_with_locks(league_db, tmp_path / "snap.db", [mine, other])
    before = snap.read_bytes()
    out = migration.sanitise_backup(snap, tmp_path / "clean.db", mine, league_db)
    assert snap.read_bytes() == before                                          # snapshot never modified
    assert _qb(tmp_path / "clean.db", "SELECT name, holder FROM pipeline_locks") == [("other_lock", "o" * 32)]
    assert out["other_lock_rows_kept"] == 1 and out["integrity"] == "ok"


@pytest.mark.parametrize("change", [{"holder": "x" * 32}, {"job": "monitor"}, {"expires_at_utc": "2099-01-01T00:00:00Z"},
                                    {"acquired_at_utc": "2000-01-01T00:00:00Z"}, {"name": "other"}])
def test_wrong_lock_identity_is_refused(league_db, tmp_path, change):
    mine = _lock()
    snap = _snapshot_with_locks(league_db, tmp_path / "snap.db", [mine])
    with pytest.raises(migration.BackupSanitisationError, match="exact lock row"):
        migration.sanitise_backup(snap, tmp_path / "clean.db", {**mine, **change}, league_db)
    assert not (tmp_path / "clean.db").exists()


def test_missing_lock_row_is_refused(league_db, tmp_path):
    snap = _snapshot_with_locks(league_db, tmp_path / "snap.db", [])
    with pytest.raises(migration.BackupSanitisationError, match="exact lock row"):
        migration.sanitise_backup(snap, tmp_path / "clean.db", _lock(), league_db)
    assert not (tmp_path / "clean.db").exists()


def test_sanitisation_never_touches_the_live_database_or_overwrites(league_db, tmp_path):
    mine = _lock()
    snap = _snapshot_with_locks(league_db, tmp_path / "snap.db", [mine])
    live_before = league_db.read_bytes()
    for s, t in ((snap, league_db), (league_db, tmp_path / "clean.db")):
        with pytest.raises(migration.BackupSanitisationError, match="live database"):
            migration.sanitise_backup(s, t, mine, league_db)
    (tmp_path / "exists.db").write_bytes(b"keep")
    with pytest.raises(migration.BackupSanitisationError, match="already exists"):
        migration.sanitise_backup(snap, tmp_path / "exists.db", mine, league_db)
    assert league_db.read_bytes() == live_before and (tmp_path / "exists.db").read_bytes() == b"keep"


# ---------------------------------------------------------------- failure paths abort safely

def test_sanitisation_failure_aborts_migration_and_certifies_nothing(tracked, tmp_path, monkeypatch):
    def failing(snapshot, target, lock, live_db):
        shutil.copyfile(snapshot, target)                  # a partial copy exists when verification fails
        raise migration.BackupSanitisationError("sanitised backup verification failed: simulated")

    monkeypatch.setattr(migration, "sanitise_backup", failing)
    with pytest.raises(migration.BackupSanitisationError, match="simulated"):
        migration.apply(tracked, backup_dir=tmp_path / "c", log=lambda m: None, unit=COMP)
    files = sorted(p.name for p in (tmp_path / "c").iterdir())
    assert files == ["nba_edge_pre_totals_comparisons_migration.FAILED-not-a-backup.db",
                     "nba_edge_pre_totals_comparisons_migration.unsanitised.db"]   # no certified backup name
    assert "totals_market_comparisons" not in _objects(tracked)
    assert _q(tracked, "SELECT * FROM pipeline_locks") == []
    assert not _q(tracked, "SELECT 1 FROM schema_meta WHERE key=?", (comparison_schema.SCHEMA_KEY,))


def test_real_verification_failure_aborts_migration(tracked, tmp_path, monkeypatch):
    real_lock_rows = migration._lock_rows
    calls = {"n": 0}

    def lock_rows(conn):                                    # second read = the cleaned copy: pretend a row remained
        calls["n"] += 1
        rows = real_lock_rows(conn)
        return rows + [("daily", "z" * 32, "monitor", "a", "b")] if calls["n"] == 2 else rows

    monkeypatch.setattr(migration, "_lock_rows", lock_rows)
    with pytest.raises(migration.BackupSanitisationError, match="lock_rows_ok=False"):
        migration.apply(tracked, backup_dir=tmp_path / "c", log=lambda m: None, unit=COMP)
    assert not (tmp_path / "c" / "nba_edge_pre_totals_comparisons_migration.db").exists()
    assert "totals_market_comparisons" not in _objects(tracked)
    assert _q(tracked, "SELECT * FROM pipeline_locks") == []


def test_backup_failure_leaves_schema_unchanged_and_releases_the_lock(tracked, tmp_path, monkeypatch):
    def broken(conn, path):
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(migration, "_raw_backup", broken)
    with pytest.raises(OSError, match="simulated"):
        migration.apply(tracked, backup_dir=tmp_path / "c", log=lambda m: None, unit=COMP)
    assert "totals_market_comparisons" not in _objects(tracked)
    assert _q(tracked, "SELECT * FROM pipeline_locks") == []
    assert not (tmp_path / "c" / "nba_edge_pre_totals_comparisons_migration.db").exists()


# ---------------------------------------------------------------- plan reporting

def test_plan_lists_every_expected_object_and_is_read_only(tracked, tmp_path):
    before = tracked.read_bytes()
    p = migration.plan(tracked, unit=COMP)
    assert tracked.read_bytes() == before
    marker = f"schema_meta:{comparison_schema.SCHEMA_KEY}"
    assert [o["name"] for o in p["objects"]["table"]] == ["totals_market_comparisons"]
    assert [o["name"] for o in p["objects"]["index"]] == list(comparison_schema.INDEXES)
    assert [o["name"] for o in p["objects"]["trigger"]] == list(comparison_schema.TRIGGERS)
    assert [o["name"] for o in p["objects"]["schema_marker"]] == [marker]
    assert len(p["to_create"]) == 6 and p["already_present"] == [] and p["name_conflicts"] == []
    migration.apply(tracked, backup_dir=tmp_path / "c", log=lambda m: None, unit=COMP)
    p2 = migration.plan(tracked, unit=COMP)
    assert p2["to_create"] == [] and set(p2["already_present"]) == set(p["to_create"])
    assert all(o["exists"] for objs in p2["objects"].values() for o in objs)
    pd_ = migration.plan(tracked)                                       # Phase D unit lists its indexes too
    assert [o["name"] for o in pd_["objects"]["index"]] == list(schema.INDEXES) and pd_["to_create"] == []


def test_plan_reports_partial_state_and_conflicts(tracked):
    with closing(sqlite3.connect(tracked)) as c:
        c.execute(comparison_schema.DDL_STATEMENTS[0])                  # the table only
        c.execute("CREATE TABLE trg_totals_market_comparisons_no_delete (x)")   # wrong type under a trigger name
        c.commit()
    p = migration.plan(tracked, unit=COMP)
    assert p["already_present"] == ["totals_market_comparisons"]
    assert set(p["to_create"]) == set(comparison_schema.INDEXES) | {"trg_totals_market_comparisons_immutable",
                                                                    f"schema_meta:{comparison_schema.SCHEMA_KEY}"}
    assert p["name_conflicts"] == ["trg_totals_market_comparisons_no_delete"]


# ---------------------------------------------------------------- no live database access

def test_migration_tests_never_open_the_live_database(tracked, tmp_path, monkeypatch):
    opened = []
    real = sqlite3.connect

    def spy(database, *a, **k):
        opened.append(str(database))
        return real(database, *a, **k)

    monkeypatch.setattr(sqlite3, "connect", spy)
    migration.plan(tracked, unit=COMP)
    migration.apply(tracked, backup_dir=tmp_path / "c", log=lambda m: None, unit=COMP)
    live = DEFAULT_DB_PATH.resolve().as_posix().lower()
    norm = [o.replace("\\", "/").lower() for o in opened]
    assert opened and not any(live in o or "nba-edge-ai/data" in o for o in norm)
    tmp = tmp_path.resolve().as_posix().lower()
    assert all(tmp in o for o in norm)
