"""View-only mode (phone / shared screen) and a start-up that never creates or migrates the database.
Temporary databases only."""

import sqlite3
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from nba_edge.config import view_only
from nba_edge.db import get_connection, init_db, read_sql, schema_status
from nba_edge.db import __main__ as dbcli

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
ACTION_PAGES = ["app_pages/daily_games.py", "app_pages/data_center.py", "app_pages/markets_dashboard.py",
                "app_pages/prediction_tracker.py", "app_pages/model_training.py", "app_pages/players.py",
                "app_pages/market_evidence.py", "app_pages/backtesting_lab.py", "app_pages/ensemble_predictions.py"]


def _bytes(p: Path) -> tuple:
    """The database file's bytes plus the amount of uncheckpointed data in its write-ahead log. (A read-only
    connection to a WAL database may create an EMPTY -wal file and a -shm index next to it; neither holds data.)"""
    wal = p.with_name(p.name + "-wal")
    return p.read_bytes(), wal.stat().st_size if wal.exists() else 0


@pytest.mark.parametrize("value,expected", [("1", True), ("true", True), ("YES", True), (" on ", True), ("0", False),
                                            ("", False), ("no", False)])
def test_view_only_flag(monkeypatch, value, expected):
    monkeypatch.setenv("NBA_EDGE_VIEW_ONLY", value)
    assert view_only() is expected


def test_view_only_connections_are_read_only(db_path, monkeypatch):
    with get_connection(db_path) as conn:
        conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('probe', 'x')")
    monkeypatch.setenv("NBA_EDGE_VIEW_ONLY", "1")
    assert read_sql("SELECT value FROM schema_meta WHERE key='probe'", path=db_path)["value"].tolist() == ["x"]
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        with get_connection(db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('probe', 'y')")


def test_view_only_init_db_writes_nothing_and_never_creates(db_path, tmp_path, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_VIEW_ONLY", "1")
    before = _bytes(db_path)
    init_db(db_path)
    assert _bytes(db_path) == before
    missing = tmp_path / "nope" / "missing.db"
    assert init_db(missing) == missing and not missing.exists()
    with pytest.raises(FileNotFoundError, match="view-only mode never creates"):
        read_sql("SELECT 1", path=missing)


def test_schema_status_is_read_only(db_path, tmp_path):
    before = _bytes(db_path)
    st = schema_status(db_path)
    assert st["initialised"] and st["current"] and _bytes(db_path) == before
    blank = tmp_path / "blank.db"
    sqlite3.connect(blank).close()
    assert schema_status(blank)["initialised"] is False
    assert schema_status(tmp_path / "absent.db") == {**schema_status(tmp_path / "absent.db"), "exists": False}
    assert not (tmp_path / "absent.db").exists()


def test_db_command_status_and_init(tmp_path, monkeypatch, capsys):
    target = tmp_path / "fresh.db"
    monkeypatch.setenv("NBA_EDGE_DB_PATH", str(target))
    assert dbcli.main(["status"]) == 1 and not target.exists()
    assert dbcli.main(["init"]) == 0 and schema_status(target)["current"]
    monkeypatch.setenv("NBA_EDGE_VIEW_ONLY", "1")
    assert dbcli.main(["init"]) == 3 and "refused" in capsys.readouterr().out
    assert dbcli.main(["bogus"]) == 2


def test_app_start_never_creates_a_database(tmp_path, monkeypatch):
    target = tmp_path / "not_created.db"
    monkeypatch.setenv("NBA_EDGE_DB_PATH", str(target))
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception and not target.exists()
    assert any("python -m nba_edge.db init" in e.value for e in at.error)


def test_app_start_does_not_migrate_an_existing_database(db_path, monkeypatch):
    with get_connection(db_path) as conn:
        conn.execute("UPDATE schema_meta SET value='0' WHERE key='schema_version'")    # simulate an older schema
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    assert any("older than this app expects" in w.value for w in at.warning)
    assert read_sql("SELECT value FROM schema_meta WHERE key='schema_version'", path=db_path)["value"].tolist() == ["0"]


@pytest.mark.parametrize("page", ACTION_PAGES)
def test_view_only_disables_every_action_and_writes_nothing(db_path, monkeypatch, page):
    monkeypatch.setenv("NBA_EDGE_VIEW_ONLY", "1")
    before = _bytes(db_path)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.switch_page(page).run()
    assert not at.exception, at.exception
    assert any("View-only mode" in i.value for i in at.info)
    assert all(b.disabled for b in at.button), [b.label for b in at.button if not b.disabled]
    assert _bytes(db_path) == before                                       # nothing written while browsing


def test_normal_mode_keeps_actions_enabled(db_path, monkeypatch):
    monkeypatch.delenv("NBA_EDGE_VIEW_ONLY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.switch_page("app_pages/daily_games.py").run()
    assert not at.exception and any(not b.disabled for b in at.button)
