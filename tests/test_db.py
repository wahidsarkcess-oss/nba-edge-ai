from nba_edge.db import db_summary, get_connection, init_db, reset_db


def test_init_creates_tables(db_path):
    with get_connection(db_path) as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"imports", "team_games", "validation_issues", "team_game_features", "schema_meta"} <= names


def test_init_is_idempotent(db_path):
    init_db(db_path)
    init_db(db_path)
    assert db_summary(db_path)["team_rows"] == 0


def test_summary_empty(db_path):
    s = db_summary(db_path)
    assert s["games"] == 0 and s["imports"] == 0 and s["feature_rows"] == 0
    assert s["first_date"] is None


def test_reset_clears_data(db_path):
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO imports(source_name, file_hash, imported_at, status) VALUES ('x','h','t','success')"
        )
    assert db_summary(db_path)["imports"] == 1
    reset_db(db_path)
    assert db_summary(db_path)["imports"] == 0


def test_rollback_on_error(db_path):
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                "INSERT INTO imports(source_name, file_hash, imported_at, status) VALUES ('x','h','t','success')"
            )
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert db_summary(db_path)["imports"] == 0
