"""The test-suite must never read or write the live database, model registry, reports or logs."""

from pathlib import Path

import pytest

import nba_edge.config as app_config


def test_default_locations_are_redirected():
    from nba_edge import collection
    from nba_edge.ml import registry
    from nba_edge.ml.backtest import backtests_dir
    from nba_edge.ml.tuning import tuning_dir
    from nba_edge.evidence_monitor import scheduler_log_dir
    live = app_config.PROJECT_ROOT.resolve()
    for p in (app_config.get_db_path(), registry.models_dir(), backtests_dir(), tuning_dir(), scheduler_log_dir(),
              collection.REPORT_DIR):
        assert live not in Path(p).resolve().parents, p


def test_opening_live_database_is_refused():
    from nba_edge.db import read_sql
    with pytest.raises(RuntimeError, match="test isolation violated"):
        read_sql("SELECT 1", path=app_config.DEFAULT_DB_PATH)


def test_function_without_db_path_uses_temporary_database():
    from nba_edge.evidence_monitor import scheduler_health
    _, alerts = scheduler_health(Path(app_config.get_db_path()).parent / "no_logs", None, None)
    assert not [a for a in alerts if a.category == "pipeline_stuck"]
