"""Shared pytest fixtures.

Every test gets its own temporary SQLite database via NBA_EDGE_DB_PATH, so
the real ``data/db/nba_edge.db`` is never touched.

The fixture CSV uses obviously synthetic teams (AAA, BBB, CCC, DDD) - it is
test data only and is never loaded into the application database.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# ---------------------------------------------------------------- live-data isolation (runs before any app import)
# Every location the application writes to by default is redirected to a throw-away session folder BEFORE the
# application modules are imported, so a test that forgets a fixture can never read or write the live database,
# model registry, reports or logs.
_SESSION_DIR = Path(tempfile.mkdtemp(prefix="nba_edge_tests_"))
_ENV = {
    "NBA_EDGE_DB_PATH": str(_SESSION_DIR / "fallback.db"),
    "NBA_EDGE_MODELS_DIR": str(_SESSION_DIR / "models"),
    "NBA_EDGE_BACKTESTS_DIR": str(_SESSION_DIR / "backtests"),
    "NBA_EDGE_TUNING_DIR": str(_SESSION_DIR / "tuning"),
    "NBA_EDGE_TOTALS_MODELS_DIR": str(_SESSION_DIR / "totals_models"),
    "NBA_EDGE_SCHEDULER_LOG_DIR": str(_SESSION_DIR / "scheduler_logs"),
    "NBA_EDGE_QUERY_TASKS": "0",
    "NBA_EDGE_ODDS_CAPTURE_DIR": str(_SESSION_DIR / "odds_captures"),
    "NBA_EDGE_ODDS_QUOTA_LEDGER": str(_SESSION_DIR / "odds_quota" / "ledger.json"),
}
os.environ.update(_ENV)
# A real provider key must never be visible to the test process (tests set synthetic keys explicitly).
os.environ.pop("NBA_EDGE_ODDS_API_KEY", None)

import nba_edge.config as _app_config  # noqa: E402
import nba_edge.utils.logging as _app_logging  # noqa: E402

_LIVE_DB = _app_config.DEFAULT_DB_PATH.resolve()
_LIVE_DIRS = (_app_config.DATA_DIR.resolve(), _app_config.LOG_DIR.resolve(),
              (_app_config.PROJECT_ROOT / "artifacts").resolve())
# hard-coded (non-env) locations: logger file handler and saved daily reports
_app_logging.LOG_DIR = _SESSION_DIR / "logs"

import nba_edge.collection as _app_collection  # noqa: E402
import nba_edge.db.connection as _app_connection  # noqa: E402
import nba_edge.ml.config as _app_mlconfig  # noqa: E402

_app_collection.REPORT_DIR = _SESSION_DIR / "reports"
_app_mlconfig.MODELS_DIR = _SESSION_DIR / "models"
_app_mlconfig.BACKTESTS_DIR = _SESSION_DIR / "backtests"
_app_mlconfig.TUNING_DIR = _SESSION_DIR / "tuning"

_real_connect = _app_connection._connect


def _guarded_connect(path):
    p = Path(path).resolve()
    if p == _LIVE_DB or any(d == p or d in p.parents for d in _LIVE_DIRS):
        raise RuntimeError(f"test isolation violated: attempted to open the live database / data folder {p}")
    return _real_connect(path)


_app_connection._connect = _guarded_connect

from nba_edge.db import init_db  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _isolated_environment(tmp_path, monkeypatch):
    """Per-test defaults: an initialised temporary database and temporary scheduler-log folder. Tests that need
    a specific database still use ``db_path`` (or pass explicit paths)."""
    for k, v in _ENV.items():
        monkeypatch.setenv(k, v)
    path = tmp_path / "test.db"
    monkeypatch.setenv("NBA_EDGE_DB_PATH", str(path))
    monkeypatch.setenv("NBA_EDGE_SCHEDULER_LOG_DIR", str(tmp_path / "scheduler_logs"))
    init_db(path)
    yield


@pytest.fixture
def db_path(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "test.db"
    monkeypatch.setenv("NBA_EDGE_DB_PATH", str(path))
    # isolate scheduler monitoring from the real machine (no schtasks query, temporary log folder)
    monkeypatch.setenv("NBA_EDGE_QUERY_TASKS", "0")
    monkeypatch.setenv("NBA_EDGE_SCHEDULER_LOG_DIR", str(tmp_path / "scheduler_logs"))
    init_db(path)
    return path


@pytest.fixture
def sample_csv() -> Path:
    return FIXTURES / "sample_team_games.csv"


@pytest.fixture
def sample_bytes(sample_csv) -> bytes:
    return sample_csv.read_bytes()


# ---------------------------------------------------------------- Phase 2 fixtures

@pytest.fixture(scope="session")
def league_csv(tmp_path_factory) -> Path:
    from tests.synthetic import make_league
    return make_league(tmp_path_factory.mktemp("league") / "synthetic_league.csv")


@pytest.fixture
def ml_env(tmp_path, monkeypatch):
    """Isolated model registry + backtest folders."""
    monkeypatch.setenv("NBA_EDGE_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("NBA_EDGE_BACKTESTS_DIR", str(tmp_path / "backtests"))
    return tmp_path


@pytest.fixture
def league_db(db_path, league_csv, ml_env):
    from nba_edge.ingestion import import_csv_file
    rep = import_csv_file(league_csv, db_path=db_path)
    assert rep.rows_invalid == 0, rep.issues.head()
    return db_path


@pytest.fixture
def fast_cfg():
    from nba_edge.ml.config import TrainingConfig
    return TrainingConfig(min_games_per_season=50, n_estimators=25, n_jobs=1)


@pytest.fixture(scope="session")
def league_with_players(tmp_path_factory):
    from tests.synthetic import make_league
    d = tmp_path_factory.mktemp("league_p")
    teams = make_league(d / "teams.csv", players_path=d / "players.csv", seed=11)
    return teams, d / "players.csv"


@pytest.fixture
def player_db(db_path, league_with_players, ml_env):
    from nba_edge.ingestion import import_csv_file
    from nba_edge.players.ingest import import_player_csv
    teams, players = league_with_players
    assert import_csv_file(teams, db_path=db_path).rows_invalid == 0
    rep = import_player_csv(players.read_bytes(), "players.csv", db_path=db_path)
    assert rep.invalid == 0, rep.message
    return db_path
