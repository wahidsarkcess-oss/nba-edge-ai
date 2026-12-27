"""Shared pytest fixtures.

Every test gets its own temporary SQLite database via NBA_EDGE_DB_PATH, so
the real ``data/db/nba_edge.db`` is never touched.

The fixture CSV uses obviously synthetic teams (AAA, BBB, CCC, DDD) - it is
test data only and is never loaded into the application database.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nba_edge.db import init_db

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _no_other_leagues(monkeypatch):
    """Other leagues fetch live ESPN data in the pipeline; tests opt in explicitly (NBA_EDGE_LEAGUES)."""
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "")


@pytest.fixture(autouse=True)
def _no_free_extras(monkeypatch):
    """The daily run's injury-report and Pinnacle downloads reach the internet; tests call those modules directly."""
    monkeypatch.setenv("NBA_EDGE_FREE_EXTRAS", "off")
    monkeypatch.delenv("NBA_EDGE_ODDSPAPI_KEY", raising=False)


@pytest.fixture(autouse=True)
def _no_lineup_feeds(monkeypatch):
    """Part 3 lineup feeds (nba.com daily lineups, ESPN football summaries) reach the internet; tests call those
    modules directly with fake payloads."""
    monkeypatch.setenv("NBA_EDGE_LINEUP_FEED", "off")
    monkeypatch.setenv("NBA_EDGE_FOOTBALL_LINEUPS", "off")


@pytest.fixture(autouse=True)
def _no_quiet_hours(monkeypatch):
    """Quiet hours depend on the wall clock; tests opt in explicitly (NBA_EDGE_QUIET_HOURS) so they never flake."""
    monkeypatch.setenv("NBA_EDGE_QUIET_HOURS", "off")


@pytest.fixture(autouse=True)
def _isolated_market_registry(tmp_path, monkeypatch):
    """Tests never see the machine's real market registry (artifacts/market_models): an empty folder means no
    market champion, i.e. every market is served by the legacy deployment. Tests that need one set it up."""
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(tmp_path / "market_models"))


@pytest.fixture(autouse=True)
def _own_betting_limit(tmp_path, monkeypatch):
    """My Slips reads the weekly betting limit: tests never see the one that is kept on this machine."""
    monkeypatch.setenv("NBA_EDGE_BETTING_LIMIT_PATH", str(tmp_path / "betting_limit.json"))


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
