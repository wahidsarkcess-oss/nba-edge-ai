"""Regression tests for issues found in the Phase 3 completion audit."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from nba_edge.db import get_connection
from nba_edge.features import load_team_games
from nba_edge.fixtures import is_predictable, normalize_schedule, upsert_fixtures
from nba_edge.ml import registry
from nba_edge.ml.ensemble import combine
from nba_edge.ml.evaluation import residual_quantiles
from nba_edge.ml.training import train_models, train_production
from nba_edge.players.availability import (
    current_statuses,
    fetch_espn_injuries,
    injury_freshness,
    record_status,
)
from nba_edge.tracker import DuplicatePredictionError, load_predictions, record_prediction


# ---------------------------------------------------------------- production weights / residuals are out-of-sample

def test_production_reported_ensemble_is_crossfitted(league_db, fast_cfg):
    _, res, _ = train_production(league_db, fast_cfg, save=False)
    cf = res.validation["ensemble"]["crossfit"]
    assert cf["rows"] == res.n_games["validation"] and len(cf["folds"]) == 2
    p = res.predictions.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    half = len(p) // 2
    names = list(res.class_weights)
    for fold, rows in zip(cf["folds"], (p.iloc[:half], p.iloc[half:])):
        w = np.array([fold["class_weights"][n] for n in names])
        manual = combine(rows[[f"p_{n}" for n in names]].to_numpy(), w)
        assert np.allclose(manual, rows["p_ensemble"])  # each half scored with the OTHER half's weights
    # weights used to score the first half were fitted on the second half and vice versa
    assert cf["folds"][0]["scored_half"] == "first" and cf["folds"][1]["scored_half"] == "second"


def test_production_residuals_come_from_crossfitted_predictions(league_db, fast_cfg):
    _, res, _ = train_production(league_db, fast_cfg, save=False)
    p = res.predictions
    q = residual_quantiles(p["home_pts"], p["away_pts"], p["pred_home_pts"], p["pred_away_pts"])
    for k in ("home", "away", "total", "margin"):
        assert res.residual_quantiles[k] == pytest.approx(q[k])
    assert "out-of-sample" in res.residual_quantiles["source"]


def test_production_never_overwrites_research_files(league_db, fast_cfg):
    r, _, _ = train_models(league_db, fast_cfg)
    before = {f.name: f.stat().st_mtime_ns for f in (registry.models_dir() / r).iterdir()}
    p, _, _ = train_production(league_db, fast_cfg)
    after = {f.name: f.stat().st_mtime_ns for f in (registry.models_dir() / r).iterdir()}
    assert before == after and p != r
    assert registry.load_metadata(r)["kind"] == "research" and registry.load_metadata(p)["kind"] == "production"
    assert registry.load_metadata(p)["test_metrics"] == {}  # no fake test results for production


# ---------------------------------------------------------------- fixtures

def _sched(status=1, text="7:00 pm ET", postponed="A"):
    return pd.DataFrame([{
        "gameId": "0022600999", "gameDateEst": "2030-01-04T00:00:00Z", "gameDateTimeUTC": "2030-01-05T00:00:00Z",
        "gameStatus": status, "gameStatusText": text, "postponedStatus": postponed, "homeTeam_teamId": 1,
        "awayTeam_teamId": 2, "homeTeam_teamTricode": "AAA", "awayTeam_teamTricode": "BBB", "homeTeam_score": 0,
        "awayTeam_score": 0, "arenaName": "X", "isNeutral": 0}])


def test_cancelled_fixture_stored_and_not_predictable(db_path):
    rows = normalize_schedule(_sched(text="Cancelled"), "2029-30")
    assert rows.iloc[0]["status"] == "cancelled"
    upsert_fixtures(rows, db_path)  # CHECK constraint accepts 'cancelled'
    ok, why = is_predictable(rows.iloc[0], datetime(2030, 1, 1, tzinfo=UTC))
    assert not ok and "cancelled" in why


def test_fixtures_migration_adds_cancelled(tmp_path):
    """An old fixtures table without 'cancelled' is migrated in place, keeping its rows."""
    import sqlite3
    from contextlib import closing
    from nba_edge.db import init_db
    path = tmp_path / "old.db"
    init_db(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP TABLE fixtures")
        conn.execute("""CREATE TABLE fixtures (game_id TEXT PRIMARY KEY, season TEXT, game_date TEXT NOT NULL,
            tipoff_utc TEXT, home_team_id INTEGER NOT NULL, away_team_id INTEGER NOT NULL, home_team TEXT,
            away_team TEXT, status TEXT NOT NULL CHECK (status IN ('scheduled','live','final','postponed')),
            status_text TEXT, home_score INTEGER, away_score INTEGER, arena TEXT, is_neutral INTEGER,
            game_type TEXT, source TEXT, updated_at TEXT NOT NULL)""")
        conn.execute("INSERT INTO fixtures(game_id, game_date, home_team_id, away_team_id, status, updated_at) "
                     "VALUES ('g1','2030-01-01',1,2,'scheduled','t')")
    init_db(path)
    with closing(sqlite3.connect(path)) as conn:
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name='fixtures'").fetchone()[0]
        assert "'cancelled'" in sql
        assert conn.execute("SELECT COUNT(*) FROM fixtures").fetchone()[0] == 1


# ---------------------------------------------------------------- tracker duplicates

def _pred(version="v001_x", game_date="2030-01-01"):
    return {"version": version, "model_kind": "production", "game_date": game_date, "home_team_id": 1,
            "away_team_id": 2, "home_team": "AAA", "away_team": "BBB", "home_win_prob": 0.6, "away_win_prob": 0.4,
            "pred_home_pts": 110.0, "pred_away_pts": 105.0, "pred_total": 215.0, "pred_margin": 5.0,
            "intervals": {}, "lineup": {"complete": False, "notes": []}}


def test_duplicate_fixture_prediction_rejected_but_new_version_allowed(db_path):
    a = record_prediction(_pred(), game_id="g1", db_path=db_path)
    with pytest.raises(DuplicatePredictionError) as e:
        record_prediction(_pred(), game_id="g1", db_path=db_path)
    assert e.value.prediction_id == a
    b = record_prediction(_pred(version="v002_y"), game_id="g1", db_path=db_path)  # new model version
    m1 = record_prediction(_pred(), db_path=db_path)  # manual predictions have no game_id
    m2 = record_prediction(_pred(), db_path=db_path)
    assert len({a, b, m1, m2}) == 4 and len(load_predictions(db_path)) == 4


def test_unique_index_enforced_at_database_level(db_path):
    import sqlite3
    record_prediction(_pred(), game_id="g9", db_path=db_path)
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db_path) as conn:
            conn.execute("INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, "
                         "home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob) "
                         "VALUES ('g9','t','v001_x','production','2030-01-01',1,2,'AAA','BBB',0.5,0.5)")


# ---------------------------------------------------------------- injury data

def test_espn_delisted_player_becomes_unknown_not_available(player_db):
    listed = {"injuries": [{"displayName": "Synthetic TAA", "injuries": [
        {"status": "Out", "athlete": {"displayName": "TAA Player 1"}}]}]}
    fetch_espn_injuries(player_db, payload=listed)
    assert current_statuses(player_db).set_index("player_name").loc["TAA Player 1", "status"] == "out"
    r = fetch_espn_injuries(player_db, payload={"injuries": []})  # he recovered and dropped off the list
    assert r["delisted"] == 1
    row = current_statuses(player_db).set_index("player_name").loc["TAA Player 1"]
    assert row["status"] == "unknown" and "no longer listed" in row["raw_status"]
    assert fetch_espn_injuries(player_db, payload={"injuries": []})["delisted"] == 0  # not repeated


def test_manual_status_not_touched_by_delisting(player_db):
    record_status("TAA Player 2", "out", player_id=1700000001 * 100 + 1, source="manual", db_path=player_db)
    fetch_espn_injuries(player_db, payload={"injuries": []})
    assert current_statuses(player_db).set_index("player_name").loc["TAA Player 2", "status"] == "out"


def test_injury_freshness_flags_stale_or_missing(player_db):
    assert injury_freshness(player_db)["stale"] and "No injury report" in injury_freshness(player_db)["message"]
    fetch_espn_injuries(player_db, payload={"injuries": []})
    assert not injury_freshness(player_db)["stale"]
    later = datetime.now(UTC) + timedelta(hours=30)
    f = injury_freshness(player_db, now=later)
    assert f["stale"] and "STALE" in f["message"]


def test_stale_injury_data_makes_lineup_incomplete(player_db, fast_cfg):
    from nba_edge.ml.lineup import expected_lineup
    from nba_edge.ml.predict import predict_matchup
    train_production(player_db, replace(fast_cfg, lineup_features=True))
    tg = load_team_games(player_db)
    date = str((pd.to_datetime(tg["game_date"]).max() + pd.Timedelta(days=2)).date())
    for tid in (1700000001, 1700000002):  # confirm every rotation player as available
        for r in expected_lineup(tid, date, player_db).itertuples():
            record_status(r.player_name, "available", player_id=int(r.player_id), db_path=player_db)
    p = predict_matchup(1700000001, 1700000002, date, db_path=player_db)
    assert p["lineup"]["complete"] is False  # never pulled an injury report -> stale
    assert any("injury report" in n.lower() for n in p["lineup"]["notes"])
    fetch_espn_injuries(player_db, payload={"injuries": []})
    p2 = predict_matchup(1700000001, 1700000002, date, db_path=player_db)
    assert p2["lineup"]["complete"] is True


# ---------------------------------------------------------------- daily workflow robustness

def test_results_staleness_detects_unimported_finals(db_path, sample_csv):
    from nba_edge.daily import results_staleness
    from nba_edge.ingestion import import_csv_file
    import_csv_file(sample_csv, db_path=db_path)
    assert results_staleness(db_path)["missing_final_games"] == 0
    df = _sched(status=3, text="Final")
    upsert_fixtures(normalize_schedule(df, "2029-30"), db_path)
    s = results_staleness(db_path)
    assert s["missing_final_games"] == 1 and "not imported" in s["warnings"][0]


def test_results_staleness_ignores_the_cup_final(db_path, sample_csv):
    """The NBA Cup final (game id 006...) is never imported as a result, so it must not block predictions."""
    from nba_edge.daily import results_staleness
    from nba_edge.ingestion import import_csv_file
    import_csv_file(sample_csv, db_path=db_path)
    df = _sched(status=3, text="Final")
    df["gameId"] = "0062600001"
    rows = normalize_schedule(df, "2029-30")
    assert rows.iloc[0]["game_type"] == "cup"
    upsert_fixtures(rows, db_path)
    s = results_staleness(db_path, [1, 2])
    assert s["missing_final_games"] == 0 and s["warnings"] == []


def test_refresh_all_continues_after_failures(db_path, monkeypatch):
    from nba_edge.daily import refresh_all

    def boom(*a, **k):
        raise RuntimeError("API down")
    monkeypatch.setattr("nba_edge.ingestion.nba_api_fetcher.fetch_and_import", boom)
    monkeypatch.setattr("nba_edge.players.ingest.fetch_player_season", boom)
    monkeypatch.setattr("nba_edge.fixtures.refresh_schedule", boom)
    monkeypatch.setattr("nba_edge.fixtures.refresh_live", boom)
    monkeypatch.setattr("nba_edge.players.availability.fetch_espn_injuries", boom)
    out = refresh_all(db_path, season="2029-30", log=lambda *_: None)
    assert [k for k, v in out.items() if not v["ok"]] == ["results", "players", "schedule", "live", "injuries"]
    assert out["settle"]["ok"]  # later steps still ran


# ---------------------------------------------------------------- UI hang: coverage queries on large player tables

def _bulk_player_db(path, n_games=1500, players=20):
    """Few teams with long histories: the old correlated query scanned each team's full history per row."""
    from nba_edge.db import init_db
    init_db(path)
    tg, pg = [], []
    for g in range(n_games):
        gid = f"00{g:08d}"
        for side, tid in enumerate((1, 2)):
            tg.append((gid, tid, "22020", "2020-21", "AAA" if tid == 1 else "BBB", "2020-11-01", side, "x" * 32))
            pg += [(gid, tid * 1000 + k, f"P{k}", tid, "2020-21", "2020-11-01", 20.0, 10.0) for k in range(players)]
    with get_connection(path) as conn:
        conn.executemany("INSERT INTO team_games(game_id, team_id, season_id, season, team_abbreviation, game_date, "
                         "is_home, row_hash) VALUES (?,?,?,?,?,?,?,?)", tg)
        conn.executemany("INSERT INTO player_games(game_id, player_id, player_name, team_id, season, game_date, min, "
                         "pts) VALUES (?,?,?,?,?,?,?,?)", pg)


def test_coverage_queries_fast_on_large_player_table(tmp_path):
    import time
    from nba_edge.ml.lineup import lineup_coverage
    from nba_edge.players.ingest import player_coverage
    path = tmp_path / "big.db"
    _bulk_player_db(path)
    t = time.perf_counter()
    cov = lineup_coverage(path)
    pc = player_coverage(path)
    elapsed = time.perf_counter() - t
    assert cov["covered"] == cov["team_games"] == 3000
    assert int(pc["player_rows"].sum()) == 60000 and int(pc["games_with_players"].sum()) == 1500
    assert elapsed < 3.0, f"coverage queries took {elapsed:.1f}s"


def test_coverage_query_plan_avoids_team_only_index(tmp_path):
    from nba_edge.db import read_sql
    from nba_edge.ml.lineup import COVERAGE_SQL
    path = tmp_path / "plan.db"
    _bulk_player_db(path, n_games=50)
    plan = " ".join(read_sql("EXPLAIN QUERY PLAN " + COVERAGE_SQL, path=path)["detail"])
    assert "ix_player_games_team " not in plan + " "
    idx = read_sql("SELECT name FROM sqlite_master WHERE type='index' AND name='ix_player_games_game_team'", path=path)
    assert len(idx) == 1



def test_fresh_report_completes_lineup_without_manual_statuses(player_db, fast_cfg):
    from nba_edge.ml.lineup import expected_lineup
    from nba_edge.ml.predict import predict_matchup
    train_production(player_db, replace(fast_cfg, lineup_features=True))
    tg = load_team_games(player_db)
    date = str((pd.to_datetime(tg["game_date"]).max() + pd.Timedelta(days=2)).date())
    p = predict_matchup(1700000001, 1700000002, date, db_path=player_db)
    assert p["lineup"]["complete"] is False                     # no report yet: unknown stays uncertain
    star = expected_lineup(1700000001, date, player_db).iloc[0]
    fetch_espn_injuries(player_db, payload={"injuries": []})   # fresh report that lists nobody
    p2 = predict_matchup(1700000001, 1700000002, date, db_path=player_db)
    assert p2["lineup"]["complete"] is True and p2["lineup"]["unlisted_treated_as_available"] is True
    assert "lineup information incomplete" not in p2["confidence_downgrades"]
    record_status(star["player_name"], "questionable", player_id=int(star["player_id"]), db_path=player_db)
    p3 = predict_matchup(1700000001, 1700000002, date, db_path=player_db)
    assert p3["lineup"]["complete"] is False
    assert star["player_name"] in p3["lineup"]["teams"]["home"]["uncertain_rotation_players"]

    # ESPN lists a home player with no stored games: reported, but no expected minutes -> still complete
    record_status(star["player_name"], "available", player_id=int(star["player_id"]), db_path=player_db)
    fetch_espn_injuries(player_db, payload={"injuries": [{"displayName": "Synthetic TAA", "injuries": [
        {"athlete": {"displayName": "Nobody We Know"}, "status": "Out"}]}]})
    p4 = predict_matchup(1700000001, 1700000002, date, db_path=player_db)
    assert p4["lineup"]["complete"] is True
    assert any("Nobody We Know" in n for n in p4["lineup"]["notes"])
