"""Results-freshness guard for totals predictions. Temporary databases and SYNTHETIC fixtures/results only."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.totals import cli
from nba_edge.totals import freshness as F
from nba_edge.totals import tracking

DAY = "2031-01-20"                       # prediction date


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _fx(db, gid, date, status="final", home=(1, "HHH"), away=(2, "AAA"), tip_hour=0):
    tip = pd.Timestamp(date, tz="UTC") + pd.Timedelta(hours=24 + tip_hour)      # evening ET = next day UTC
    with get_connection(db) as conn:
        conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                        home_team, away_team, status, updated_at) VALUES (?, '2030-31', ?, ?, ?, ?, ?, ?, ?, ?)""",
                     (gid, date, _iso(tip), home[0], away[0], home[1], away[1], status, _iso(tip)))


def _res(db, gid, date, home=(1, "HHH"), away=(2, "AAA"), rows=2, wl=True, minutes=240):
    data = []
    for (tid, ab), pts, opp, is_home in ((home, 110, 100, 1), (away, 100, 110, 0))[:rows]:
        data.append((gid, tid, "2030-31", ab, date, is_home, pts, ("W" if pts > opp else "L") if wl else None,
                     minutes, f"h{gid}{tid}"))
    with get_connection(db) as conn:
        conn.executemany("INSERT INTO team_games(game_id, team_id, season, team_abbreviation, game_date, is_home, pts, "
                         "wl, min, row_hash) VALUES (?,?,?,?,?,?,?,?,?,?)", data)


def _game(db, gid, date, **kw):
    _fx(db, gid, date)
    _res(db, gid, date, **kw)


# ---------------------------------------------------------------- the check

def test_complete_results_pass(db_path):
    for i, d in enumerate(("2031-01-17", "2031-01-18", "2031-01-19")):
        _game(db_path, f"00230000{i}", d)
    r = F.require_fresh_results(DAY, db_path)
    assert r["ok"] and (r["expected_games"], r["missing_count"], r["latest_complete_date"]) == (3, 0, "2031-01-19")


def test_missing_result_blocks_and_reports(db_path):
    _game(db_path, "0023000001", "2031-01-17")
    _fx(db_path, "0023000002", "2031-01-18")                                   # final, but no stored result
    _game(db_path, "0023000003", "2031-01-19")
    with pytest.raises(F.StaleResults) as exc:
        F.require_fresh_results(DAY, db_path)
    rep = exc.value.report
    assert (rep["missing_count"], rep["missing_dates"], rep["latest_complete_date"]) == (1, ["2031-01-18"], "2031-01-17")
    assert rep["missing"][0] == {"game_id": "0023000002", "game_date": "2031-01-18", "matchup": "AAA @ HHH",
                                 "status": "final", "reason": "no stored result"}
    assert "1 regular-season result(s)" in str(exc.value) and "2031-01-17" in str(exc.value)


@pytest.mark.parametrize("status", ["scheduled", "live"])
def test_delayed_results_block(db_path, status):
    _game(db_path, "0023000001", "2031-01-17")
    _fx(db_path, "0023000002", "2031-01-19", status=status)                    # date passed, not final yet
    rep = F.check_results(DAY, db_path)
    assert not rep["ok"] and rep["missing"][0]["reason"] == f"result pending: fixture {status}"


@pytest.mark.parametrize("kw", [{"rows": 1}, {"wl": False}, {"minutes": 200}])
def test_incomplete_stored_result_blocks(db_path, kw):
    _game(db_path, "0023000001", "2031-01-19", **kw)
    rep = F.check_results(DAY, db_path)
    assert rep["missing"][0]["reason"] == "incomplete stored result" and rep["latest_complete_date"] is None


@pytest.mark.parametrize("status", ["postponed", "cancelled"])
def test_postponed_and_cancelled_games_are_not_expected(db_path, status):
    _game(db_path, "0023000001", "2031-01-18")
    _fx(db_path, "0023000002", "2031-01-19", status=status)                    # never played on this date
    rep = F.require_fresh_results(DAY, db_path)
    assert rep["ok"] and rep["expected_games"] == 1 and rep["postponed_or_cancelled"] == 1


def test_multiple_games_on_the_same_date(db_path):
    _game(db_path, "0023000001", "2031-01-18", home=(1, "HHH"), away=(2, "AAA"))
    _game(db_path, "0023000002", "2031-01-19", home=(3, "CCC"), away=(4, "DDD"))
    _fx(db_path, "0023000003", "2031-01-19", home=(5, "EEE"), away=(6, "FFF"))   # same date, missing
    _game(db_path, "0023000004", "2031-01-19", home=(7, "GGG"), away=(8, "III"))
    rep = F.check_results(DAY, db_path)
    assert (rep["missing_count"], rep["missing_dates"], rep["latest_complete_date"]) == (1, ["2031-01-19"], "2031-01-18")
    assert rep["expected_games"] == 4


def test_games_on_or_after_the_prediction_date_are_not_required(db_path):
    _game(db_path, "0023000001", "2031-01-19")
    _fx(db_path, "0023000002", DAY, status="final")                            # same day, no result yet
    _fx(db_path, "0023000003", "2031-01-21", status="scheduled")               # upcoming
    assert F.require_fresh_results(DAY, db_path)["expected_games"] == 1


def test_early_season_and_preseason(db_path):
    _fx(db_path, "0013000001", "2031-01-15")                                   # preseason, no result: ignored
    rep = F.require_fresh_results(DAY, db_path)
    assert rep["ok"] and rep["expected_games"] == 0 and rep["latest_complete_date"] is None


def test_database_errors_fail_closed(db_path, tmp_path):
    with pytest.raises(F.FreshnessCheckError, match="invalid prediction date"):
        F.check_results("not a date", db_path)
    with pytest.raises(F.FreshnessCheckError, match="could not be checked"):
        F.check_results(DAY, tmp_path / "does_not_exist.db")
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"this is not a sqlite database" * 100)
    with pytest.raises(F.FreshnessCheckError, match="could not be checked"):
        F.check_results(DAY, corrupt)
    with get_connection(db_path) as conn:
        conn.execute("ALTER TABLE team_games RENAME TO team_games_gone")
    with pytest.raises(F.FreshnessCheckError, match="could not be checked"):
        F.check_results(DAY, db_path)


def test_check_is_read_only(db_path):
    _game(db_path, "0023000001", "2031-01-19")
    _fx(db_path, "0023000002", "2031-01-19")
    before = Path(db_path).read_bytes()
    F.check_results(DAY, db_path)
    with pytest.raises(F.StaleResults):
        F.require_fresh_results(DAY, db_path)
    assert Path(db_path).read_bytes() == before


# ---------------------------------------------------------------- integration with predict_day and the CLI

def _schema(db):
    from nba_edge.totals import schema
    with get_connection(db) as conn:
        schema.apply(conn, "2031-01-01T00:00:00Z")


def test_no_future_fixture_needs_no_guard_and_no_model(db_path):
    _fx(db_path, "0023000002", "2031-01-18")                                   # stale history, but nothing to predict
    r = tracking.predict_day(DAY, version="model_that_does_not_exist", db_path=db_path,
                             now=datetime(2031, 1, 20, 12, tzinfo=UTC), record=False)
    assert (r["predicted"], r["freshness"], r["predictions"]) == (0, None, [])


def test_predict_day_refuses_before_loading_any_model(db_path):
    _schema(db_path)
    _fx(db_path, "0023000002", "2031-01-18")                                   # missing result
    _fx(db_path, "0023000009", DAY, status="scheduled")                        # the game to predict
    for record in (True, False):
        with pytest.raises(F.StaleResults):                                    # not FileNotFoundError for the model
            tracking.predict_day(DAY, version="model_that_does_not_exist", db_path=db_path,
                                 now=datetime(2031, 1, 20, 12, tzinfo=UTC), record=record)
    assert read_sql("SELECT COUNT(*) n FROM totals_predictions", path=db_path)["n"].iloc[0] == 0


def test_cli_refuses_with_a_report(db_path, capsys):
    _schema(db_path)
    today = datetime.now(UTC)
    complete, missing = ((today - timedelta(days=n)).strftime("%Y-%m-%d") for n in (3, 2))
    _game(db_path, "0023000001", complete)
    _fx(db_path, "0023000002", missing)
    tomorrow = (today + timedelta(days=1)).strftime("%Y-%m-%d")
    _fx(db_path, "0023000009", tomorrow, status="scheduled")
    assert cli.main(["predict-day", "--date", tomorrow, "--version", "model_that_does_not_exist"]) == 3
    out = capsys.readouterr().out
    assert "refused: 1 regular-season result(s)" in out and "0023000002" in out and "no stored result" in out
    assert f"latest date with complete results: {complete}" in out
    assert read_sql("SELECT COUNT(*) n FROM totals_predictions", path=db_path)["n"].iloc[0] == 0


def test_recorded_prediction_carries_freshness_and_data_through(tdb, predictor_version):  # noqa: F811
    from nba_edge.totals.config import TotalsConfig
    from tests.test_totals_tracking import _fixture, _status, _teams
    h, a = _teams(tdb)[:2]
    last = read_sql("SELECT MAX(game_date) d FROM team_games", path=tdb)["d"].iloc[0]
    day = (pd.Timestamp(last) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    tip = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=23)
    _fixture(tdb, "0029999999", h, a, tip=tip.to_pydatetime(), date=day)
    orig = tracking.TotalsPredictor
    tracking.TotalsPredictor = lambda v: orig(v, TotalsConfig(min_games_per_season=50))
    try:
        r = tracking.predict_day(day, predictor_version, tdb, now=(tip - pd.Timedelta(hours=6)).to_pydatetime())
    finally:
        tracking.TotalsPredictor = orig
    row = _status(tdb, r["recorded_ids"][0])
    assert row["data_through"] == last
    fr = json.loads(row["details_json"])["results_freshness"]
    assert fr["prediction_date"] == day and set(fr) == {"prediction_date", "expected_games", "postponed_or_cancelled",
                                                        "latest_complete_date"}
    assert r["freshness"]["ok"] is True


from tests.test_totals_tracking import predictor_version, synthetic_allowlist, tdb  # noqa: E402,F401
