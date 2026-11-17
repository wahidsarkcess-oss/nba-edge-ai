"""All-or-nothing recording for ``predict-day --require-market`` (D1). Temporary databases, a small SYNTHETIC model,
SYNTHETIC fixtures and quotes from FICTIONAL allowlisted bookmakers only. No network, no real database."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.totals import cli, tracking
from nba_edge.totals.config import TotalsConfig
from tests.test_totals_tracking import (_fixture, _teams, predictor_version, synthetic_allowlist,  # noqa: F401
                                        tdb)

G1, G2 = "0029999991", "0029999992"
_N = {"n": 0}


def _iso(t):
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def _snap(db, game, book, line, captured, tip):
    """One complete synthetic Over/Under snapshot, stored as ingestion would."""
    _N["n"] += 1
    with get_connection(db) as conn:
        rid = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                           "('synthetic', ?, 'success')", (_iso(captured),)).lastrowid
        sid = conn.execute("""INSERT INTO odds_snapshots(refresh_id, provider, bookmaker, external_event_id, game_id,
                              captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status,
                              created_at_utc) VALUES (?, 'synthetic', ?, ?, ?, ?, ?, 1, '{}', ?, 'mapped', ?)""",
                           (rid, book, f"ev-{game}", game, _iso(captured), _iso(tip), f"atomic{_N['n']}",
                            _iso(captured))).lastrowid
        for sel in ("over", "under"):
            conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name,
                            selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                            VALUES (?, ?, ?, 'total', 'totals', ?, ?, 1.91, ?, ?, ?)""",
                         (sid, game, book, sel, line, 1 / 1.91, _iso(captured), f"ev-{game}"))
        conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) VALUES "
                     "(?, ?, ?, 'first_capture')", (sid, rid, _iso(captured)))
    return sid


def _rows(db):
    return read_sql("SELECT prediction_id, game_id, created_at_utc, details_json FROM totals_predictions "
                    "ORDER BY prediction_id", path=db)


@pytest.fixture
def run(tdb, predictor_version, monkeypatch):  # noqa: F811
    """Two predictable fixtures on one day, each with a valid decision-time line 10 minutes before ``now``."""
    teams = _teams(tdb)
    last = read_sql("SELECT MAX(game_date) d FROM team_games", path=tdb)["d"].iloc[0]
    day = (pd.Timestamp(last) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    tip = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=23)
    _fixture(tdb, G1, teams[0], teams[1], tip=tip.to_pydatetime(), date=day)
    _fixture(tdb, G2, teams[2], teams[3], tip=tip.to_pydatetime(), date=day)
    orig = tracking.TotalsPredictor
    monkeypatch.setattr(tracking, "TotalsPredictor", lambda v: orig(v, TotalsConfig(min_games_per_season=50)))
    now = (tip - pd.Timedelta(hours=6)).to_pydatetime()
    _snap(tdb, G1, "Test Book A", 221.5, now - timedelta(minutes=10), tip)
    _snap(tdb, G2, "Test Book B", 230.5, now - timedelta(minutes=10), tip)
    return {"db": tdb, "day": day, "now": now, "version": predictor_version, "tip": tip}


def _predict(r):
    return tracking.predict_day(r["day"], r["version"], r["db"], now=r["now"], require_market=True)


# ---------------------------------------------------------------- success

def test_atomic_recording_when_every_fixture_passes(run):
    out = _predict(run)
    rows = _rows(run["db"])
    assert rows["game_id"].tolist() == [G1, G2] and out["recorded_ids"] == rows["prediction_id"].tolist()
    assert rows["created_at_utc"].nunique() == 1 and rows["created_at_utc"].iloc[0] == _iso(run["now"])
    assert all(p["market"]["bookmakers"] for p in out["predictions"])


# ---------------------------------------------------------------- evidence changes during the run

def _drop_book_b(monkeypatch):
    from nba_edge.totals import market_config as mc
    books = {k: v for k, v in mc.BOOKMAKERS.items() if k != "Test Book B"}
    monkeypatch.setattr(mc, "BOOKMAKERS", books)
    monkeypatch.setattr(mc, "_ALIAS", {a: c for c, al in books.items() for a in (c.lower(), *al)})


def test_evidence_invalidated_after_readiness_rolls_back_everything(run, monkeypatch):
    """Readiness passes; the final fixture's bookmaker is then removed from the allowlist before recording, so its
    evidence is no longer valid (quotes themselves are immutable in the database)."""
    real = tracking.predict_fixtures

    def invalidate_then_predict(*a, **k):
        _drop_book_b(monkeypatch)
        return real(*a, **k)
    monkeypatch.setattr(tracking, "predict_fixtures", invalidate_then_predict)
    built = []
    real_build = tracking.build_totals_row
    monkeypatch.setattr(tracking, "build_totals_row", lambda p, *a, **k: built.append(p["fixture"]["game_id"]) or
                        real_build(p, *a, **k))
    with pytest.raises(tracking.RecordingRefused) as exc:
        _predict(run)
    assert built == [G1, G2]                                   # the earlier fixture was processed first
    assert exc.value.game_id == G2 and exc.value.recorded == 0
    assert "validation failed" in str(exc.value) and "nothing was recorded" in str(exc.value)
    assert _rows(run["db"]).empty                              # no partial rows


def test_fixture_no_longer_predictable_mid_run_leaves_no_rows(run, monkeypatch):
    """The final fixture is postponed in the database after readiness: its fixture check fails at build time."""
    real = tracking.predict_fixtures

    def postpone_then_predict(*a, **k):
        with get_connection(run["db"]) as conn:
            conn.execute("UPDATE fixtures SET status='postponed' WHERE game_id=?", (G2,))
        return real(*a, **k)
    monkeypatch.setattr(tracking, "predict_fixtures", postpone_then_predict)
    with pytest.raises(tracking.RecordingRefused) as exc:
        _predict(run)
    assert exc.value.game_id == G2 and "validation failed" in str(exc.value) and _rows(run["db"]).empty


def test_final_fixture_failing_after_earlier_fixtures_leaves_no_rows(run, monkeypatch):
    real = tracking.market_evidence

    def lose_g2(game_id, *a, **k):
        ev = real(game_id, *a, **k)
        return {**ev, "bookmakers": [], "reference_bookmaker": None} if game_id == G2 else ev
    monkeypatch.setattr(tracking, "market_evidence", lose_g2)
    with pytest.raises(tracking.RecordingRefused) as exc:
        _predict(run)
    assert exc.value.game_id == G2 and _rows(run["db"]).empty


# ---------------------------------------------------------------- insertion failure halfway

def test_insertion_failure_halfway_rolls_back_the_transaction(run, monkeypatch):
    real = tracking._insert_row
    calls = {"n": 0}

    def fail_second(conn, row):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated disk error")
        return real(conn, row)                                 # the first row IS inserted inside the transaction
    monkeypatch.setattr(tracking, "_insert_row", fail_second)
    with pytest.raises(tracking.RecordingRefused) as exc:
        _predict(run)
    assert calls["n"] == 2 and exc.value.game_id == G2
    assert "insertion failed: simulated disk error" in str(exc.value)
    assert _rows(run["db"]).empty                              # the first insert was rolled back


# ---------------------------------------------------------------- CLI

def test_cli_reports_rollback_with_exit_code_5_and_no_traceback(tdb, predictor_version, monkeypatch, capsys):  # noqa: F811
    teams = _teams(tdb)
    tip = datetime.now(UTC) + timedelta(hours=6)
    day = (tip - timedelta(hours=6)).strftime("%Y-%m-%d")
    _fixture(tdb, G1, teams[0], teams[1], tip=tip, date=day)
    _fixture(tdb, G2, teams[2], teams[3], tip=tip, date=day)
    _snap(tdb, G1, "Test Book A", 221.5, datetime.now(UTC) - timedelta(minutes=10), tip)
    _snap(tdb, G2, "Test Book B", 230.5, datetime.now(UTC) - timedelta(minutes=10), tip)
    orig = tracking.TotalsPredictor
    monkeypatch.setattr(tracking, "TotalsPredictor", lambda v: orig(v, TotalsConfig(min_games_per_season=50)))
    real = tracking._insert_row
    calls = {"n": 0}

    def fail_second(conn, row):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated disk error")
        return real(conn, row)
    monkeypatch.setattr(tracking, "_insert_row", fail_second)
    code = cli.main(["predict-day", "--date", day, "--version", predictor_version, "--require-market"])
    out = capsys.readouterr().out
    assert code == 5
    assert "refused: insertion failed: simulated disk error" in out
    assert "nothing was recorded (the whole run was rolled back)" in out
    assert _rows(tdb).empty


def test_cli_validation_refusal_message(monkeypatch, capsys, db_path):
    def refuse(*a, **k):
        raise tracking.RecordingRefused("validation failed: no valid decision-time totals line at X", G2)
    monkeypatch.setattr(tracking, "predict_day", refuse)
    assert cli.main(["predict-day", "--date", "2031-01-20", "--require-market"]) == 5
    out = capsys.readouterr().out
    assert f"refused: validation failed: no valid decision-time totals line at X ({G2}); nothing was recorded" in out


# ---------------------------------------------------------------- ordinary runs are unchanged

def test_ordinary_run_records_per_row_without_market_requirement(run, monkeypatch):
    _drop_book_b(monkeypatch)                                  # G2 has no valid line: still recorded, as before
    out = tracking.predict_day(run["day"], run["version"], run["db"], now=run["now"])
    rows = _rows(run["db"])
    assert rows["game_id"].tolist() == [G1, G2] and len(out["recorded_ids"]) == 2
    import json
    assert json.loads(rows["details_json"].iloc[1])["market"]["bookmakers"] == []
