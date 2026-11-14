"""Live prediction settlement: matching by game id, verified finals only, idempotent, immutable."""

import sqlite3
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge.db import get_connection
from nba_edge.fixtures import upsert_fixtures
from nba_edge.tracker import evaluate_settlement, load_predictions, record_prediction, settle, settle_detailed

HOME, AWAY, OTHER = 101, 202, 303
ABBR = {HOME: "HHH", AWAY: "AAA", OTHER: "OOO"}


def _tip(hours: float) -> str:
    return (datetime.now(UTC) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fixture(db, gid, status="scheduled", home=HOME, away=AWAY, hs=None, as_=None, tip_hours=-5.0,
             date="2030-01-01"):
    upsert_fixtures(pd.DataFrame([{
        "game_id": gid, "season": "2029-30", "game_date": date, "tipoff_utc": _tip(tip_hours),
        "home_team_id": home, "away_team_id": away, "home_team": ABBR[home], "away_team": ABBR[away],
        "status": status, "status_text": status, "home_score": hs, "away_score": as_, "arena": "X",
        "is_neutral": 0, "game_type": "regular", "source": "test", "updated_at": _tip(0)}]), db)


def _result(db, gid, home_pts, away_pts, home=HOME, away=AWAY, wl=True, date="2030-01-01"):
    """Insert both team rows of an imported game (wl=False simulates an in-progress/incomplete row)."""
    rows = []
    for tid, pts, opp in ((home, home_pts, away_pts), (away, away_pts, home_pts)):
        w = ("W" if pts > opp else "L") if wl else None
        rows.append((gid, tid, "2029-30", ABBR[tid], date, int(tid == home), pts, w, "h" * 32))
    with get_connection(db) as conn:
        conn.executemany("INSERT INTO team_games(game_id, team_id, season, team_abbreviation, game_date, is_home, "
                         "pts, wl, row_hash) VALUES (?,?,?,?,?,?,?,?,?)", rows)


def _predict(db, gid, p_home=0.7, home=HOME, away=AWAY, version="v004_test", date="2030-01-01"):
    pred = {"version": version, "model_kind": "production", "game_date": date, "home_team_id": home,
            "away_team_id": away, "home_team": ABBR[home], "away_team": ABBR[away], "home_win_prob": p_home,
            "away_win_prob": 1 - p_home, "pred_home_pts": 112.0, "pred_away_pts": 106.0, "pred_total": 218.0,
            "pred_margin": 6.0, "intervals": {}, "lineup": {"complete": False, "notes": []}}
    return record_prediction(pred, game_id=gid, db_path=db)


def _row(db, pid):
    return load_predictions(db).set_index("prediction_id").loc[pid]


def _reason(db, pid):
    return evaluate_settlement(db).set_index("prediction_id").loc[pid, "reason"]


# ---------------------------------------------------------------- successful settlement

def test_successful_settlement_from_results_table(db_path):
    _fixture(db_path, "G1", status="final", hs=118, as_=104)
    _result(db_path, "G1", 118, 104)
    pid = _predict(db_path, "G1", p_home=0.7)
    r = settle_detailed(db_path)
    assert (r["eligible"], r["settled"], r["pending"]) == (1, 1, 0)
    row = _row(db_path, pid)
    assert row["actual_home_pts"] == 118 and row["actual_away_pts"] == 104
    assert row["actual_winner"] == "HHH" and row["correct"] == 1 and pd.notna(row["settled_at"])


def test_settlement_from_official_final_fixture_only(db_path):
    _fixture(db_path, "G2", status="final", hs=99, as_=101)  # results not imported yet
    pid = _predict(db_path, "G2", p_home=0.65)
    assert settle(db_path) == 1
    row = _row(db_path, pid)
    assert row["actual_winner"] == "AAA" and row["correct"] == 0  # predicted home, away won
    assert evaluate_settlement(db_path).empty


def test_incorrect_prediction_and_away_pick(db_path):
    _result(db_path, "G3", 100, 110)
    _fixture(db_path, "G3", status="final", hs=100, as_=110)
    pid = _predict(db_path, "G3", p_home=0.30)  # picked away
    settle(db_path)
    assert _row(db_path, pid)["correct"] == 1


def test_original_prediction_values_preserved(db_path):
    _fixture(db_path, "G4", status="final", hs=120, as_=90)
    pid = _predict(db_path, "G4", p_home=0.61)
    before = _row(db_path, pid)
    settle(db_path)
    after = _row(db_path, pid)
    for c in ("home_win_prob", "away_win_prob", "pred_home_pts", "pred_away_pts", "pred_total", "pred_margin",
              "created_at", "model_version", "game_id"):
        assert after[c] == before[c]


# ---------------------------------------------------------------- missing / postponed / pending

def test_missing_final_scores_stay_pending(db_path):
    _fixture(db_path, "G5", status="final", hs=None, as_=None)
    pid = _predict(db_path, "G5")
    assert settle(db_path) == 0
    assert _reason(db_path, pid) == "incomplete result"
    assert pd.isna(_row(db_path, pid)["settled_at"])


def test_incomplete_result_rows_never_settle(db_path):
    """Imported rows without W/L (e.g. an in-progress game) are not a verified final."""
    _fixture(db_path, "G6", status="live", hs=55, as_=50, tip_hours=-1)
    _result(db_path, "G6", 55, 50, wl=False)
    pid = _predict(db_path, "G6")
    assert settle(db_path) == 0 and _reason(db_path, pid) == "incomplete result"


@pytest.mark.parametrize("status", ["postponed", "cancelled"])
def test_postponed_and_cancelled_games_stay_pending(db_path, status):
    _fixture(db_path, "G7", status=status)
    pid = _predict(db_path, "G7")
    assert settle(db_path) == 0 and _reason(db_path, pid) == status


def test_pending_reasons(db_path):
    _fixture(db_path, "F1", status="scheduled", tip_hours=+5)   # future
    _fixture(db_path, "F2", status="live", tip_hours=-1, hs=40, as_=38)
    _fixture(db_path, "F3", status="scheduled", tip_hours=-4)   # started, feed not refreshed, no result
    a, b, c = _predict(db_path, "F1"), _predict(db_path, "F2"), _predict(db_path, "F3")
    d = _predict(db_path, "NOFIX")                                # no fixture and no result at all
    assert settle(db_path) == 0
    reasons = evaluate_settlement(db_path).set_index("prediction_id")["reason"].to_dict()
    assert reasons == {a: "not started", b: "in progress", c: "awaiting results import",
                       d: "no fixture or result found"}


# ---------------------------------------------------------------- matching

def test_wrong_game_id_is_not_rematched_by_team_names(db_path):
    """The prediction's game id points at a game between other teams: never settle it, even though a
    final game between the predicted teams exists on the same date under another id."""
    _fixture(db_path, "REAL", status="final", hs=110, as_=100)
    _result(db_path, "REAL", 110, 100)
    _fixture(db_path, "WRONG", status="final", home=OTHER, away=AWAY, hs=90, as_=95)
    pid = _predict(db_path, "WRONG")  # teams HHH vs AAA, but game WRONG is OOO vs AAA
    assert settle(db_path) == 0
    assert _reason(db_path, pid) == "game id mismatch"
    assert pd.isna(_row(db_path, pid)["actual_winner"])


def test_conflicting_sources_are_not_settled(db_path):
    _fixture(db_path, "G8", status="final", hs=101, as_=99)
    _result(db_path, "G8", 99, 101)  # imported result disagrees with the fixture feed
    pid = _predict(db_path, "G8")
    assert settle(db_path) == 0 and _reason(db_path, pid) == "result conflict"


def test_manual_prediction_matched_only_when_unique(db_path):
    _result(db_path, "M1", 105, 100, date="2030-02-01")
    pid = _predict(db_path, None, date="2030-02-01")  # manual: no game id
    assert settle(db_path) == 1 and _row(db_path, pid)["actual_home_pts"] == 105


# ---------------------------------------------------------------- idempotence & immutability

def test_duplicate_refresh_is_idempotent(db_path):
    _fixture(db_path, "G9", status="final", hs=112, as_=108)
    _result(db_path, "G9", 112, 108)
    pid = _predict(db_path, "G9")
    assert settle(db_path) == 1
    first = _row(db_path, pid)
    assert settle(db_path) == 0 and settle_detailed(db_path)["evaluated"] == 0
    second = _row(db_path, pid)
    assert first.equals(second) and len(load_predictions(db_path)) == 1


def test_settled_outcome_cannot_be_overwritten(db_path):
    _fixture(db_path, "G10", status="final", hs=100, as_=90)
    pid = _predict(db_path, "G10")
    settle(db_path)
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db_path) as conn:
            conn.execute("UPDATE predictions SET actual_home_pts=1, correct=0 WHERE prediction_id=?", (pid,))
    assert _row(db_path, pid)["actual_home_pts"] == 100


# ---------------------------------------------------------------- multiple games

def test_multiple_games_settled_correctly_and_rest_pending(db_path):
    games = {"A1": (120, 100, 0.8), "A2": (95, 105, 0.6), "A3": (101, 99, 0.4), "A4": (88, 90, 0.2)}
    pids = {}
    for gid, (h, a, p) in games.items():
        _fixture(db_path, gid, status="final", hs=h, as_=a)
        _result(db_path, gid, h, a)
        pids[gid] = _predict(db_path, gid, p_home=p)
    _fixture(db_path, "A5", status="scheduled", tip_hours=+3)
    pend = _predict(db_path, "A5")
    r = settle_detailed(db_path)
    assert (r["eligible"], r["settled"], r["pending"]) == (4, 4, 1)
    assert r["pending_by_reason"] == {"not started": 1}
    expect = {"A1": ("HHH", 1), "A2": ("AAA", 0), "A3": ("HHH", 0), "A4": ("AAA", 1)}
    for gid, (winner, correct) in expect.items():
        row = _row(db_path, pids[gid])
        assert (row["actual_winner"], row["correct"]) == (winner, correct)
        assert (row["actual_home_pts"], row["actual_away_pts"]) == games[gid][:2]
    assert pd.isna(_row(db_path, pend)["settled_at"])


# ---------------------------------------------------------------- audit regressions (settlement provenance, metrics)

def test_settlement_source_is_recorded_and_immutable(db_path):
    _fixture(db_path, "S1", status="final", hs=110, as_=100)
    _result(db_path, "S1", 110, 100)
    _fixture(db_path, "S2", status="final", hs=95, as_=99)      # fixture only
    a, b = _predict(db_path, "S1"), _predict(db_path, "S2")
    settle(db_path)
    assert _row(db_path, a)["settlement_source"] == "results table"
    assert _row(db_path, b)["settlement_source"] == "official final fixture"
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection(db_path) as conn:
            conn.execute("UPDATE predictions SET settlement_source='manual' WHERE prediction_id=?", (a,))


def test_settlement_source_migration_keeps_existing_rows(tmp_path):
    """An older predictions table without settlement_source gains the column; existing values are untouched."""
    from contextlib import closing
    from nba_edge.db import init_db
    path = tmp_path / "old.db"
    init_db(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP TRIGGER trg_predictions_settle_once")
        conn.execute("DROP TRIGGER trg_predictions_immutable")
        conn.execute("DROP TRIGGER trg_predictions_no_delete")
        conn.execute("DROP TABLE predictions")
        conn.execute("""CREATE TABLE predictions (prediction_id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT,
            created_at TEXT NOT NULL, model_version TEXT NOT NULL, model_kind TEXT NOT NULL, game_date TEXT NOT NULL,
            tipoff_utc TEXT, home_team_id INTEGER NOT NULL, away_team_id INTEGER NOT NULL, home_team TEXT NOT NULL,
            away_team TEXT NOT NULL, home_win_prob REAL NOT NULL, away_win_prob REAL NOT NULL, pred_home_pts REAL,
            pred_away_pts REAL, pred_total REAL, pred_margin REAL, home_pts_lo REAL, home_pts_hi REAL,
            away_pts_lo REAL, away_pts_hi REAL, total_lo REAL, total_hi REAL, margin_lo REAL, margin_hi REAL,
            interval_level REAL, elo_home_prob REAL, confidence REAL, uncertainty TEXT, lineup_complete INTEGER,
            lineup_notes TEXT, source TEXT, details_json TEXT, actual_home_pts REAL, actual_away_pts REAL,
            actual_winner TEXT, correct INTEGER, settled_at TEXT)""")
        conn.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, home_team_id,
            away_team_id, home_team, away_team, home_win_prob, away_win_prob, actual_home_pts, actual_away_pts,
            actual_winner, correct, settled_at) VALUES ('g','t','v','production','2030-01-01',1,2,'H','A',0.6,0.4,
            100,90,'H',1,'2030-01-02')""")
    init_db(path)
    with closing(sqlite3.connect(path)) as conn:
        row = conn.execute("SELECT home_win_prob, actual_home_pts, correct, settlement_source FROM predictions").fetchone()
        assert row == (0.6, 100.0, 1, None)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE predictions SET settlement_source='x'")


def test_live_metrics_use_only_settled_predictions_and_saved_probabilities(db_path):
    import numpy as np
    from nba_edge.monitoring import live_records, summary_metrics
    _fixture(db_path, "L1", status="final", hs=110, as_=100)
    _fixture(db_path, "L2", status="final", hs=90, as_=100)
    _fixture(db_path, "L3", status="scheduled", tip_hours=+4)
    _predict(db_path, "L1", p_home=0.7)
    _predict(db_path, "L2", p_home=0.8)
    _predict(db_path, "L3", p_home=0.9)                       # pending: must not count as a loss
    _predict(db_path, "L1", p_home=0.4, version="v005_other")  # another model version: separate record
    settle(db_path)
    live = live_records(db_path)
    assert len(live) == 3 and set(live["model"]) == {"v004_test", "v005_other"}
    m = summary_metrics(live[live["model"] == "v004_test"])
    y, q = np.array([1, 0]), np.array([0.7, 0.8])
    assert m["n"] == 2 and m["accuracy"] == 0.5
    assert m["log_loss"] == pytest.approx(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
    assert m["brier"] == pytest.approx(np.mean((q - y) ** 2))


def test_live_season_label_spans_new_year(db_path):
    from nba_edge.monitoring import live_records
    for gid, d in (("N1", "2030-11-20"), ("N2", "2031-01-15")):
        _fixture(db_path, gid, status="final", hs=100, as_=90, date=d)
        _predict(db_path, gid, date=d)
    settle(db_path)
    assert set(live_records(db_path)["season"]) == {"2030-31"}  # not split into calendar years
