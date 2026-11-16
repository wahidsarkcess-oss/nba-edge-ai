"""Totals Phase D: research prediction tracking and settlement. Temporary databases / folders only."""

import hashlib
import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.fixtures import upsert_fixtures
from nba_edge.totals import evaluation as ev
from nba_edge.totals import migration, registry, schema, tracking
from nba_edge.totals.config import TotalsConfig

T0 = datetime(2031, 1, 10, 12, 0, tzinfo=UTC)          # prediction time
TIP = T0 + timedelta(hours=8)                           # scheduled tipoff
AFTER = T0 + timedelta(days=1)                          # settlement time


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture(scope="session")
def predictor_version(league_csv, tmp_path_factory):
    """A small synthetic totals model saved like a research version (model + its out-of-sample residuals)."""
    from nba_edge.ingestion import import_csv_file
    from nba_edge.totals.data import complete_seasons, eligible_games, load_team_games
    from nba_edge.totals.estimators import TotalsEstimator
    from nba_edge.totals.features import build_totals_frame, feature_set
    db = tmp_path_factory.mktemp("pred") / "p.db"
    init_db(db)
    import_csv_file(league_csv, db_path=db)
    cfg = TotalsConfig(min_games_per_season=50)
    tg, _ = eligible_games(load_team_games(db))
    frame = build_totals_frame(tg, cfg)
    last = sorted(frame["season"].unique())[-1]
    fit, hold = frame[frame["season"] < last], frame[frame["season"] == last]
    est = TotalsEstimator("ridge_core", feature_set("core", cfg), {"total": "ridge", "margin": "ridge"}).fit(fit)
    h = pd.concat([hold[["game_id", "game_date", "season", "home_pts", "away_pts", "total", "margin"]].reset_index(drop=True),
                   est.predict(hold).reset_index(drop=True)], axis=1).assign(model="selected")
    return registry.save_version(est, {"kind": "test"}, {"holdout_predictions": h})


@pytest.fixture
def predictor(predictor_version):
    return tracking.TotalsPredictor(predictor_version, TotalsConfig(min_games_per_season=50))


@pytest.fixture
def tdb(league_db):
    with get_connection(league_db) as conn:
        schema.apply(conn, _iso(T0))
    return league_db


def _teams(db):
    t = read_sql("SELECT DISTINCT team_id, team_abbreviation FROM team_games ORDER BY team_id", path=db)
    return list(t.itertuples(index=False, name=None))


def _fixture(db, gid, home, away, status="scheduled", hs=None, as_=None, tip=TIP, date="2031-01-10"):
    upsert_fixtures(pd.DataFrame([{
        "game_id": gid, "season": "2030-31", "game_date": date, "tipoff_utc": _iso(tip), "home_team_id": home[0],
        "away_team_id": away[0], "home_team": home[1], "away_team": away[1], "status": status, "status_text": status,
        "home_score": hs, "away_score": as_, "arena": "X", "is_neutral": 0, "game_type": "regular",
        "source": "test", "updated_at": _iso(T0)}]), db)


def _pred(gid, predictor, total=220.0, margin=4.0):
    p = pd.DataFrame({"pred_total": [total], "pred_margin": [margin],
                      "pred_home_pts": [(total + margin) / 2], "pred_away_pts": [(total - margin) / 2]})
    for k, col in (("total", "pred_total"), ("margin", "pred_margin"), ("home", "pred_home_pts"),
                   ("away", "pred_away_pts")):
        lo, hi = ev.interval(p[col], predictor.q[k], 0.8)
        p[f"{k}_lo"], p[f"{k}_hi"] = lo, hi
    return {"fixture": {"game_id": gid}, "projection": p.iloc[0].to_dict(), "data_through": "2031-01-09"}


def _record(db, predictor, gid="G1", now=T0, **kw):
    snap = kw.pop("market_snapshot_id", None)
    return tracking.record_totals_prediction(_pred(gid, predictor, **kw), predictor, db, now=now,
                                             market_snapshot_id=snap)


def _final(db, gid, home, away, hs, as_):
    _fixture(db, gid, home, away, status="final", hs=hs, as_=as_)


def _results(db, gid, home, away, hs, as_, wl=True, minutes=240):
    rows = []
    for (tid, ab), pts, opp, is_home in ((home, hs, as_, 1), (away, as_, hs, 0)):
        w = ("W" if pts > opp else "L") if wl else None
        rows.append((gid, tid, "2030-31", ab, "2031-01-10", is_home, pts, w, minutes, "h" * 32))
    with get_connection(db) as conn:
        conn.executemany("INSERT INTO team_games(game_id, team_id, season, team_abbreviation, game_date, is_home, pts, "
                         "wl, min, row_hash) VALUES (?,?,?,?,?,?,?,?,?,?)", rows)


def _total_market(db, gid, line, over=1.91, under=1.91, captured=T0 - timedelta(minutes=10), lines=None):
    lo, lu = lines or (line, line)
    with get_connection(db) as conn:
        sid = conn.execute("""INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, game_id, captured_at_utc,
                              commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status, created_at_utc)
                              VALUES ('manual_csv','Book A',?,?,?,?,?, '{}', ?, 'mapped', ?)""",
                           (gid, gid, _iso(captured), _iso(TIP), int(captured < TIP), f"h{gid}{line}{captured}",
                            _iso(captured))).lastrowid
        for sel, ln, odds in (("over", lo, over), ("under", lu, under)):
            conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name, selection,
                            line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                            VALUES (?,?,?, 'total','total',?,?,?,?,?,?)""",
                         (sid, gid, "Book A", sel, ln, odds, 1 / odds, _iso(captured), gid))
    return sid


def _status(db, pid):
    return read_sql("SELECT * FROM totals_prediction_status WHERE prediction_id=?", (pid,), path=db).iloc[0]


def _reason(db, pid, now=AFTER):
    return tracking.evaluate_totals_settlement(db, now).set_index("prediction_id").loc[pid, "reason"]


# ---------------------------------------------------------------- persistence and immutability

def test_prediction_is_persisted_with_all_fields(tdb, predictor):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    pid = _record(tdb, predictor)
    r = _status(tdb, pid)
    assert r["game_id"] == "G1" and r["home_team"] == h[1] and r["away_team"] == a[1]
    assert r["tipoff_utc"] == _iso(TIP) and r["created_at_utc"] == _iso(T0)
    assert r["model_version"] == predictor.version and r["model_name"].startswith("totals:")
    assert r["model_artifact_sha256"] == hashlib.sha256(predictor.artifact.read_bytes()).hexdigest()
    assert abs(r["pred_home_pts"] + r["pred_away_pts"] - r["pred_total"]) < 1e-9 and r["pred_total"] == 220.0
    assert r["total_lo"] < 220 < r["total_hi"] and r["residual_sd"] > 0 and r["status"] == "open"
    d = json.loads(r["distribution_json"])
    assert d["method"] == "empirical" and d["n"] > 30 and len(d["residual_sha256"]) == 64
    # no genuine bookmaker line -> no over/under probabilities
    assert pd.isna(r["prob_over"]) and pd.isna(r["market_line"])


def test_predictions_and_settlements_are_immutable(tdb, predictor):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    pid = _record(tdb, predictor)
    for sql in ("UPDATE totals_predictions SET pred_total=1 WHERE prediction_id=?",
                "DELETE FROM totals_predictions WHERE prediction_id=?"):
        with pytest.raises(sqlite3.IntegrityError):
            with get_connection(tdb) as conn:
                conn.execute(sql, (pid,))
    _final(tdb, "G1", h, a, 110, 104)
    tracking.settle_totals(tdb, AFTER)
    for sql in ("UPDATE totals_settlements SET actual_total=1 WHERE prediction_id=?",
                "DELETE FROM totals_settlements WHERE prediction_id=?"):
        with pytest.raises(sqlite3.IntegrityError):
            with get_connection(tdb) as conn:
                conn.execute(sql, (pid,))
    # a second settlement pass never duplicates or alters the outcome
    assert tracking.settle_totals(tdb, AFTER)["written"] == 0


def test_repeat_predictions_of_a_game_are_kept_separately(tdb, predictor):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    first = _record(tdb, predictor, total=220.0)
    before = _status(tdb, first)
    second = _record(tdb, predictor, now=T0 + timedelta(hours=1), total=224.0)
    assert second != first
    rows = read_sql("SELECT prediction_id, created_at_utc, pred_total FROM totals_predictions WHERE game_id='G1'",
                    path=tdb)
    assert list(rows["pred_total"]) == [220.0, 224.0] and rows["created_at_utc"].nunique() == 2
    pd.testing.assert_series_equal(_status(tdb, first), before)
    with pytest.raises(sqlite3.IntegrityError):              # identical timestamp + version = accidental duplicate
        _record(tdb, predictor, now=T0 + timedelta(hours=1), total=224.0)


def test_multiple_model_versions_and_report(tdb, predictor, predictor_version):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    _record(tdb, predictor)
    est = registry.load_model(predictor_version)
    hold = registry.load_frame("holdout_predictions", predictor_version)
    other = registry.save_version(est, {"kind": "test-v2"}, {"holdout_predictions": hold})
    p2 = tracking.TotalsPredictor(other, TotalsConfig(min_games_per_season=50))
    _record(tdb, p2, total=230.0)
    _final(tdb, "G1", h, a, 112, 110)
    tracking.settle_totals(tdb, AFTER)
    rep = tracking.performance_report(tdb)["versions"]
    assert set(rep) == {predictor.version, other}
    assert rep[predictor.version]["total_mae"] == pytest.approx(2.0) and rep[other]["total_mae"] == pytest.approx(8.0)


def test_prediction_refused_after_tipoff_or_without_schema(league_db, tdb, predictor):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    with pytest.raises(ValueError, match="Tipoff"):
        _record(tdb, predictor, now=TIP + timedelta(minutes=1))
    bare = league_db.parent / "bare.db"
    init_db(bare)
    with pytest.raises(schema.TotalsSchemaMissing):
        tracking.record_totals_prediction(_pred("G1", predictor), predictor, bare, now=T0)


# ---------------------------------------------------------------- settlement

def test_correct_score_calculations(tdb, predictor):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    pid = _record(tdb, predictor, total=220.0, margin=4.0)      # home 112, away 108
    _final(tdb, "G1", h, a, 118, 99)
    _results(tdb, "G1", h, a, 118, 99)
    r = tracking.settle_totals(tdb, AFTER)
    assert r["settled"] == 1
    s = _status(tdb, pid)
    assert s["status"] == "settled" and s["result_source"] == "results table + official final fixture"
    assert (s["actual_home_pts"], s["actual_away_pts"], s["actual_total"], s["actual_margin"]) == (118, 99, 217, 19)
    assert (s["err_home"], s["err_away"], s["err_total"], s["err_margin"]) == (-6, 9, 3, -15)
    assert 0 < s["pit_total"] < 1 and s["total_in_interval"] in (0, 1)


@pytest.mark.parametrize("hs,as_,expected,lean", [(120, 110, "over", "win"), (100, 105, "under", "loss"),
                                                   (110, 110 - 0, None, None)])
def test_over_under_push_against_a_genuine_line(tdb, predictor, hs, as_, expected, lean):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    line = 219.5 if expected else 221.0
    sid = _total_market(tdb, "G1", line)
    pid = _record(tdb, predictor, total=225.0, market_snapshot_id=sid)
    p = _status(tdb, pid)
    assert p["market_line"] == line and p["prob_over"] > p["prob_under"]
    assert abs(p["prob_over"] + p["prob_under"] + p["prob_push"] - 1) < 1e-9
    if expected is None:                                # 221 = 221 whole-number line -> push
        hs, as_ = 111, 110
    _final(tdb, "G1", h, a, hs, as_)
    tracking.settle_totals(tdb, AFTER)
    s = _status(tdb, pid)
    assert s["market_result"] == (expected or "push") and s["model_lean"] == "over"
    assert s["lean_result"] == (lean or "push")
    if expected is None:
        assert p["prob_push"] > 0


def test_missing_bookmaker_line_gives_no_market_or_bet_result(tdb, predictor):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    pid = _record(tdb, predictor)
    _final(tdb, "G1", h, a, 130, 120)
    tracking.settle_totals(tdb, AFTER)
    s = _status(tdb, pid)
    assert s["status"] == "settled" and pd.isna(s["market_result"]) and pd.isna(s["model_lean"])
    assert pd.isna(s["lean_result"]) and pd.isna(s["prob_over"])
    rep = tracking.performance_report(tdb)["versions"][predictor.version]
    assert rep["with_genuine_line"] == 0 and "line_calibration" not in rep


def test_invalid_market_snapshots_are_rejected(tdb, predictor):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    late = _total_market(tdb, "G1", 220.5, captured=T0 + timedelta(minutes=30))
    with pytest.raises(ValueError, match="after the prediction"):
        _record(tdb, predictor, market_snapshot_id=late)
    odd = _total_market(tdb, "G1", 220.5, lines=(220.5, 221.5), captured=T0 - timedelta(minutes=20))
    with pytest.raises(ValueError, match="lines differ"):
        _record(tdb, predictor, market_snapshot_id=odd)
    assert read_sql("SELECT COUNT(*) n FROM totals_predictions", path=tdb)["n"].iloc[0] == 0


@pytest.mark.parametrize("status,tip,reason", [
    ("scheduled", TIP, "not started"),
    ("live", T0 - timedelta(hours=1), "in progress"),
    ("scheduled", T0 - timedelta(hours=1), "awaiting results import"),
    ("postponed", TIP, "postponed"),
])
def test_pending_states_are_never_settled(tdb, predictor, status, tip, reason):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    pid = _record(tdb, predictor)
    _fixture(tdb, "G1", h, a, status=status, tip=tip)
    now = T0 + timedelta(hours=2) if reason == "not started" else AFTER
    assert _reason(tdb, pid, now) == reason
    r = tracking.settle_totals(tdb, now)
    assert r["written"] == 0 and _status(tdb, pid)["status"] == "open"


def test_cancelled_game_is_void_and_missing_result_stays_pending(tdb, predictor):
    h, a, c, d = _teams(tdb)[:4]
    _fixture(tdb, "G1", h, a)
    _fixture(tdb, "G2", c, d)
    p1, p2 = _record(tdb, predictor, gid="G1"), _record(tdb, predictor, gid="G2")
    _fixture(tdb, "G1", h, a, status="cancelled")
    with get_connection(tdb) as conn:
        conn.execute("DELETE FROM fixtures WHERE game_id='G2'")
    r = tracking.settle_totals(tdb, AFTER)
    assert r["voided"] == 1 and _status(tdb, p1)["status"] == "void"
    assert pd.isna(_status(tdb, p1)["actual_total"])
    assert _reason(tdb, p2) == "missing result" and _status(tdb, p2)["status"] == "open"


def test_unverified_results_block_settlement(tdb, predictor):
    teams = _teams(tdb)
    cases = {}
    # in-progress snapshot stored as a result while the official final exists (the 0022600237 pattern)
    _fixture(tdb, "G1", teams[0], teams[1]); cases["G1"] = _record(tdb, predictor, gid="G1")
    _final(tdb, "G1", teams[0], teams[1], 123, 131)
    _results(tdb, "G1", teams[0], teams[1], 7, 23, wl=False, minutes=36)
    # results table and official final disagree
    _fixture(tdb, "G2", teams[2], teams[3]); cases["G2"] = _record(tdb, predictor, gid="G2")
    _final(tdb, "G2", teams[2], teams[3], 100, 90)
    _results(tdb, "G2", teams[2], teams[3], 101, 90)
    # official final without a score
    _fixture(tdb, "G3", teams[4], teams[5]); cases["G3"] = _record(tdb, predictor, gid="G3")
    _final(tdb, "G3", teams[4], teams[5], None, None)
    r = tracking.settle_totals(tdb, AFTER)
    assert r["written"] == 0
    for gid, pid in cases.items():
        assert _reason(tdb, pid).startswith("unverified result"), gid


def test_rescheduled_game_is_flagged(tdb, predictor):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    pid = _record(tdb, predictor)
    _fixture(tdb, "G1", h, a, status="final", hs=100, as_=99, date="2031-02-20")
    tracking.settle_totals(tdb, AFTER)
    assert _status(tdb, pid)["game_date_changed"] == 1


# ---------------------------------------------------------------- winner engine untouched

def test_existing_winner_predictions_are_preserved(tdb, predictor):
    from nba_edge.tracker import record_prediction, settle_detailed
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    wid = record_prediction({"version": "v004_test", "model_kind": "production", "game_date": "2031-01-10",
                             "home_team_id": h[0], "away_team_id": a[0], "home_team": h[1], "away_team": a[1],
                             "home_win_prob": 0.6, "away_win_prob": 0.4, "pred_home_pts": 112.0,
                             "pred_away_pts": 106.0, "pred_total": 218.0, "pred_margin": 6.0, "intervals": {},
                             "lineup": {"complete": False, "notes": []}}, game_id="G1", db_path=tdb)
    before = read_sql("SELECT * FROM predictions", path=tdb)
    _record(tdb, predictor)
    _final(tdb, "G1", h, a, 110, 104)
    tracking.settle_totals(tdb, AFTER)
    tracking.performance_report(tdb)
    after = read_sql("SELECT * FROM predictions", path=tdb)
    pd.testing.assert_frame_equal(before, after)                      # totals work never touches winner rows
    assert settle_detailed(tdb)["settled"] == 1                        # winner settlement still works independently
    assert read_sql("SELECT correct FROM predictions WHERE prediction_id=?", (wid,), path=tdb)["correct"].iloc[0] == 1


def test_reset_preserves_totals_history(tdb, predictor):
    from nba_edge.db import reset_db
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    _record(tdb, predictor)
    reset_db(tdb)
    assert read_sql("SELECT COUNT(*) n FROM totals_predictions", path=tdb)["n"].iloc[0] == 1


# ---------------------------------------------------------------- migration

def test_migration_plan_is_read_only_and_apply_is_additive(league_db, tmp_path):
    before = league_db.read_bytes()
    p = migration.plan(league_db)
    assert league_db.read_bytes() == before
    assert p["integrity"] == "ok" and set(p["to_create"]) >= set(schema.TABLES) and not p["lock"]["held"]
    counts = {t: read_sql(f'SELECT COUNT(*) n FROM "{t}"', path=league_db)["n"].iloc[0] for t in ("team_games", "imports")}
    r = migration.apply(league_db, backup_dir=tmp_path / "bk", log=lambda m: None)
    assert r["integrity"] == "ok" and set(r["new_tables"]) == set(schema.TABLES)
    assert sqlite3.connect(r["backup"]).execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    for t, n in counts.items():
        assert read_sql(f'SELECT COUNT(*) n FROM "{t}"', path=league_db)["n"].iloc[0] == n
    assert read_sql("SELECT COUNT(*) n FROM pipeline_locks", path=league_db)["n"].iloc[0] == 0
    assert migration.plan(league_db)["to_create"] == []


def test_migration_refused_while_a_pipeline_job_holds_the_lock(league_db, tmp_path):
    with get_connection(league_db) as conn:
        conn.execute("INSERT INTO pipeline_locks(name, holder, job, acquired_at_utc, expires_at_utc) "
                     "VALUES ('daily','x','monitor',?,?)", (_iso(datetime.now(UTC)),
                                                            _iso(datetime.now(UTC) + timedelta(minutes=30))))
    with pytest.raises(RuntimeError, match="holds the lock"):
        migration.apply(league_db, backup_dir=tmp_path / "bk", log=lambda m: None)
    assert not (tmp_path / "bk").exists() and migration.plan(league_db)["to_create"]


# ---------------------------------------------------------------- end to end with the real feature pipeline

def test_predict_day_end_to_end(tdb, predictor_version):
    h, a = _teams(tdb)[:2]
    last = read_sql("SELECT MAX(game_date) d FROM team_games", path=tdb)["d"].iloc[0]
    day = (pd.Timestamp(last) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    tip = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=23)
    _fixture(tdb, "GX", h, a, tip=tip.to_pydatetime(), date=day)
    now = (tip - pd.Timedelta(hours=6)).to_pydatetime()
    import nba_edge.totals.tracking as T
    orig = T.TotalsPredictor
    T.TotalsPredictor = lambda v: orig(v, TotalsConfig(min_games_per_season=50))
    try:
        r = T.predict_day(day, predictor_version, tdb, now=now)
    finally:
        T.TotalsPredictor = orig
    assert r["predicted"] == 1 and len(r["recorded_ids"]) == 1
    row = _status(tdb, r["recorded_ids"][0])
    assert 150 < row["pred_total"] < 300 and row["data_through"] == last
