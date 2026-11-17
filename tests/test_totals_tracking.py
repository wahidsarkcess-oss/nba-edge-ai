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


from nba_edge.totals import market_config as _mc  # noqa: E402

def K(name):
    """Bookmaker identity key of a synthetic snapshot stored by this module's helpers."""
    return f"manual_csv:-:{name}"


_REAL_BOOKMAKERS, _REAL_ORDER = dict(_mc.BOOKMAKERS), tuple(_mc.REFERENCE_ORDER)   # before any monkeypatch


@pytest.fixture(autouse=True)
def synthetic_allowlist(monkeypatch):
    """Fictional bookmakers, allowlisted for these tests only (no real bookmaker data is used)."""
    from nba_edge.totals import market_config as mc
    books = {"Test Book A": ("test book a",), "Test Book B": ("test book b",), "Test Book C": ("test book c",)}
    monkeypatch.setattr(mc, "BOOKMAKERS", books)
    monkeypatch.setattr(mc, "_ALIAS", {a: c for c, al in books.items() for a in (c.lower(), *al)})
    monkeypatch.setattr(mc, "REFERENCE_ORDER", ("Test Book B", "Test Book A", "Test Book C"))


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
    return tracking.record_totals_prediction(_pred(gid, predictor, **kw), predictor, db, now=now)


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


_SNAP = {"n": 0}


def _total_market(db, gid, line, over=1.91, under=1.91, captured=T0 - timedelta(minutes=10), lines=None,
                  book="Test Book A", provider="manual_csv", observed=(), pre_tipoff=None, sides=("over", "under"),
                  payload=None):
    """One SYNTHETIC stored snapshot (fictional allowlisted bookmakers only). ``observed`` = later reconfirmations."""
    lo, lu = lines or (line, line)
    _SNAP["n"] += 1
    pre = int(captured < TIP) if pre_tipoff is None else pre_tipoff
    with get_connection(db) as conn:
        rid = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES (?, ?, 'success')",
                           (provider, _iso(captured))).lastrowid
        sid = conn.execute("""INSERT INTO odds_snapshots(refresh_id, provider, bookmaker, external_event_id, game_id,
                              captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status,
                              created_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?, 'mapped', ?)""",
                           (rid, provider, book, gid, gid, _iso(captured), _iso(TIP), pre, json.dumps(payload or {}),
                            f"h{_SNAP['n']}", _iso(captured))).lastrowid
        for sel, ln, odds in (("over", lo, over), ("under", lu, under)):
            if sel in sides:
                conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name,
                                selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                                VALUES (?,?,?, 'total','total',?,?,?,?,?,?)""",
                             (sid, gid, book, sel, ln, odds, 1 / odds, _iso(captured), gid))
        conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) "
                     "VALUES (?,?,?, 'first_capture')", (sid, rid, _iso(captured)))
        for t in observed:
            r2 = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES (?, ?, 'success')",
                              (provider, _iso(t))).lastrowid
            conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) "
                         "VALUES (?,?,?, 'reconfirmed')", (sid, r2, _iso(t)))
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
    pid = _record(tdb, predictor, total=225.0)
    assert _status(tdb, pid)["market_snapshot_id"] == sid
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


def test_invalid_market_snapshots_are_never_attached(tdb, predictor):
    h, a = _teams(tdb)[:2]
    _fixture(tdb, "G1", h, a)
    late = _total_market(tdb, "G1", 220.5, captured=T0 + timedelta(minutes=30))      # after the prediction
    _total_market(tdb, "G1", 220.5, lines=(220.5, 221.5), captured=T0 - timedelta(minutes=20), book="Test Book B")
    pid = _record(tdb, predictor)
    p = _status(tdb, pid)
    assert pd.isna(p["market_line"]) and pd.isna(p["market_snapshot_id"]) and pd.isna(p["prob_over"])
    m = json.loads(p["details_json"])["market"]
    # the snapshot stored after the prediction is never even considered (F1); the invalid one is rejected
    assert {r["reason"] for r in m["rejected_snapshots"]} == {"mismatched lines"}
    assert m["stored_after_prediction"] == [late]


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


# ---------------------------------------------------------------- Phase E3: decision-time bookmaker lines
# Synthetic snapshots of fictional allowlisted bookmakers only; prediction time T0, tipoff T0 + 8 h.

def _evidence(db, pid):
    return json.loads(_status(db, pid)["details_json"])["market"]


def _g1(db):
    h, a = _teams(db)[:2]
    _fixture(db, "G1", h, a)
    return h, a


def _no_market(p):
    return all(pd.isna(p[c]) for c in ("market_line", "market_bookmaker", "market_snapshot_id", "market_over_odds",
                                       "market_under_odds", "market_captured_at_utc", "prob_over", "prob_under",
                                       "prob_push"))


def test_e3_one_valid_bookmaker_is_attached_with_exact_line_probabilities(tdb, predictor):
    from nba_edge.totals import markets as M
    _g1(tdb)
    cap = T0 - timedelta(minutes=10)
    sid = _total_market(tdb, "G1", 221.5, over=1.95, under=1.87, captured=cap)
    pid = _record(tdb, predictor, total=225.0)
    p, m = _status(tdb, pid), _evidence(tdb, pid)
    assert (p["market_line"], p["market_bookmaker"], p["market_snapshot_id"]) == (221.5, K("Test Book A"), sid)
    assert (p["market_over_odds"], p["market_under_odds"], p["market_captured_at_utc"]) == (1.95, 1.87, _iso(cap))
    exp = predictor.dist.over_under(225.0, 221.5)
    assert (p["prob_over"], p["prob_under"], p["prob_push"]) == pytest.approx((exp["over"], exp["under"], 0.0))
    assert abs(p["prob_over"] + p["prob_under"] + p["prob_push"] - 1) < 1e-9
    [b] = m["bookmakers"]
    assert m["reference_bookmaker"] == K("Test Book A") and b["snapshot_id"] == sid
    assert b["observed_at_utc"] == _iso(cap) and b["captured_at_utc"] == _iso(cap)
    assert b["model_probabilities"]["over"] == p["prob_over"]
    nv = M.no_vig_total(1.95, 1.87, 221.5)            # bookmaker no-vig kept separately from the model
    assert b["bookmaker_no_vig"] == pytest.approx(nv)
    assert b["bookmaker_no_vig"]["no_vig_over"] != pytest.approx(p["prob_over"])
    assert m["prediction_created_at_utc"] == _iso(T0) and m["unavailable"] == {} and m["rejected_snapshots"] == []


def test_e3_multiple_bookmakers_keep_their_own_lines_and_prices(tdb, predictor):
    _g1(tdb)
    sa = _total_market(tdb, "G1", 221.5, book="Test Book A")
    sb = _total_market(tdb, "G1", 223.0, over=1.87, under=1.95, book="Test Book B", captured=T0 - timedelta(minutes=5))
    sc = _total_market(tdb, "G1", 220.5, over=1.80, under=2.02, book="Test Book C", captured=T0 - timedelta(minutes=30))
    pid = _record(tdb, predictor, total=225.0)
    p, m = _status(tdb, pid), _evidence(tdb, pid)
    books = {b["bookmaker"]: b for b in m["bookmakers"]}
    assert {k: (v["snapshot_id"], v["line"], v["over_odds"], v["under_odds"]) for k, v in books.items()} == {
        K("Test Book A"): (sa, 221.5, 1.91, 1.91), K("Test Book B"): (sb, 223.0, 1.87, 1.95),
        K("Test Book C"): (sc, 220.5, 1.80, 2.02)}
    for b in books.values():                          # each bookmaker's probabilities at its OWN line
        exp = predictor.dist.over_under(225.0, b["line"])
        assert b["model_probabilities"] == pytest.approx(exp)
    # the row's market columns are ONE bookmaker (REFERENCE_ORDER tie-break), never a blend
    assert m["reference_bookmaker"] == K("Test Book B")
    assert (p["market_bookmaker"], p["market_snapshot_id"], p["market_line"]) == (K("Test Book B"), sb, 223.0)
    assert (p["market_over_odds"], p["market_under_odds"]) == (1.87, 1.95)
    assert p["prob_over"] == pytest.approx(books[K("Test Book B")]["model_probabilities"]["over"])
    assert p["prob_push"] > 0                          # 223.0 is a whole-number line


def test_e3_no_bookmaker_odds_records_prediction_without_market(tdb, predictor):
    _g1(tdb)
    pid = _record(tdb, predictor, total=219.0)
    p, m = _status(tdb, pid), _evidence(tdb, pid)
    assert p["pred_total"] == 219.0 and _no_market(p)          # the projection is never used as a line
    assert m["bookmakers"] == [] and m["reference_bookmaker"] is None


def test_e3_missing_over_or_under_is_not_attached(tdb, predictor):
    _g1(tdb)
    _total_market(tdb, "G1", 221.5, sides=("over",), book="Test Book A")
    _total_market(tdb, "G1", 221.5, sides=("under",), book="Test Book B")
    pid = _record(tdb, predictor)
    m = _evidence(tdb, pid)
    assert _no_market(_status(tdb, pid)) and m["bookmakers"] == []
    assert [r["reason"] for r in m["rejected_snapshots"]] == ["incomplete over/under pair"] * 2


def test_e3_odds_observed_after_the_prediction_are_never_used(tdb, predictor):
    _g1(tdb)
    early = _total_market(tdb, "G1", 220.5, captured=T0 - timedelta(minutes=10))
    after_a = _total_market(tdb, "G1", 223.5, captured=T0 + timedelta(minutes=3))   # newer, but after prediction
    after_b = _total_market(tdb, "G1", 221.0, captured=T0 + timedelta(minutes=2), book="Test Book B")
    # an older snapshot re-observed only AFTER the prediction does not become current at prediction time
    _total_market(tdb, "G1", 219.5, captured=T0 - timedelta(minutes=40), book="Test Book C",
                  observed=(T0 + timedelta(minutes=1),))
    sc = _total_market(tdb, "G1", 222.5, captured=T0 - timedelta(minutes=20), book="Test Book C")
    pid = _record(tdb, predictor)
    p, m = _status(tdb, pid), _evidence(tdb, pid)
    books = {b["bookmaker"]: b for b in m["bookmakers"]}
    assert books[K("Test Book A")]["snapshot_id"] == early and books[K("Test Book A")]["line"] == 220.5
    assert books[K("Test Book C")]["snapshot_id"] == sc
    # Test Book B's only snapshot was stored after the prediction: it is never considered at all (F1)
    assert K("Test Book B") not in books and K("Test Book B") not in m["unavailable"]
    assert sorted(m["stored_after_prediction"]) == sorted([after_a, after_b])
    assert all(b["observed_at_utc"] <= _iso(T0) for b in books.values())
    assert p["market_bookmaker"] == K("Test Book A")      # B (first in order) had nothing usable at T0


def test_e3_odds_captured_at_or_after_tipoff_are_rejected(tdb, predictor):
    _g1(tdb)
    _total_market(tdb, "G1", 221.5, pre_tipoff=0)       # ingestion marked it as captured after tipoff
    pid = _record(tdb, predictor)
    m = _evidence(tdb, pid)
    assert _no_market(_status(tdb, pid))
    assert [r["reason"] for r in m["rejected_snapshots"]] == ["captured at or after tipoff"]


def test_e3_stale_snapshot_is_not_used_unless_reconfirmed(tdb, predictor):
    _g1(tdb)
    _total_market(tdb, "G1", 221.5, captured=T0 - timedelta(minutes=90))
    pid = _record(tdb, predictor)
    m = _evidence(tdb, pid)
    assert _no_market(_status(tdb, pid)) and "stale" in m["unavailable"][K("Test Book A")]
    # the same price reconfirmed by a refresh 5 minutes before the prediction is current
    sid = _total_market(tdb, "G1", 222.5, captured=T0 - timedelta(minutes=95), book="Test Book B",
                        observed=(T0 - timedelta(minutes=5),))
    p2 = _status(tdb, _record(tdb, predictor, now=T0 + timedelta(seconds=1)))
    assert p2["market_snapshot_id"] == sid and p2["market_captured_at_utc"] == _iso(T0 - timedelta(minutes=95))
    b = _evidence(tdb, int(p2["prediction_id"]))["bookmakers"]
    assert [x["observed_at_utc"] for x in b] == [_iso(T0 - timedelta(minutes=5))]


def test_e3_latest_of_several_eligible_snapshots_is_selected(tdb, predictor):
    _g1(tdb)
    for mins, line in ((50, 219.5), (30, 220.5)):
        _total_market(tdb, "G1", line, captured=T0 - timedelta(minutes=mins))
    last = _total_market(tdb, "G1", 221.5, captured=T0 - timedelta(minutes=5))
    pid = _record(tdb, predictor)
    m = _evidence(tdb, pid)
    assert [b["snapshot_id"] for b in m["bookmakers"]] == [last]
    assert _status(tdb, pid)["market_line"] == 221.5


def test_e3_whole_number_line_push_probability_and_settlement(tdb, predictor):
    h, a = _g1(tdb)
    _total_market(tdb, "G1", 222.0)
    pid = _record(tdb, predictor, total=222.0)
    p = _status(tdb, pid)
    exp = predictor.dist.over_under(222.0, 222.0)
    assert p["prob_push"] > 0 and p["prob_push"] == pytest.approx(exp["push"])
    assert abs(p["prob_over"] + p["prob_under"] + p["prob_push"] - 1) < 1e-9
    _final(tdb, "G1", h, a, 112, 110)
    tracking.settle_totals(tdb, AFTER)
    assert _status(tdb, pid)["market_result"] == "push"


@pytest.mark.parametrize("line", [180.5, 205.0, 221.5, 225.0, 260.5])
def test_e3_probabilities_sum_to_one(tdb, predictor, line):
    _g1(tdb)
    _total_market(tdb, "G1", line)
    p = _status(tdb, _record(tdb, predictor, total=225.0))
    assert p["market_line"] == line
    assert abs(p["prob_over"] + p["prob_under"] + p["prob_push"] - 1) < 1e-9
    assert (p["prob_push"] > 0) == float(line).is_integer()


def test_e3_snapshot_and_provenance_are_associated(tdb, predictor):
    _g1(tdb)
    payload = {"source_file": "synthetic_totals.csv", "source": "synthetic test source",
               "rows": [{"market": "total", "source_url": "https://example.invalid/totals", "collected_by": "tester"},
                        {"market": "moneyline", "source_url": "https://example.invalid/other", "collected_by": "x"}]}
    sid = _total_market(tdb, "G1", 221.5, payload=payload)
    pid = _record(tdb, predictor)
    [b] = _evidence(tdb, pid)["bookmakers"]
    snap = read_sql("SELECT * FROM odds_snapshots WHERE snapshot_id=?", (sid,), path=tdb).iloc[0]
    pv = b["provenance"]
    assert b["snapshot_id"] == sid == _status(tdb, pid)["market_snapshot_id"]
    assert (pv["provider"], pv["refresh_id"], pv["payload_hash"]) == ("manual_csv", snap["refresh_id"],
                                                                     snap["payload_hash"])
    assert (pv["source_file"], pv["source"]) == ("synthetic_totals.csv", "synthetic test source")
    assert pv["source_url"] == ["https://example.invalid/totals"] and pv["collected_by"] == ["tester"]
    assert pv["external_event_id"] == "G1" and b["source_bookmaker"] == "Test Book A"


def test_e3_unverified_bookmaker_is_not_used(tdb, predictor):
    _g1(tdb)
    _total_market(tdb, "G1", 221.5, book="Unlisted Book")
    pid = _record(tdb, predictor)
    assert _no_market(_status(tdb, pid))
    assert [r["reason"] for r in _evidence(tdb, pid)["rejected_snapshots"]] == ["unverified bookmaker"]


def test_e3_prediction_with_market_evidence_is_immutable(tdb, predictor):
    _g1(tdb)
    _total_market(tdb, "G1", 221.5)
    pid = _record(tdb, predictor)
    with get_connection(tdb) as conn:
        for stmt in ("UPDATE totals_predictions SET market_line = 230.5 WHERE prediction_id = ?",
                     "UPDATE totals_predictions SET details_json = '{}' WHERE prediction_id = ?",
                     "UPDATE totals_predictions SET prob_over = 0.9 WHERE prediction_id = ?",
                     "DELETE FROM totals_predictions WHERE prediction_id = ?"):
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(stmt, (pid,))
    assert _status(tdb, pid)["market_line"] == 221.5


def _digest(db, tables):
    out = {}
    with sqlite3.connect(db) as conn:
        for t in tables:
            rows = conn.execute(f'SELECT * FROM "{t}" ORDER BY rowid').fetchall()
            out[t] = hashlib.sha256(repr(rows).encode()).hexdigest()
    return out


def test_e3_winner_records_and_odds_evidence_are_unchanged(tdb, predictor):
    from nba_edge.tracker import record_prediction, settle_detailed
    h, a = _g1(tdb)
    record_prediction({"version": "v004_test", "model_kind": "production", "game_date": "2031-01-10",
                       "home_team_id": h[0], "away_team_id": a[0], "home_team": h[1], "away_team": a[1],
                       "home_win_prob": 0.6, "away_win_prob": 0.4, "pred_home_pts": 112.0, "pred_away_pts": 106.0,
                       "pred_total": 218.0, "pred_margin": 6.0, "intervals": {},
                       "lineup": {"complete": False, "notes": []}}, game_id="G1", db_path=tdb)
    _total_market(tdb, "G1", 221.5)
    tables = ("predictions", "market_assessments", "odds_snapshots", "market_quotes", "odds_observations",
              "odds_refresh_log", "team_games", "fixtures")
    before = _digest(tdb, tables)
    _record(tdb, predictor)
    assert _digest(tdb, tables) == before
    _final(tdb, "G1", h, a, 110, 104)
    tracking.settle_totals(tdb, AFTER)
    assert settle_detailed(tdb)["settled"] == 1


def test_e3_predict_day_attaches_market_and_dry_run_writes_nothing(tdb, predictor_version):
    h, a = _teams(tdb)[:2]
    last = read_sql("SELECT MAX(game_date) d FROM team_games", path=tdb)["d"].iloc[0]
    day = (pd.Timestamp(last) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    tip = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=23)
    _fixture(tdb, "GX", h, a, tip=tip.to_pydatetime(), date=day)
    now = (tip - pd.Timedelta(hours=6)).to_pydatetime()
    sid = _total_market(tdb, "GX", 221.5, captured=now - timedelta(minutes=10), pre_tipoff=1)
    import nba_edge.totals.tracking as T
    orig = T.TotalsPredictor
    T.TotalsPredictor = lambda v: orig(v, TotalsConfig(min_games_per_season=50))
    try:
        dry = T.predict_day(day, predictor_version, tdb, now=now, record=False)
        assert read_sql("SELECT COUNT(*) n FROM totals_predictions", path=tdb)["n"].iloc[0] == 0
        assert [b["snapshot_id"] for b in dry["predictions"][0]["market"]["bookmakers"]] == [sid]
        r = T.predict_day(day, predictor_version, tdb, now=now)
    finally:
        T.TotalsPredictor = orig
    row = _status(tdb, r["recorded_ids"][0])
    assert row["market_snapshot_id"] == sid and row["market_line"] == 221.5
    assert r["predictions"][0]["market"]["bookmakers"][0]["snapshot_id"] == sid
    exp = dry["predictions"][0]["market"]["bookmakers"][0]["model_probabilities"]
    assert row["prob_over"] == pytest.approx(exp["over"])


def test_e3_reference_order_covers_every_allowlisted_bookmaker_once():
    """The real configuration: the reference tie-break must rank every allowlisted bookmaker, so the reference is
    never chosen by an implicit fallback."""
    assert sorted(_REAL_ORDER) == sorted(_REAL_BOOKMAKERS) and len(set(_REAL_ORDER)) == len(_REAL_ORDER)
