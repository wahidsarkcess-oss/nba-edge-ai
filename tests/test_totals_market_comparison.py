"""Phase E4: decision-time vs closing totals market comparisons. Temporary databases and SYNTHETIC snapshots of
fictional allowlisted bookmakers ("Test Book A/B/C") only."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.totals import comparison_schema, migration, schema, tracking
from nba_edge.totals import market_comparison as MC
from nba_edge.totals import markets as M
from nba_edge.totals.locks import LockHeld
from tests.test_totals_tracking import (  # noqa: F401  (fixtures are used by name)
    T0, TIP, _digest, _fixture, _iso, _record, _teams, _total_market, predictor, predictor_version,
    synthetic_allowlist, tdb)

def K(name):
    """Bookmaker identity key of a synthetic snapshot stored by this module's helpers."""
    return f"manual_csv:-:{name}"


NOW = TIP + timedelta(minutes=MC.FINALISE_AFTER_MINUTES + 1)     # comparison time (after the closing window)


@pytest.fixture
def cdb(tdb):
    with get_connection(tdb) as conn:
        comparison_schema.apply(conn, _iso(T0))
    return tdb


def _g1(db):
    h, a = _teams(db)[:2]
    _fixture(db, "G1", h, a)
    return h, a


def _rows(db):
    return read_sql("SELECT * FROM totals_market_comparisons ORDER BY bookmaker", path=db)


def _one(res, pid=None):
    [b] = [x for x in res["predictions"] if pid is None or x["prediction_id"] == pid]
    return b


# ---------------------------------------------------------------- evidence content

def test_complete_evidence_per_bookmaker_with_different_lines(cdb, predictor):
    _g1(cdb)
    da = _total_market(cdb, "G1", 221.5, over=1.95, under=1.87, captured=T0 - timedelta(minutes=10))
    db_ = _total_market(cdb, "G1", 219.0, book="Test Book B", captured=T0 - timedelta(minutes=5),
                        observed=(TIP - timedelta(minutes=5),))           # same price reconfirmed near the close
    pid = _record(cdb, predictor, total=224.0)
    ca = _total_market(cdb, "G1", 223.5, over=1.90, under=1.92, captured=TIP - timedelta(minutes=10))
    r = MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    assert r["inserted"] == 2 and _one(r)["category"] == "complete"
    rows = _rows(cdb).set_index("bookmaker")
    a, b = rows.loc[K("Test Book A")], rows.loc[K("Test Book B")]
    assert (a["status"], a["decision_snapshot_id"], a["closing_snapshot_id"]) == ("complete", da, ca)
    assert (a["decision_line"], a["closing_line"], a["line_move"]) == (221.5, 223.5, 2.0)
    assert a["over_odds_move"] == pytest.approx(1.90 - 1.95) and a["under_odds_move"] == pytest.approx(1.92 - 1.87)
    assert a["decision_observed_at_utc"] == _iso(T0 - timedelta(minutes=10))
    assert a["closing_observed_at_utc"] == _iso(TIP - timedelta(minutes=10)) and a["same_snapshot"] == 0
    # B: one snapshot is both the decision and the closing price, observed twice
    assert (b["decision_snapshot_id"], b["closing_snapshot_id"], b["same_snapshot"], b["line_move"]) == \
        (db_, db_, 1, 0.0)
    assert b["closing_observed_at_utc"] == _iso(TIP - timedelta(minutes=5))
    # no-vig (bookmaker) and model probabilities are separate and each at the bookmaker's own line
    nv_d, nv_c = M.no_vig_total(1.95, 1.87, 221.5), M.no_vig_total(1.90, 1.92, 223.5)
    assert (a["decision_no_vig_over"], a["decision_overround"]) == pytest.approx((nv_d["no_vig_over"],
                                                                                 nv_d["overround"]))
    assert a["closing_no_vig_over"] == pytest.approx(nv_c["no_vig_over"])
    assert a["no_vig_over_move"] == pytest.approx(nv_c["no_vig_over"] - nv_d["no_vig_over"])
    stored = {x["bookmaker"]: x for x in json.loads(
        read_sql("SELECT details_json FROM totals_predictions", path=cdb)["details_json"].iloc[0])["market"]["bookmakers"]}
    assert a["model_prob_over_at_decision"] == stored[K("Test Book A")]["model_probabilities"]["over"]
    assert a["model_prob_over_at_closing"] == pytest.approx(predictor.dist.over_under(224.0, 223.5)["over"])
    assert a["model_prob_over_at_closing"] != pytest.approx(a["closing_no_vig_over"])
    # whole-number line: push probability and probabilities sum to one
    assert b["model_prob_push_at_decision"] > 0 and b["model_prob_push_at_closing"] > 0
    for side in ("decision", "closing"):
        assert abs(sum(b[f"model_prob_{k}_at_{side}"] for k in ("over", "under", "push")) - 1) < 1e-9
    assert a["model_prob_push_at_closing"] == 0
    assert set(rows["prediction_id"]) == {pid}


def test_latest_of_several_snapshots_is_used_for_each_side(cdb, predictor):
    _g1(cdb)
    for mins, line in ((45, 219.5), (25, 220.5)):
        _total_market(cdb, "G1", line, captured=T0 - timedelta(minutes=mins))
    dec = _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=5))
    _record(cdb, predictor)
    for mins, line in ((50, 222.5), (20, 223.5)):
        _total_market(cdb, "G1", line, captured=TIP - timedelta(minutes=mins))
    close = _total_market(cdb, "G1", 224.5, captured=TIP - timedelta(minutes=3))
    MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    [row] = _rows(cdb).to_dict(orient="records")
    assert (row["decision_snapshot_id"], row["closing_snapshot_id"], row["line_move"]) == (dec, close, 3.0)


def test_missing_decision_evidence_is_explicit(cdb, predictor):
    _g1(cdb)
    _record(cdb, predictor)                                   # no odds at prediction time
    c = _total_market(cdb, "G1", 222.5, captured=TIP - timedelta(minutes=15))
    r = MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    [row] = _rows(cdb).to_dict(orient="records")
    assert row["status"] == "closing_only" and row["closing_snapshot_id"] == c
    assert all(pd.isna(row[k]) for k in ("decision_snapshot_id", "decision_line", "model_prob_over_at_decision",
                                          "line_move", "same_snapshot"))
    assert json.loads(row["details_json"])["decision_reason"] == "no decision-time line recorded for this bookmaker"
    assert _one(r)["category"] == "no_valid_decision_odds"


def test_missing_closing_evidence_is_explicit(cdb, predictor):
    _g1(cdb)
    _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=10))   # last seen ~8 h before tipoff
    _record(cdb, predictor)
    r = MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    [row] = _rows(cdb).to_dict(orient="records")
    assert row["status"] == "decision_only" and pd.isna(row["closing_snapshot_id"]) and pd.isna(row["line_move"])
    assert pd.isna(row["model_prob_over_at_closing"])
    assert json.loads(row["details_json"])["closing_reason"].startswith("Closing odds unavailable")
    assert _one(r)["category"] == "decision_without_closing"


def test_no_evidence_at_all_creates_no_rows(cdb, predictor):
    _g1(cdb)
    _record(cdb, predictor)
    r = MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    assert r["inserted"] == 0 and _rows(cdb).empty and _one(r)["category"] == "no_valid_decision_odds"


# ---------------------------------------------------------------- temporal rules and leakage

def test_stale_future_and_post_tipoff_evidence_is_never_used(cdb, predictor):
    _g1(cdb)
    _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=90))           # stale at prediction time
    _record(cdb, predictor)
    _total_market(cdb, "G1", 230.5, captured=TIP + timedelta(minutes=5), pre_tipoff=0, book="Test Book B")
    _total_market(cdb, "G1", 229.5, captured=TIP - timedelta(minutes=90), book="Test Book C",
                  observed=(TIP + timedelta(minutes=2),))       # only re-observed after tipoff
    _total_market(cdb, "G1", 231.5, captured=NOW + timedelta(hours=2), book="Test Book B", pre_tipoff=1)
    r = MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    assert r["inserted"] == 0 and _rows(cdb).empty
    rep = MC.report(cdb, now=NOW)
    assert rep["decision_unavailable_by_reason"] == {"stale": 1}
    assert rep["rejected_snapshots_by_reason"] == {"captured at or after tipoff": 1, "timestamp in the future": 1}
    assert any(k.startswith("Closing odds unavailable") for k in rep["closing_unavailable_by_reason"])
    assert rep["prediction_categories"] == {"no_valid_decision_odds": 1}


@pytest.mark.parametrize("gap,available", [(60, True), (59, True), (61, False), (0, False)])
def test_closing_window_boundaries(cdb, predictor, gap, available):
    _g1(cdb)
    _record(cdb, predictor)
    sid = _total_market(cdb, "G1", 222.5, captured=TIP - timedelta(minutes=120),     # outside window itself
                        observed=(TIP - timedelta(minutes=gap),))
    MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    rows = _rows(cdb)
    if available:
        assert rows["closing_snapshot_id"].tolist() == [sid]
        assert rows["closing_observed_at_utc"].tolist() == [_iso(TIP - timedelta(minutes=gap))]
    else:                                  # 61 min: outside the window; 0 min: observed AT tipoff (not pre-tipoff)
        assert rows.empty


def test_odds_stored_after_the_prediction_never_become_decision_evidence(cdb, predictor):
    _g1(cdb)
    _record(cdb, predictor)
    late = _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=5))      # imported later, captured before
    r = MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    b = _one(r)
    assert _rows(cdb).empty and b["category"] == "no_valid_decision_odds"
    assert [x["snapshot_id"] for x in b["retrospective_decision"]] == [late]


def test_comparison_waits_for_the_closing_window_and_skips_changed_fixtures(cdb, predictor):
    h, a = _g1(cdb)
    _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=10))
    _record(cdb, predictor)
    early = MC.generate(cdb, now=TIP + timedelta(minutes=10), apply=True, log=lambda m: None)
    assert _one(early)["state"] == "awaiting_closing_window" and early["inserted"] == 0
    _fixture(cdb, "G1", h, a, tip=TIP + timedelta(days=1))                 # rescheduled after the prediction
    moved = MC.generate(cdb, now=NOW + timedelta(days=2), apply=True, log=lambda m: None)
    assert _one(moved)["state"] == "not_comparable" and "tipoff changed" in _one(moved)["reason"]
    _fixture(cdb, "G1", h, a, status="postponed")
    assert _one(MC.plan(cdb, now=NOW))["reason"] == "fixture postponed"
    assert _rows(cdb).empty


def test_recorded_decision_evidence_must_still_verify(cdb, predictor, monkeypatch):
    from nba_edge.totals import market_config as mc
    _g1(cdb)
    _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=10))
    _record(cdb, predictor)
    books = {"Test Book B": ("test book b",)}                       # Test Book A removed from the allowlist
    monkeypatch.setattr(mc, "BOOKMAKERS", books)
    monkeypatch.setattr(mc, "_ALIAS", {"test book b": "Test Book B"})
    b = _one(MC.plan(cdb, now=NOW))
    assert b["rows"] == [] and "no longer a valid" in b["decision_not_verified"][K("Test Book A")]


# ---------------------------------------------------------------- provenance, idempotency, immutability

def test_snapshot_and_provenance_linkage(cdb, predictor):
    _g1(cdb)
    payload = {"source_file": "synthetic.csv", "source": "synthetic source",
               "rows": [{"market": "total", "source_url": "https://example.invalid/t", "collected_by": "tester"}]}
    d = _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=10), payload=payload)
    pid = _record(cdb, predictor)
    c = _total_market(cdb, "G1", 222.5, captured=TIP - timedelta(minutes=10), payload=payload)
    MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    [row] = _rows(cdb).to_dict(orient="records")
    snaps = read_sql("SELECT snapshot_id, payload_hash FROM odds_snapshots", path=cdb).set_index("snapshot_id")
    assert row["prediction_id"] == pid
    assert row["decision_payload_hash"] == snaps.loc[d, "payload_hash"]
    assert row["closing_payload_hash"] == snaps.loc[c, "payload_hash"]
    prov = json.loads(row["provenance_json"])
    assert prov["decision"]["source_file"] == "synthetic.csv" and prov["closing"]["source_url"] == ["https://example.invalid/t"]
    assert prov["closing"]["provider"] == "manual_csv" and prov["decision"]["collected_by"] == ["tester"]


def test_generation_is_idempotent_and_never_overwrites(cdb, predictor):
    _g1(cdb)
    _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=10))
    _record(cdb, predictor)
    _total_market(cdb, "G1", 222.5, captured=TIP - timedelta(minutes=20))
    first = MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    before = _rows(cdb)
    second = MC.generate(cdb, now=NOW + timedelta(hours=1), apply=True, log=lambda m: None)
    assert (first["inserted"], second["inserted"], second["unchanged"], second["conflicts"]) == (1, 0, 1, [])
    # a pre-tipoff price imported later changes the recomputed closing evidence -> reported, never overwritten
    _total_market(cdb, "G1", 223.5, captured=TIP - timedelta(minutes=2))
    third = MC.generate(cdb, now=NOW + timedelta(hours=2), apply=True, log=lambda m: None)
    assert third["inserted"] == 0 and len(third["conflicts"]) == 1
    pd.testing.assert_frame_equal(before, _rows(cdb))
    assert MC.report(cdb, now=NOW + timedelta(hours=2))["conflicts"] == third["conflicts"]


def test_dry_run_writes_nothing(cdb, predictor):
    _g1(cdb)
    _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=10))
    _record(cdb, predictor)
    tables = ("totals_market_comparisons", "totals_predictions", "pipeline_locks", "odds_snapshots")
    before = _digest(cdb, tables)
    r = MC.generate(cdb, now=NOW, apply=False)
    MC.report(cdb, now=NOW)
    assert len(r["new"]) == 1 and r["inserted"] == 0 and _digest(cdb, tables) == before


def test_comparisons_are_immutable_and_constraints_hold(cdb, predictor):
    _g1(cdb)
    _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=10))
    _record(cdb, predictor)
    _total_market(cdb, "G1", 222.5, captured=TIP - timedelta(minutes=20))
    [good] = MC.plan(cdb, now=NOW)["new"]
    MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    with get_connection(cdb) as conn:
        for stmt in ("UPDATE totals_market_comparisons SET closing_line = 230.5",
                     "UPDATE totals_market_comparisons SET details_json = '{}'",
                     "DELETE FROM totals_market_comparisons"):
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(stmt)
    bad_rows = {
        "decision observed after prediction": {"decision_observed_at_utc": _iso(T0 + timedelta(minutes=1))},
        "closing observed at tipoff": {"closing_observed_at_utc": _iso(TIP)},
        "closing outside window": {"closing_observed_at_utc": _iso(TIP - timedelta(minutes=61)),
                                   "closing_captured_at_utc": _iso(TIP - timedelta(minutes=61))},
        "inconsistent status": {"status": "decision_only"},
        "wrong line movement": {"line_move": 5.0},
        "partial closing side": {"closing_over_odds": None},
        "model probabilities not summing to one": {"model_prob_over_at_closing": 0.9},
    }
    for label, change in bad_rows.items():
        row = {**good, **change, "bookmaker": f"x {label}", "created_at_utc": _iso(NOW)}
        with pytest.raises(sqlite3.IntegrityError), get_connection(cdb) as conn:
            conn.execute(f"INSERT INTO totals_market_comparisons({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                         tuple(row.values()))
    assert len(_rows(cdb)) == 1


def test_generation_refused_while_the_pipeline_lock_is_held(cdb, predictor):
    _g1(cdb)
    _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=10))
    _record(cdb, predictor)
    with get_connection(cdb) as conn:
        conn.execute("INSERT INTO pipeline_locks(name, holder, job, acquired_at_utc, expires_at_utc) VALUES "
                     "('daily','x','monitor',?,?)", (_iso(datetime.now(UTC)),
                                                     _iso(datetime.now(UTC) + timedelta(minutes=30))))
    with pytest.raises(LockHeld):
        MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    assert _rows(cdb).empty
    assert read_sql("SELECT holder FROM pipeline_locks", path=cdb)["holder"].tolist() == ["x"]


def test_requires_the_comparison_schema(tdb, predictor):
    with pytest.raises(comparison_schema.ComparisonSchemaMissing):
        MC.plan(tdb, now=NOW)


# ---------------------------------------------------------------- report and preservation

def test_report_separates_the_evidence_categories(cdb, predictor):
    h, a = _teams(cdb)[:2]
    games = {"G1": "complete", "G2": "decision_without_closing", "G3": "no_valid_decision_odds"}
    for gid in games:
        _fixture(cdb, gid, h, a)
    _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=10))
    _total_market(cdb, "G2", 221.5, captured=T0 - timedelta(minutes=10))
    for gid in games:
        _record(cdb, predictor, gid=gid)
    _total_market(cdb, "G1", 222.0, captured=TIP - timedelta(minutes=10))
    MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    rep = MC.report(cdb, now=NOW)
    assert rep["prediction_categories"] == {"complete": 1, "decision_without_closing": 1, "no_valid_decision_odds": 1}
    assert {p["game_id"]: p["category"] for p in rep["predictions"]} == games
    assert rep["stored_rows_by_status"] == {"complete": 1, "decision_only": 1} and rep["pending_new_rows"] == 0
    assert rep["stored_movement_descriptive"]["mean_line_move"] == 0.5
    keys = " ".join(list(rep) + list(rep["stored_movement_descriptive"])).lower()
    assert not any(w in keys for w in ("roi", "profit", "yield", "edge", "stake", "recommend", "bet"))


def test_existing_records_are_preserved(cdb, predictor):
    from nba_edge.tracker import record_prediction, settle_detailed
    h, a = _g1(cdb)
    record_prediction({"version": "v004_test", "model_kind": "production", "game_date": "2031-01-10",
                       "home_team_id": h[0], "away_team_id": a[0], "home_team": h[1], "away_team": a[1],
                       "home_win_prob": 0.6, "away_win_prob": 0.4, "pred_home_pts": 112.0, "pred_away_pts": 106.0,
                       "pred_total": 218.0, "pred_margin": 6.0, "intervals": {},
                       "lineup": {"complete": False, "notes": []}}, game_id="G1", db_path=cdb)
    _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=10))
    _record(cdb, predictor)
    _total_market(cdb, "G1", 222.5, captured=TIP - timedelta(minutes=10))
    tables = ("predictions", "market_assessments", "totals_predictions", "totals_settlements", "odds_snapshots",
              "market_quotes", "odds_observations", "team_games", "fixtures")
    before = _digest(cdb, tables)
    MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    MC.report(cdb, now=NOW)
    assert _digest(cdb, tables) == before and len(_rows(cdb)) == 1
    from tests.test_totals_tracking import _final
    _final(cdb, "G1", h, a, 112, 110)
    assert tracking.settle_totals(cdb, NOW + timedelta(days=1))["settled"] == 1
    assert settle_detailed(cdb)["settled"] == 1


def test_reset_preserves_comparisons(cdb, predictor):
    from nba_edge.db import reset_db
    _g1(cdb)
    _total_market(cdb, "G1", 221.5, captured=T0 - timedelta(minutes=10))
    _record(cdb, predictor)
    MC.generate(cdb, now=NOW, apply=True, log=lambda m: None)
    reset_db(cdb)
    assert len(_rows(cdb)) == 1


# ---------------------------------------------------------------- migration (temporary databases)

def _objects(db):
    return {r[0] for r in sqlite3.connect(db).execute("SELECT name FROM sqlite_master")}


def test_comparison_migration_requires_tracking_and_is_additive(league_db, tmp_path):
    unit = migration.UNITS["comparisons"]
    p = migration.plan(league_db, unit=unit)
    assert p["missing_prerequisites"] == [schema.SCHEMA_KEY]
    with pytest.raises(RuntimeError, match="prerequisite"):
        migration.apply(league_db, backup_dir=tmp_path / "c0", log=lambda m: None, unit=unit)
    assert not (tmp_path / "c0").exists() and "totals_market_comparisons" not in _objects(league_db)
    assert read_sql("SELECT COUNT(*) n FROM pipeline_locks", path=league_db)["n"].iloc[0] == 0
    migration.apply(league_db, backup_dir=tmp_path / "d", log=lambda m: None)            # Phase D (default unit)
    before = league_db.read_bytes()
    p = migration.plan(league_db, unit=unit)
    assert league_db.read_bytes() == before and p["missing_prerequisites"] == []
    assert set(p["to_create"]) == (set(comparison_schema.TABLES) | set(comparison_schema.INDEXES)
                                   | set(comparison_schema.TRIGGERS) | {f"schema_meta:{comparison_schema.SCHEMA_KEY}"})
    r = migration.apply(league_db, backup_dir=tmp_path / "c", log=lambda m: None, unit=unit)
    assert r["new_tables"] == ["totals_market_comparisons"] and r["integrity"] == "ok"
    assert r["backup"].endswith("nba_edge_pre_totals_comparisons_migration.db")
    assert "totals_market_comparisons" not in _objects(r["backup"])          # backup = pre-migration state
    assert set(comparison_schema.INDEXES) <= _objects(league_db)
    assert read_sql("SELECT value FROM schema_meta WHERE key=?", (comparison_schema.SCHEMA_KEY,),
                    path=league_db)["value"].size == 1
    assert migration.plan(league_db, unit=unit)["to_create"] == []


def test_failed_comparison_migration_rolls_back_completely(league_db, tmp_path, monkeypatch):
    migration.apply(league_db, backup_dir=tmp_path / "d", log=lambda m: None)
    counts = {t: n for t, n in migration._counts(sqlite3.connect(league_db)).items()}
    monkeypatch.setattr(comparison_schema, "DDL_STATEMENTS",
                        comparison_schema.DDL_STATEMENTS + ("CREATE TABLE broken (",))
    with pytest.raises(sqlite3.OperationalError):
        migration.apply(league_db, backup_dir=tmp_path / "c", log=lambda m: None, unit=comparison_schema)
    objs = _objects(league_db)
    assert not ({"totals_market_comparisons", "broken"} | set(comparison_schema.TRIGGERS)) & objs
    assert read_sql("SELECT COUNT(*) n FROM schema_meta WHERE key=?", (comparison_schema.SCHEMA_KEY,),
                    path=league_db)["n"].iloc[0] == 0
    assert migration._counts(sqlite3.connect(league_db)) == counts
    assert read_sql("SELECT COUNT(*) n FROM pipeline_locks", path=league_db)["n"].iloc[0] == 0
    # the verified backup taken before the attempt restores the exact pre-migration state
    restored = tmp_path / "restored.db"
    files = sorted(p.name for p in (tmp_path / "c").iterdir())
    assert files == ["nba_edge_pre_totals_comparisons_migration.db"]       # only the clean, certified backup
    with sqlite3.connect(tmp_path / "c" / files[0]) as src, sqlite3.connect(restored) as dst:
        src.backup(dst)
    rc = sqlite3.connect(restored)              # clean restore point: identical counts, no migration lock row
    assert migration._counts(rc) == counts
    assert rc.execute("SELECT * FROM pipeline_locks").fetchall() == []
    assert rc.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert "totals_market_comparisons" not in _objects(restored)
