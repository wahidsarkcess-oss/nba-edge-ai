"""Phase E2: manual totals odds CSV - read-only validation and guarded import. Temporary databases, fictional
bookmakers ("Test Book A/B") and fictional teams only; no real odds."""

import io
import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.fixtures import upsert_fixtures
from nba_edge.totals import market_config as mc
from nba_edge.totals import odds_csv as O

def K(name):
    """Bookmaker identity key of a synthetic snapshot stored by this module's helpers."""
    return f"manual_csv:-:{name}"


NOW = datetime(2031, 3, 1, 12, 0, tzinfo=UTC)
TIP = NOW + timedelta(hours=8)
CAP = NOW - timedelta(minutes=20)
TEAMS = {101: "HHH", 102: "AAA", 103: "CCC", 104: "DDD"}


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture(autouse=True)
def synthetic_allowlist(monkeypatch):
    books = {"Test Book A": ("test book a",), "Test Book B": ("test book b",)}
    monkeypatch.setattr(mc, "BOOKMAKERS", books)
    monkeypatch.setattr(mc, "_ALIAS", {a: c for c, al in books.items() for a in (c.lower(), *al)})


@pytest.fixture
def odb(db_path):
    rows = []
    for gid, h, a in (("0099900001", 101, 102), ("0099900002", 103, 104)):
        rows.append({"game_id": gid, "season": "2030-31", "game_date": "2031-03-01", "tipoff_utc": _iso(TIP),
                     "home_team_id": h, "away_team_id": a, "home_team": TEAMS[h], "away_team": TEAMS[a],
                     "status": "scheduled", "status_text": "", "home_score": None, "away_score": None, "arena": "X",
                     "is_neutral": 0, "game_type": "regular", "source": "test", "updated_at": _iso(NOW)})
    upsert_fixtures(pd.DataFrame(rows), db_path)
    return db_path


def _row(**kw):
    r = {"event_id": "", "game_id": "0099900001", "commence_time_utc": _iso(TIP), "home_team": "HHH",
         "away_team": "AAA", "bookmaker": "Test Book A", "market": "total", "selection": "over", "line": "221.5",
         "decimal_odds": "1.91", "captured_at_utc": _iso(CAP), "source": "synthetic test fixture",
         "source_url": "https://example.invalid/test", "collected_by": "pytest", "notes": ""}
    r.update(kw)
    return r


def _pair(**kw):
    return [_row(selection="over", **kw), _row(selection="under", **kw)]


def _csv(rows, drop=()):
    df = pd.DataFrame(rows).drop(columns=list(drop))
    return df.to_csv(index=False).encode()


def _validate(db, rows, **kw):
    return O.validate_csv(_csv(rows, **kw), "t.csv", db, now=NOW)


def _reasons(rep):
    return {r["line"]: r["reasons"] for r in rep["rows"] if r["status"] == "rejected"}


# ---------------------------------------------------------------- validation

def test_valid_file_is_accepted_without_writing(odb):
    rows = _pair() + _pair(bookmaker="Test Book B", line="222.0", decimal_odds="1.95") + \
        _pair(game_id="", home_team="CCC", away_team="DDD")                      # mapped by teams + tipoff
    rows[3]["decimal_odds"] = "1.87"
    before = odb.read_bytes()
    rep = _validate(odb, rows)
    assert odb.read_bytes() == before                                               # dry run: database untouched
    assert rep["ok"], _reasons(rep)
    s = rep["summary"]
    assert (s["rows"], s["accepted"], s["valid_snapshots"], s["games"]) == (6, 6, 3, 2)
    assert {r["game_id"] for r in rep["rows"]} == {"0099900001", "0099900002"}
    assert "claims" in rep["bookmaker_identity"]


def test_missing_columns_and_fields(odb):
    rep = _validate(odb, _pair(), drop=("source",))
    assert not rep["ok"] and any("missing column" in e for e in rep["file_errors"])
    rep = _validate(odb, _pair(source=""))
    assert not rep["ok"] and all("missing source" in r for rs in _reasons(rep).values() for r in rs[:1])
    rep = _validate(odb, [_row(captured_at_utc=""), _row(selection="under")])
    assert "missing captured_at_utc" in _reasons(rep)[2]


@pytest.mark.parametrize("change,needle", [
    ({"home_team": "AAA", "away_team": "HHH"}, "orientation_mismatch"),
    ({"game_id": "0099999999"}, "unknown_game_id"),
    ({"game_id": "", "commence_time_utc": _iso(TIP + timedelta(hours=10))}, "no_fixture"),
    ({"home_team": "ZZZ"}, "unknown_team"),
    ({"commence_time_utc": _iso(TIP + timedelta(hours=5))}, "disagrees with fixture tipoff"),
])
def test_incorrect_game_mappings(odb, change, needle):
    rep = _validate(odb, _pair(**change))
    assert not rep["ok"] and all(any(needle in r for r in rs) for rs in _reasons(rep).values())


@pytest.mark.parametrize("field,value,needle", [
    ("captured_at_utc", "2031-03-01T11:40:00", "no timezone"),
    ("captured_at_utc", "yesterday-ish", "unparseable"),
    ("commence_time_utc", "2031-03-01 20:00", "no timezone"),
    ("captured_at_utc", _iso(NOW + timedelta(hours=1)), "in the future"),
])
def test_invalid_timestamps(odb, field, value, needle):
    rep = _validate(odb, _pair(**{field: value}))
    assert not rep["ok"] and any(needle in r for r in _reasons(rep)[2])


def test_explicit_offsets_are_converted_to_utc(odb):
    local = (CAP + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S+02:00")
    rep = _validate(odb, _pair(captured_at_utc=local))
    assert rep["ok"] and rep["rows"][0]["captured_at_utc"] == _iso(CAP)


@pytest.mark.parametrize("rows,needle", [
    ([_row(selection="over")], "incomplete over/under pair (missing under)"),
    ([_row(selection="over"), _row(selection="under", line="222.5")], "mismatched lines"),
    ([_row(selection="over"), _row(selection="over", line="222.5"), _row(selection="under")], "ambiguous"),
    (_pair(decimal_odds="1.0"), "invalid price"),
    (_pair(decimal_odds="abc"), "invalid price"),
    (_pair(decimal_odds="25"), "invalid price"),
    (_pair(decimal_odds="2.6"), "implausible overround"),
    (_pair(line="221.3"), "implausible total line"),
    (_pair(market="spread"), "market must be 'total'"),
    (_pair(bookmaker="Unlisted Book"), "unverified bookmaker"),
])
def test_pair_line_price_and_bookmaker_rules(odb, rows, needle):
    rep = _validate(odb, rows)
    assert not rep["ok"] and any(needle in r for rs in _reasons(rep).values() for r in rs)


def test_snapshot_with_rejected_rows_is_not_counted_complete(odb):
    rep = _validate(odb, _pair() + _pair(bookmaker="Unlisted Book"))
    assert rep["summary"]["snapshots"] == 2 and rep["summary"]["valid_snapshots"] == 1


def test_duplicate_rows_and_late_odds(odb):
    rep = _validate(odb, _pair() + [_row(selection="over")])
    assert "duplicate of line 2" in _reasons(rep)[4] and not rep["ok"]
    rep = _validate(odb, _pair(captured_at_utc=_iso(TIP + timedelta(minutes=1))))
    assert any("late odds" in r for r in _reasons(rep)[2])


# ---------------------------------------------------------------- import

def _validated(odb, tmp_path, rows=None, name="t.csv"):
    data = _csv(rows or (_pair() + _pair(bookmaker="Test Book B", decimal_odds="1.90")))
    rep = O.validate_csv(data, name, odb, now=NOW)
    assert rep["ok"], _reasons(rep)
    rp = O.write_report(rep, tmp_path / (name + ".validation.json"))
    return data, rp, rep["file_sha256"][:12]


def _counts(db):
    return {t: read_sql(f"SELECT COUNT(*) n FROM {t}", path=db)["n"].iloc[0]
            for t in ("odds_snapshots", "market_quotes", "odds_observations", "pipeline_runs", "pipeline_locks")}


def test_import_writes_immutable_evidence_with_provenance(odb, tmp_path):
    data, rp, confirm = _validated(odb, tmp_path)
    res = O.import_csv(data, "t.csv", rp, confirm, odb, now=NOW, log=lambda m: None)
    assert res["snapshots_inserted"] == 2 and res["quotes_inserted"] == 4
    snap = read_sql("SELECT * FROM odds_snapshots ORDER BY snapshot_id", path=odb)
    assert set(snap["provider"]) == {"manual_csv"} and (snap["pre_tipoff"] == 1).all()
    payload = json.loads(snap["raw_payload"].iloc[0])
    assert payload["rows"][0]["source_url"] == "https://example.invalid/test" and payload["rows"][0]["collected_by"]
    op = read_sql("SELECT * FROM pipeline_operations WHERE operation='totals_odds_import'", path=odb).iloc[0]
    d = json.loads(op["details_json"])
    assert op["status"] == "success" and d["file_sha256"].startswith(confirm) and d["refresh_id"] == res["refresh_id"]
    assert d["validation_summary"]["accepted"] == 4
    assert _counts(odb)["pipeline_locks"] == 0
    # the E1 reader sees the imported genuine-format data
    from nba_edge.totals.markets import load_total_snapshots
    r = load_total_snapshots("0099900001", odb, now=NOW)
    assert set(r["valid"]) == {K("Test Book A"), K("Test Book B")} and not r["rejected"]
    # never imported twice: same file, or the same quotes under another name
    again = O.validate_csv(data, "t.csv", odb, now=NOW)
    assert not again["ok"] and again["imported_before"] == res["run_id"]
    renamed = O.validate_csv(data, "renamed.csv", odb, now=NOW)
    assert not renamed["ok"] and all(any("already stored" in x for x in r["reasons"]) for r in renamed["rows"])
    with pytest.raises(sqlite3_error()):
        with get_connection(odb) as conn:
            conn.execute("UPDATE market_quotes SET decimal_odds=3 WHERE quote_id=1")


def sqlite3_error():
    import sqlite3
    return sqlite3.IntegrityError


@pytest.mark.parametrize("case", ["no_report", "other_file", "not_ok", "tampered", "wrong_confirm"])
def test_import_refusals_write_nothing(odb, tmp_path, case):
    data, rp, confirm = _validated(odb, tmp_path)
    before = _counts(odb)
    if case == "no_report":
        rp = tmp_path / "missing.json"
    elif case == "other_file":
        data = data.replace(b"1.90", b"1.89")
    elif case == "not_ok":
        bad = _csv([_row(selection="over")])
        rep = O.validate_csv(bad, "bad.csv", odb, now=NOW)
        rp, data, confirm = O.write_report(rep, tmp_path / "bad.json"), bad, rep["file_sha256"][:12]
    elif case == "tampered":
        j = json.loads(rp.read_text())
        j["rows"][0]["decimal_odds"] = 9.9
        rp.write_text(json.dumps(j))
    elif case == "wrong_confirm":
        confirm = "000000000000"
    with pytest.raises(O.ImportRefused):
        O.import_csv(data, "t.csv", rp, confirm, odb, now=NOW, log=lambda m: None)
    assert _counts(odb) == before


def test_import_refused_while_pipeline_lock_is_held(odb, tmp_path):
    from nba_edge.totals.locks import LockHeld
    data, rp, confirm = _validated(odb, tmp_path)
    with get_connection(odb) as conn:
        conn.execute("INSERT INTO pipeline_locks(name, holder, job, acquired_at_utc, expires_at_utc) VALUES "
                     "('daily','sched','monitor',?,?)", (_iso(datetime.now(UTC)),
                                                         _iso(datetime.now(UTC) + timedelta(minutes=30))))
    before = _counts(odb)
    with pytest.raises(LockHeld):
        O.import_csv(data, "t.csv", rp, confirm, odb, now=NOW, log=lambda m: None)
    assert _counts(odb) == before                                    # the scheduler's lock is left untouched


def test_import_refused_when_revalidation_differs(odb, tmp_path):
    data, rp, confirm = _validated(odb, tmp_path)
    with get_connection(odb) as conn:   # fixture tipoff moved earlier after validation -> odds now late
        conn.execute("UPDATE fixtures SET tipoff_utc=? WHERE game_id='0099900001'", (_iso(CAP - timedelta(minutes=5)),))
    before = _counts(odb)
    with pytest.raises(O.ImportRefused, match="re-validation"):
        O.import_csv(data, "t.csv", rp, confirm, odb, now=NOW, log=lambda m: None)
    after = _counts(odb)
    assert after == before


def test_ingestion_failure_rolls_back_and_is_recorded(odb, tmp_path, monkeypatch):
    import nba_edge.markets.ingest as ING
    data, rp, confirm = _validated(odb, tmp_path)
    calls = {"n": 0}
    real = ING.implied_probability

    def flaky(o):
        calls["n"] += 1
        if calls["n"] == 3:                      # fail while storing the second snapshot
            raise RuntimeError("simulated disk error")
        return real(o)

    monkeypatch.setattr(ING, "implied_probability", flaky)
    with pytest.raises(RuntimeError, match="simulated"):
        O.import_csv(data, "t.csv", rp, confirm, odb, now=NOW, log=lambda m: None)
    c = _counts(odb)
    assert (c["odds_snapshots"], c["market_quotes"], c["odds_observations"], c["pipeline_locks"]) == (0, 0, 0, 0)
    run = read_sql("SELECT status FROM pipeline_runs WHERE job='totals_odds_import'", path=odb)
    assert list(run["status"]) == ["failed"]
    assert list(read_sql("SELECT status FROM odds_refresh_log", path=odb)["status"]) == ["failed"]
    monkeypatch.setattr(ING, "implied_probability", real)
    assert O.validate_csv(data, "t.csv", odb, now=NOW)["ok"]            # nothing half-stored; a retry is possible


def test_existing_winner_records_are_preserved(odb, tmp_path):
    from nba_edge.tracker import record_prediction
    record_prediction({"version": "v004_test", "model_kind": "production", "game_date": "2031-03-01",
                       "home_team_id": 101, "away_team_id": 102, "home_team": "HHH", "away_team": "AAA",
                       "home_win_prob": 0.6, "away_win_prob": 0.4, "pred_home_pts": 112.0, "pred_away_pts": 106.0,
                       "pred_total": 218.0, "pred_margin": 6.0, "intervals": {},
                       "lineup": {"complete": False, "notes": []}}, game_id="0099900001", db_path=odb)
    before = {t: read_sql(f"SELECT * FROM {t}", path=odb) for t in ("predictions", "market_assessments")}
    data, rp, confirm = _validated(odb, tmp_path)
    O.import_csv(data, "t.csv", rp, confirm, odb, now=NOW, log=lambda m: None)
    for t, df in before.items():
        pd.testing.assert_frame_equal(df, read_sql(f"SELECT * FROM {t}", path=odb))


def test_csv_provider_payload_unchanged_without_extra_columns():
    """Additive provider change: without extra columns the stored rows keep exactly the original keys."""
    from nba_edge.markets.providers.csv_provider import TEMPLATE_COLUMNS, CsvOddsProvider
    data = _csv(_pair())
    plain = CsvOddsProvider(data, "x.csv").fetch()
    extra = CsvOddsProvider(data, "x.csv", extra_columns=O.EXTRA).fetch()
    assert list(plain[0].raw_payload["rows"][0]) == list(TEMPLATE_COLUMNS)
    assert list(extra[0].raw_payload["rows"][0]) == list(TEMPLATE_COLUMNS) + list(O.EXTRA)


def test_template_matches_the_validator():
    from pathlib import Path
    header = (Path(__file__).resolve().parent.parent / "docs" / "totals_odds_template.csv").read_text().strip()
    assert tuple(header.split(",")) == O.COLUMNS
    assert pd.read_csv(io.StringIO(header + "\n")).empty
