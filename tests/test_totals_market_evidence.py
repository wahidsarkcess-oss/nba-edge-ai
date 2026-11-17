"""Decision-time totals market evidence: independent validation of stored evidence, attachment at prediction time,
model-vs-market comparisons from stored evidence, readiness checks and the --require-market guard.

Temporary databases, SYNTHETIC fixtures and SYNTHETIC quotes from FICTIONAL allowlisted bookmakers only. No network,
no real database, no real odds."""

import json
from datetime import UTC, datetime, timedelta

import pytest
import streamlit as st

from nba_edge.db import get_connection, read_sql
from nba_edge.totals import cli
from nba_edge.totals import confidence as K
from nba_edge.totals import market_config as mc
from nba_edge.totals import markets as M
from nba_edge.totals import model_market as MM
from nba_edge.totals import schema as totals_schema
from nba_edge.totals import tracking

TIP = datetime(2031, 3, 1, 0, 30, tzinfo=UTC)
PRED_AT = TIP - timedelta(hours=6)
_N = {"n": 0}


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture(autouse=True)
def synthetic_allowlist(monkeypatch):
    books = {f"Test Book {c}": (f"test book {c.lower()}",) for c in "ABC"}
    monkeypatch.setattr(mc, "BOOKMAKERS", books)
    monkeypatch.setattr(mc, "_ALIAS", {a: c for c, al in books.items() for a in (c.lower(), *al)})
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def edb(db_path):
    with get_connection(db_path) as conn:
        totals_schema.apply(conn, _iso(PRED_AT - timedelta(days=1)))
    _fixture(db_path, "G1", TIP, (1, "HHH"), (2, "AAA"))
    _fixture(db_path, "G2", TIP + timedelta(hours=1), (3, "CCC"), (4, "DDD"))
    return db_path


def _fixture(db, gid, tip, home, away, status="scheduled"):
    with get_connection(db) as conn:
        conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                        home_team, away_team, status, updated_at) VALUES (?, '2030-31', ?, ?, ?, ?, ?, ?, ?, ?)""",
                     (gid, (tip - timedelta(hours=6)).strftime("%Y-%m-%d"), _iso(tip), home[0], away[0], home[1],
                      away[1], status, _iso(tip)))


def _snap(db, game, book, quotes, captured, *, observed=()):
    """One synthetic snapshot as ingestion stores it. ``quotes`` = [(selection, line, decimal_odds), ...]."""
    _N["n"] += 1
    with get_connection(db) as conn:
        rid = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                           "('synthetic', ?, 'success')", (_iso(captured),)).lastrowid
        sid = conn.execute("""INSERT INTO odds_snapshots(refresh_id, provider, bookmaker, external_event_id, game_id,
                              captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status,
                              created_at_utc) VALUES (?, 'synthetic', ?, ?, ?, ?, ?, 1, '{}', ?, 'mapped', ?)""",
                           (rid, book, f"ev-{game}", game, _iso(captured), _iso(TIP), f"h{_N['n']}",
                            _iso(captured))).lastrowid
        for sel, line, odds in quotes:
            conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name,
                            selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                            VALUES (?, ?, ?, 'total', 'totals', ?, ?, ?, ?, ?, ?)""",
                         (sid, game, book, sel, line, odds, 1 / odds, _iso(captured), f"ev-{game}"))
        conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) VALUES "
                     "(?, ?, ?, 'first_capture')", (sid, rid, _iso(captured)))
        for t in observed:
            r2 = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                              "('synthetic', ?, 'success')", (_iso(t),)).lastrowid
            conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) VALUES "
                         "(?, ?, ?, 'reconfirmed')", (sid, r2, _iso(t)))
    return sid


def _pair(line, over=1.91, under=1.91):
    return [("over", line, over), ("under", line, under)]


def _entry(book="Test Book A", minutes_before=10, created=PRED_AT, **over):
    ident = mc.bookmaker_identity("synthetic", book)
    t = _iso(created - timedelta(minutes=minutes_before))
    e = {"bookmaker": ident["key"], "bookmaker_name": ident["bookmaker_name"], "provider": "synthetic",
         "region": ident["region"], "source_bookmaker": book, "snapshot_id": 7, "line": 221.5, "over_odds": 1.91,
         "under_odds": 1.91, "captured_at_utc": t, "observed_at_utc": t}
    return {**e, **over}


def _ref(db, game, entry, *, snapshot_game="same", mapped_to=None):
    """Store a bare synthetic snapshot row for ``entry`` and point the entry at it. ``snapshot_game`` = the snapshot's
    own game_id ("same" = ``game``; None = unmapped); ``mapped_to`` adds a confirmed event mapping."""
    _N["n"] += 1
    sg = game if snapshot_game == "same" else snapshot_game
    with get_connection(db) as conn:
        sid = conn.execute("""INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, game_id,
                              captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status,
                              created_at_utc) VALUES ('synthetic', ?, ?, ?, ?, ?, 1, '{}', ?, ?, ?)""",
                           (entry["source_bookmaker"], f"ref-{_N['n']}", sg, entry["captured_at_utc"], _iso(TIP),
                            f"ref{_N['n']}", "mapped" if sg else "unmapped", entry["captured_at_utc"])).lastrowid
        if mapped_to:
            conn.execute("""INSERT INTO market_event_mappings(provider, external_event_id, game_id, confirmed_home_team,
                            confirmed_away_team, confirmed_game_date, confirmed_at_utc) VALUES
                            ('synthetic', ?, ?, 'HHH', 'AAA', '2031-02-28', ?)""",
                         (f"ref-{_N['n']}", mapped_to, entry["captured_at_utc"]))
    return {**entry, "snapshot_id": sid}


def _evidence(*entries, created=PRED_AT, **extra):
    return {"version": "e3-1", "prediction_created_at_utc": _iso(created), "tipoff_utc": _iso(TIP),
            "bookmakers": list(entries), "unavailable": {}, "rejected_snapshots": [], **extra}


class _Dist:
    @staticmethod
    def over_under(projection, line):
        return {"over": 0.5, "under": 0.5, "push": 0.0}


class _Predictor:
    dist = _Dist()


def _totals_pred(db, total, *, game="G1", at=PRED_AT, teams=(1, 2), market=None):
    hp, ap = (total + 4) / 2, (total - 4) / 2
    details = {"research_only": True} if market is None else {"research_only": True, "market": market}
    row = {"game_id": game, "game_date": "2031-02-28", "tipoff_utc": _iso(TIP), "home_team_id": teams[0],
           "away_team_id": teams[1], "home_team": "HHH", "away_team": "AAA", "created_at_utc": _iso(at),
           "model_name": "totals:test", "model_version": "t_test", "model_artifact": "x",
           "model_artifact_sha256": "0" * 64, "pred_home_pts": hp, "pred_away_pts": ap, "pred_total": total,
           "pred_margin": 4.0, "interval_level": 0.8, "total_lo": total - 15, "total_hi": total + 15,
           "margin_lo": -6, "margin_hi": 14, "home_lo": hp - 10, "home_hi": hp + 10, "away_lo": ap - 10,
           "away_hi": ap + 10, "residual_sd": 15.0, "distribution_method": "empirical", "distribution_json": "{}",
           "details_json": json.dumps(details)}
    with get_connection(db) as conn:
        return conn.execute(f"INSERT INTO totals_predictions({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                            tuple(row.values())).lastrowid


# ---------------------------------------------------------------- independent validation of stored evidence

def test_valid_stored_evidence():
    chk = M.validate_stored_evidence(_evidence(_entry(), _entry("Test Book B", 30, line=222.5, snapshot_id=8)),
                                     _iso(PRED_AT))
    assert chk["status"] == M.EVIDENCE_VALID and [e["age_min"] for e in chk["valid"]] == [10.0, 30.0]
    assert [e["line"] for e in chk["valid"]] == [221.5, 222.5] and chk["rejected"] == []


@pytest.mark.parametrize("kw,reason", [
    ({"minutes_before": 61}, "stale: observed 61 min before the prediction (max 60)"),
    ({"minutes_before": -1}, "observed after the prediction"),
    ({"captured_at_utc": _iso(PRED_AT - timedelta(minutes=5)), "observed_at_utc": _iso(PRED_AT - timedelta(minutes=9))},
     "observation precedes capture"),
    ({"observed_at_utc": None}, "invalid observation timestamp"),
    ({"observed_at_utc": "2031-02-28T18:20:00"}, "invalid observation timestamp"),      # no timezone
    ({"captured_at_utc": "yesterday"}, "invalid capture timestamp"),
    ({"source_bookmaker": "Unknown Book"}, "unverified or inconsistent bookmaker identity"),
    ({"bookmaker": "synthetic:-:Test Book B"}, "unverified or inconsistent bookmaker identity"),
    ({"snapshot_id": None}, "snapshot reference missing"),
    ({"line": None}, "line missing"),
    ({"line": 221.3}, "implausible line"),
    ({"over_odds": 1.0}, "invalid price"),
    ({"under_odds": None}, "invalid price"),
])
def test_invalid_stored_entries_are_rejected(kw, reason):
    chk = M.validate_stored_evidence(_evidence(_entry(**kw)), _iso(PRED_AT))
    assert chk["status"] == M.EVIDENCE_REJECTED and chk["valid"] == []
    assert chk["rejected"][0]["reason"] == reason


def test_stored_max_age_is_configurable(monkeypatch):
    monkeypatch.setenv("NBA_EDGE_DECISION_MAX_AGE_MINUTES", "20")
    chk = M.validate_stored_evidence(_evidence(_entry(minutes_before=30)), _iso(PRED_AT))
    assert chk["rejected"][0]["reason"].startswith("stale: observed 30 min")


def test_observation_at_or_after_tipoff_is_rejected():
    late_pred = TIP + timedelta(minutes=5)
    chk = M.validate_stored_evidence(_evidence(_entry(created=late_pred, minutes_before=2), created=late_pred),
                                     _iso(late_pred), _iso(TIP))
    assert chk["rejected"][0]["reason"] == "observed at or after tipoff"


def test_evidence_timestamp_must_match_the_prediction():
    ev = _evidence(_entry(), created=PRED_AT - timedelta(minutes=1))
    chk = M.validate_stored_evidence(ev, _iso(PRED_AT))
    assert chk["status"] == M.EVIDENCE_REJECTED
    assert chk["rejected"][0]["reason"] == "evidence timestamp differs from the prediction time"


def test_duplicate_bookmaker_entries_count_once():
    chk = M.validate_stored_evidence(_evidence(_entry(), _entry(minutes_before=5)), _iso(PRED_AT))
    assert len(chk["valid"]) == 1 and chk["rejected"] == [{"bookmaker": _entry()["bookmaker"],
                                                           "reason": "duplicate bookmaker entry"}]


@pytest.mark.parametrize("market,status", [(None, M.EVIDENCE_NOT_RECORDED), ("x", M.EVIDENCE_NOT_RECORDED),
                                           (_evidence(), M.EVIDENCE_NONE)])
def test_missing_or_empty_evidence(market, status):
    assert M.validate_stored_evidence(market, _iso(PRED_AT))["status"] == status


# ---------------------------------------------------------------- attachment at prediction time (end to end)

def test_evidence_attached_at_prediction_time_pairs_exact_lines_and_matches_the_fixture(edb):
    cap = PRED_AT - timedelta(minutes=20)
    _snap(edb, "G1", "Test Book A", _pair(221.5, 1.95, 1.87), cap, observed=[cap + timedelta(minutes=10)])
    _snap(edb, "G1", "Test Book B", [("over", 222.5, 1.9), ("under", 223.5, 1.9)], cap)     # mismatched lines
    _snap(edb, "G1", "Test Book C", [("over", 221.5, 1.9)], cap)                           # incomplete pair
    _snap(edb, "G2", "Test Book B", _pair(230.5), cap)                                     # another fixture
    _snap(edb, "G1", "Test Book B", _pair(224.5), PRED_AT + timedelta(minutes=5))          # after the prediction
    ev = tracking.market_evidence("G1", _iso(PRED_AT), 226.0, _Predictor(), edb)
    assert [(b["bookmaker"], b["line"], b["over_odds"], b["under_odds"]) for b in ev["bookmakers"]] == [
        ("synthetic:-:Test Book A", 221.5, 1.95, 1.87)]
    b = ev["bookmakers"][0]
    assert b["observed_at_utc"] == _iso(cap + timedelta(minutes=10)) and b["captured_at_utc"] == _iso(cap)
    assert b["provider"] == "synthetic" and b["source_bookmaker"] == "Test Book A" and b["provenance"]["external_event_id"] == "ev-G1"
    reasons = sorted(r["reason"] for r in ev["rejected_snapshots"])
    assert reasons == ["incomplete over/under pair", "mismatched lines"]
    assert M.validate_stored_evidence(ev, _iso(PRED_AT))["status"] == M.EVIDENCE_VALID

    pid = _totals_pred(edb, 226.0, market=ev)
    out = MM.compare(edb, now=PRED_AT + timedelta(minutes=30))
    c = out["comparisons"]
    assert c["prediction_id"].tolist() == [pid] and c["line"].tolist() == [221.5]
    assert c["model_edge"].tolist() == [4.5] and c["evidence_basis"].tolist() == [MM.STORED]
    assert c["age_at_prediction_min"].tolist() == [10.0]
    cov = out["coverage"].iloc[0]
    assert cov["status"] == MM.WITH_MARKET and cov["rejected_quotes"] == 2 and cov["valid_bookmakers"] == 1


def test_multiple_bookmakers_keep_their_own_lines(edb):
    ev = _evidence(_ref(edb, "G1", _entry("Test Book A", line=221.5)),
                   _ref(edb, "G1", _entry("Test Book B", line=223.5, over_odds=1.95)))
    _totals_pred(edb, 222.0, market=ev)
    c = MM.compare(edb, now=PRED_AT)["comparisons"].sort_values("bookmaker")
    assert c["line"].tolist() == [221.5, 223.5] and c["model_edge"].tolist() == [0.5, -1.5]
    best = MM.best_prices(c)
    assert best["line"].tolist() == [221.5, 223.5] and best["verified_bookmakers"].tolist() == [1, 1]


def test_stored_evidence_is_authoritative_and_later_odds_never_attach(edb):
    # recorded with E3 and nothing usable then (like the eight live t002 rows)
    pid = _totals_pred(edb, 226.0, market=_evidence())
    _snap(edb, "G1", "Test Book A", _pair(221.5), PRED_AT - timedelta(minutes=5))   # valid-looking, not in evidence
    _snap(edb, "G1", "Test Book B", _pair(222.5), PRED_AT + timedelta(minutes=30))  # imported later
    out = MM.compare(edb, now=PRED_AT + timedelta(hours=1))
    assert out["comparisons"].empty
    cov = out["coverage"].set_index("prediction_id").loc[pid]
    assert cov["status"] == MM.NO_MARKET and "no genuine decision-time totals line was stored" in cov["reason"]
    assert out["summary"] == {"projections": 1, "with_market": 0, "without_market": 1, "comparisons": 0,
                              "rejected_quotes": 0, "stale_quotes": 0, "invalid_projections": 0}


def test_stale_and_rejected_stored_quotes_are_counted(edb):
    ev = _evidence(_ref(edb, "G1", _entry("Test Book A", minutes_before=75)), _ref(edb, "G1", _entry("Test Book B")),
                   unavailable={"synthetic:-:Test Book C": "Decision-time odds unavailable (latest odds confirmed 95 "
                                                           "min before the prediction - stale)."},
                   rejected_snapshots=[{"snapshot_id": 9, "reason": "invalid price"}])
    _totals_pred(edb, 226.0, market=ev)
    out = MM.compare(edb, now=PRED_AT)
    assert len(out["comparisons"]) == 1
    s = out["summary"]
    assert (s["with_market"], s["comparisons"], s["rejected_quotes"], s["stale_quotes"]) == (1, 1, 2, 2)


def test_pre_e3_rows_are_rederived_from_odds_stored_before_the_prediction(edb):
    _totals_pred(edb, 226.0)                                                        # no market block at all
    _snap(edb, "G1", "Test Book A", _pair(221.5), PRED_AT - timedelta(minutes=5))
    out = MM.compare(edb, now=PRED_AT)
    assert out["comparisons"]["evidence_basis"].tolist() == [MM.REDERIVED]


def test_duplicate_observations_do_not_duplicate_comparisons(edb):
    cap = PRED_AT - timedelta(minutes=30)
    _snap(edb, "G1", "Test Book A", _pair(221.5), cap, observed=[cap + timedelta(minutes=10)] * 2)
    ev = tracking.market_evidence("G1", _iso(PRED_AT), 226.0, _Predictor(), edb)
    assert len(ev["bookmakers"]) == 1
    _totals_pred(edb, 226.0, market=ev)
    assert len(MM.compare(edb, now=PRED_AT)["comparisons"]) == 1


def test_confidence_uses_the_same_independent_check(edb):
    good = _totals_pred(edb, 226.0, market=_evidence(_ref(edb, "G1", _entry())))
    stale = _totals_pred(edb, 226.0, game="G2", teams=(3, 4),
                         market=_evidence(_ref(edb, "G2", _entry(minutes_before=90))))
    preds = K.load_predictions(edb).set_index("prediction_id")
    assert K.stored_market_evidence(preds.loc[good].to_dict())["available"] is True
    s = K.stored_market_evidence(preds.loc[stale].to_dict())
    assert s["available"] is False and s["rejected"][0]["reason"].startswith("stale")


def test_comparison_engine_is_read_only(edb):
    _totals_pred(edb, 226.0, market=_evidence(_ref(edb, "G1", _entry())))
    before = open(edb, "rb").read()
    MM.compare(edb, now=PRED_AT)
    K.assess_all(edb)
    assert open(edb, "rb").read() == before


# ---------------------------------------------------------------- readiness and the --require-market guard

def test_market_readiness_reports_usable_lines_and_expiry(edb):
    now = PRED_AT
    _snap(edb, "G1", "Test Book A", _pair(221.5), now - timedelta(minutes=10))
    _snap(edb, "G2", "Test Book B", _pair(230.5), now - timedelta(minutes=90))       # stale at 'now'
    r = tracking.market_readiness("2031-02-28", edb, now)
    g = {x["game_id"]: x for x in r["games"]}
    assert (r["ready"], r["not_ready"]) == (1, 1)
    assert g["G1"]["bookmakers"][0]["usable_until_utc"] == _iso(now + timedelta(minutes=50))
    assert not g["G2"]["ready"] and "stale" in next(iter(g["G2"]["unavailable"].values()))


def test_require_market_refuses_before_recording_anything(edb):
    _snap(edb, "G1", "Test Book A", _pair(221.5), PRED_AT - timedelta(minutes=10))   # G2 has no line
    with pytest.raises(tracking.MarketEvidenceMissing) as exc:
        tracking.predict_day("2031-02-28", version="model_that_does_not_exist", db_path=edb, now=PRED_AT,
                             require_market=True)
    assert "G2" in str(exc.value) and exc.value.report["ready"] == 1
    assert read_sql("SELECT COUNT(*) n FROM totals_predictions", path=edb)["n"].iloc[0] == 0


def test_cli_require_market_exit_code_and_readiness_command(db_path, capsys):
    with get_connection(db_path) as conn:
        totals_schema.apply(conn, _iso(datetime.now(UTC) - timedelta(days=1)))
    tip = datetime.now(UTC) + timedelta(hours=6)
    _fixture(db_path, "G9", tip, (1, "HHH"), (2, "AAA"))
    day = (tip - timedelta(hours=6)).strftime("%Y-%m-%d")
    assert cli.main(["market-readiness", "--date", day]) == 0
    assert "0 ready, 1 without a valid line" in capsys.readouterr().out
    assert cli.main(["predict-day", "--date", day, "--version", "model_that_does_not_exist",
                     "--require-market"]) == 5
    out = capsys.readouterr().out
    assert "refused: no valid decision-time totals line for 1 fixture(s): G9" in out and "Nothing was" in out
    assert read_sql("SELECT COUNT(*) n FROM totals_predictions", path=db_path)["n"].iloc[0] == 0


# ---------------------------------------------------------------- D2: stored evidence must reference the same fixture

def _check(db, *entries, game="G1"):
    return M.validate_stored_evidence(_evidence(*entries), _iso(PRED_AT), _iso(TIP), game_id=game, db_path=db)


def test_fixture_identity_correct_fixture_is_valid(edb):
    chk = _check(edb, _ref(edb, "G1", _entry()))
    assert chk["status"] == M.EVIDENCE_VALID and chk["rejected"] == []


def test_fixture_identity_via_confirmed_event_mapping(edb):
    chk = _check(edb, _ref(edb, "G1", _entry(), snapshot_game=None, mapped_to="G1"))
    assert chk["status"] == M.EVIDENCE_VALID


def test_fixture_identity_wrong_fixture_is_rejected(edb):
    chk = _check(edb, _ref(edb, "G1", _entry(), snapshot_game="G2"))
    assert chk["status"] == M.EVIDENCE_REJECTED
    assert chk["rejected"][0]["reason"] == "snapshot belongs to another fixture (G2, not G1)"


def test_fixture_identity_unmapped_snapshot_is_rejected(edb):
    chk = _check(edb, _ref(edb, "G1", _entry(), snapshot_game=None))
    assert chk["rejected"][0]["reason"] == "snapshot belongs to another fixture (unmapped, not G1)"


def test_fixture_identity_missing_snapshot_is_rejected(edb):
    chk = _check(edb, _entry(snapshot_id=987654))
    assert chk["status"] == M.EVIDENCE_REJECTED and chk["rejected"][0]["reason"] == "referenced snapshot not found"


def test_fixture_identity_invalid_snapshot_reference(edb):
    chk = _check(edb, _entry(snapshot_id="abc"))
    assert chk["rejected"][0]["reason"] == "invalid snapshot reference"


def test_duplicate_snapshot_references_count_once(edb):
    a = _ref(edb, "G1", _entry("Test Book A"))
    b = {**_entry("Test Book B"), "snapshot_id": a["snapshot_id"]}               # second bookmaker, same snapshot
    chk = _check(edb, a, b)
    assert len(chk["valid"]) == 1 and chk["rejected"] == [{"bookmaker": b["bookmaker"],
                                                           "reason": "duplicate snapshot reference"}]


def test_multiple_bookmakers_mixed_fixture_identity(edb):
    ok_a = _ref(edb, "G1", _entry("Test Book A", line=221.5))
    ok_b = _ref(edb, "G1", _entry("Test Book B", line=222.5))
    wrong = _ref(edb, "G1", _entry("Test Book C", line=230.5), snapshot_game="G2")
    chk = _check(edb, ok_a, ok_b, wrong)
    assert [e["bookmaker"] for e in chk["valid"]] == [ok_a["bookmaker"], ok_b["bookmaker"]]
    assert [r["bookmaker"] for r in chk["rejected"]] == [wrong["bookmaker"]]


def test_wrong_fixture_evidence_never_reaches_model_vs_market_or_confidence(edb):
    pid = _totals_pred(edb, 226.0, market=_evidence(_ref(edb, "G1", _entry(), snapshot_game="G2")))
    out = MM.compare(edb, now=PRED_AT)
    assert out["comparisons"].empty
    cov = out["coverage"].set_index("prediction_id").loc[pid]
    assert cov["rejected_quotes"] == 1 and "snapshot belongs to another fixture" in cov["reason"]
    row = K.load_predictions(edb).set_index("prediction_id").loc[pid].to_dict() | {"prediction_id": pid}
    s = K.stored_market_evidence(row, edb)
    assert s["available"] is False and "another fixture" in s["rejected"][0]["reason"]
    conf = K.assess_all(edb).set_index("prediction_id").loc[pid]
    assert "snapshot belongs to another fixture" in conf["market"]


def test_valid_evidence_still_reaches_both(edb):
    pid = _totals_pred(edb, 226.0, market=_evidence(_ref(edb, "G1", _entry())))
    assert MM.compare(edb, now=PRED_AT)["comparisons"]["prediction_id"].tolist() == [pid]
    assert K.assess_all(edb).set_index("prediction_id").loc[pid, "market"].startswith(
        "decision-time line stored with prediction")
