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


def _snap(db, game, book, quotes, captured, *, observed=(), stored=None):
    """One synthetic snapshot as ingestion stores it. ``quotes`` = [(selection, line, decimal_odds), ...];
    ``stored`` = when it was imported (default: at capture)."""
    _N["n"] += 1
    stored = stored or captured
    with get_connection(db) as conn:
        rid = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                           "('synthetic', ?, 'success')", (_iso(stored),)).lastrowid
        sid = conn.execute("""INSERT INTO odds_snapshots(refresh_id, provider, bookmaker, external_event_id, game_id,
                              captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status,
                              created_at_utc) VALUES (?, 'synthetic', ?, ?, ?, ?, ?, 1, '{}', ?, 'mapped', ?)""",
                           (rid, book, f"ev-{game}", game, _iso(captured), _iso(TIP), f"h{_N['n']}",
                            _iso(stored))).lastrowid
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


def _ref(db, game, entry, *, snapshot_game="same", mapped_to=None, stored=None, quotes="match"):
    """Store a synthetic snapshot row (with its own Over/Under quotes) for ``entry`` and point the entry at it.
    ``snapshot_game`` = the snapshot's own game_id ("same" = ``game``; None = unmapped); ``mapped_to`` adds a confirmed
    event mapping; ``stored`` = when the snapshot was stored (default: at capture); ``quotes`` = "match" (the entry's
    line and prices), "none", or a list of (selection, line, odds)."""
    _N["n"] += 1
    sg = game if snapshot_game == "same" else snapshot_game
    with get_connection(db) as conn:
        sid = conn.execute("""INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, game_id,
                              captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status,
                              created_at_utc) VALUES ('synthetic', ?, ?, ?, ?, ?, 1, '{}', ?, ?, ?)""",
                           (entry["source_bookmaker"], f"ref-{_N['n']}", sg, entry["captured_at_utc"], _iso(TIP),
                            f"ref{_N['n']}", "mapped" if sg else "unmapped",
                            stored or entry["captured_at_utc"])).lastrowid
        rows = ([("over", entry["line"], entry["over_odds"]), ("under", entry["line"], entry["under_odds"])]
                if quotes == "match" else [] if quotes == "none" else quotes)
        for sel, line, odds in rows:
            conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name,
                            selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                            VALUES (?, ?, ?, 'total', 'totals', ?, ?, ?, ?, ?, ?)""",
                         (sid, sg, entry["source_bookmaker"], sel, line, odds, 1 / odds, entry["captured_at_utc"],
                          f"ref-{_N['n']}"))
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
                                     _iso(PRED_AT), database_checks=False)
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
    chk = M.validate_stored_evidence(_evidence(_entry(**kw)), _iso(PRED_AT), database_checks=False)
    assert chk["status"] == M.EVIDENCE_REJECTED and chk["valid"] == []
    assert chk["rejected"][0]["reason"] == reason


def test_stored_max_age_is_configurable(monkeypatch):
    monkeypatch.setenv("NBA_EDGE_DECISION_MAX_AGE_MINUTES", "20")
    chk = M.validate_stored_evidence(_evidence(_entry(minutes_before=30)), _iso(PRED_AT), database_checks=False)
    assert chk["rejected"][0]["reason"].startswith("stale: observed 30 min")


def test_observation_at_or_after_tipoff_is_rejected():
    late_pred = TIP + timedelta(minutes=5)
    chk = M.validate_stored_evidence(_evidence(_entry(created=late_pred, minutes_before=2), created=late_pred),
                                     _iso(late_pred), _iso(TIP), database_checks=False)
    assert chk["rejected"][0]["reason"] == "observed at or after tipoff"


def test_evidence_timestamp_must_match_the_prediction():
    ev = _evidence(_entry(), created=PRED_AT - timedelta(minutes=1))
    chk = M.validate_stored_evidence(ev, _iso(PRED_AT), database_checks=False)
    assert chk["status"] == M.EVIDENCE_REJECTED
    assert chk["rejected"][0]["reason"] == "evidence timestamp differs from the prediction time"


def test_duplicate_bookmaker_entries_count_once():
    chk = M.validate_stored_evidence(_evidence(_entry(), _entry(minutes_before=5)), _iso(PRED_AT),
                                     database_checks=False)
    assert len(chk["valid"]) == 1 and chk["rejected"] == [{"bookmaker": _entry()["bookmaker"],
                                                           "reason": "duplicate bookmaker entry", "snapshot_id": 7}]


@pytest.mark.parametrize("market,status", [(None, M.EVIDENCE_NOT_RECORDED), ("x", M.EVIDENCE_NOT_RECORDED),
                                           (_evidence(), M.EVIDENCE_NONE)])
def test_missing_or_empty_evidence(market, status):
    assert M.validate_stored_evidence(market, _iso(PRED_AT), database_checks=False)["status"] == status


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
    assert M.validate_stored_evidence(ev, _iso(PRED_AT), database_checks=False)["status"] == M.EVIDENCE_VALID

    pid = _totals_pred(edb, 226.0, market=ev)
    out = MM.compare(edb, now=PRED_AT + timedelta(minutes=30))
    c = out["comparisons"]
    assert c["prediction_id"].tolist() == [pid] and c["line"].tolist() == [221.5]
    assert c["model_edge"].tolist() == [4.5] and c["evidence_basis"].tolist() == [MM.STORED]
    assert c["age_at_prediction_min"].tolist() == [10.0]
    cov = out["coverage"].iloc[0]
    assert cov["status"] == MM.WITH_MARKET and cov["rejected_snapshots"] == 2 and cov["valid_bookmakers"] == 1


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
                              "rejected_snapshots": 0, "stale_lines": 0, "invalid_projections": 0}


def test_stale_and_rejected_stored_quotes_are_counted(edb):
    ev = _evidence(_ref(edb, "G1", _entry("Test Book A", minutes_before=75)), _ref(edb, "G1", _entry("Test Book B")),
                   unavailable={"synthetic:-:Test Book C": "Decision-time odds unavailable (latest odds confirmed 95 "
                                                           "min before the prediction - stale)."},
                   rejected_snapshots=[{"snapshot_id": 9, "reason": "invalid price"}])
    _totals_pred(edb, 226.0, market=ev)
    out = MM.compare(edb, now=PRED_AT)
    assert len(out["comparisons"]) == 1
    s = out["summary"]
    # rejected: the stale entry's snapshot + recorded snapshot 9; stale lines: Test Book A (entry) + C (unavailable)
    assert (s["with_market"], s["comparisons"], s["rejected_snapshots"], s["stale_lines"]) == (1, 1, 2, 2)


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
                                                           "reason": "duplicate snapshot reference",
                                                           "snapshot_id": a["snapshot_id"]}]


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
    assert cov["rejected_snapshots"] == 1 and "snapshot belongs to another fixture" in cov["reason"]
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



# ---------------------------------------------------------------- F1: decision-time storage cutoff

def test_snapshot_stored_after_the_prediction_is_never_attached(edb):
    """Captured 10 minutes before the prediction, but imported 3 minutes after it (the scenario from the review)."""
    late = _snap(edb, "G1", "Test Book A", _pair(221.5), PRED_AT - timedelta(minutes=10),
                 stored=PRED_AT + timedelta(minutes=3))
    ev = tracking.market_evidence("G1", _iso(PRED_AT), 226.0, _Predictor(), edb)
    assert ev["bookmakers"] == [] and ev["stored_after_prediction"] == [late]
    r = tracking.market_readiness("2031-02-28", edb, PRED_AT)
    assert not next(g for g in r["games"] if g["game_id"] == "G1")["ready"]
    # once the prediction time is after the import, the same snapshot is usable
    later = PRED_AT + timedelta(minutes=5)
    assert len(tracking.market_evidence("G1", _iso(later), 226.0, _Predictor(), edb)["bookmakers"]) == 1


def test_stored_entry_whose_snapshot_was_stored_later_is_rejected(edb):
    chk = _check(edb, _ref(edb, "G1", _entry(), stored=_iso(PRED_AT + timedelta(minutes=3))))
    assert chk["status"] == M.EVIDENCE_REJECTED and chk["rejected"][0]["reason"] == "snapshot stored after the prediction"


# ---------------------------------------------------------------- F3: decision-time limit safeguards

NON_ASCII_DIGITS = ["²", "٣٠", "６０", "¹⁰"]       # superscript, Arabic-Indic, full-width


@pytest.mark.parametrize("value", ["61", "100000", "0", "-5", "+30", "abc", "30.5", "60.0", "1e2", "", "   ", "\t",
                                   *NON_ASCII_DIGITS])
def test_invalid_totals_decision_age_is_refused_everywhere(edb, monkeypatch, value):
    _totals_pred(edb, 226.0, market=_evidence(_ref(edb, "G1", _entry())))
    monkeypatch.setenv(mc.TOTALS_DECISION_ENV, value)
    with pytest.raises(mc.TotalsConfigError):
        mc.decision_max_age_minutes()
    with pytest.raises(ValueError):
        M.validate_stored_evidence(_evidence(_entry()), _iso(PRED_AT), database_checks=False)
    with pytest.raises(ValueError):
        tracking.market_evidence("G1", _iso(PRED_AT), 226.0, _Predictor(), edb)
    with pytest.raises(ValueError):
        tracking.market_readiness("2031-02-28", edb, PRED_AT)
    with pytest.raises(ValueError):
        MM.compare(edb, now=PRED_AT)


def test_stricter_decision_age_is_honoured_and_noted(edb, monkeypatch):
    assert mc.decision_age_note() is None
    monkeypatch.setenv("NBA_EDGE_DECISION_MAX_AGE_MINUTES", "30")
    assert mc.decision_max_age_minutes() == 30 and "at most 30 min" in mc.decision_age_note()
    chk = M.validate_stored_evidence(_evidence(_entry(minutes_before=45)), _iso(PRED_AT), database_checks=False)
    assert chk["rejected"][0]["reason"] == "stale: observed 45 min before the prediction (max 30)"
    assert MM.compare(edb, now=PRED_AT)["decision_age_note"].startswith("Stricter shared decision-time limit applies")


def test_stricter_limit_recorded_with_the_evidence_is_applied(edb):
    ev = _evidence(_ref(edb, "G1", _entry(minutes_before=30)), decision_max_age_minutes=20)
    chk = M.validate_stored_evidence(ev, _iso(PRED_AT), _iso(TIP), game_id="G1", db_path=edb)
    assert chk["max_age_minutes"] == 20 and chk["rejected"][0]["reason"].startswith("stale: observed 30 min")
    looser = _evidence(_ref(edb, "G1", _entry("Test Book B", minutes_before=30)), decision_max_age_minutes=600)
    assert M.validate_stored_evidence(looser, _iso(PRED_AT), _iso(TIP), game_id="G1",
                                      db_path=edb)["max_age_minutes"] == 60    # a looser recorded limit never widens


# ---------------------------------------------------------------- F5: stored entry must match its snapshot

@pytest.mark.parametrize("alter,reason", [
    ({"line": 222.5}, "stored line or prices do not match the referenced snapshot"),
    ({"over_odds": 1.95}, "stored line or prices do not match the referenced snapshot"),
    ({"under_odds": 1.87}, "stored line or prices do not match the referenced snapshot"),
    ("bookmaker", "bookmaker does not match the referenced snapshot"),
    ("capture", "capture time does not match the referenced snapshot"),
])
def test_altered_stored_entries_are_rejected(edb, alter, reason):
    ref = _ref(edb, "G1", _entry())
    if alter == "bookmaker":                             # entry rewritten to claim another (allowlisted) bookmaker
        other = _entry("Test Book B")
        ref = {**ref, **{k: other[k] for k in ("bookmaker", "bookmaker_name", "source_bookmaker")}}
    elif alter == "capture":
        ref = {**ref, "captured_at_utc": _iso(PRED_AT - timedelta(minutes=12)),
               "observed_at_utc": _iso(PRED_AT - timedelta(minutes=10))}
    else:
        ref = {**ref, **alter}
    chk = _check(edb, ref)
    assert chk["status"] == M.EVIDENCE_REJECTED and chk["rejected"][0]["reason"] == reason


@pytest.mark.parametrize("quotes", ["none", [("over", 221.5, 1.91)],
                                    [("over", 221.5, 1.91), ("over", 222.5, 1.91), ("under", 221.5, 1.91)]])
def test_snapshot_without_a_single_pair_is_rejected(edb, quotes):
    chk = _check(edb, _ref(edb, "G1", _entry(), quotes=quotes))
    assert chk["rejected"][0]["reason"] == "referenced snapshot has no single over/under pair"


def test_altered_evidence_reaches_neither_model_vs_market_nor_confidence(edb):
    pid = _totals_pred(edb, 226.0, market=_evidence({**_ref(edb, "G1", _entry()), "line": 219.5}))
    out = MM.compare(edb, now=PRED_AT)
    assert out["comparisons"].empty
    assert "do not match the referenced snapshot" in out["coverage"].set_index("prediction_id").loc[pid, "reason"]
    assert "do not match the referenced snapshot" in K.assess_all(edb).set_index("prediction_id").loc[pid, "market"]


# ---------------------------------------------------------------- F7: rejected/stale counts are deduplicated

def test_counts_are_deduplicated_across_overlapping_predictions(edb):
    stale_unavailable = {"synthetic:-:Test Book C": "Decision-time odds unavailable (latest odds confirmed 95 min "
                                                    "before the prediction - stale)."}
    shared_rejection = [{"snapshot_id": 9, "reason": "invalid price"}]
    ref = _ref(edb, "G1", _entry("Test Book A", minutes_before=12))
    for i in range(2):                                   # two predictions of the same game share the same evidence
        at = PRED_AT + timedelta(minutes=i)
        _totals_pred(edb, 226.0, at=at, market=_evidence(ref, created=at, unavailable=stale_unavailable,
                                                         rejected_snapshots=shared_rejection))
    out = MM.compare(edb, now=PRED_AT)
    cov = out["coverage"]
    assert cov["rejected_snapshots"].tolist() == [1, 1] and cov["stale_lines"].tolist() == [1, 1]
    assert (out["summary"]["rejected_snapshots"], out["summary"]["stale_lines"]) == (1, 1)


def test_duplicate_references_are_not_counted_as_rejected_snapshots(edb):
    a = _ref(edb, "G1", _entry("Test Book A"))
    dup = {**_entry("Test Book B"), "snapshot_id": a["snapshot_id"]}
    _totals_pred(edb, 226.0, market=_evidence(a, dup))
    assert MM.compare(edb, now=PRED_AT)["summary"]["rejected_snapshots"] == 0



# ---------------------------------------------------------------- N2: independent totals decision-time limit

def _clear_decision_env(monkeypatch):
    for k in (mc.TOTALS_DECISION_ENV, "NBA_EDGE_DECISION_MAX_AGE_MINUTES", "NBA_EDGE_ODDS_STALE_MINUTES"):
        monkeypatch.delenv(k, raising=False)


def test_totals_default_is_60_without_any_setting(monkeypatch):
    _clear_decision_env(monkeypatch)
    lim = mc.decision_limit()
    assert (lim["minutes"], lim["source"], lim["note"]) == (60, "totals", None)


@pytest.mark.parametrize("value,minutes", [("1", 1), ("45", 45), ("60", 60), (" 45 ", 45), ("060", 60)])
def test_totals_specific_values_within_range(monkeypatch, value, minutes):
    _clear_decision_env(monkeypatch)
    monkeypatch.setenv(mc.TOTALS_DECISION_ENV, value)
    assert mc.decision_max_age_minutes() == minutes
    assert (mc.decision_age_note() is None) == (minutes == 60)


@pytest.mark.parametrize("shared_env", ["NBA_EDGE_ODDS_STALE_MINUTES", "NBA_EDGE_DECISION_MAX_AGE_MINUTES"])
@pytest.mark.parametrize("shared", ["30", "45"])
def test_stricter_shared_limit_is_preserved(monkeypatch, shared_env, shared):
    _clear_decision_env(monkeypatch)
    monkeypatch.setenv(shared_env, shared)
    lim = mc.decision_limit()
    assert lim["minutes"] == int(shared) and lim["source"] == "shared (stricter)"
    assert lim["note"].startswith(f"Stricter shared decision-time limit applies: decision-time lines must be at most "
                                  f"{shared} min old")


def test_totals_setting_stricter_than_shared_wins(monkeypatch):
    _clear_decision_env(monkeypatch)
    monkeypatch.setenv(mc.TOTALS_DECISION_ENV, "20")
    monkeypatch.setenv("NBA_EDGE_DECISION_MAX_AGE_MINUTES", "45")
    assert mc.decision_max_age_minutes() == 20


@pytest.mark.parametrize("env,value", [("NBA_EDGE_ODDS_STALE_MINUTES", "120"),
                                       ("NBA_EDGE_DECISION_MAX_AGE_MINUTES", "90")])
def test_weaker_shared_setting_is_ignored_and_never_admits_older_lines(edb, monkeypatch, env, value):
    """A shared value above 60 does not disable totals; a 75-minute-old line is still stale for totals, although the
    shared (moneyline/spread) selector, whose behaviour is unchanged, accepts it."""
    from nba_edge.markets.intelligence import select_aligned
    _clear_decision_env(monkeypatch)
    monkeypatch.setenv(env, value)
    lim = mc.decision_limit()
    assert lim["minutes"] == 60 and "is ignored for totals" in lim["note"]
    _snap(edb, "G1", "Test Book A", _pair(221.5), PRED_AT - timedelta(minutes=75))
    ev = tracking.market_evidence("G1", _iso(PRED_AT), 226.0, _Predictor(), edb)
    assert ev["bookmakers"] == [] and ev["decision_max_age_minutes"] == 60 and ev["decision_limit_source"] == "totals"
    reason = ev["unavailable"]["synthetic:-:Test Book A"]
    assert "stale" in reason and "totals limit 60 min" in reason
    snap = {"snapshot_id": 1, "captured_at_utc": _iso(PRED_AT - timedelta(minutes=75)),
            "observed": [_iso(PRED_AT - timedelta(minutes=75))]}
    assert select_aligned([snap], _iso(PRED_AT), _iso(TIP))["decision"]["snapshot"] is not None   # shared unchanged
    assert MM.compare(edb, now=PRED_AT)["decision_age_note"] == lim["note"]
    assert tracking.market_readiness("2031-02-28", edb, PRED_AT)["decision_max_age_minutes"] == 60


@pytest.mark.parametrize("value", ["abc", "0", "-5"])
def test_invalid_shared_setting_is_ignored_for_totals(edb, monkeypatch, value):
    _clear_decision_env(monkeypatch)
    monkeypatch.setenv("NBA_EDGE_ODDS_STALE_MINUTES", value)
    lim = mc.decision_limit()
    assert lim["minutes"] == 60 and "is not a positive whole number and is ignored for totals" in lim["note"]
    _snap(edb, "G1", "Test Book A", _pair(221.5), PRED_AT - timedelta(minutes=10))
    assert len(tracking.market_evidence("G1", _iso(PRED_AT), 226.0, _Predictor(), edb)["bookmakers"]) == 1


def test_recorded_evidence_keeps_the_stricter_shared_limit(edb, monkeypatch):
    _clear_decision_env(monkeypatch)
    monkeypatch.setenv("NBA_EDGE_DECISION_MAX_AGE_MINUTES", "30")
    _snap(edb, "G1", "Test Book A", _pair(221.5), PRED_AT - timedelta(minutes=40))
    ev = tracking.market_evidence("G1", _iso(PRED_AT), 226.0, _Predictor(), edb)
    assert ev["bookmakers"] == [] and ev["decision_max_age_minutes"] == 30
    assert ev["decision_limit_source"] == "shared (stricter)"


@pytest.mark.parametrize("cmd", [["market-report"], ["market-compare"], ["market-readiness", "--date", "2031-02-28"],
                                 ["predict-day", "--date", "2031-02-28", "--version", "model_that_does_not_exist"]])
@pytest.mark.parametrize("value", ["90", "", "30.5", *NON_ASCII_DIGITS])
def test_cli_invalid_totals_setting_is_a_controlled_refusal(edb, monkeypatch, capsys, cmd, value):
    before = open(edb, "rb").read()
    monkeypatch.setenv(mc.TOTALS_DECISION_ENV, value)
    assert cli.main(cmd) == cli.CONFIG_EXIT == 6          # no plain ValueError traceback escapes
    assert open(edb, "rb").read() == before                # nothing written
    out = capsys.readouterr().out
    assert "refused: invalid totals configuration" in out and mc.TOTALS_DECISION_ENV in out
    assert read_sql("SELECT COUNT(*) n FROM totals_predictions", path=edb)["n"].iloc[0] == 0


def test_cli_e4_works_with_a_weaker_shared_setting(edb, monkeypatch, capsys):
    from nba_edge.totals import comparison_schema
    with get_connection(edb) as conn:
        comparison_schema.apply(conn, _iso(PRED_AT - timedelta(days=1)))
    monkeypatch.setenv("NBA_EDGE_ODDS_STALE_MINUTES", "120")
    assert cli.main(["market-report"]) == 0
    assert cli.main(["market-compare"]) == 0                          # dry run: nothing written
    assert "invalid totals configuration" not in capsys.readouterr().out


def test_cli_e4_missing_table_is_still_a_controlled_refusal(edb, capsys):
    assert cli.main(["market-report"]) == 3                           # previously an uncaught traceback
    assert "refused:" in capsys.readouterr().out


@pytest.mark.parametrize("page", ["app_pages/markets_dashboard.py", "app_pages/odds_explorer.py",
                                  "app_pages/model_vs_market.py", "app_pages/market_evidence.py",
                                  "app_pages/totals_explorer.py", "app_pages/model_vs_market_totals.py",
                                  "app_pages/prediction_confidence.py"])
def test_market_pages_work_with_a_shared_stale_value_above_60(edb, monkeypatch, page):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("NBA_EDGE_ODDS_STALE_MINUTES", "120")
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "streamlit_app.py"), default_timeout=30)
    at.run()
    at.switch_page(page).run()
    assert not at.exception, at.exception
    assert not [e for e in at.error if "TOTALS_DECISION" in e.value or "outside the allowed range" in e.value]


# ---------------------------------------------------------------- N3: observation timestamp provenance

def _entry_for(sid, captured, observed, book="Test Book A", line=221.5):
    return {**_entry(book), "snapshot_id": sid, "line": line, "captured_at_utc": _iso(captured),
            "observed_at_utc": _iso(observed)}


def test_legitimate_reobservation_is_accepted(edb):
    cap = PRED_AT - timedelta(minutes=50)
    sid = _snap(edb, "G1", "Test Book A", _pair(221.5), cap, observed=[PRED_AT - timedelta(minutes=10)])
    chk = _check(edb, _entry_for(sid, cap, PRED_AT - timedelta(minutes=10)))
    assert chk["status"] == M.EVIDENCE_VALID


def test_capture_time_as_observation_is_accepted(edb):
    cap = PRED_AT - timedelta(minutes=10)
    sid = _snap(edb, "G1", "Test Book A", _pair(221.5), cap)
    assert _check(edb, _entry_for(sid, cap, cap))["status"] == M.EVIDENCE_VALID


def test_falsified_observation_time_is_rejected(edb):
    """A 50-minute-old capture whose stored entry claims an observation 5 minutes before the prediction that no
    refresh ever recorded (it would otherwise pass the freshness rule)."""
    cap = PRED_AT - timedelta(minutes=50)
    sid = _snap(edb, "G1", "Test Book A", _pair(221.5), cap)
    chk = _check(edb, _entry_for(sid, cap, PRED_AT - timedelta(minutes=5)))
    assert chk["rejected"][0]["reason"] == "observation time not recorded for the referenced snapshot"


def test_observation_recorded_by_a_refresh_after_the_prediction_is_rejected(edb):
    cap = PRED_AT - timedelta(minutes=50)
    sid = _snap(edb, "G1", "Test Book A", _pair(221.5), cap)
    with get_connection(edb) as conn:                     # back-dated observation from a later refresh
        rid = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                           "('synthetic', ?, 'success')", (_iso(PRED_AT + timedelta(minutes=20)),)).lastrowid
        conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) VALUES "
                     "(?, ?, ?, 'reconfirmed')", (sid, rid, _iso(PRED_AT - timedelta(minutes=5))))
    chk = _check(edb, _entry_for(sid, cap, PRED_AT - timedelta(minutes=5)))
    assert chk["rejected"][0]["reason"] == "observation time not recorded for the referenced snapshot"


def test_observation_without_a_refresh_record_is_rejected(edb):
    cap = PRED_AT - timedelta(minutes=50)
    sid = _snap(edb, "G1", "Test Book A", _pair(221.5), cap)
    with get_connection(edb) as conn:
        conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) VALUES "
                     "(?, NULL, ?, 'reconfirmed')", (sid, _iso(PRED_AT - timedelta(minutes=5))))
    chk = _check(edb, _entry_for(sid, cap, PRED_AT - timedelta(minutes=5)))
    assert chk["rejected"][0]["reason"] == "observation time not recorded for the referenced snapshot"


def test_evidence_recorded_by_the_recorder_passes_the_observation_check(edb):
    cap = PRED_AT - timedelta(minutes=40)
    _snap(edb, "G1", "Test Book A", _pair(221.5), cap, observed=[PRED_AT - timedelta(minutes=8)])
    ev = tracking.market_evidence("G1", _iso(PRED_AT), 226.0, _Predictor(), edb)
    chk = M.validate_stored_evidence(ev, _iso(PRED_AT), _iso(TIP), game_id="G1", db_path=edb)
    assert chk["status"] == M.EVIDENCE_VALID and chk["valid"][0]["observed_at_utc"] == _iso(PRED_AT - timedelta(minutes=8))



# ---------------------------------------------------------------- N4: database checks are part of the contract

def test_validator_without_game_id_is_refused_unless_explicitly_field_only():
    with pytest.raises(ValueError, match="needs game_id"):
        M.validate_stored_evidence(_evidence(_entry()), _iso(PRED_AT))
    with pytest.raises(ValueError, match="needs game_id"):
        M.validate_stored_evidence(None, _iso(PRED_AT))                     # even with nothing recorded
    assert M.validate_stored_evidence(_evidence(_entry()), _iso(PRED_AT),
                                      database_checks=False)["status"] == M.EVIDENCE_VALID


def test_production_callers_always_run_the_database_checks(edb, monkeypatch):
    seen = []
    real = M.validate_stored_evidence

    def spy(*a, **k):
        seen.append((k.get("game_id"), k.get("database_checks", True)))
        return real(*a, **k)
    monkeypatch.setattr(M, "validate_stored_evidence", spy)
    _totals_pred(edb, 226.0, market=_evidence(_ref(edb, "G1", _entry())))
    MM.compare(edb, now=PRED_AT)
    K.assess_all(edb)
    assert seen and all(g == "G1" and checks is True for g, checks in seen)


# ---------------------------------------------------------------- N5: stale counts keep their documented meaning

def _stale_unavailable(*books):
    return {f"synthetic:-:Test Book {b}": "Decision-time odds unavailable (latest odds confirmed 95 min before the "
                                          "prediction - stale)." for b in books}


def test_repeated_stale_events_for_one_game_and_bookmaker_count_once(edb):
    """'Stale bookmaker lines' = unique (game, bookmaker); the same stale line seen by three predictions of the game
    at different times is one stale line, per projection and in the summary."""
    ref = _ref(edb, "G1", _entry("Test Book A", minutes_before=12))
    for i in range(3):
        at = PRED_AT + timedelta(minutes=i)
        _totals_pred(edb, 226.0, at=at, market=_evidence(ref, created=at, unavailable=_stale_unavailable("C")))
    out = MM.compare(edb, now=PRED_AT)
    assert out["coverage"]["stale_lines"].tolist() == [1, 1, 1] and out["summary"]["stale_lines"] == 1


def test_distinct_bookmakers_and_games_are_separate_stale_lines(edb):
    _totals_pred(edb, 226.0, market=_evidence(_ref(edb, "G1", _entry("Test Book A")),
                                              unavailable=_stale_unavailable("B", "C")))
    _totals_pred(edb, 231.0, game="G2", teams=(3, 4),
                 market=_evidence(_ref(edb, "G2", _entry("Test Book A")), unavailable=_stale_unavailable("C")))
    out = MM.compare(edb, now=PRED_AT)
    assert sorted(out["coverage"]["stale_lines"].tolist()) == [1, 2] and out["summary"]["stale_lines"] == 3


def test_stale_stored_entry_and_unavailable_line_of_the_same_bookmaker_count_once(edb):
    ev = _evidence(_ref(edb, "G1", _entry("Test Book A", minutes_before=75)), _ref(edb, "G1", _entry("Test Book B")),
                   unavailable=_stale_unavailable("A"))
    _totals_pred(edb, 226.0, market=ev)
    out = MM.compare(edb, now=PRED_AT)
    assert out["summary"]["stale_lines"] == 1 and out["summary"]["rejected_snapshots"] == 1
