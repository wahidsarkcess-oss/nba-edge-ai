"""E5b: Odds API capture archive, read-only validation and confirmed import. SYNTHETIC responses, temporary
directories and temporary databases only; network connections are blocked."""

import copy
import json
import socket
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.markets.providers import the_odds_api as T
from nba_edge.totals import cli
from nba_edge.totals import markets as M
from nba_edge.totals import odds_api_capture as C
from nba_edge.totals import odds_quota as Q
from nba_edge.totals.locks import LockHeld

DATA = Path(__file__).parent / "data"
RETRIEVED = "2031-02-28T23:40:00Z"
NOW = datetime(2031, 2, 28, 23, 45, tzinfo=UTC)
BOOKS = ["pinnacle", "williamhill", "unibet_uk", "betfair_sb_uk", "betway"]
REQ = {"sport": "basketball_nba", **T.request_params(BOOKS)}
HEADERS = {"x-requests-remaining": "480", "x-requests-used": "20", "x-requests-last": "1"}
FIXTURES = (("0099900101", "2031-03-01T00:30:00Z", "LAL", 1610612747, "BOS", 1610612738),
            ("0099900102", "2031-03-01T03:00:00Z", "LAC", 1610612746, "GSW", 1610612744))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def cdb(db_path):
    with get_connection(db_path) as conn:
        for gid, tip, h, hid, a, aid in FIXTURES:
            conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                            home_team, away_team, status, updated_at) VALUES (?, '2030-31', '2031-02-28', ?, ?, ?, ?, ?,
                            'scheduled', ?)""", (gid, tip, hid, aid, h, a, tip))
    return db_path


def _events():
    return json.loads((DATA / "odds_api_nba_totals_valid.json").read_bytes())


def _cap(tmp_path, events=None, *, raw=None, retrieved=RETRIEVED, request=None, status=200, headers=None,
         folder="caps"):
    body = raw if raw is not None else (json.dumps(events).encode() if events is not None
                                        else (DATA / "odds_api_nba_totals_valid.json").read_bytes())
    return C.write_capture(body, retrieved, request or REQ, status, HEADERS if headers is None else headers,
                           tmp_path / folder)


def _mut(fn):
    ev = _events()
    fn(ev)
    return ev


def _book(ev, e, key):
    return next(b for b in ev[e]["bookmakers"] if b["key"] == key)


def _validate(meta, db, **kw):
    return C.validate_capture(meta, db, now=NOW, **kw)


def _reasons(rep):
    return sorted(r["reason"] for r in rep["rejected"])


def _validated(tmp_path, cdb, events=None, **kw):
    meta = _cap(tmp_path, events, **kw)
    rep = _validate(meta, cdb)
    return meta, C.write_report(rep, C.default_report_path(meta)), rep


# ---------------------------------------------------------------- capture archive and integrity

def test_valid_capture_archives_exact_bytes_and_linked_metadata(tmp_path):
    raw = (DATA / "odds_api_nba_totals_valid.json").read_bytes()
    meta_path = _cap(tmp_path)
    meta = json.loads(meta_path.read_text())
    sha = C.sha256(raw)
    assert meta["capture_id"] == f"oddsapi_20310228T234000Z_{sha[:12]}" and C.CAPTURE_ID.match(meta["capture_id"])
    assert (tmp_path / "caps" / meta["raw_file"]).read_bytes() == raw
    assert (meta["raw_sha256"], meta["raw_size_bytes"], meta["http_status"]) == (sha, len(raw), 200)
    assert (meta["provider"], meta["endpoint"], meta["schema_version"]) == ("the_odds_api", C.ENDPOINT, 1)
    assert meta["request"] == dict(sorted(REQ.items())) and meta["retrieved_at_utc"] == RETRIEVED
    assert meta["quota_headers"] == HEADERS and meta["redacted_params"] == []
    assert sorted(p.name for p in (tmp_path / "caps").iterdir()) == sorted([meta_path.name, meta["raw_file"]])


def test_duplicate_capture_is_refused_and_the_original_preserved(tmp_path):
    meta_path = _cap(tmp_path)
    before = {p.name: p.read_bytes() for p in (tmp_path / "caps").iterdir()}
    with pytest.raises(C.CaptureConflict, match="original is preserved"):
        _cap(tmp_path, headers={"x-requests-remaining": "1"})
    assert {p.name: p.read_bytes() for p in (tmp_path / "caps").iterdir()} == before
    assert meta_path.exists()


def test_secrets_are_never_stored(tmp_path):
    secret = "SECRET-1234567890"
    req = {**REQ, "apiKey": secret, "access_token": secret}
    hdr = {**HEADERS, "Authorization": f"Bearer {secret}", "Set-Cookie": f"s={secret}", "X-Api-Key": secret}
    meta_path = _cap(tmp_path, request=req, headers=hdr)
    meta = json.loads(meta_path.read_text())
    assert meta["redacted_params"] == ["access_token", "apiKey"] and meta["quota_headers"] == HEADERS
    for p in (tmp_path / "caps").iterdir():
        assert secret not in p.read_text(encoding="utf-8") and secret not in p.name


def test_retrieval_time_must_be_explicit(tmp_path):
    for bad in ("2031-02-28T23:40:00", "2031-02-28T23:40:00+25:00", "", None):
        with pytest.raises((ValueError, TypeError)):
            _cap(tmp_path, retrieved=bad)
    assert not (tmp_path / "caps").exists() or not list((tmp_path / "caps").iterdir())


def _edit_meta(meta_path, **changes):
    meta = json.loads(meta_path.read_text())
    meta.update(changes)
    meta_path.write_text(json.dumps(meta))


@pytest.mark.parametrize("change,error", [
    ({"raw_sha256": "0" * 64}, "sha256/size does not match"),
    ({"raw_size_bytes": 1}, "sha256/size does not match"),
    ({"raw_file": "../../outside.json"}, "raw_file must be"),
    ({"capture_id": "../../evil"}, "invalid capture_id"),
    ({"schema_version": 99}, "unsupported capture schema"),
    ({"provider": "other"}, "provider must be"),
    ({"endpoint": "GET /v4/sports/basketball_nba/odds?apiKey=x"}, "endpoint must be"),
    ({"http_status": 429}, "HTTP status 429"),
    ({"retrieved_at_utc": "2031-02-28T23:40:00"}, "has no timezone"),
    ({"quota_headers": {"authorization": "x"}}, "quota_headers may only contain"),
    ({"request": {**REQ, "regions": "gh", "bookmakers": ""}}, "unknown region"),
    ({"request": {**REQ, "markets": "totals,h2h"}}, "markets must be exactly 'totals'"),
    ({"request": {**REQ, "oddsFormat": "american"}}, "oddsFormat must be 'decimal'"),
    ({"request": {**REQ, "apiKey": "x"}}, "credential-like"),
])
def test_metadata_integrity_and_request_checks(tmp_path, cdb, change, error):
    meta_path = _cap(tmp_path)
    _edit_meta(meta_path, **change)
    rep = _validate(meta_path, cdb)
    assert not rep["eligible"] and any(error in e for e in rep["file_errors"]), rep["file_errors"]


def test_missing_or_unreadable_metadata_and_raw(tmp_path, cdb):
    meta_path = _cap(tmp_path)
    raw = meta_path.with_name(meta_path.name.replace(".meta.json", ".response.json"))
    raw.unlink()
    assert "raw response unreadable" in _validate(meta_path, cdb)["file_errors"][0]
    meta_path.write_text("{broken")
    assert "metadata unreadable" in _validate(meta_path, cdb)["file_errors"][0]
    assert "metadata unreadable" in _validate(tmp_path / "nope.meta.json", cdb)["file_errors"][0]


def test_renamed_metadata_file_is_detected(tmp_path, cdb):
    meta_path = _cap(tmp_path)
    moved = meta_path.with_name("renamed.meta.json")
    meta_path.rename(moved)
    assert any("does not match its capture_id" in e for e in _validate(moved, cdb)["file_errors"])


# ---------------------------------------------------------------- validation content

def test_valid_capture_is_eligible_and_validation_is_read_only_and_deterministic(tmp_path, cdb):
    meta_path = _cap(tmp_path)
    files = {p.name: p.read_bytes() for p in (tmp_path / "caps").iterdir()}
    db_before = Path(cdb).read_bytes()
    rep = _validate(meta_path, cdb)
    assert rep["eligible"] and rep["file_errors"] == [] and rep["rejected"] == []
    s = rep["summary"]
    assert (s["events"], s["accepted_events"], s["rejected_events"], s["accepted_pairs"]) == (2, 2, 0, 6)
    assert s["identities"] == ["the_odds_api:-:Betway", "the_odds_api:-:Pinnacle", "the_odds_api:-:William Hill",
                               "the_odds_api:uk:Betfair Sportsbook", "the_odds_api:uk:Unibet"]
    assert {e["event_id"][-1]: (e["game_id"], e["mapping_method"]) for e in rep["events"]} == {
        "1": ("0099900101", "teams_time"), "2": ("0099900102", "teams_time")}
    ages = {(p["event_id"][-1], p["bookmaker"]): p["provider_age_seconds"] for p in rep["pairs"]}
    assert ages[("1", "pinnacle")] == 50 and ages[("2", "betway")] == 175
    assert rep["quota"]["headers"] == HEADERS and rep["quota"]["estimate"]["credits"] == 1
    assert rep["quota"]["estimate"]["confirmed"] is False
    assert Path(cdb).read_bytes() == db_before
    assert {p.name: p.read_bytes() for p in (tmp_path / "caps").iterdir()} == files
    again = C.validate_capture(meta_path, cdb, now=NOW + timedelta(hours=1))
    assert again["report_digest"] == rep["report_digest"] and again["validated_at_utc"] != rep["validated_at_utc"]
    assert C._core(again) == C._core(rep)


def test_moneyline_and_spreads_in_a_response_are_ignored(tmp_path, cdb):
    rep = _validate(_cap(tmp_path), cdb)
    bf = next(p for p in rep["pairs"] if p["bookmaker"] == "betfair_sb_uk")
    assert bf["status"] == "accepted" and (bf["line"], bf["over_odds"]) == (228.5, 1.9)


@pytest.mark.parametrize("mutate,reason", [
    (lambda ev: _book(ev, 0, "pinnacle")["markets"][0]["outcomes"].pop(0), "missing Over"),
    (lambda ev: _book(ev, 0, "pinnacle")["markets"][0]["outcomes"].pop(1), "missing Under"),
    (lambda ev: _book(ev, 0, "pinnacle")["markets"][0]["outcomes"][1].update(point=229.5), "mismatched lines"),
    (lambda ev: _book(ev, 0, "pinnacle")["markets"][0]["outcomes"][0].update(price="1.95"), "invalid price"),
    (lambda ev: _book(ev, 0, "pinnacle")["markets"][0]["outcomes"][0].update(price=-110), "invalid price"),
    (lambda ev: _book(ev, 0, "pinnacle")["markets"][0].pop("last_update"), "timestamp missing"),
    (lambda ev: _book(ev, 0, "pinnacle")["markets"][0].update(last_update="2031-02-28T23:39:00"), "no timezone"),
    (lambda ev: _book(ev, 0, "pinnacle")["markets"][0].update(last_update="2031-02-28T23:39:00+25:00"),
     "invalid timestamp"),
    (lambda ev: ev[0].update(home_team="Lakers"), "unknown home team"),
    (lambda ev: ev[0]["bookmakers"].append(copy.deepcopy(ev[0]["bookmakers"][0])), "duplicate bookmaker"),
    (lambda ev: ev.append(copy.deepcopy(ev[0])), "duplicate event id"),
    (lambda ev: _book(ev, 0, "pinnacle")["markets"].append(copy.deepcopy(_book(ev, 0, "pinnacle")["markets"][0])),
     "several totals markets"),
    (lambda ev: [o.update(description="LeBron James") for o in _book(ev, 0, "pinnacle")["markets"][0]["outcomes"]],
     "participant description"),
    (lambda ev: ev[0]["bookmakers"].append({"key": "marathonbet", "title": "Marathon Bet",
                                            "markets": copy.deepcopy(ev[0]["bookmakers"][0]["markets"])}),
     "not on the allowlist"),
])
def test_structural_problems_are_rejected_with_reasons(tmp_path, cdb, mutate, reason):
    rep = _validate(_cap(tmp_path, _mut(mutate)), cdb)
    assert not rep["eligible"] and any(reason in r for r in _reasons(rep)), _reasons(rep)
    assert rep["summary"]["rejected_items"] >= 1 and rep["summary"]["rejection_reasons"]


def _last_update(seconds_before):
    t = pd.Timestamp(RETRIEVED) - pd.Timedelta(seconds=seconds_before)
    return lambda ev: _book(ev, 0, "pinnacle")["markets"][0].update(last_update=t.strftime("%Y-%m-%dT%H:%M:%SZ"))


@pytest.mark.parametrize("seconds_before,ok,reason", [(300, True, None), (301, False, "stale provider timestamp"),
                                                      (-60, True, None), (-61, False, "in the future"),
                                                      (3600, False, "stale provider timestamp")])
def test_provider_timestamp_freshness_and_clock_tolerance(tmp_path, cdb, seconds_before, ok, reason):
    rep = _validate(_cap(tmp_path, _mut(_last_update(seconds_before))), cdb)
    pin = next(p for p in rep["pairs"] if p["event_id"].endswith("1") and p["bookmaker"] == "pinnacle")
    assert pin["provider_age_seconds"] == seconds_before
    assert (pin["status"] == "accepted") is ok and rep["eligible"] is ok
    if reason:
        assert any(reason in r for r in pin["reasons"])


def test_stale_market_stays_stale_even_if_retrieved_recently(tmp_path, cdb):
    rep = _validate(_cap(tmp_path, _mut(_last_update(900))), cdb, max_age_minutes=5)
    assert not rep["eligible"]
    assert C.validate_capture(_cap(tmp_path, _mut(_last_update(900)), folder="c2"), cdb, now=NOW,
                              max_age_minutes=20)["eligible"]               # configurable, recorded in the report


@pytest.mark.parametrize("mutate,reason", [
    (lambda ev: ev[0].update(home_team="Boston Celtics", away_team="Los Angeles Lakers"), "orientation_reversed"),
    (lambda ev: ev[0].update(commence_time="2031-03-01T06:00:00Z"), "no_fixture"),
    (lambda ev: _book(ev, 0, "pinnacle")["markets"][0]["outcomes"][0].update(point=120.5) or
     _book(ev, 0, "pinnacle")["markets"][0]["outcomes"][1].update(point=120.5), "implausible line"),
    (lambda ev: [o.update(price=1.5) for o in _book(ev, 0, "pinnacle")["markets"][0]["outcomes"]],
     "implausible overround"),
    (lambda ev: _book(ev, 0, "pinnacle")["markets"][0]["outcomes"][0].update(price=15.0), "invalid price"),
    (lambda ev: _book(ev, 0, "pinnacle").update(title=""), "bookmaker title missing"),
])
def test_mapping_and_e1_safeguards(tmp_path, cdb, mutate, reason):
    rep = _validate(_cap(tmp_path, _mut(mutate)), cdb)
    assert not rep["eligible"] and any(reason in r for r in _reasons(rep)), _reasons(rep)


def test_capture_after_tipoff_and_unrequested_bookmaker_are_rejected(tmp_path, cdb):
    late = _mut(lambda ev: [m.update(last_update="2031-03-01T00:59:00Z") for e in ev for b in e["bookmakers"]
                            for m in b["markets"]])
    rep = C.validate_capture(_cap(tmp_path, late, retrieved="2031-03-01T01:00:00Z"), cdb,
                             now=datetime(2031, 3, 1, 1, 5, tzinfo=UTC))
    assert rep["file_errors"] == [] and any("captured at or after tipoff" in r for r in _reasons(rep))
    lal = [p for p in rep["pairs"] if p["game_id"] == "0099900101"]
    assert lal and all("captured at or after tipoff" in p["reasons"] for p in lal)
    only_pin = {"sport": "basketball_nba", **T.request_params(["pinnacle"])}
    rep = _validate(_cap(tmp_path, request=only_pin, folder="c2"), cdb)
    assert any("bookmaker was not requested" in r for r in _reasons(rep))


def test_retrieval_time_in_the_future_is_a_file_error(tmp_path, cdb):
    rep = C.validate_capture(_cap(tmp_path), cdb, now=datetime(2031, 2, 28, 23, 0, tzinfo=UTC))
    assert rep["file_errors"] == ["retrieval time is in the future"] and not rep["eligible"]


def test_non_list_response_is_a_file_error(tmp_path, cdb):
    rep = _validate(_cap(tmp_path, raw=b'{"message": "Usage quota has been reached"}'), cdb)
    assert rep["file_errors"] == ["response: response is not a list of events"]


# ---------------------------------------------------------------- capture() with a simulated transport

class FakeTransport:
    name = "simulated"

    def __init__(self, body=None, headers=None, status=200, fail=None):
        self.body = body if body is not None else (DATA / "odds_api_nba_totals_valid.json").read_bytes()
        self.headers, self.status, self.fail, self.calls = headers or HEADERS, status, fail, []

    def get(self, endpoint, params):
        self.calls.append((endpoint, dict(params)))
        if self.fail:
            raise self.fail
        return self.status, self.headers, self.body


def test_capture_reserves_calls_archives_and_settles(tmp_path):
    led = Q.Ledger(tmp_path / "q.json")
    t = FakeTransport()
    clock = iter([NOW, datetime(2031, 2, 28, 23, 40, 0, tzinfo=UTC), NOW])
    out = C.capture(t, REQ, ledger=led, budget=Q.Budget(5, 0), directory=tmp_path / "caps",
                    clock=lambda: next(clock))
    assert t.calls == [(C.ENDPOINT, REQ)] and not any("key" in k.lower() for k in t.calls[0][1])
    assert out["meta_path"].exists() and out["settle"]["basis"] == "header" and out["settle"]["credits"] == 1
    assert led.status(Q.Budget(5, 0), now=NOW)["used_today"] == 1
    assert json.loads(out["meta_path"].read_text())["transport"] == "simulated"


def test_capture_refused_by_budget_never_calls_the_transport(tmp_path):
    led = Q.Ledger(tmp_path / "q.json")
    budget = Q.Budget(daily_ceiling=1, reserve=0)
    led.reserve({"credits": 1}, budget, now=NOW)            # today's single credit is already used
    t = FakeTransport()
    with pytest.raises(Q.QuotaRefused, match="daily credit ceiling"):
        C.capture(t, REQ, ledger=led, budget=budget, directory=tmp_path / "caps", clock=lambda: NOW)
    assert t.calls == [] and not (tmp_path / "caps").exists()
    assert led.status(budget, now=NOW)["used_today"] == 1


def test_capture_refuses_credentials_in_parameters_before_spending(tmp_path):
    led = Q.Ledger(tmp_path / "q.json")
    t = FakeTransport()
    with pytest.raises(C.CaptureError, match="credentials"):
        C.capture(t, {**REQ, "apiKey": "x"}, ledger=led, budget=Q.Budget(5, 0), directory=tmp_path / "caps")
    assert t.calls == [] and not led.path.exists()


def test_failed_transport_keeps_the_estimate_and_writes_no_capture(tmp_path):
    led = Q.Ledger(tmp_path / "q.json")
    with pytest.raises(C.CaptureError, match=r"request failed \(unexpected_error:OSError\)") as exc:
        C.capture(FakeTransport(fail=OSError("simulated outage")), REQ, ledger=led, budget=Q.Budget(5, 0),
                  directory=tmp_path / "caps", clock=lambda: NOW)
    assert "simulated outage" not in str(exc.value) and exc.value.__cause__ is None   # original message dropped
    assert led.status(Q.Budget(5, 0), now=NOW)["used_today"] == 1 and not (tmp_path / "caps").exists()
    settle = [e for e in json.loads(led.path.read_text())["entries"] if e["kind"] == "settle"]
    assert [e["error"] for e in settle] == ["unexpected_error:OSError"]


def test_cli_cannot_capture_or_reach_the_network():
    with pytest.raises(SystemExit):
        cli.main(["odds-api-capture"])
    src = Path(C.__file__).read_text(encoding="utf-8")
    for banned in ("import requests", "urllib", "http.client", "import socket", "httpx", "aiohttp"):
        assert banned not in src


# ---------------------------------------------------------------- confirmed import

def _count(db, table):
    return read_sql(f"SELECT COUNT(*) n FROM {table}", path=db)["n"].iloc[0]


def test_confirmed_import_stores_totals_with_provenance(tmp_path, cdb):
    meta, report, rep = _validated(tmp_path, cdb)
    sha = rep["raw_sha256"]
    r = C.import_capture(meta, report, sha[:12], db_path=cdb, now=NOW, log=lambda m: None)
    assert r["status"] == "imported" and r["snapshots_inserted"] == 6 and r["quotes_inserted"] == 12
    s = read_sql("SELECT * FROM odds_snapshots ORDER BY snapshot_id", path=cdb)
    assert set(s["provider"]) == {"the_odds_api"} and set(s["captured_at_utc"]) == {RETRIEVED}
    pl = json.loads(s["raw_payload"].iloc[0])
    assert pl["capture"] == {"capture_id": rep["capture_id"], "raw_sha256": sha, "endpoint": C.ENDPOINT,
                             "retrieved_at_utc": RETRIEVED, "http_status": 200}
    assert pl["market"]["last_update"] and pl["response_sha256"] == sha
    op = read_sql("SELECT * FROM pipeline_operations WHERE operation=?", (C.OPERATION,), path=cdb).iloc[0]
    d = json.loads(op["details_json"])
    assert (op["status"], op["source"]) == ("success", C.OPERATION_SOURCE)
    assert (d["capture_id"], d["raw_sha256"], d["provider"], d["endpoint"], d["retrieved_at_utc"]) == \
        (rep["capture_id"], sha, "the_odds_api", C.ENDPOINT, RETRIEVED)
    assert d["request"]["markets"] == "totals" and len(d["provider_last_update_range"]) == 2
    assert read_sql("SELECT status FROM pipeline_runs WHERE run_id=?", (int(op["run_id"]),), path=cdb)["status"].iloc[0] \
        == "success"
    assert _count(cdb, "pipeline_locks") == 0
    sel = M.select_total_lines("0099900101", RETRIEVED, cdb, NOW)              # E1 reads it per identity
    assert {k: v["decision"]["line"] for k, v in sel["bookmakers"].items()} == {
        "the_odds_api:-:Pinnacle": 228.5, "the_odds_api:-:William Hill": 228.0,
        "the_odds_api:uk:Unibet": 229.5, "the_odds_api:uk:Betfair Sportsbook": 228.5}


def test_duplicate_import_is_idempotent(tmp_path, cdb):
    meta, report, rep = _validated(tmp_path, cdb)
    C.import_capture(meta, report, rep["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)
    n = _count(cdb, "odds_snapshots"), _count(cdb, "odds_observations"), _count(cdb, "pipeline_runs")
    again = C.import_capture(meta, report, rep["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)
    assert again["status"] == "already_imported" and again["snapshots_inserted"] == 0
    assert (_count(cdb, "odds_snapshots"), _count(cdb, "odds_observations"), _count(cdb, "pipeline_runs")) == n
    assert _validate(meta, cdb)["already_imported_run_id"] == again["run_id"]


@pytest.mark.parametrize("confirm,match", [(None, "explicit confirmation"), ("", "explicit confirmation"),
                                           ("0" * 12, "does not match this capture")])
def test_confirmation_is_required(tmp_path, cdb, confirm, match):
    meta, report, _ = _validated(tmp_path, cdb)
    with pytest.raises(C.ImportRefused, match=match):
        C.import_capture(meta, report, confirm, db_path=cdb, now=NOW, log=lambda m: None)
    assert _count(cdb, "odds_snapshots") == 0


def test_report_for_another_capture_is_refused(tmp_path, cdb):
    meta_a, report_a, _ = _validated(tmp_path, cdb)
    meta_b = _cap(tmp_path, _mut(lambda ev: _book(ev, 0, "pinnacle")["markets"][0]["outcomes"][0].update(price=1.96)),
                  folder="b")
    sha_b = json.loads(meta_b.read_text())["raw_sha256"]
    with pytest.raises(C.ImportRefused, match="different capture"):
        C.import_capture(meta_b, report_a, sha_b[:12], db_path=cdb, now=NOW, log=lambda m: None)
    assert _count(cdb, "odds_snapshots") == 0


def test_altered_or_outdated_report_is_refused(tmp_path, cdb):
    meta, report, rep = _validated(tmp_path, cdb)
    doc = json.loads(report.read_text())
    doc["summary"]["rejected_items"] = 0
    doc["pairs"][0]["line"] = 999
    report.write_text(json.dumps(doc))
    with pytest.raises(C.ImportRefused, match="altered"):
        C.import_capture(meta, report, rep["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)
    old = {**rep, "validator_version": "e5b-0"}
    old["report_digest"] = C.report_digest(old)
    report.write_text(json.dumps(old))
    with pytest.raises(C.ImportRefused, match="from validator 'e5b-0'"):
        C.import_capture(meta, report, rep["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)


def test_capture_or_metadata_modified_after_validation_is_refused(tmp_path, cdb):
    meta, report, rep = _validated(tmp_path, cdb)
    _edit_meta(meta, transport="edited")
    with pytest.raises(C.ImportRefused, match="metadata changed since validation"):
        C.import_capture(meta, report, rep["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)
    meta2, report2, rep2 = _validated(tmp_path / "x", cdb)
    raw = meta2.with_name(meta2.name.replace(".meta.json", ".response.json"))
    raw.write_bytes(raw.read_bytes().replace(b"1.95", b"1.99"))
    with pytest.raises(C.ImportRefused, match="integrity"):
        C.import_capture(meta2, report2, rep2["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)
    assert _count(cdb, "odds_snapshots") == 0


def test_rejected_rows_prevent_import(tmp_path, cdb):
    meta, report, rep = _validated(tmp_path, cdb, _mut(_last_update(600)))
    assert not rep["eligible"]
    with pytest.raises(C.ImportRefused, match="not eligible"):
        C.import_capture(meta, report, rep["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)
    assert _count(cdb, "odds_snapshots") == 0


def test_revalidation_inside_the_lock_must_match(tmp_path, cdb):
    meta, report, rep = _validated(tmp_path, cdb)
    with get_connection(cdb) as conn:                    # the fixture's tipoff moves before the import
        conn.execute("UPDATE fixtures SET tipoff_utc='2031-02-28T23:30:00Z' WHERE game_id='0099900101'")
    with pytest.raises(C.ImportRefused, match="differs from the saved report"):
        C.import_capture(meta, report, rep["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)
    assert _count(cdb, "odds_snapshots") == 0 and _count(cdb, "pipeline_locks") == 0


def test_failure_during_ingestion_rolls_back_and_releases_the_lock(tmp_path, cdb, monkeypatch):
    import nba_edge.markets.ingest as I
    meta, report, rep = _validated(tmp_path, cdb)

    def broken(*a, **k):
        raise RuntimeError("simulated failure inside the snapshot transaction")
    monkeypatch.setattr(I, "map_event", broken)
    with pytest.raises(RuntimeError, match="simulated failure"):
        C.import_capture(meta, report, rep["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)
    assert _count(cdb, "odds_snapshots") == 0 and _count(cdb, "market_quotes") == 0
    assert read_sql("SELECT status FROM odds_refresh_log", path=cdb)["status"].tolist() == ["failed"]
    op = read_sql("SELECT status, error FROM pipeline_operations WHERE operation=?", (C.OPERATION,), path=cdb).iloc[0]
    assert op["status"] == "failed" and "simulated failure" in op["error"]
    assert _count(cdb, "pipeline_locks") == 0
    monkeypatch.undo()
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    ok = C.import_capture(meta, report, rep["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)
    assert ok["status"] == "imported"                    # a failed attempt does not count as imported


def test_lock_contention_refuses_import(tmp_path, cdb):
    meta, report, rep = _validated(tmp_path, cdb)
    with get_connection(cdb) as conn:
        conn.execute("INSERT INTO pipeline_locks(name, holder, job, acquired_at_utc, expires_at_utc) VALUES "
                     "('daily','x','monitor',?,?)", (datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                                     (datetime.now(UTC) + timedelta(minutes=30))
                                                     .strftime("%Y-%m-%dT%H:%M:%SZ")))
    with pytest.raises(LockHeld):
        C.import_capture(meta, report, rep["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)
    assert _count(cdb, "odds_snapshots") == 0
    assert read_sql("SELECT holder FROM pipeline_locks", path=cdb)["holder"].tolist() == ["x"]


def test_manual_csv_workflow_still_works_alongside(tmp_path, cdb):
    from nba_edge.totals import odds_csv
    meta, report, rep = _validated(tmp_path, cdb)
    C.import_capture(meta, report, rep["raw_sha256"][:12], db_path=cdb, now=NOW, log=lambda m: None)
    csv = (",".join(odds_csv.COLUMNS) + "\n" + "\n".join(
        f",0099900102,2031-03-01T03:00:00Z,LAC,GSW,Betway (GH),total,{s},222.5,{o},2031-02-28T23:42:00Z,synthetic,,,"
        for s, o in (("over", "1.88"), ("under", "1.94")))).encode()
    v = odds_csv.validate_csv(csv, "s.csv", cdb, now=NOW)
    assert v["ok"], v["rows"]
    odds_csv.write_report(v, tmp_path / "s.json")
    odds_csv.import_csv(csv, "s.csv", tmp_path / "s.json", v["file_sha256"][:12], cdb, now=NOW, log=lambda m: None)
    sel = M.select_total_lines("0099900102", "2031-02-28T23:44:00Z", cdb, NOW)
    assert {k: v["decision"]["line"] for k, v in sel["bookmakers"].items()} == {
        "the_odds_api:-:Pinnacle": 221.0, "the_odds_api:-:Betway": 220.5, "manual_csv:gh:Betway": 222.5}


def test_cli_validate_and_import_on_a_synthetic_capture(tmp_path, cdb, capsys, monkeypatch):
    meta = _cap(tmp_path)
    monkeypatch.setattr(C, "datetime", type("D", (), {"now": staticmethod(lambda tz=None: NOW)}))
    assert cli.main(["odds-api-validate", str(meta)]) == 0
    out = capsys.readouterr().out
    assert "ELIGIBLE" in out and "the_odds_api:uk:Unibet" in out
    report = C.default_report_path(meta)
    sha = json.loads(report.read_text())["raw_sha256"]
    assert cli.main(["odds-api-import", str(meta), "--report", str(report), "--confirm", "abc"]) == 3
    assert cli.main(["odds-api-import", str(meta), "--report", str(report)]) == 3
    assert cli.main(["odds-api-import", str(meta), "--report", str(report), "--confirm", sha[:12]]) == 0
    assert '"status": "imported"' in capsys.readouterr().out
    assert _count(cdb, "odds_snapshots") == 6
