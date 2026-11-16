"""E5b: credit estimate, budget guard and durable quota ledger. Temporary files only; no provider calls."""

import json
import socket
import threading
from datetime import UTC, datetime, timedelta

import pytest

from nba_edge.totals import odds_quota as Q

T0 = datetime(2031, 2, 28, 12, 0, tzinfo=UTC)
ONE = {"credits": 1, "basis": "estimate", "confirmed": False}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def ledger(tmp_path):
    return Q.Ledger(tmp_path / "quota" / "ledger.json", lock_timeout=2.0)


# ---------------------------------------------------------------- estimate

@pytest.mark.parametrize("req,credits,units", [
    ({"markets": "totals", "bookmakers": "pinnacle,betway"}, 1, 1),
    ({"markets": "totals", "bookmakers": ",".join(f"b{i}" for i in range(10))}, 1, 1),
    ({"markets": "totals", "bookmakers": ",".join(f"b{i}" for i in range(11))}, 2, 2),
    ({"markets": "totals", "regions": "uk,eu"}, 2, 2),
    ({"markets": "totals,h2h", "regions": "uk,eu"}, 4, 2),
])
def test_credit_estimate_follows_the_documented_rule(req, credits, units):
    e = Q.estimate_credits(req)
    assert (e["credits"], e["region_units"]) == (credits, units)
    assert e["basis"] == "estimate" and e["confirmed"] is False          # never claimed as confirmed


@pytest.mark.parametrize("req", [{"markets": "totals", "regions": "uk", "bookmakers": "pinnacle"},
                                 {"markets": "totals"}, {"bookmakers": "pinnacle"}])
def test_unverifiable_requests_have_no_estimate(req):
    with pytest.raises(ValueError):
        Q.estimate_credits(req)


def test_budget_configuration(monkeypatch):
    assert Q.Budget.from_env() == Q.Budget(20, 50)
    monkeypatch.setenv("NBA_EDGE_ODDS_API_DAILY_CREDIT_CEILING", "7")
    monkeypatch.setenv("NBA_EDGE_ODDS_API_RESERVED_CREDITS", "0")
    assert Q.Budget.from_env() == Q.Budget(7, 0)
    for bad in ("0", "-1", "two"):
        monkeypatch.setenv("NBA_EDGE_ODDS_API_DAILY_CREDIT_CEILING", bad)
        with pytest.raises(ValueError):
            Q.Budget.from_env()


def test_quota_headers_are_parsed_case_insensitively_and_others_ignored():
    q = Q.parse_quota_headers({"X-Requests-Remaining": "480", "x-requests-last": "1", "x-requests-used": "abc",
                               "Authorization": "Bearer secret"})
    assert q == {"values": {"x-requests-remaining": 480, "x-requests-last": 1}, "invalid": ["x-requests-used"]}


# ---------------------------------------------------------------- budget

def test_within_budget_and_at_the_ceiling(ledger):
    b = Q.Budget(daily_ceiling=3, reserve=0)
    for _ in range(3):
        ledger.reserve(ONE, b, now=T0)
    assert ledger.status(b, now=T0)["used_today"] == 3 and ledger.status(b, now=T0)["available_today"] == 0
    with pytest.raises(Q.QuotaRefused, match="daily credit ceiling") as exc:
        ledger.reserve(ONE, b, now=T0)
    assert exc.value.audit["used_today"] == 3 and exc.value.audit["projected_cost"] == 1
    assert exc.value.audit["cost_confirmed"] is False


def test_request_exceeding_the_ceiling_is_refused_without_a_record(ledger):
    b = Q.Budget(daily_ceiling=3, reserve=0)
    ledger.reserve({"credits": 2}, b, now=T0)
    before = ledger.path.read_bytes()
    with pytest.raises(Q.QuotaRefused):
        ledger.reserve({"credits": 2}, b, now=T0)
    assert ledger.path.read_bytes() == before


def test_reserved_provider_credits_are_protected(ledger):
    b = Q.Budget(daily_ceiling=100, reserve=50)
    rid = ledger.reserve(ONE, b, now=T0)
    ledger.settle(rid, {"x-requests-remaining": "51", "x-requests-last": "1"}, now=T0)
    rid = ledger.reserve(ONE, b, now=T0)                                  # 51 - 1 = 50 >= 50
    ledger.settle(rid, {"x-requests-remaining": "50", "x-requests-last": "1"}, now=T0)
    with pytest.raises(Q.QuotaRefused, match="reserve 50"):
        ledger.reserve(ONE, b, now=T0)


def test_insufficient_remaining_quota_is_refused(ledger):
    b = Q.Budget(daily_ceiling=100, reserve=0)
    rid = ledger.reserve(ONE, b, now=T0)
    ledger.settle(rid, {"x-requests-remaining": "0"}, now=T0)
    with pytest.raises(Q.QuotaRefused, match="remaining 0"):
        ledger.reserve(ONE, b, now=T0)


def test_missing_headers_keep_the_estimate(ledger):
    b = Q.Budget(daily_ceiling=10, reserve=0)
    rid = ledger.reserve({"credits": 2}, b, now=T0)
    s = ledger.settle(rid, {}, capture_id="c1", now=T0)
    assert (s["credits"], s["basis"], s["remaining"]) == (None, "estimate", None)
    assert ledger.status(b, now=T0)["used_today"] == 2 and ledger.status(b, now=T0)["last_remaining"] is None
    rid = ledger.reserve({"credits": 2}, b, now=T0)
    ledger.settle(rid, {"x-requests-last": "1"}, now=T0)                  # header value replaces the estimate
    assert ledger.status(b, now=T0)["used_today"] == 3


def test_unsettled_reservation_keeps_counting_and_usage_survives_restart(ledger):
    b = Q.Budget(daily_ceiling=2, reserve=0)
    ledger.reserve({"credits": 2}, b, now=T0)                             # process "crashes" before settling
    again = Q.Ledger(ledger.path)
    st = again.status(b, now=T0)
    assert st["used_today"] == 2 and st["unsettled_reservations"] == 1
    with pytest.raises(Q.QuotaRefused):
        again.reserve(ONE, b, now=T0)
    assert again.status(b, now=T0 + timedelta(days=1))["used_today"] == 0   # a new UTC day, not a restart, resets


@pytest.mark.parametrize("damage", ["garbage", "tamper", "schema", "orphan"])
def test_corrupt_ledger_fails_safely_and_is_never_reset(ledger, damage):
    b = Q.Budget(daily_ceiling=10, reserve=0)
    ledger.reserve(ONE, b, now=T0)
    doc = json.loads(ledger.path.read_text())
    if damage == "garbage":
        ledger.path.write_text("{not json")
    elif damage == "tamper":
        doc["entries"][0]["credits"] = 0
        ledger.path.write_text(json.dumps(doc))
    elif damage == "schema":
        doc["schema"] = "other"
        ledger.path.write_text(json.dumps(doc))
    else:
        doc["entries"].append({"id": "x", "kind": "settle", "ref": "missing"})
        doc["checksum"] = Q._checksum(doc["entries"])
        ledger.path.write_text(json.dumps(doc))
    before = ledger.path.read_bytes()
    for call in (lambda: ledger.reserve(ONE, b, now=T0), lambda: ledger.status(b, now=T0)):
        with pytest.raises(Q.LedgerCorrupt):
            call()
    assert ledger.path.read_bytes() == before


def test_concurrent_reservations_never_overspend(ledger):
    b = Q.Budget(daily_ceiling=5, reserve=0)
    ok, refused, errors = [], [], []

    def worker():
        try:
            ok.append(Q.Ledger(ledger.path, lock_timeout=10).reserve(ONE, b, now=T0))
        except Q.QuotaRefused:
            refused.append(1)
        except Exception as exc:                          # any other outcome is a defect
            errors.append(type(exc).__name__)
    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and len(ok) == 5 and len(refused) == 15
    assert ledger.status(b, now=T0)["used_today"] == 5
    assert not ledger.lock_path.exists()


def test_held_lock_times_out_clearly(ledger):
    ledger.path.parent.mkdir(parents=True, exist_ok=True)
    ledger.lock_path.write_text("other process")
    with pytest.raises(Q.LedgerLocked, match="locked"):
        Q.Ledger(ledger.path, lock_timeout=0.1).reserve(ONE, Q.Budget(5, 0), now=T0)
    assert ledger.lock_path.read_text() == "other process"               # someone else's lock is not removed


def test_settle_rules(ledger):
    b = Q.Budget(daily_ceiling=5, reserve=0)
    rid = ledger.reserve(ONE, b, now=T0)
    ledger.settle(rid, {}, now=T0)
    with pytest.raises(Q.QuotaError, match="already settled"):
        ledger.settle(rid, {}, now=T0)
    with pytest.raises(Q.QuotaError, match="unknown reservation"):
        ledger.settle("nope", {}, now=T0)
