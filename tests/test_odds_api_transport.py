"""E5c: HTTPS transport, credential safety and the one-request command. Offline only: every request goes to a fake
urllib opener; real sockets are blocked and any attempt is recorded and fails the test. The key used here is a
synthetic value set only inside each test."""

import io
import json
import socket
import ssl
import urllib.error
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nba_edge.markets.providers import odds_api_transport as X
from nba_edge.totals import cli
from nba_edge.totals import odds_api_capture as C
from nba_edge.totals import odds_quota as Q
from tests.test_odds_api_capture import cdb  # noqa: F401  (fixture: temp DB with the two synthetic fixtures)

DATA = Path(__file__).parent / "data"
KEY = "synthkeyA1b2C3d4E5f6G7h8I9j0K1l2"            # synthetic, 32 characters
T_RET = datetime(2031, 2, 28, 23, 40, tzinfo=UTC)
BOOKS = "pinnacle,williamhill,unibet_uk,betfair_sb_uk,betway"
QUOTA = {"x-requests-remaining": "499", "x-requests-used": "1", "x-requests-last": "1"}
ATTEMPTS: list = []


@pytest.fixture(autouse=True)
def network_guard(monkeypatch):
    """Block real sockets. The transport converts unexpected exceptions into categories, so attempts are also
    RECORDED and checked at teardown - a swallowed attempt still fails the test."""
    ATTEMPTS.clear()

    def refuse(*a, **k):
        ATTEMPTS.append(a[1:] if a else k)
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield
    assert ATTEMPTS == [], f"network access attempted: {ATTEMPTS}"


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv(X.KEY_ENV, KEY)
    return KEY


class FakeResponse:
    def __init__(self, status=200, headers=None, body=b"[]"):
        self.status, self.headers, self.body = status, dict(headers or QUOTA), body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        return self.body if n < 0 else self.body[:n]


class FakeOpener:
    def __init__(self, outcome):
        self.outcome, self.seen = outcome, []

    def open(self, request, timeout=None):
        self.seen.append({"url": request.full_url, "headers": dict(request.header_items()), "timeout": timeout,
                          "method": request.get_method()})
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


PARAMS = {"sport": "basketball_nba", "markets": "totals", "oddsFormat": "decimal", "dateFormat": "iso",
          "bookmakers": "pinnacle"}


def _valid_body():
    return (DATA / "odds_api_nba_totals_valid.json").read_bytes()


# ---------------------------------------------------------------- transport

def test_successful_request_sends_the_key_only_in_the_header(key):
    op = FakeOpener(FakeResponse(body=b"[1]"))
    t = X.OddsApiHttpTransport(opener=op)
    assert C.ENDPOINT in X.ENDPOINTS                                 # capture and transport agree on the endpoint
    status, headers, body = t.get(C.ENDPOINT, PARAMS)
    assert (status, body, headers["x-requests-last"]) == (200, b"[1]", "1")
    [r] = op.seen
    assert r["url"].startswith("https://api.the-odds-api.com/v4/sports/basketball_nba/odds?")
    assert KEY not in r["url"] and "apiKey" not in r["url"] and "sport=" not in r["url"]
    assert "markets=totals" in r["url"] and "oddsFormat=decimal" in r["url"]
    assert r["headers"]["X-api-key"] == KEY and r["timeout"] == 30 and r["method"] == "GET"


def test_http_error_responses_are_returned_for_archiving(key):
    err = urllib.error.HTTPError("https://api.the-odds-api.com/x", 401, "Unauthorized",
                                 {"x-requests-remaining": "0"}, io.BytesIO(b'{"message": "invalid key"}'))
    status, headers, body = X.OddsApiHttpTransport(opener=FakeOpener(err)).get(C.ENDPOINT, PARAMS)
    assert (status, headers, body) == (401, {"x-requests-remaining": "0"}, b'{"message": "invalid key"}')


def test_redirects_are_refused_and_returned_as_responses(key):
    assert X._NoRedirect().redirect_request(None, None, 302, "Found", {}, "http://elsewhere.example/") is None
    err = urllib.error.HTTPError("https://api.the-odds-api.com/x", 302, "Found", {"Location": "http://x"},
                                 io.BytesIO(b""))
    assert X.OddsApiHttpTransport(opener=FakeOpener(err)).get(C.ENDPOINT, PARAMS)[0] == 302


@pytest.mark.parametrize("failure,category", [
    (socket.timeout("timed out"), "timeout"),
    (TimeoutError(), "timeout"),
    (urllib.error.URLError(socket.timeout("timed out")), "timeout"),
    (urllib.error.URLError(ConnectionRefusedError(f"refused {KEY}")), "connection_error"),
    (urllib.error.URLError(ssl.SSLError("bad cert")), "tls_error"),
    (ConnectionResetError(f"reset {KEY}"), "connection_error"),
    (ValueError(f"weird {KEY} https://api.the-odds-api.com/?apiKey={KEY}"), "unexpected_error"),
])
def test_network_failures_are_reduced_to_categories_without_text(key, failure, category):
    op = FakeOpener(failure)
    t = X.OddsApiHttpTransport(opener=op)
    with pytest.raises(X.TransportError) as exc:
        t.get(C.ENDPOINT, PARAMS)
    e = exc.value
    assert e.category == category and str(e) == f"transport failed: {category}"
    assert e.__cause__ is None and e.__suppress_context__ is True and KEY not in repr(e)
    assert len(op.seen) == 1 and t.calls == 1                       # one attempt, no retry


def test_missing_or_malformed_key_never_reaches_the_network(monkeypatch):
    op = FakeOpener(FakeResponse())
    monkeypatch.delenv(X.KEY_ENV, raising=False)
    with pytest.raises(X.TransportError, match="missing_api_key"):
        X.OddsApiHttpTransport(opener=op).get(C.ENDPOINT, PARAMS)
    monkeypatch.setenv(X.KEY_ENV, "short key\r\nInjected: 1")
    with pytest.raises(X.TransportError, match="invalid_api_key_format"):
        X.OddsApiHttpTransport(opener=op).get(C.ENDPOINT, PARAMS)
    assert op.seen == []


def test_representations_never_show_the_key(key):
    t = X.OddsApiHttpTransport(opener=FakeOpener(FakeResponse()))
    t.get(C.ENDPOINT, PARAMS)
    for text in (repr(t), str(t), json.dumps({k: str(v) for k, v in vars(t).items()})):
        assert KEY not in text
    assert repr(t) == "OddsApiHttpTransport(key_env='NBA_EDGE_ODDS_API_KEY', timeout=30)"


def test_only_the_nba_odds_endpoint_and_safe_parameters_are_allowed(key):
    t = X.OddsApiHttpTransport(opener=FakeOpener(FakeResponse()))
    for endpoint, params in (("GET /v4/sports/basketball_nba/events", PARAMS), ("GET /v4/historical/x", PARAMS),
                             (C.ENDPOINT, {**PARAMS, "apiKey": "x"}), (C.ENDPOINT, {**PARAMS, "token": "x"}),
                             (C.ENDPOINT, "not a dict")):
        with pytest.raises(X.TransportError, match="invalid_request"):
            t.get(endpoint, params)
    assert X.API_BASE.startswith("https://") and t.url_for(C.ENDPOINT, PARAMS).startswith("https://")


def test_oversized_response_is_refused(key):
    t = X.OddsApiHttpTransport(opener=FakeOpener(FakeResponse(body=b"x" * 11)), max_bytes=10)
    with pytest.raises(X.TransportError, match="response_too_large"):
        t.get(C.ENDPOINT, PARAMS)


def test_contains_secret(key, monkeypatch):
    t = X.OddsApiHttpTransport()
    assert t.contains_secret(f"a{KEY}b") and t.contains_secret(KEY.encode()) and not t.contains_secret("clean")
    monkeypatch.setenv(X.KEY_ENV, "bad key!")                        # unverifiable -> fails closed
    assert t.contains_secret("anything")
    monkeypatch.delenv(X.KEY_ENV)
    assert not t.contains_secret("anything")


# ---------------------------------------------------------------- capture_once (library)

def _once(tmp_path, transport, **kw):
    kw.setdefault("approve", True)
    return C.capture_once(kw.pop("books", BOOKS), capture_directory=tmp_path / "caps", ledger_file=tmp_path / "q.json",
                          transport=transport, clock=kw.pop("clock", lambda: T_RET),
                          budget=kw.pop("budget", Q.Budget(1, 0)), **kw)


def _no_trace(tmp_path):
    return not (tmp_path / "caps").exists() and not (tmp_path / "q.json").exists()


@pytest.mark.parametrize("approve", [False, None, "yes", 1])
def test_capture_once_refuses_without_explicit_approval(tmp_path, key, approve):
    op = FakeOpener(FakeResponse(body=_valid_body()))
    with pytest.raises(C.CaptureError, match="--approve-one-request"):
        _once(tmp_path, X.OddsApiHttpTransport(opener=op), approve=approve)
    assert op.seen == [] and _no_trace(tmp_path)


def test_capture_once_refuses_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv(X.KEY_ENV, raising=False)
    op = FakeOpener(FakeResponse(body=_valid_body()))
    with pytest.raises(C.CaptureError, match="NBA_EDGE_ODDS_API_KEY is not set"):
        _once(tmp_path, X.OddsApiHttpTransport(opener=op))
    assert op.seen == [] and _no_trace(tmp_path)


def test_capture_once_requires_explicit_paths(tmp_path, key, monkeypatch):
    monkeypatch.delenv("NBA_EDGE_ODDS_CAPTURE_DIR", raising=False)
    monkeypatch.delenv("NBA_EDGE_ODDS_QUOTA_LEDGER", raising=False)
    op = FakeOpener(FakeResponse(body=_valid_body()))
    with pytest.raises(C.CaptureError, match="no default location"):
        C.capture_once(BOOKS, approve=True, transport=X.OddsApiHttpTransport(opener=op), clock=lambda: T_RET)
    assert op.seen == []


@pytest.mark.parametrize("books,match", [("", "1-10 distinct"), (",".join(f"b{i}" for i in range(11)), "1-10"),
                                         ("pinnacle,pinnacle", "distinct"), ("Pinnacle", "lowercase"),
                                         ("marathonbet", "not on the allowlist"),
                                         ("pinnacle,unibet_fr", "not on the allowlist")])
def test_capture_once_rejects_invalid_bookmaker_selections(tmp_path, key, books, match):
    op = FakeOpener(FakeResponse())
    with pytest.raises(C.CaptureError, match=match):
        _once(tmp_path, X.OddsApiHttpTransport(opener=op), books=books)
    assert op.seen == [] and _no_trace(tmp_path)


@pytest.mark.parametrize("hours", [0, 0.5, 73, "abc", None])
def test_capture_once_rejects_invalid_windows(tmp_path, key, hours):
    op = FakeOpener(FakeResponse())
    with pytest.raises(C.CaptureError, match="window hours"):
        _once(tmp_path, X.OddsApiHttpTransport(opener=op), window_hours=hours)
    assert op.seen == []


@pytest.mark.parametrize("start,end,match", [
    ("2031-03-01 00:00:00", None, "YYYY-MM-DDTHH:MM:SSZ"), ("2031-03-01T00:00:00+00:00", None, "YYYY-MM-DDTHH:MM:SSZ"),
    ("2031-03-01T05:00:00Z", "2031-03-01T04:00:00Z", "before"), ("2031-03-01T00:00:00Z", "2031-03-05T00:00:00Z",
                                                                 "longer than 72 h"),
    ("2031-02-30T00:00:00Z", None, "not a valid time")])
def test_commencement_window_rules(start, end, match):
    req = {**PARAMS, "commenceTimeFrom": start, **({"commenceTimeTo": end} if end else {})}
    assert any(match in p for p in C._request_problems(req)), C._request_problems(req)


def test_non_totals_requests_are_rejected(tmp_path, key):
    op = FakeOpener(FakeResponse())
    for bad in ({**PARAMS, "markets": "h2h"}, {**PARAMS, "markets": "totals,spreads"}, {**PARAMS, "oddsFormat": "american"}):
        with pytest.raises(C.CaptureError):
            C.capture(X.OddsApiHttpTransport(opener=op), bad, ledger=Q.Ledger(tmp_path / "q.json"),
                      budget=Q.Budget(1, 0), directory=tmp_path / "caps")
    assert op.seen == [] and _no_trace(tmp_path)
    with pytest.raises(SystemExit):                                  # the command offers no market option at all
        cli.main(["odds-api-capture-once", "--bookmakers", "pinnacle", "--markets", "h2h"])


def test_quota_ceiling_and_reserve_are_enforced_before_the_request(tmp_path, key):
    op = FakeOpener(FakeResponse(body=_valid_body()))
    led = Q.Ledger(tmp_path / "q.json")
    led.reserve({"credits": 1}, Q.Budget(1, 0), now=T_RET)           # today's single credit already used
    with pytest.raises(Q.QuotaRefused, match="daily credit ceiling"):
        _once(tmp_path, X.OddsApiHttpTransport(opener=op))
    led2 = Q.Ledger(tmp_path / "q2.json")
    rid = led2.reserve({"credits": 1}, Q.Budget(100, 0), now=T_RET - timedelta(days=1))
    led2.settle(rid, {"x-requests-remaining": "50", "x-requests-last": "1"}, now=T_RET - timedelta(days=1))
    with pytest.raises(Q.QuotaRefused, match="reserve 50"):
        C.capture_once(BOOKS, approve=True, capture_directory=tmp_path / "caps", ledger_file=tmp_path / "q2.json",
                       transport=X.OddsApiHttpTransport(opener=op), clock=lambda: T_RET, budget=Q.Budget(5, 50))
    assert op.seen == [] and not (tmp_path / "caps").exists()


def test_one_approved_capture_end_to_end_with_a_mocked_response(tmp_path, key, cdb):  # noqa: F811
    op = FakeOpener(FakeResponse(body=_valid_body()))
    t = X.OddsApiHttpTransport(opener=op)
    r = _once(tmp_path, t)
    assert len(op.seen) == 1 and t.calls == 1 and r["http_status"] == 200
    meta = json.loads(r["meta_path"].read_text())
    assert meta["request"]["commenceTimeFrom"] == "2031-02-28T23:40:00Z"
    assert meta["request"]["commenceTimeTo"] == "2031-03-02T11:40:00Z" and meta["request"]["markets"] == "totals"
    assert meta["quota_headers"] == QUOTA and meta["transport"] == "the_odds_api_https"
    assert r["settle"]["credits"] == 1 and r["settle"]["basis"] == "header" and r["settle"]["remaining"] == 499
    rep = C.validate_capture(r["meta_path"], cdb, now=T_RET + timedelta(minutes=5))
    assert rep["eligible"] and rep["summary"]["accepted_pairs"] == 6
    with pytest.raises(Q.QuotaRefused):                              # a second request the same day is refused
        _once(tmp_path, t)
    assert len(op.seen) == 1
    for p in tmp_path.rglob("*"):
        if p.is_file():
            assert KEY not in p.read_text(encoding="utf-8", errors="replace") and KEY not in p.name


def test_key_never_leaks_when_the_request_fails(tmp_path, key, capsys):
    op = FakeOpener(OSError(f"connect failed https://api.the-odds-api.com/?apiKey={KEY} x-api-key: {KEY}"))
    with pytest.raises(C.CaptureError) as exc:
        _once(tmp_path, X.OddsApiHttpTransport(opener=op))
    assert str(exc.value) == "request failed (transport_error:connection_error); nothing archived"
    assert exc.value.__cause__ is None and len(op.seen) == 1
    ledger_text = (tmp_path / "q.json").read_text()
    assert KEY not in ledger_text and "transport_error:connection_error" in ledger_text
    assert not (tmp_path / "caps").exists()


def test_response_echoing_the_key_is_refused_and_not_archived(tmp_path, key):
    op = FakeOpener(FakeResponse(body=f'[{{"echo": "{KEY}"}}]'.encode()))
    with pytest.raises(C.CaptureError, match="contains the configured credential"):
        _once(tmp_path, X.OddsApiHttpTransport(opener=op))
    assert not (tmp_path / "caps").exists()
    led = json.loads((tmp_path / "q.json").read_text())
    assert [e.get("error") for e in led["entries"] if e["kind"] == "settle"] == ["credential_in_response"]
    assert KEY not in json.dumps(led)


def test_ledger_never_stores_free_text_errors(tmp_path):
    led = Q.Ledger(tmp_path / "q.json")
    for text in (f"boom {KEY}", "has spaces", "x" * 200, "transport_error:connection error"):
        rid = led.reserve({"credits": 0}, Q.Budget(5, 0), now=T_RET)
        assert led.settle(rid, {}, now=T_RET, error=text)["error"] == "unclassified_error"
    rid = led.reserve({"credits": 0}, Q.Budget(5, 0), now=T_RET)
    assert led.settle(rid, {}, now=T_RET, error="transport_error:timeout")["error"] == "transport_error:timeout"
    assert KEY not in led.path.read_text()


def test_write_capture_fails_closed_on_a_credential(tmp_path, key):
    t = X.OddsApiHttpTransport()
    with pytest.raises(C.CaptureError, match="nothing written"):
        C.write_capture(b"[]", T_RET, {**PARAMS, "note": KEY}, 200, {}, tmp_path / "caps",
                        secret_check=t.contains_secret)
    assert not list((tmp_path / "caps").glob("*"))


# ---------------------------------------------------------------- the CLI command

def test_cli_is_inert_without_the_approval_flag(tmp_path, key, capsys, monkeypatch):
    called = []
    monkeypatch.setattr(X, "_default_opener", lambda: called.append(1) or FakeOpener(FakeResponse()))
    rc = cli.main(["odds-api-capture-once", "--bookmakers", "pinnacle", "--capture-dir", str(tmp_path / "caps"),
                   "--ledger", str(tmp_path / "q.json")])
    assert rc == 3 and "--approve-one-request" in capsys.readouterr().out
    assert called == [] and _no_trace(tmp_path)


def test_cli_refuses_when_the_key_is_missing(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(X.KEY_ENV, raising=False)
    called = []
    monkeypatch.setattr(X, "_default_opener", lambda: called.append(1) or FakeOpener(FakeResponse()))
    rc = cli.main(["odds-api-capture-once", "--bookmakers", "pinnacle", "--approve-one-request",
                   "--capture-dir", str(tmp_path / "caps"), "--ledger", str(tmp_path / "q.json")])
    assert rc == 3 and "is not set" in capsys.readouterr().out and called == [] and _no_trace(tmp_path)


def test_cli_one_request_with_mocked_transport_and_no_leak(tmp_path, key, capsys, monkeypatch):
    op = FakeOpener(FakeResponse(body=_valid_body()))
    monkeypatch.setattr(X, "_default_opener", lambda: op)
    monkeypatch.setenv("NBA_EDGE_ODDS_API_DAILY_CREDIT_CEILING", "1")
    args = ["odds-api-capture-once", "--bookmakers", "pinnacle,betway", "--approve-one-request",
            "--capture-dir", str(tmp_path / "caps"), "--ledger", str(tmp_path / "q.json")]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "HTTP 200" in out and "no further request will be made" in out and KEY not in out
    assert cli.main(args) == 3                                       # second run: refused by the daily ceiling
    out2 = capsys.readouterr().out
    assert "refused by quota guard" in out2 and KEY not in out2 and len(op.seen) == 1


def test_cli_failure_output_never_contains_the_key(tmp_path, key, capsys, monkeypatch):
    monkeypatch.setattr(X, "_default_opener", lambda: FakeOpener(RuntimeError(f"secret {KEY}")))
    rc = cli.main(["odds-api-capture-once", "--bookmakers", "pinnacle", "--approve-one-request",
                   "--capture-dir", str(tmp_path / "caps"), "--ledger", str(tmp_path / "q.json")])
    out = capsys.readouterr()
    assert rc == 3 and "transport_error:unexpected_error" in out.out
    assert KEY not in out.out and KEY not in out.err and KEY not in (tmp_path / "q.json").read_text()
