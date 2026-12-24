"""The lasting record of paid requests (nba_edge/booking/ledger.py): nothing is paid that isn't written down first, one
request wins, and a request with an unknown outcome blocks its picks for any process until it is settled.

GitHub and the code provider are the stand-ins of test_booking_codes; "a restarted app" is a new desk that shares nothing with
the old one but what the stand-in GitHub holds. Two tests use real processes, one of them killed in the middle of a request:
they talk to the same stand-ins through a server on this machine. Nothing reaches the internet or spends a credit.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import threading
from dataclasses import replace
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

import pytest
import requests

from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import workflow as W
from tests.test_booking_codes import (BOOK, EPL, KEY, LOST, NBA, NOW, OWNER, REPO, ROOT, TOKEN, Answer, GitHub, _pool, _refusal,
                                      _review, _yes, desk, new_desk, new_ledger, provider)  # noqa: F401

LATER = NOW + timedelta(minutes=30)


def _ask(d, after=0, **k) -> L.Record:
    review = _review(d)
    return d.generate(review, _yes(review, after_attempt=after, **k), review.fingerprint)


def _lose(d, provider, problem=None) -> L.Record:  # noqa: F811 - the imported fixture's name
    """A paid request whose answer never came."""
    provider.answers["/book"] = problem or requests.ReadTimeout("x")
    lost = _ask(d)
    provider.answers.clear()
    assert lost.status == L.UNKNOWN
    return lost


def _booked(provider) -> int:  # noqa: F811
    return provider.paths().count("/book")


def _entry(lost, **changes) -> dict:
    """A row of the provider's operation ledger, as its documentation shows one."""
    return {"operation_id": "op_7", "request_id": "req_1", "action": "book", "status": "outcome_unknown",
            "target": {"key": BOOK, "name": "1xBet Ghana"}, "destination_code": None, "credits": 2,
            "created_at": (lost.at + timedelta(seconds=2)).isoformat(), **changes}


# ---------------------------------------------------------------- written down first
def test_the_claim_is_saved_and_read_back_before_the_paid_request(desk, provider):  # noqa: F811
    seen = []

    def book(body):
        [row] = json.loads(provider.github.text)["records"]
        seen.append((row["status"], [m for m, *_ in provider.github.calls][-2:]))
        return Answer(201, provider.book(body))
    provider.answers["/book"] = book
    assert _ask(desk).status == L.CREATED
    assert seen == [("sending", ["PUT", "GET"])]
    assert json.loads(provider.github.text)["records"][0]["status"] == "created"


@pytest.mark.parametrize("how", ["no answer", "refused", "server error", "other version", "public", "gone", "unreadable", "never ends"])
def test_without_a_saved_claim_nothing_is_paid(desk, provider, how):  # noqa: F811
    review, github = _review(desk), provider.github
    if how == "no answer":
        github.answers["PUT"] = [requests.ReadTimeout("x")]
    elif how == "refused":
        github.answers["PUT"] = [Answer(403, {})]
    elif how == "server error":
        github.answers["PUT"] = [Answer(502, {})]
    elif how == "other version":                              # GitHub says yes, but to something else
        github.answers["PUT"] = [Answer(200, {"content": {"sha": "0" * 40}})]
    elif how == "never ends":
        github.answers["PUT"] = [Answer(409, {})] * 50
    elif how == "public":
        github.private = False
    elif how == "gone":
        github.versions.clear()
    else:
        github.versions.append(b'{"version": 1, "records": [{"status": "unk')
    with pytest.raises(L.LedgerUnavailable):
        desk.generate(review, _yes(review), review.fingerprint)
    assert _booked(provider) == 0


def test_a_claim_that_was_saved_although_the_answer_got_lost_is_used_once(desk, provider):  # noqa: F811
    provider.github.answers["PUT"] = [lambda answer: requests.ReadTimeout("x")]
    assert _ask(desk).status == L.CREATED
    assert _booked(provider) == 1 and len(desk.ledger.records()) == 1


def test_a_claim_that_can_not_be_read_back_is_given_back(desk, provider):  # noqa: F811
    review = _review(desk)
    provider.github.answers["GET"] = [None, None, *[Answer(500, {})] * 3]      # two looks before the claim, three after it
    with pytest.raises(L.LedgerUnavailable):
        desk.generate(review, _yes(review), review.fingerprint)
    [left] = desk.ledger.records()
    assert left.status == L.FAILED and _booked(provider) == 0
    assert _ask(new_desk(), after=1).status == L.CREATED


def test_a_process_that_was_held_up_after_its_claim_sends_nothing(desk, provider):  # noqa: F811
    normal = desk.ledger.claim

    def slow(*a, **k):
        record = normal(*a, **k)
        desk.now.now += timedelta(minutes=2)
        return record
    desk.ledger.claim = slow
    assert _ask(desk).status == L.FAILED and _booked(provider) == 0


# ---------------------------------------------------------------- one request wins
def test_the_same_picks_are_one_booking_whatever_the_check(desk, provider):  # noqa: F811
    first = _review(desk)
    provider.odds["ev-Arsenal"] = "1.75"
    other = _review(new_desk(now=NOW + timedelta(hours=1, minutes=-55)), NBA, EPL)        # another order, plan, time and price
    assert first.id != other.id and first.plan_id != other.plan_id and first.fingerprint == other.fingerprint
    assert W.fingerprint(BOOK, [("a", "home")]) != W.fingerprint(BOOK, [("a", "away")]) != W.fingerprint("x", [("a", "away")])


def test_a_second_confirmation_of_the_same_slip_is_refused(desk, provider):  # noqa: F811
    review = _review(desk)
    assert desk.generate(review, _yes(review), review.fingerprint).status == L.CREATED
    for d in (desk, new_desk()):                              # a second tap, a second tab or a restarted app
        fresh = _review(d)
        for r in (review, fresh):
            with pytest.raises(L.AlreadyRequested):
                d.generate(r, _yes(r), r.fingerprint)
            with pytest.raises(L.AlreadyRequested, match="another"):
                d.generate(r, _yes(r, after_attempt=1), r.fingerprint)
    assert _booked(provider) == 1


def test_one_more_code_needs_its_own_yes_and_that_yes_is_good_once(desk, provider):  # noqa: F811
    assert _ask(desk).attempt == 1
    review = _review(desk)
    said = _yes(review, after_attempt=1, another=True)
    assert desk.generate(review, said, review.fingerprint).attempt == 2
    with pytest.raises(L.AlreadyRequested):
        desk.generate(review, said, review.fingerprint)
    assert _booked(provider) == 2
    keys = [h["Idempotency-Key"] for _, p, _, h in provider.calls if p == "/book"]
    assert keys == [f"nba-edge-{review.fingerprint}-1", f"nba-edge-{review.fingerprint}-2"]


def test_of_many_requests_at_the_same_moment_one_is_sent(provider):  # noqa: F811
    """Eight processes, as far as the app can tell: each has its own desk, and all read the record before anyone writes."""
    desks = [new_desk() for _ in range(8)]
    reviews = [_review(d) for d in desks]
    together, came = threading.Barrier(8), []
    normal = provider.github._answer
    local = threading.local()

    def answer(method, is_file, body):
        done = normal(method, is_file, body)
        if method == "GET" and is_file:
            local.reads = getattr(local, "reads", 0) + 1
            if local.reads == 2:                              # the look right before the claim
                together.wait(timeout=20)
        return done
    provider.github._answer = answer

    def go(d, r):
        try:
            came.append(d.generate(r, _yes(r), r.fingerprint).status)
        except (L.AlreadyRequested, L.LedgerUnavailable) as e:
            came.append(type(e).__name__)
    threads = [threading.Thread(target=go, args=x) for x in zip(desks, reviews)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert _booked(provider) == 1 and came.count(L.CREATED) == 1 and len(came) == 8
    assert len(new_ledger().records()) == 1


def test_different_bookings_at_the_same_moment_are_both_kept(provider):  # noqa: F811
    a, b, go, done = new_desk(), new_desk(), threading.Barrier(2), []

    def ask(d, row):
        review = _review(d, row)
        go.wait()
        done.append(d.generate(review, _yes(review), review.fingerprint).status)
    threads = [threading.Thread(target=ask, args=x) for x in ((a, EPL), (b, NBA))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert done == [L.CREATED] * 2 and _booked(provider) == 2
    assert [r.status for r in new_ledger().records()] == [L.CREATED] * 2


# ---------------------------------------------------------------- an unknown outcome outlives the app
def test_an_unknown_outcome_stays_blocked_after_a_restart_and_for_ever(desk, provider):  # noqa: F811
    lost = _lose(desk, provider)
    for wait in (0, 5, 60, 400):                              # a plan of these picks is still possible all that time
        d = new_desk(now=NOW + timedelta(minutes=wait))
        provider.expires = (d.now() + timedelta(minutes=10)).isoformat()
        with pytest.raises(L.UnresolvedRequest):
            _ask(d, after=1, another=True)
    assert _booked(provider) == 1
    assert new_ledger().records() == [lost]
    assert W.shown_status(lost, NOW + timedelta(days=300)) == L.UNKNOWN


@pytest.mark.parametrize("when", ["before the request", "during the request", "before the outcome is saved"])
def test_an_app_that_dies_leaves_a_block(desk, provider, when):  # noqa: F811
    class Died(BaseException):
        pass

    def die(*a, **k):
        raise Died
    if when == "before the request":                          # claimed, and gone before anything was sent
        desk.client.book = die
        desk.ledger.finish = die
    elif when == "during the request":
        provider.answers["/book"] = lambda body: die()
        desk.ledger.finish = die
    else:
        desk.ledger.finish = die
    with pytest.raises(Died):
        _ask(desk)
    [left] = new_ledger().records()
    assert left.status == L.SENDING and W.shown_status(left, NOW) == L.SENDING
    assert W.shown_status(left, NOW + timedelta(minutes=5)) == L.UNKNOWN
    booked = _booked(provider)
    provider.answers.clear()
    for d in (new_desk(), new_desk(now=NOW + timedelta(minutes=5))):
        with pytest.raises(L.UnresolvedRequest):
            _ask(d, after=1)
    assert _booked(provider) == booked


def test_an_interrupted_run_is_recorded_as_unknown(desk, provider):  # noqa: F811
    provider.answers["/book"] = lambda body: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        _ask(desk)
    assert [r.status for r in new_ledger().records()] == [L.UNKNOWN]


def test_an_outcome_that_can_not_be_saved_is_shown_and_still_blocks(desk, provider):  # noqa: F811
    review = _review(desk)
    provider.answers["/book"] = lambda body: provider.github.answers.update(PUT=[Answer(500, {})] * 5) or Answer(201, provider.book(body))
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.code) == (L.CREATED, "TEST5") and "Copy the code now" in done.warnings[-1]
    [left] = new_ledger().records()
    assert left.status == L.SENDING
    with pytest.raises(L.UnresolvedRequest):
        _ask(new_desk(), after=1)
    row = _entry(left, status="succeeded", destination_code="TEST5")      # and the look-up finds the code again
    provider.answers["/operations"] = Answer(200, {"items": [row]})
    assert new_desk(now=LATER).look_up(left)[0].code == "TEST5"


# ---------------------------------------------------------------- real processes
PROCESS = """
import sys
from nba_edge.booking import client as C, ledger as L, workflow as W
from tests.test_booking_codes import EPL, NBA, _review, _yes, new_desk
C.API, L.GITHUB = sys.argv[1] + "/provider", sys.argv[1] + "/github"
desk = new_desk()
review = _review(desk)
try:
    print(desk.generate(review, _yes(review, after_attempt=int(sys.argv[2])), review.fingerprint).status)
except (ValueError, L.LedgerUnavailable) as e:
    print(type(e).__name__)
"""


@pytest.fixture
def server(provider):  # noqa: F811
    """The stand-ins of ``provider`` for other processes on this machine."""
    class Handler(BaseHTTPRequestHandler):
        def _go(self):
            url = urlsplit(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            k = {"json": json.loads(self.rfile.read(size)) if size else None, "headers": dict(self.headers), "timeout": 1,
                 "allow_redirects": False}
            if url.path.startswith("/github"):
                a = provider.github(self.command, L.GITHUB + url.path.removeprefix("/github"), **k)
            else:
                a = provider(self.command, C.API + url.path.removeprefix("/provider"), params=dict(parse_qsl(url.query)), **k)
            data = json.dumps(a._body).encode()
            try:
                self.send_response(a.status_code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:                                   # the process that asked was killed
                pass
        do_GET = do_POST = do_PUT = _go

        def log_message(self, *a):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def _start(server, after=0) -> subprocess.Popen:
    env = {**os.environ, "PYTHONPATH": str(ROOT), "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
    return subprocess.Popen([sys.executable, "-c", PROCESS, server, str(after)], cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def test_a_killed_process_leaves_a_block_for_the_next_one(server, provider):  # noqa: F811
    arrived, hold = threading.Event(), threading.Event()
    provider.answers["/book"] = lambda body: arrived.set() or hold.wait(60) or Answer(201, provider.book(body))
    first = _start(server)
    assert arrived.wait(60), first.communicate(timeout=5)
    first.kill()                                              # as a restart does: no chance to write anything
    first.wait(10)
    hold.set()
    provider.answers.clear()
    [left] = new_ledger().records()
    assert left.status == L.SENDING
    for after in (0, 1):
        out, err = _start(server, after).communicate(timeout=60)
        assert out.strip() == "UnresolvedRequest", err
    assert _booked(provider) == 1


def test_two_processes_at_the_same_moment_send_one_request(server, provider):  # noqa: F811
    together, checks = threading.Barrier(2), []

    def resolve(body):
        if "odds" in body["picks"][0]:                        # the last look of each process, right before its claim
            checks.append(1)
            together.wait(timeout=60)
        return Answer(200, provider.resolve(body))
    provider.answers["/resolve"] = resolve
    said = sorted(p.communicate(timeout=90)[0].strip() for p in [_start(server), _start(server)])
    assert len(checks) == 2 and _booked(provider) == 1
    assert L.CREATED in said and said != [L.CREATED] * 2
    assert len(new_ledger().records()) == 1


# ---------------------------------------------------------------- looking it up
def test_the_look_up_uses_the_requests_number_if_there_is_one(desk, provider):  # noqa: F811
    lost = _lose(desk, provider, _refusal(504, "outcome_unknown", operation_id="op_7"))
    assert lost.operation_id == "op_7"
    d = new_desk(now=LATER)
    provider.calls.clear()
    provider.answers["/operations/op_7"] = [Answer(200, _entry(lost)), Answer(200, _entry(lost, operation_id="op_8", status="failed")),
                                            Answer(200, _entry(lost, action="convert", status="failed")),
                                            Answer(200, _entry(lost, target={"key": "onexbet"}, status="failed")),
                                            Answer(200, _entry(lost, status="pending")), Answer(200, _entry(lost, status="succeeded")),
                                            _refusal(404, "operation_not_found"),
                                            Answer(200, _entry(lost, status="succeeded", destination_code="TEST5"))]
    for _ in range(7):                                        # nothing that isn't clearly this request's end settles it
        assert d.look_up(lost)[0].status == L.UNKNOWN
    found, said = d.look_up(lost)
    assert (found.status, found.code, found.verified, found.credits) == (L.CREATED, "TEST5", None, 2) and found.warnings and said
    assert {(m, p) for m, p, *_ in provider.calls} == {("GET", "/operations/op_7")}
    assert new_ledger().records()[0] == found


def test_without_a_number_it_is_looked_up_by_the_key_of_the_request(desk, provider):  # noqa: F811
    lost = _lose(desk, provider)
    assert lost.operation_id == ""
    provider.answers["/operations"] = Answer(200, {"items": [_entry(lost, status="succeeded", destination_code="TEST5")], "total": 1})
    provider.calls.clear()
    assert new_desk(now=LATER).look_up(lost)[0].code == "TEST5"
    [(method, path, asked, _)] = provider.calls
    assert (method, path) == ("GET", "/operations")
    assert asked == {"idempotency_key": lost.idempotency_key, "action": "book", "limit": 10}


@pytest.mark.parametrize("body", [
    {"items": []}, {"items": [{}, {}]}, {"items": [{}], "more": []}, {"items": ["x"]}, {"total": 0},
    {"items": [{"action": "book", "status": "failed"}]}])
def test_an_answer_that_is_not_clearly_about_this_request_settles_nothing(desk, provider, body):  # noqa: F811
    lost = _lose(desk, provider)
    provider.answers["/operations"] = Answer(200, body)
    record, said = new_desk(now=LATER).look_up(lost)
    assert record.status == L.UNKNOWN and said
    assert new_ledger().records() == [lost]


def test_an_entry_of_another_time_is_another_request(desk, provider):  # noqa: F811
    lost = _lose(desk, provider)
    for minutes in (-60, 60):
        row = _entry(lost, status="failed", created_at=(lost.at + timedelta(minutes=minutes)).isoformat())
        provider.answers["/operations"] = Answer(200, {"items": [row]})
        assert new_desk(now=LATER).look_up(lost)[0].status == L.UNKNOWN


def test_only_the_provider_saying_failed_makes_a_new_request_possible(desk, provider):  # noqa: F811
    lost = _lose(desk, provider)
    provider.answers["/operations"] = Answer(200, {"items": [_entry(lost, status="failed")]})
    assert new_desk(now=LATER).look_up(lost)[0].status == L.FAILED
    provider.answers.clear()
    with pytest.raises(L.AlreadyRequested):                   # an old tick is still not good for it
        _ask(new_desk())
    assert _ask(new_desk(), after=1).status == L.CREATED


@pytest.mark.parametrize("problem", [requests.ReadTimeout("x"), _refusal(500, "internal_error"), _refusal(401, "invalid_key"),
                                     _refusal(429, "rate_limited")])
def test_a_look_up_that_gets_no_answer_changes_nothing_and_ends_no_block(desk, provider, problem):  # noqa: F811
    lost = _lose(desk, provider)
    provider.answers["/operations"] = problem
    d = new_desk(now=LATER)
    for step in (lambda: d.look_up(lost), lambda: d.clear(lost, True)):
        with pytest.raises(C.ApiError):
            step()
    assert new_ledger().records() == [lost]


def test_a_request_that_may_be_on_its_way_is_not_judged_yet(desk, provider):  # noqa: F811
    desk.ledger.claim("b", BOOK, ("x",), "2.0", NOW, 0)
    [sending] = desk.ledger.records()
    provider.calls.clear()
    with pytest.raises(W.TooEarly):
        desk.look_up(sending)
    assert provider.calls == []


# ---------------------------------------------------------------- the owner ends a block
def test_the_owner_can_end_a_block_on_purpose_and_only_then(desk, provider):  # noqa: F811
    lost = _lose(desk, provider)
    provider.answers["/operations"] = Answer(200, {"items": []})
    with pytest.raises(W.TooEarly):
        new_desk(now=NOW + timedelta(minutes=9)).clear(lost, True)
    d = new_desk(now=LATER)
    for unsure in (False, None, 1, "yes"):
        with pytest.raises(W.ConfirmationRequired):
            d.clear(lost, unsure)
    assert new_ledger().records() == [lost]
    done, said = d.clear(lost, True)
    assert done.status == L.CLEARED and "does not prove" in said and _booked(provider) == 1       # it asks for no code itself
    provider.answers.clear()
    with pytest.raises(L.AlreadyRequested):
        _ask(new_desk())                                      # the new request needs a new yes, too
    again = _ask(new_desk(), after=1)
    assert (again.status, again.attempt) == (L.CREATED, 2) and again.idempotency_key != lost.idempotency_key


def test_ending_a_block_asks_the_provider_first(desk, provider):  # noqa: F811
    lost = _lose(desk, provider)
    provider.answers["/operations"] = Answer(200, {"items": [_entry(lost, status="succeeded", destination_code="TEST5")]})
    done, _ = new_desk(now=LATER).clear(lost, True)
    assert (done.status, done.code) == (L.CREATED, "TEST5")


def test_a_code_that_arrives_after_all_is_kept(desk, provider):  # noqa: F811
    lost = _lose(desk, provider)
    desk.ledger.finish(lost, L.CLEARED)
    assert desk.ledger.finish(lost, L.FAILED).status == L.CLEARED
    assert desk.ledger.finish(lost, L.CREATED, code="TEST5").status == L.CREATED
    assert desk.ledger.finish(lost, L.UNKNOWN).status == L.CREATED        # and no later word takes it away


def test_a_lost_record_is_not_replaced_by_itself_and_the_provider_still_knows_the_request(desk, provider):  # noqa: F811
    lost = _lose(desk, provider)
    provider.github.versions.clear()                          # somebody deleted the file
    review = _review(new_desk())
    with pytest.raises(L.LedgerMissing):
        new_desk().generate(review, _yes(review), review.fingerprint)
    new_ledger().create()                                     # only the owner does this, on the page
    provider.answers["/book"] = _refusal(409, "idempotency_conflict")
    second = _ask(new_desk())
    assert second.idempotency_key == lost.idempotency_key and second.status == L.UNKNOWN      # the provider's own lock


# ---------------------------------------------------------------- the file and its settings
def test_the_record_holds_no_key_and_nobodys_name(desk, provider):  # noqa: F811
    for problem in LOST[:8]:
        provider.github.versions[:] = [L._dump([]).encode()]
        _lose(new_desk(), provider, problem)
    everything = b"".join(provider.github.versions).decode() + json.dumps(provider.github.calls)
    for secret in (KEY, TOKEN, OWNER, "plan_", "@"):
        assert secret not in everything
    [row] = json.loads(provider.github.text)["records"]
    assert set(row) == {"booking", "attempt", "bookmaker", "picks", "odds", "at", "nonce", "status", "message", "code", "verified",
                        "total_odds", "credits", "request_id", "operation_id", "warnings"}
    assert row["picks"] == ["Over 2.5 · Arsenal vs Everton", "Boston Celtics to win · Boston Celtics vs New York Knicks"]
    assert {json.dumps(body["message"]) for m, _, body in provider.github.calls if m == "PUT"} == {'"Booking record"'}


def test_a_code_with_the_key_in_it_is_neither_shown_nor_saved(desk, provider):  # noqa: F811
    provider.answers["/book"] = lambda body: Answer(201, provider.book(body, code=KEY))
    assert _ask(desk).status == L.UNKNOWN and KEY not in provider.github.text


GOOD = replace(L.Record("b", 1, BOOK, ("x",), "2.0", NOW, "n"), status=L.UNKNOWN)


@pytest.mark.parametrize("change", [
    {"status": "fine"}, {"status": None}, {"attempt": 0}, {"attempt": "1"}, {"attempt": True}, {"at": "yesterday"},
    {"at": "2030-01-05T12:00:00"}, {"booking": ""}, {"picks": "x"}, {"extra": 1}, {"code": None}, {"verified": "yes"}])
def test_a_record_that_is_not_understood_stops_everything(provider, change):  # noqa: F811
    data = json.loads(L._dump([GOOD]))
    data["records"][0].update(change)
    provider.github.versions.append(json.dumps(data).encode())
    with pytest.raises(L.LedgerUnavailable):
        new_ledger().records()


@pytest.mark.parametrize("text", ["", "[]", "{}", "null", '{"version": 2, "records": []}', '{"version": 1, "records": null}',
                                  '{"version": 1, "records": [1]}'])
def test_a_file_that_is_not_the_record_stops_everything(provider, text):  # noqa: F811
    provider.github.versions.append(text.encode())
    with pytest.raises(L.LedgerUnavailable):
        new_ledger().records()
    twice = json.loads(L._dump([GOOD, GOOD]))
    provider.github.versions.append(json.dumps(twice).encode())
    with pytest.raises(L.LedgerUnavailable):
        new_ledger().records()


@pytest.mark.parametrize("answer", [Answer(500, {}), Answer(403, {}), Answer(301, {}), Answer(200), Answer(200, {"sha": "x"}),
                                    Answer(200, {"encoding": "none", "content": "", "sha": "x"}),
                                    Answer(200, {"encoding": "base64", "content": "e30=", "sha": "x"}), requests.ConnectionError("x")])
def test_a_bad_answer_from_github_is_no_record(provider, answer):  # noqa: F811
    provider.github.answers["GET"] = [answer]
    with pytest.raises(L.LedgerUnavailable) as e:
        new_ledger().records()
    assert TOKEN not in str(e.value) + repr(e.value)


def test_the_record_is_made_once_and_never_over_another(provider):  # noqa: F811
    provider.github.versions.clear()
    with pytest.raises(L.LedgerMissing):
        new_ledger().records()
    new_ledger().create()
    assert new_ledger().records() == []
    new_ledger().claim("b", BOOK, ("x",), "2.0", NOW, 0)
    with pytest.raises(L.LedgerUnavailable, match="already there"):
        new_ledger().create()
    assert len(new_ledger().records()) == 1


def test_making_the_record_first_proves_that_outdated_writers_are_refused(provider):  # noqa: F811
    github = provider.github
    github.versions.clear()
    new_ledger().create()
    assert [v for v in github.versions if b'"wrong"' in v] == [] and len(github.versions) == 2
    asked = [body for m, _, body in github.calls if m == "PUT"]
    assert len(asked) == 5                                    # two that count, three that must be refused
    for broken in range(1, 5):
        github.versions.clear()
        normal, count = github._answer, []

        def careless(method, is_file, body, normal=normal, count=count, broken=broken):
            """A GitHub that lets one outdated writer through."""
            if method == "PUT":
                count.append(1)
                if len(count) - 1 == broken:
                    body = {**body, "sha": L._version(github.versions[-1])}
            return normal(method, is_file, body)
        github._answer = careless
        if broken == 3:                                       # that one is the rightful writer
            new_ledger().create()
        else:
            with pytest.raises(L.LedgerUnavailable, match="would not be safe"):
                new_ledger().create()
            github._answer = normal
            with pytest.raises(L.LedgerUnavailable):          # and nobody can pay with what is left
                new_ledger().records()
        github._answer = normal


def test_missing_shared_or_strange_settings_are_refused():
    good = {L.REPO_SECRET: REPO, L.TOKEN_SECRET: TOKEN}
    assert isinstance(L.from_settings(good.get), L.Ledger)
    for bad, words in (({}, L.REPO_SECRET), ({L.REPO_SECRET: REPO}, L.TOKEN_SECRET), ({**good, L.REPO_SECRET: "no-owner"}, "name/repository"),
                       ({**good, L.REPO_SECRET: "a/b/../../user"}, "name/repository"), ({**good, L.TOKEN_SECRET: "has a space"}, "unreadable"),
                       ({**good, "NBA_EDGE_STORAGE_REPO": REPO.upper()}, "app's own data"),
                       ({**good, "NBA_EDGE_STORAGE_TOKEN": TOKEN}, "app's own data"),
                       ({**good, "NBA_EDGE_STORAGE_WRITE_TOKEN": TOKEN}, "app's own data")):
        with pytest.raises(L.LedgerUnavailable, match=words) as e:
            L.from_settings(bad.get)
        assert TOKEN not in str(e.value)
    file = L.GitHubFile(REPO, TOKEN)
    assert TOKEN not in repr(file)
    with pytest.raises(TypeError):
        pickle.dumps(file)


def test_a_public_or_closed_repository_is_not_used(monkeypatch):
    for answer, words in ((Answer(200, {"private": False}), "not private"), (Answer(200, {}), "not private"),
                          (Answer(404, {}), "can't be opened"), (Answer(401, {}), "expired")):
        monkeypatch.setattr(requests, "get", lambda url, answer=answer, **k: answer)
        monkeypatch.setattr(requests, "put", lambda *a, **k: pytest.fail("nothing may be written"))
        for step in (new_ledger().records, new_ledger().create, lambda: new_ledger().claim("b", BOOK, ("x",), "2", NOW, 0)):
            with pytest.raises(L.LedgerUnavailable, match=words):
                step()


def test_old_settled_records_may_go_but_an_open_one_never():
    old = NOW - timedelta(days=400)
    rows = [replace(GOOD, attempt=i + 1, at=old, status=L.CREATED) for i in range(L.KEEP)]
    keep = [replace(GOOD, booking="open", at=old), replace(GOOD, booking="new", status=L.FAILED), replace(GOOD, booking="s", at=old, status=L.SENDING)]
    assert L._pruned([*rows, *keep], NOW) == keep and L._pruned(rows[:-1], NOW) == rows[:-1]


def test_a_full_record_stays_below_the_size_github_gives_back():
    big = replace(GOOD, picks=("Over 2.5 goals · A Football Club With A Long Name vs Another One Like It",) * 20, message="x" * 200)
    text = L._dump([replace(big, attempt=i + 1) for i in range(L.KEEP)])
    assert len(text.encode()) < 900_000 and len(L._load(text)) == L.KEEP


def test_the_stand_in_refuses_a_stale_writer_as_github_does():
    g = GitHub()
    k = {"headers": {"Authorization": f"Bearer {TOKEN}"}, "timeout": 1, "allow_redirects": False}
    url = f"{L.GITHUB}/repos/{REPO}/contents/{L.FILE}"
    old = g("GET", url, **k).json()["sha"]
    assert g("PUT", url, json={"content": "e30=", "sha": old}, **k).status_code == 200
    assert g("PUT", url, json={"content": "e30=", "sha": old}, **k).status_code == 409
    assert g("PUT", url, json={"content": "e30="}, **k).status_code == 422
    assert len(g.versions) == 2 and _pool(EPL) is not None
