"""Answers of the provider that are nested too deeply, too long, or broken inside (nba_edge/booking/answers.py, client.py): every one is
refused in words, none is a program error, none sends a paid request, and a paid request that was answered like that stays blocked until it
is looked up. The answers come in the bytes in which they would arrive, for the reader of every real one. No test uses the network.
"""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
import requests

from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import workflow as W
from tests.test_booking_codes import BOOK, EPL, NBA, NOW, Answer, _pool, _review, _yes, desk, new_desk, new_ledger, provider  # noqa: F401
from tests.test_booking_page import _button, _long_ago, _open, _started_anew, _text, _tick, fixtures  # noqa: F401

SHAPES = {"lists": ("[", "", "]"), "objects": ('{"a":', "1", "}"), "both in turn": ('[{"a":', "1", "}]"),
          "lists with neighbours": ('[1,"x",', "2", ",null]")}
# one level more than the app reads; what Python 3.13 still reads and writes; what Python 3.15 reads and can't write; what neither can read
DEPTHS = [50, 500, 9_000, 50_000, 100_000]

CALLS = {"/bookmakers": lambda c: c.bookmakers(), "/events/search": lambda c: c.search(BOOK, "football", []),
         "/resolve": lambda c: c.resolve(BOOK, []), "/book": lambda c: c.book(BOOK, "plan_1", "a key of the request"),
         "/operations": lambda c: c.operations("a key of the request"), "/operations/op_1": lambda c: c.operation("op_1"),
         "/usage": lambda c: c.usage()}
UNREAD = {"/usage": ("account", "keys", "recent_charges")}      # whose account it is: the client keeps these fields to itself
SAFE = "req_5d79b84082cb485f"                                 # as the provider writes them


def _deep(n: int, shape: str = "lists") -> str:
    """So many levels of lists or objects, one in the other."""
    start, middle, end = SHAPES[shape]
    n //= start.count("[") + start.count("{")
    return start * n + middle + end * n


def _wire(text: str, status: int = 200) -> requests.Response:
    answer = requests.Response()
    answer.status_code, answer._content = status, text.encode()
    return answer


def _with(data: dict, extra: str, name: str = "extra") -> str:
    """The text of an answer with one more field, or with another text in place of this one."""
    return json.dumps({k: v for k, v in data.items() if k != name})[:-1] + f', "{name}": {extra}}}'


def _documented(p) -> dict[str, dict]:
    """An ordinary answer to every call, with all the fields that the provider's documentation shows. None has a part of the key: how the
    owner's keys begin, as ``/usage`` may tell it, is in test_booking_usage.py."""
    found = p.search({"queries": [{"q": "Arsenal vs Everton"}, {"q": "Bodø/Glimt vs 1. FC Köln"}]})
    events = [x["events"][0] for x in found["results"]]
    chosen = [{"event_id": e["event_id"], "home_team": e["home"], "away_team": e["away"], "league": e["league"], "kickoff": e["kickoff"],
               "key": "football:full:goals:total:any", "outcome": "over", "line": "2.5"} for e in events]
    row = {"operation_id": "op_9f3c1d2a", "request_id": "req_01ab23cd45ef6789", "batch_id": "b_8f3c1d", "action": "book",
           "status": "succeeded", "source": None, "target": {"key": BOOK, "name": "1xBet Ghana"}, "destination_code": "3V9T6KW",
           "credits": 2, "odds": 1.25, "charge_state": "settled", "retry_of": None, "created_at": "2026-12-18T10:15:00Z", "tags": [],
           "extra": {}, "final": True}
    return {"/bookmakers": p.bookmakers(None), "/events/search": found, "/resolve": p.resolve({"bookmaker": BOOK, "picks": chosen}),
            "/book": {"request_id": SAFE, **p.book({"bookmaker": BOOK})}, "/operations": {"items": [row], "total": 1},
            "/operations/op_1": row, "/usage": p.usage(None, keys=[{"id": "key_7", "name": "Key of the app", "current": True}])}


def _handed_on(path: str, sent: dict) -> dict:
    """What the client gives to the rest of the app of this answer: all of it, but for ``UNREAD``."""
    return {name: x for name, x in sent.items() if name not in UNREAD.get(path, ())}


def _error(call) -> C.ApiError:
    with pytest.raises(C.ApiError) as e:
        call(new_desk().client)
    assert e.value.__cause__ is None
    return e.value


# ---------------------------------------------------------------- every call
@pytest.mark.parametrize("depth", DEPTHS)
@pytest.mark.parametrize("shape", SHAPES)
def test_an_answer_that_is_nested_too_deeply_is_refused_in_words(provider, shape, depth):  # noqa: F811
    """Beside all the fields that the app needs, or in the place of one of them."""
    for path, sent in _documented(provider).items():
        for name in ("extra", *list(sent)[:2]):
            text = _with(sent, _deep(depth, shape), name)
            provider.answers = {path: _wire(text)}
            e = _error(CALLS[path])
            if path == "/book":
                assert type(e) is C.OutcomeUnknown and e.status == 200 and "nested too deeply" in str(e) and "may or may not" in str(e)
                continue
            assert "Manage Bet Codes did not answer in the agreed format" in str(e) and "nested too deeply" in str(e)
            assert (e.code, e.details.status) == ("bad_response", 200) and e.next_step
            assert e.details.rows()[2:] == (("Answer", "not read"), ("Note", "nested too deeply, over 50 levels"))


@pytest.mark.parametrize("depth", DEPTHS)
def test_an_error_that_is_nested_too_deeply_is_still_an_error(provider, depth):  # noqa: F811
    error = {"code": "invalid_request", "message": "x", "request_id": "req_1", "details": {}}
    for status in (400, 409, 422, 429, 500, 502):
        for text in (_with({"error": error}, _deep(depth)), f'{{"error": {_with(error, _deep(depth), "details")}}}', _deep(depth + 1)):
            for path, call in CALLS.items():
                provider.answers = {path: _wire(text, status)}
                e = _error(call)
                assert e.status == status
                if path == "/book":                           # which refusal it is can't be read, so it proves nothing
                    assert type(e) is C.OutcomeUnknown and "nested too deeply" in str(e)
                else:
                    assert f"HTTP {status}" in str(e) and "nested too deeply" in dict(e.details.rows())["Note"]


@pytest.mark.parametrize("shape", SHAPES)
def test_an_answer_with_a_usual_depth_comes_through(provider, shape):  # noqa: F811
    """The deepest one that is known has eleven levels."""
    for path, sent in _documented(provider).items():
        for depth in (0, 1, 2, 10, 49):                       # and the answer itself is a level
            text = _with(sent, _deep(depth, shape) or "[]")
            provider.answers = {path: _wire(text)}
            assert CALLS[path](new_desk().client) == _handed_on(path, json.loads(text))
        for wide in ("[" + ",".join(["[]"] * 100_000) + "]", json.dumps([{"a": [i, {}]} for i in range(20_000)])):
            provider.answers = {path: _wire(_with(sent, wide))}
            assert CALLS[path](new_desk().client)["extra"] == json.loads(wide)


BROKEN = {"never closed": "[" * 60, "never closed, very deep": "[" * 200_000, "closed the wrong way": "[" * 60 + "}" * 60,
          "crossed": '{"a":[' * 60 + "}]" * 60, "closed too often": "[]]", "a word inside": "[" * 30 + "x" + "]" * 30,
          "half of a text": '[["abc', "half of a number": "[[1.", "a comma too many": "[[1,],]", "no name": "{{}}",
          "half of a word": "[[tru", "a name without a value": '{"a"}', "two values": "[1 2]", "a text with a line break": '["a\nb"]'}


@pytest.mark.parametrize("broken", BROKEN.values(), ids=BROKEN)
def test_broken_nested_data_is_refused_in_words(provider, broken):  # noqa: F811
    for path, sent in _documented(provider).items():
        for text in (_with(sent, broken), broken):
            for status in (200, 500):
                provider.answers = {path: _wire(text, status)}
                e = _error(CALLS[path])
                assert ("agreed format" if status == 200 else "HTTP 500") in str(e) or path == "/book" and type(e) is C.OutcomeUnknown


def test_an_answer_that_is_far_too_long_is_not_read(provider):  # noqa: F811
    """The longest one that is known has 213,000 bytes."""
    for path, sent in _documented(provider).items():
        for text in (_with(sent, f'"{"x" * 2_100_000}"'), _with(sent, "[" + "[]," * 700_000 + "[]]")):
            provider.answers = {path: _wire(text)}
            e = _error(CALLS[path])
            assert "too long" in str(e) and (type(e) is C.OutcomeUnknown) == (path == "/book")
        provider.answers = {path: _wire(_with(sent, f'"{"x" * 900_000}"'))}
        assert CALLS[path](new_desk().client)["extra"] == "x" * 900_000


# ---------------------------------------------------------------- the steps of a booking
MIXED = {
    "a result": lambda d: d["results"].insert(0, [[[[]]]]),
    "the events of another result": lambda d: d["results"].append({"events": [[[]], [{}]]}),
    "a field that isn't needed": lambda d: d.update(meta=[[[{"a": [[]]}]]]),
    "another event": lambda d: d["results"][0]["events"].append([[]]),
    "the fields of another event": lambda d: d["results"][0]["events"].append({"home": [[{}]], "away": {"a": []}, "league": [[]],
                                                                               "kickoff": [[]]})}


@pytest.mark.parametrize("change", MIXED.values(), ids=MIXED)
def test_malformed_nested_fields_beside_valid_ones_spoil_nothing(desk, provider, change):  # noqa: F811
    """As long as they aren't deep: the picks with a valid answer of their own are found."""
    def answer(body):
        change(data := provider.search(body))
        return _wire(json.dumps(data))
    provider.answers["/events/search"] = answer
    assert _review(desk).lines[0].home == "Arsenal"


SPOTS = {"event": [[[]]], "market": [[1]], "outcome": [["over"]], "status": [["resolved"]], "confidence": {"a": ["exact"]},
         "bookable": [[True]], "index": [[0]]}


@pytest.mark.parametrize("name", SPOTS)
def test_a_malformed_nested_field_that_is_needed_is_refused(desk, provider, name):  # noqa: F811
    def answer(body):
        data = provider.resolve(body)
        data["picks"][0][name] = SPOTS[name]
        return _wire(json.dumps(data))
    provider.answers["/resolve"] = answer
    try:
        done = desk.prepare([EPL["key"], NBA["key"]], _pool(EPL, NBA), BOOK)
        assert done.review is None and [p.key for p in done.problems] == [EPL["key"]]
    except C.ApiError as e:
        assert name == "index" and "not clear which answer belongs to which pick" in str(e)
    assert "/book" not in provider.paths() and new_ledger().records() == []


@pytest.mark.parametrize("depth", DEPTHS)
def test_a_deep_answer_at_the_last_look_pays_nothing(desk, provider, depth):  # noqa: F811
    review = _review(desk)
    provider.answers["/resolve"] = lambda body: _wire(_with(provider.resolve(body), _deep(depth)))
    with pytest.raises(W.ReviewOutdated, match="nested too deeply") as e:
        desk.generate(review, _yes(review), review.fingerprint)
    assert e.value.details.stage == "Resolve" and "No code was requested." in str(e.value)
    assert "/book" not in provider.paths() and new_ledger().records() == []


@pytest.mark.parametrize("depth", DEPTHS)
@pytest.mark.parametrize("status", [200, 201, 302, 400, 409, 422, 500, 504])
def test_a_deep_answer_to_a_paid_request_is_an_unknown_outcome(desk, provider, status, depth):  # noqa: F811
    """Whatever it seems to say, and also if it says that nothing was made: the picks stay blocked, and the free look-up settles it."""
    sent = {**provider.book({"bookmaker": BOOK}), "request_id": "req_1"} if status < 300 else {"error": {"code": "games_not_bookable"}}
    review = _review(desk)
    provider.answers["/book"] = _wire(_with(sent, _deep(depth)), status)
    lost = desk.generate(review, _yes(review), review.fingerprint)
    assert (lost.status, lost.code) == (L.UNKNOWN, "") and "nested too deeply" in lost.message and "may or may not" in lost.message
    provider.answers.clear()
    for known in (0, 1):
        again = _review(later := new_desk(now=NOW + timedelta(minutes=5)))
        with pytest.raises(L.UnresolvedRequest):
            later.generate(again, _yes(again, after_attempt=known, another=True), again.fingerprint)
    later = new_desk(now=NOW + timedelta(minutes=30))
    row = {"action": "book", "status": "succeeded", "destination_code": "TEST5", "created_at": lost.at.isoformat()}
    provider.answers["/operations"] = _wire(_with({"items": [row]}, _deep(depth)))
    assert later.look_up(lost)[0].status == L.UNKNOWN and new_ledger().records() == [lost]
    provider.answers["/operations"] = Answer(200, {"items": [row]})
    assert later.look_up(lost)[0].code == "TEST5" and provider.paths().count("/book") == 1


# ---------------------------------------------------------------- on the page
@pytest.mark.parametrize("depth", [50_000, 100_000])
@pytest.mark.parametrize(("path", "step"), [("/bookmakers", "Bookmaker lookup"), ("/events/search", "Event search"),
                                            ("/resolve", "Resolve")])
def test_a_deep_answer_is_no_program_error_on_the_page(monkeypatch, fixtures, path, step, depth):  # noqa: F811
    normal = {"/bookmakers": fixtures.bookmakers, "/events/search": fixtures.search, "/resolve": fixtures.resolve}[path]
    fixtures.answers[path] = lambda body: _wire(_with(normal(body), _deep(depth)))
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    assert not at.exception and _button(at, "bc_generate_") is None
    assert (f"{step} failed: Manage Bet Codes did not answer in the agreed format. Its answer is nested too deeply, so the app did not "
            "read it. No code was requested.") in at.error[0].value
    assert f"Step: {step} · HTTP status: 200 · Answer: not read · Note: nested too deeply, over 50 levels" in _text(at)
    fixtures.answers.clear()                                  # the picks are kept, and the next normal check passes
    at.button(key="bc_check").click().run()
    assert not at.exception and not at.error and _button(at, "bc_generate_") is not None and "/book" not in fixtures.paths()


@pytest.mark.parametrize("depth", [50_000, 100_000])
def test_a_deep_answer_to_a_paid_request_blocks_the_picks_on_the_page(monkeypatch, fixtures, depth):  # noqa: F811
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    fixtures.answers["/book"] = lambda body: _wire(_with(fixtures.book(body), _deep(depth)), 201)
    _button(at, "bc_generate_").click().run()
    assert not at.exception and "Outcome unknown" in _text(at) and "nested too deeply" in _text(at) and not at.code
    assert at.button(key="bc_check").disabled and _button(at, "bc_generate_") is None
    sent = _long_ago(monkeypatch, fixtures)
    at = _open(monkeypatch)
    row = {"action": "book", "status": "succeeded", "destination_code": "TEST5", "created_at": sent.isoformat()}
    fixtures.answers["/operations"] = _wire(_with({"items": [row]}, _deep(depth)))
    _button(at, "bc_look_").click().run()
    assert not at.exception and "stay blocked" in _text(at) and "Outcome unknown" in _text(at) and not at.code
    fixtures.answers["/operations"] = Answer(200, {"items": [row]})
    _button(at, "bc_look_").click().run()
    assert [c.value for c in at.code] == ["TEST5"] and fixtures.paths().count("/book") == 1
