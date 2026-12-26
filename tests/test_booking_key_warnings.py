"""What the owner is told when an answer of the provider had a part of the API key in it (nba_edge/booking/answers.py, client.py,
workflow.py, ledger.py). The text itself is left out: that is tested in test_booking_key_in_answers.py. Here: wherever it was, whatever
became of the request, the booking says so, it is saved like that, and it is still there when the record is opened again, after a restart,
a look-up or the end of a block. An ordinary answer brings no such warning, and none of this changes what a request comes to.

The key is made up, and the provider and GitHub are the stand-ins of test_booking_codes: no test uses the network.
"""

from __future__ import annotations

import base64
import codecs
import json
import re
import unicodedata
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import requests

from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import workflow as W
from tests.test_booking_codes import BOOK, EPL, NBA, NOW, Answer, Clock, Provider, _review, _yes, new_ledger, provider  # noqa: F401
from tests.test_booking_errors import Headed
from tests.test_booking_key_in_answers import (_TRACES, A_PART, FAKE, FORMS, MINE, SECRET, WHOLE, _ask_for_the_code, _book, _changed,
                                               _desk, _fields, _page, _put, _traces, desk)  # noqa: F401
from tests.test_booking_nested_answers import CALLS, SAFE, _deep, _wire
from tests.test_booking_page import _button, _long_ago, _open, _restart, _started_anew, _text, _tick, fixtures  # noqa: F401
from tests.test_booking_search_results import CITY, _check

LATER = NOW + timedelta(minutes=30)
# a code was made, and the app could not compare all of the answer with the picks
COMPARE = ("A text in the provider's answer that looks like the API key was left out, so the app could not compare all of it. "
           "Compare every pick before you use the code.")
# in every other case
LEFT_OUT = "The provider sent text that looks like your API key. The app left it out, so it is neither shown nor saved."
# an earlier version of the app has saved it
IN_THE_FILE = ("This record holds text that looks like your API key, so it is not shown. It is still in booking-ledger.json in your "
               "private repository.")
UNUSED = ("The provider's answer holds text that looks like the API key, so the app did not use it. A code may or may not have been "
          "created, and credits may be held. The app has not tried again.")
NOT_SAVED = "The record could not be saved for certain, so no code was requested."
AFTERWARDS = "This code was found afterwards, so the provider's check of it is not known. Compare every pick before you use it."
FIELDS = {"booking", "attempt", "bookmaker", "picks", "odds", "at", "nonce", "status", "message", "code", "verified", "total_odds",
          "credits", "request_id", "operation_id", "warnings"}
MASKED = f"mbc_test_{SECRET[:4]}...{SECRET[-4:]}"             # as many services write a key that they don't want to show


_RUNS = {letters[i:i + run] for letters, run in ((re.sub(r"[\W_]+", "", form).casefold(), run) for form, run in _TRACES.values())
         for i in range(len(letters) - run + 1)}


def _nothing_of_it(*things) -> bool:
    """Whether _traces() would find nothing in these things. It asks the same so quickly that every place can be tried."""
    text = unicodedata.normalize("NFKC", " ".join(map(str, things)).replace("\u0301", "")).casefold()
    letters = re.sub(r"[\W_]+", "", text)
    return not any(run in letters for run in _RUNS) and "mbc_" not in text.replace("mbc_api_key", "")


def test_the_quick_look_finds_the_same():
    ordinary = "Copy the key into MBC_API_KEY in Streamlit Secrets again. Arsenal vs Everton, 1.90, req_01ab23cd45ef6789"
    assert [name for name, form in FORMS.items() if _nothing_of_it(f"{ordinary} {form} x")] == [] and _nothing_of_it(ordinary, SAFE, [1])


def _said(warnings) -> list[str]:
    return [x for x in warnings if "API key" in x]


def _stays(provider, record, *says) -> None:  # noqa: F811 - the imported fixture's name
    """The record says exactly this about the key, once. It is saved like that, in the usual fields, a restarted app shows all of it again,
    and nothing of the key is anywhere."""
    [row], [again] = json.loads(provider.github.text)["records"], W.saved(_desk(NOW + timedelta(days=3)))
    assert _said(record.warnings) == list(says) and row["warnings"] == list(record.warnings) and set(row) == FIELDS
    assert again == record == new_ledger().records()[0]
    assert _nothing_of_it(record, provider.github.calls, b" ".join(provider.github.versions).decode())


# ---------------------------------------------------------------- the answer to a paid request
PAID = {"request_id": SAFE, **Provider().book({"bookmaker": BOOK}, failures=[{"index": 0, "reason": "x"}], picks=[
    {"index": 0, "event": {"home": "Arsenal", "away": "Everton"}, "legs": [{"odds": "1.90"}]}, {"index": 1}])}
PAID["billing"]["operation_id"] = "op_7"
PLACES = _fields(PAID)


@pytest.mark.parametrize("way", PLACES, ids=lambda way: ".".join(map(str, way)))
def test_a_part_of_the_key_anywhere_beside_a_code_is_told_with_the_code(desk, provider, way):  # noqa: F811
    for text in (A_PART, f"x {A_PART.upper()} y", MASKED, [{"a": [A_PART]}], {A_PART: 1}):
        def answer(body, text=text):
            _put(data := json.loads(json.dumps(PAID)), way, text)
            return Answer(201, data)
        done = _book(desk, provider, answer)
        # without these two nobody can tell what was made; and nothing is compared with the provider's numbers
        paid, number = way not in (("success",), ("code",)), way[-1] in ("request_id", "operation_id") and isinstance(text, str)
        assert (done.status, done.code) == ((L.CREATED, "TEST5") if paid else (L.UNKNOWN, "")), text
        _stays(provider, done, COMPARE if paid and not number else LEFT_OUT)


def test_the_places_are_all_of_them():
    assert len(PLACES) > 30 and {len(way) for way in PLACES} == {1, 2, 3, 4, 5}


def test_a_part_of_the_key_in_the_header_is_told_too(desk, provider):  # noqa: F811
    for status, body, becomes in ((201, PAID, L.CREATED), (400, {"error": {"code": "plan_used"}}, L.FAILED), (400, None, L.FAILED),
                                  (504, {"error": {"code": "outcome_unknown"}}, L.UNKNOWN), (502, None, L.UNKNOWN)):
        for number in (f"req_{A_PART}", FAKE, MASKED):
            done = _book(desk, provider, Headed(status, body, X_Request_ID=number))
            assert done.status == becomes
            _stays(provider, done, LEFT_OUT)


ERRORS = [(400, "invalid_request", L.FAILED), (401, "invalid_key", L.FAILED), (403, "keys_revoked", L.FAILED), (404, "x", L.FAILED),
          (409, "plan_used", L.FAILED), (422, "odds_changed", L.FAILED), (429, "rate_limited", L.FAILED),
          (400, "outcome_unknown", L.UNKNOWN), (409, "idempotency_conflict", L.UNKNOWN), (408, "", L.UNKNOWN), (302, "", L.UNKNOWN),
          (500, "internal_error", L.UNKNOWN), (504, "outcome_unknown", L.UNKNOWN)]


@pytest.mark.parametrize(("status", "code", "becomes"), ERRORS, ids=[f"{status} {code}" for status, code, _ in ERRORS])
def test_a_part_of_the_key_in_an_error_is_told_with_the_request(desk, provider, status, code, becomes):  # noqa: F811
    sent = {"error": {"code": code, "message": "x", "request_id": SAFE, "details": {"operation_id": "op_7", "picks": [{"index": 0}]}}}
    clean = _book(desk, provider, Answer(status, sent))
    assert clean.status == becomes and _said(clean.warnings) == []
    for way in _fields(sent):
        if way == ("error", "code"):                          # another code is another error
            continue
        for text in (A_PART, FAKE, MASKED, [{"a": A_PART}]):
            _put(data := json.loads(json.dumps(sent)), way, text)
            done = _book(desk, provider, Answer(status, data))
            said = clean.message.replace("(x)", "(HTTP 404)")     # only a code that the documentation has is told beside a part of the key
            assert (done.status, done.message, done.request_id, done.operation_id) == (becomes, said, "", ""), (way, text)
            _stays(provider, done, LEFT_OUT)
    provider.answers, review = {}, _review(desk)
    if becomes == L.UNKNOWN:                                  # the warning is no way around the block
        with pytest.raises(L.UnresolvedRequest):
            desk.generate(review, _yes(review), review.fingerprint)
    assert "/book" not in provider.paths()


@pytest.mark.parametrize("form", WHOLE.values(), ids=WHOLE)
def test_an_answer_with_all_of_the_key_is_not_used_and_says_why(desk, provider, form):  # noqa: F811
    for beside in ({"sent": {"X-API-Key": form}}, {"picks": [{"key": form}, {}]}, {"code": form}):
        done = _book(desk, provider, Answer(201, {**PAID, **beside}))
        assert (done.status, done.message, done.code, done.request_id) == (L.UNKNOWN, UNUSED, "", "")
        _stays(provider, done, LEFT_OUT)
    provider.answers, review = {}, _review(desk)
    with pytest.raises(L.UnresolvedRequest):
        desk.generate(review, _yes(review), review.fingerprint)


ERROR_PAGE = "<html><h1>Something went wrong</h1><pre>X-API-Key: {}\nHost: api</pre></html>"


@pytest.mark.parametrize(("status", "becomes"), [(200, L.UNKNOWN), (400, L.FAILED), (404, L.FAILED), (502, L.UNKNOWN)])
def test_an_answer_that_is_not_read_is_looked_through_as_well(desk, provider, status, becomes):  # noqa: F811
    """An error page, or an answer that is too long or too deep. Nothing of it is used, but the owner should know what is in it."""
    for text, says in (*((ERROR_PAGE.format(form), [LEFT_OUT]) for form in (FAKE, A_PART, MASKED)),
                       *((ERROR_PAGE.format(form), []) for form in ("(hidden)", "mbc_live_your_key")), ("", [])):
        done = _book(desk, provider, _wire(text, status))
        assert done.status == becomes
        _stays(provider, done, *says)
    for text in (f'{{"a": {_deep(500)}, "b": "%s"}}', f'{{"a": "{"x" * 1_900_000}", "b": "%s", "c": "{"x" * 100_000}"}}'):
        for form, says in ((FAKE, [LEFT_OUT]), (A_PART, [LEFT_OUT]), ("x", [])):
            done = _book(desk, provider, _wire(text % form, status))
            assert done.status == L.UNKNOWN and "so the app did not read it" in done.message
            _stays(provider, done, *says)


def test_an_answer_that_is_no_text_is_looked_through_as_well(desk, provider):  # noqa: F811
    for wrap in (lambda x: b"\xff\xfe\x00" + x.encode() + b"\x80", lambda x: x.encode("utf-16"), lambda x: b'"' + x.encode() + b"\xe9"):
        for form, says in ((A_PART, [LEFT_OUT]), ("x", [])):
            answer = _wire("", 502)
            answer._content = wrap(form)
            done = _book(desk, provider, answer)
            assert done.status == L.UNKNOWN
            _stays(provider, done, *says)


# ---------------------------------------------------------------- a key that is only hinted at
@pytest.mark.parametrize("form", [MASKED, f"mbc_test_{SECRET[:4]}", f"mbc_test_{SECRET[:4]}****************", f"mbc_test_...{SECRET[-4:]}",
                                  f"mbc_...{SECRET[-4:]}", f"MBC_TEST_{SECRET[:5].upper()}", f"mbc_test_xxxxxxxx{SECRET[-4:].lower()}",
                                  f"mbc%5Ftest%5F{SECRET[:4]}", f"a key mbc_test_*** that ends with {SECRET[-4:]}",
                                  f"mbc_test_\n{SECRET[:4]}", f"{'mbc_live_your_key ':-<95}{MASKED}",
                                  f"{'mbc_live_your_key ':-<95}mbc_test_{SECRET[:4]}",
                                  f"{SECRET[:4]}...{SECRET[-4:]}", f"{SECRET[:4]}********", f"****{SECRET[-4:]}",
                                  f"** {SECRET[-4:].upper()}", f"\u2026{SECRET[-4:]}", f"{SECRET[:4].lower()}\u2026",
                                  f"\u2022\u2022 {SECRET[-4:]}", f"XXXXXXXX{SECRET[-4:]}", f"ends in *****{SECRET[-4:]}.",
                                  f"%2A%2A%2A{SECRET[-4:]}", f"{SECRET[:4]} [...]", f"___{SECRET[-4:]}", f"xxxx-xxxx-{SECRET[-4:]}"])
def test_a_masked_key_is_a_part_of_it(desk, provider, form):  # noqa: F811
    """Four signs are few, but beside the beginning of a key, or beside dots or stars, they are no coincidence."""
    error = {"code": "invalid_key", "message": f"Unknown key: {form}", "request_id": SAFE}
    for path, call in CALLS.items():
        provider.answers = {path: Answer(401, {"error": error})}
        with pytest.raises(C.ApiError) as e:
            call(C.ManageBetCodes(FAKE))
        assert (e.value.code, e.value.request_id, e.value.details.withheld) == ("invalid_key", "", True), path
        assert path == "/book" or dict(e.value.details.rows())["Left out"] == "text that looks like the API key"
    provider.calls.clear()
    _stays(provider, _book(desk, provider, Answer(401, {"error": error})), LEFT_OUT)


@pytest.mark.parametrize("form", ["mbc_live_...", "mbc_live_your_key", "mbc_test_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "mbc_resolve_picks",
                                  "MBC_API_KEY", "mbc_live_1234", "mbc_", f"mbc_test_{SECRET[:3]}...",       # three signs are too few
                                  "wait...", "****", "ab12...wxyz", f"***{SECRET[-3:]}", f"{SECRET[:4]} Arsenal...", f"{SECRET[:4]}.."])
def test_an_example_of_a_key_is_none(desk, provider, form):  # noqa: F811
    """The provider's documentation has such texts. They say nothing about the owner's key, so the number of the request stays."""
    error = {"code": "invalid_key", "message": f"Send your key as X-API-Key: {form}", "request_id": SAFE}
    for path, call in CALLS.items():
        provider.answers = {path: Answer(401, {"error": error})}
        with pytest.raises(C.ApiError) as e:
            call(C.ManageBetCodes(FAKE))
        assert (e.value.request_id, e.value.details.withheld) == (SAFE, False), path
    provider.calls.clear()
    done = _book(desk, provider, Answer(401, {"error": error}))
    assert done.request_id == SAFE
    _stays(provider, done)
    done = _book(desk, provider, Answer(200, {"error": error}))      # an error that calls itself a success: nobody knows what became of it
    assert (done.status, done.message) == (L.UNKNOWN, C.UNKNOWN)
    _stays(provider, done)


def test_an_example_in_the_place_of_the_code_is_no_code(desk, provider):  # noqa: F811
    """It says nothing about the owner's key, but the code that may have been there is lost with it."""
    done = _book(desk, provider, Answer(201, {**PAID, "code": "mbc_live_..."}))
    assert (done.status, done.message, done.request_id) == (L.UNKNOWN, UNUSED, SAFE)
    _stays(provider, done, LEFT_OUT)


def test_where_a_number_should_be_it_is_no_example(desk, provider):  # noqa: F811
    for number in ("mbc_live_...", "req_mbc_live_", "MBC_x7"):
        done = _book(desk, provider, Answer(201, {**PAID, "request_id": number}))
        assert (done.status, done.request_id) == (L.CREATED, "")
        _stays(provider, done, LEFT_OUT)


@pytest.mark.parametrize(("path", "pick"), [("/events/search", ("results", 0, "events", 0)), ("/resolve", ("picks", 0))])
def test_a_masked_key_in_the_answer_for_a_pick_refuses_it_like_any_other_part(desk, provider, path, pick):  # noqa: F811
    """The text could have said that it is another match. Beside the picks it stops nothing, and dots or stars alone never do."""
    normal = {"/events/search": provider.search, "/resolve": provider.resolve}[path]
    for form, counts in ((A_PART, True), (MASKED, True), (f"{SECRET[:4]}...{SECRET[-4:]}", True), (f"****{SECRET[-4:]}", True),
                         ("****", False), ("wait...", False)):
        for way in (pick, ()):
            def answer(body, form=form, way=way):
                _put(data := json.loads(json.dumps(normal(body))), (*way, "note"), form)
                return Answer(200, data)
            provider.answers = {path: answer}
            said, facts = _ends(desk, EPL)
            assert (said == "all of them passed") == (not counts or not way) and ("Left out" in facts) == counts, (form, way)
            assert not counts or not way or said.startswith("The provider's answer for this pick has text that looks like the API key")


# what an answer can make of a text, a part of the key among other signs for example
MADE = {"as it is": str, "backwards": lambda x: x[::-1], "rot13": lambda x: codecs.encode(x, "rot13"),
        "hexadecimal": lambda x: x.encode().hex(), "base64": lambda x: base64.b64encode(x.encode()).decode(),
        "base32": lambda x: base64.b32encode(x.encode()).decode()}


@pytest.mark.parametrize("made", MADE.values(), ids=MADE)
def test_six_signs_of_it_are_enough_in_every_known_form_wherever_they_stand(provider, made):  # noqa: F811
    """In base64 and base32 what stands before them moves them by some bits, so they look different each time. In a number five do."""
    client, ordinary = C.ManageBetCodes(FAKE), made("Arsenal vs Everton, 1.90, before 20:00")
    number = f"req_{made('Everton').rstrip('=')}"

    def sent(**fields):
        provider.answers = {"/bookmakers": Answer(200, {"bookmakers": [], **fields})}
        return client.bookmakers()
    for before in range(5):
        for behind in range(3):
            texts = [made("a" * before + SECRET[i:i + 6] + "z" * behind) for i in range(len(SECRET) - 5)]
            numbers = [made("a" * before + SECRET[i:i + 5] + "z" * behind) for i in range(len(SECRET) - 4)]
            assert [x for x in texts if not C.about(sent(note=f"Sent: {x}")).withheld] == [], (before, behind)
            assert [x for x in numbers if sent(request_id=f"req_{x.rstrip('=')}")["request_id"]] == [], (before, behind)
    assert sent(note=ordinary, request_id=number) == {"bookmakers": [], "note": ordinary, "request_id": number}


@pytest.mark.parametrize("made", MADE.values(), ids=MADE)
def test_six_signs_of_it_stay_with_the_booking_as_a_warning_in_every_known_form(desk, provider, made):  # noqa: F811
    """The least that counts as a part of the key is left out, told, and told again whenever the record is opened. The text is nowhere."""
    for i in range(0, len(SECRET) - 5, 2):
        text = made("a" * (i % 5) + SECRET[i:i + 6] + "z")
        paid = _book(desk, provider, Answer(201, {**PAID, "debug": {"sent": [text]}}))
        assert (paid.status, paid.code) == (L.CREATED, "TEST5")
        _stays(provider, paid, COMPARE)
        refused = _book(desk, provider, Answer(400, {"error": {"code": "invalid_request", "message": f"Key: {text}", "request_id": SAFE}}))
        assert refused.status == L.FAILED
        _stays(provider, refused, LEFT_OUT)
        lost = _book(desk, provider, requests.ReadTimeout("x"))
        found, _, _ = _look(provider, lost, Answer(200, {"items": [], "debug": text}))
        assert (lost.warnings, found.status) == ((), L.UNKNOWN)
        _stays(provider, found, LEFT_OUT)
        assert not any(text in repr(x) for x in (paid, refused, found, provider.github.calls, provider.github.versions))


# ---------------------------------------------------------------- the free look-up
def _row(lost, **changes) -> dict:
    return {"operation_id": "op_7", "request_id": SAFE, "action": "book", "status": "succeeded", "target": {"key": BOOK, "name": "1xBet"},
            "destination_code": "TEST5", "credits": 2, "created_at": (lost.at + timedelta(seconds=2)).isoformat(), "tags": [{"a": 1}],
            **changes}


FINDS = {"a code": (200, lambda row: {"items": [row]}, L.CREATED),
         "that it failed": (200, lambda row: {"items": [{**row, "status": "failed"}]}, L.FAILED),
         "that it is open": (200, lambda row: {"items": [{**row, "status": "pending"}]}, L.UNKNOWN),
         "nothing": (200, lambda row: {"items": []}, L.UNKNOWN), "two entries": (200, lambda row: {"items": [row, row]}, L.UNKNOWN),
         "another bookmaker's": (200, lambda row: {"items": [{**row, "target": {"key": "sportybet"}}]}, L.UNKNOWN),
         "no such request": (404, lambda row: {"error": {"code": "operation_not_found", "request_id": SAFE}}, L.UNKNOWN),
         "a refused key": (401, lambda row: {"error": {"code": "invalid_key", "request_id": SAFE}}, L.UNKNOWN),
         "too many requests": (429, lambda row: {"error": {"code": "rate_limited", "request_id": SAFE}}, L.UNKNOWN),
         "a broken provider": (500, lambda row: {"error": {"code": "internal_error", "request_id": SAFE}}, L.UNKNOWN)}


def _look(provider, lost, answer) -> tuple:  # noqa: F811
    """What a look-up with this answer comes to: (the record, what the owner is told, whether that was an error)."""
    provider.github.versions.append(L._dump([lost]).encode())
    provider.answers = {"/operations": answer}
    try:
        record, said = _desk(LATER).look_up(lost)
        return record, said, False
    except C.ApiError as e:
        return new_ledger().records()[0], str(e), True


@pytest.mark.parametrize("finds", FINDS)
def test_a_look_up_that_brings_a_part_of_the_key_is_told_and_finds_the_same(desk, provider, finds):  # noqa: F811
    lost = _book(desk, provider, requests.ReadTimeout("x"))
    status, body, becomes = FINDS[finds]
    clean, said, failed = _look(provider, lost, Answer(status, body(_row(lost))))
    assert clean.status == becomes and _said(clean.warnings) == [] and failed == (status in (401, 429, 500))
    for beside in ({"key": A_PART}, {A_PART: 1}, {"meta": {"of": [{"sent": MASKED}]}}, {"request_id": f"req_{A_PART}"}):
        answers = [Answer(status, {**body(_row(lost)), **beside}), Answer(status, body(_row(lost, **beside)))]
        for answer in answers if "items" in body(_row(lost)) and body(_row(lost))["items"] else answers[:1]:
            found, told, error = _look(provider, lost, answer)
            assert (found.status, found.code, told, error) == (clean.status, clean.code, said, failed), beside
            assert found.warnings == ((LEFT_OUT, AFTERWARDS) if becomes == L.CREATED else (LEFT_OUT,)), beside
            _stays(provider, found, LEFT_OUT)
    found, told, error = _look(provider, lost, Headed(status, body(_row(lost)), X_Request_ID=f"req_{A_PART}"))
    assert (found.status, found.code, told, error) == (clean.status, clean.code, said, failed)
    _stays(provider, found, LEFT_OUT)
    assert "/book" not in provider.paths()


def test_a_look_up_with_all_of_the_key_or_an_error_page_settles_nothing_and_is_told(desk, provider):  # noqa: F811
    lost = _book(desk, provider, requests.ReadTimeout("x"))
    for answer in (Answer(200, {"items": [_row(lost)], "sent": FAKE}), _wire(ERROR_PAGE.format(FAKE)), _wire(ERROR_PAGE.format(A_PART)),
                   Answer(200, [A_PART]), Answer(200, {"items": [_row(lost, destination_code=A_PART)]})):
        found, _said_, error = _look(provider, lost, answer)
        assert (found.status, found.code, error) == (L.UNKNOWN, "", False)
        _stays(provider, found, LEFT_OUT)


def test_a_look_up_by_the_number_of_the_request_is_told_as_well(desk, provider):  # noqa: F811
    lost = _book(desk, provider, Answer(504, {"error": {"code": "outcome_unknown", "details": {"operation_id": "op_7"}}}))
    assert lost.operation_id == "op_7" and lost.warnings == ()
    provider.answers = {"/operations/op_7": Answer(200, {**_row(lost), "key_prefix": FAKE[:15]})}
    found, _ = _desk(LATER).look_up(lost)
    assert (found.status, found.code, found.operation_id) == (L.CREATED, "TEST5", "op_7")
    _stays(provider, found, LEFT_OUT)


def test_an_error_of_a_look_up_is_told_also_if_the_record_can_not_be_reached(desk, provider):  # noqa: F811
    """The provider's own error comes first: it says what to do."""
    lost = _book(desk, provider, requests.ReadTimeout("x"))
    provider.answers = {"/operations": Answer(401, {"error": {"code": "invalid_key", "message": A_PART}})}
    provider.github.answers.update(PUT=[requests.ConnectionError("x")] * 5)
    with pytest.raises(C.ApiError, match="did not accept the API key") as e:
        _desk(LATER).look_up(lost)
    assert dict(e.value.details.rows())["Left out"] == "text that looks like the API key" and new_ledger().records() == [lost]


# ---------------------------------------------------------------- what is saved stays
def _flagged(desk, provider) -> L.Record:  # noqa: F811
    lost = _book(desk, provider, Answer(504, {"error": {"code": "outcome_unknown", "message": f"key {A_PART}"}}))
    assert (lost.status, lost.warnings) == (L.UNKNOWN, (LEFT_OUT,))
    return lost


@pytest.mark.parametrize("finds", FINDS)
def test_a_later_look_up_takes_no_warning_away(desk, provider, finds):  # noqa: F811
    lost = _flagged(desk, provider)
    status, body, becomes = FINDS[finds]
    for beside in ({}, {"key": A_PART}, {}):                  # the same warning twice would say no more
        found, _, _ = _look(provider, lost, Answer(status, {**body(_row(lost)), **beside}))
        assert found.status == becomes and found.warnings == ((LEFT_OUT, AFTERWARDS) if becomes == L.CREATED else (LEFT_OUT,))
        _stays(provider, found, LEFT_OUT)


def test_the_end_of_a_block_takes_no_warning_away(desk, provider):  # noqa: F811
    lost = _flagged(desk, provider)
    provider.answers = {"/operations": Answer(200, {"items": []})}
    ended, _ = _desk(LATER).clear(lost, True)
    assert ended.status == L.CLEARED
    _stays(provider, ended, LEFT_OUT)
    late = new_ledger().finish(ended, L.CREATED, code="TEST5", warnings=(COMPARE,))      # the answer comes after all
    assert (late.status, late.warnings) == (L.CREATED, (LEFT_OUT, COMPARE))


def _meanwhile(status, **found):
    """Another tab or process settles the open request."""
    [open_one] = [r for r in new_ledger().records() if r.status in L.BLOCKING]
    new_ledger().finish(open_one, status, **found)


@pytest.mark.parametrize("finds", ["nothing", "a code", "that it failed"])
@pytest.mark.parametrize("settled", [L.CREATED, L.FAILED, L.CLEARED])
def test_it_is_told_also_if_somebody_else_has_settled_the_request_just_before(desk, provider, settled, finds):  # noqa: F811
    """Two tabs look the same request up, and only the slower one gets a part of the key. What is known stays as it is."""
    known = {"code": "TEST5", "verified": True} if settled == L.CREATED else {}
    for beside, says in (({}, ()), ({"key": A_PART}, (LEFT_OUT,))):
        lost = _book(desk, provider, requests.ReadTimeout("x"))
        body = {**FINDS[finds][1](_row(lost)), **beside}
        provider.answers = {"/operations": lambda _, body=body: _meanwhile(settled, **known) or Answer(200, body)}
        _desk(LATER).look_up(lost)
        [done] = new_ledger().records()
        if settled == L.CLEARED and finds == "a code":        # a code still counts after the end of a block, and nothing else does
            assert (done.status, done.code, done.warnings) == (L.CREATED, "TEST5", (*says, AFTERWARDS))
        else:
            assert done == replace(lost, status=settled, warnings=says, **known)
        _stays(provider, done, *says)


def test_it_is_told_also_if_the_answer_to_a_paid_request_comes_when_it_is_settled(desk, provider):  # noqa: F811
    """Another tab has found the code by then, or the owner has ended the block."""
    found = {"code": "TEST5", "warnings": (AFTERWARDS,)}
    for status, body, after_the_end, says in (
            (201, PAID, L.CREATED, []), (201, {**PAID, "key": A_PART}, L.CREATED, [COMPARE]),
            (201, {**PAID, "request_id": f"req_{A_PART}"}, L.CREATED, [LEFT_OUT]), (201, {**PAID, "key": FAKE}, L.CLEARED, [LEFT_OUT]),
            (400, {}, L.CLEARED, []), (400, {"error": {"code": "plan_used", "key": A_PART}}, L.CLEARED, [LEFT_OUT]),
            (504, {"error": {"code": "outcome_unknown", "key": A_PART}}, L.CLEARED, [LEFT_OUT])):
        for settled, known, becomes in ((L.CREATED, found, L.CREATED), (L.CLEARED, {}, after_the_end)):
            done = _book(desk, provider, lambda _, status=status, body=body, settled=settled, known=known:
                         _meanwhile(settled, **known) or Answer(status, body))
            assert done.status == becomes and (settled == L.CLEARED or done.warnings[0] == AFTERWARDS)
            _stays(provider, done, *says)


def test_every_other_warning_stays_too(provider):  # noqa: F811
    """Whatever else is written about a request: what was said about it before is still true."""
    old = L.Record("a", 1, BOOK, ("Over 2.5",), "3.61", NOW, "n", L.UNKNOWN, message="A message.", warnings=("One.", "Two."))
    for status in (L.CREATED, L.FAILED, L.UNKNOWN, L.CLEARED):
        for found, stands in (({}, ("One.", "Two.")), ({"warnings": ()}, ("One.", "Two.")),
                              ({"warnings": ("Three.",)}, ("One.", "Two.", "Three.")),
                              ({"warnings": ("Two.", "Three.", "One.")}, ("One.", "Two.", "Three."))):
            provider.github.versions[:] = [L._dump([replace(old, booking="b"), old]).encode()]
            done = new_ledger().finish(old, status, message="Another.", **found)
            assert done == replace(old, status=status, message="Another.", warnings=stands)
            assert new_ledger().records() == [replace(old, booking="b"), done]


def test_nothing_is_written_if_the_warning_is_there_already(desk, provider):  # noqa: F811
    lost = _flagged(desk, provider)
    versions = len(provider.github.versions)
    provider.answers = {"/operations": Answer(200, {"items": [], "key": A_PART})}
    for _ in range(3):
        assert _desk(LATER).look_up(lost)[0] == lost
    assert len(provider.github.versions) == versions


def test_a_warning_that_can_not_be_saved_is_shown_in_this_visit(desk, provider):  # noqa: F811
    for change in ({"note": A_PART}, {"request_id": f"req_{A_PART}"}):
        review = _review(desk)
        provider.github.versions[:] = [L._dump([]).encode()]
        provider.answers = {"/book": lambda body, change=change: provider.github.answers.update(PUT=[Answer(500, {})] * 5)
                            or Answer(201, {**provider.book(body), **change})}
        done = desk.generate(review, _yes(review), review.fingerprint)
        provider.answers = {}
        assert (done.status, done.code) == (L.CREATED, "TEST5") and "Copy the code now" in done.warnings[-1]
        assert _said(done.warnings) == [COMPARE if "note" in change else LEFT_OUT]


def test_what_was_known_before_is_shown_as_well_if_the_outcome_can_not_be_saved(desk, provider):  # noqa: F811
    for change, says in (({}, [LEFT_OUT]), ({"note": A_PART}, [LEFT_OUT, COMPARE]), ({"request_id": f"req_{A_PART}"}, [LEFT_OUT])):
        provider.answers, review = {}, _review(desk)
        provider.github.versions[:] = [L._dump([]).encode()]
        provider.answers = {"/resolve": lambda body: Answer(200, {**provider.resolve(body), "note": A_PART}),
                            "/book": lambda body, change=change: provider.github.answers.update(PUT=[Answer(500, {})] * 5)
                            or Answer(201, {**provider.book(body), **change})}
        done = desk.generate(review, _yes(review), review.fingerprint)
        provider.answers = {}
        assert (done.status, done.code, _said(done.warnings)) == (L.CREATED, "TEST5", says) and "Copy the code now" in done.warnings[-1]


# ---------------------------------------------------------------- the check before
def test_the_last_look_before_the_payment_counts_too(desk, provider):  # noqa: F811
    """It is part of the paid step, so there is no other place where the owner could read it."""
    def resolve(body):
        return Answer(200, {**provider.resolve(body), "note": A_PART})
    for book, becomes in ((None, L.CREATED), (Answer(400, {"error": {"code": "book_failed"}}), L.FAILED),
                          (requests.ReadTimeout("x"), L.UNKNOWN)):
        for beside, says in ((resolve, [LEFT_OUT]), (None, [])):
            provider.github.versions[:], provider.answers = [L._dump([]).encode()], {}
            review = _review(desk)
            provider.answers = {"/resolve": beside, "/book": book}
            done = desk.generate(review, _yes(review), review.fingerprint)
            assert done.status == becomes
            _stays(provider, done, *says)


@pytest.mark.parametrize("path", ["/bookmakers", "/events/search", "/resolve"])
def test_the_check_that_a_booking_is_made_from_counts_as_well(desk, provider, path):  # noqa: F811
    """The small print of the check is gone after the next tap. The booking stays."""
    normal = {"/bookmakers": provider.bookmakers, "/events/search": provider.search, "/resolve": provider.resolve}[path]
    for book, becomes, says in (
            (None, L.CREATED, [LEFT_OUT]), (Answer(400, {"error": {"code": "book_failed"}}), L.FAILED, [LEFT_OUT]),
            (requests.ReadTimeout("x"), L.UNKNOWN, [LEFT_OUT]), (Answer(504, {"a": A_PART}), L.UNKNOWN, [LEFT_OUT]),
            (Answer(201, {**PAID, "a": A_PART}), L.CREATED, [LEFT_OUT, COMPARE])):
        for beside in ({"note": A_PART}, {"request_id": f"req_{A_PART}"}, {"sent": MASKED}):
            provider.github.versions[:] = [L._dump([]).encode()]
            provider.answers = {path: lambda body, beside=beside: Answer(200, {**normal(body), **beside})}
            review = _review(desk)
            provider.answers = {"/book": book}
            done = desk.generate(review, _yes(review), review.fingerprint)
            assert done.status == becomes
            _stays(provider, done, *says)


def test_a_check_from_before_an_update_of_the_app_can_still_be_used(desk, provider):  # noqa: F811
    """It can be on the page while the app gets its new version. It knows nothing about a warning, and it must not end in an error."""
    review = _review(desk)
    old = SimpleNamespace(combined_odds=review.combined_odds, **{name: getattr(review, name) for name in (
        "id", "bookmaker", "plan_id", "lines", "found", "expires_at", "fingerprint")})
    done = desk.generate(old, _yes(review), review.fingerprint)
    assert (done.status, done.code, done.warnings) == (L.CREATED, "TEST5", ())


def test_it_is_saved_before_the_paid_request_leaves(desk, provider):  # noqa: F811
    """Also if the app ends in the middle of the request."""
    review, seen = _review(desk), []
    provider.answers = {"/resolve": lambda body: Answer(200, {**provider.resolve(body), "note": A_PART}),
                        "/book": lambda body: seen.append(new_ledger().records()[0]) or Answer(201, provider.book(body))}
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert [(x.status, x.warnings) for x in seen] == [(L.SENDING, (LEFT_OUT,))] and done.status == L.CREATED


@pytest.mark.parametrize(("path", "step"), [("/bookmakers", C.LOOKUP), ("/events/search", C.SEARCH), ("/resolve", C.RESOLVE)])
def test_a_check_that_passes_says_what_was_left_out(desk, provider, path, step):  # noqa: F811
    ordinary = _check(desk, EPL, CITY)
    assert ordinary.review and ordinary.details.rows() == ()
    normal = {"/bookmakers": provider.bookmakers, "/events/search": provider.search, "/resolve": provider.resolve}[path]
    for beside in ({"meta": {"key": A_PART}}, {A_PART: [1]}, {"request_id": f"req_{A_PART}"}, {"note": [MASKED]}):
        provider.answers = {path: lambda body, beside=beside: Answer(200, {**normal(body), **beside})}
        done = _check(desk, EPL, CITY)
        assert done.review and done.problems == () and _traces(done) == []
        assert dict(done.details.rows()) == {"Step": step, "HTTP status": "200", "Answer": "valid JSON",
                                             "Left out": "text that looks like the API key"}


def test_one_of_several_searches_is_enough(desk, provider):  # noqa: F811
    """Football and basketball are looked up one after the other, so an ordinary answer can come after the other one."""
    def search(first):
        def answer(body):
            data = provider.search(body)
            return Answer(200, {**data, "note": A_PART} if ("Arsenal" in str(body)) == first else data)
        return answer
    for first in (True, False):
        provider.answers = {"/events/search": search(first)}
        done = _check(desk, EPL, NBA)
        assert done.review and dict(done.details.rows())["Left out"] == "text that looks like the API key"


def _ends(desk, *keys) -> tuple[str, dict]:  # noqa: F811
    """How a check of these picks ends: (what the owner reads, the small print under it)."""
    try:
        done = _check(desk, *keys)
    except C.ApiError as e:
        return str(e), dict(e.details.rows())
    return " ".join(x.message for x in done.problems) or "all of them passed", dict(done.details.rows())


FOOTBALL, BASKETBALL, PLAN = range(3)      # what a check of these two picks asks for, one after the other
REFUSALS = {      # (which of these answers brings the refusal, what it holds: None is an error)
    "a broken search": (BASKETBALL, lambda data: None), "no match": (BASKETBALL, lambda data: {"results": [{"index": 0, "events": []}]}),
    "an odd search": (BASKETBALL, lambda data: {"results": 5}), "an error": (PLAN, lambda data: None),
    "a changed price": (PLAN, lambda data: {**data, "picks": [{"index": 0, "status": "odds_changed"}, data["picks"][1]]}),
    "no plan": (PLAN, lambda data: {**data, "plan_id": None}), "odd picks": (PLAN, lambda data: {**data, "picks": []})}


@pytest.mark.parametrize("why", REFUSALS)
def test_a_refusal_also_tells_what_an_earlier_answer_of_the_check_had_in_it(desk, provider, why):  # noqa: F811
    """The refusal is about a later answer, which is an ordinary one: its number stays, because support can find it by that."""
    normal, (refuses, change) = {"/events/search": provider.search, "/resolve": provider.resolve}, REFUSALS[why]

    def answers(holds, beside):
        def answer(step, data):
            data = change(data) if step == refuses else data
            return Answer(200, {**data, "request_id": SAFE, **(beside if step == holds else {})}) if data else \
                Answer(503, {"error": {"code": "internal_error", "request_id": SAFE}})
        return {"/bookmakers": Answer(200, {**provider.bookmakers(None), **(beside if holds == -1 else {})}),
                "/events/search": lambda body: answer(FOOTBALL if "Arsenal" in str(body) else BASKETBALL, normal["/events/search"](body)),
                "/resolve": lambda body: answer(PLAN, normal["/resolve"](body))}
    provider.answers = answers(None, {})
    said, facts = _ends(desk, EPL, NBA)
    assert facts["Request number"] == SAFE and "Left out" not in facts and said != "all of them passed"
    for holds in range(-1, refuses):                          # -1: the list of bookmakers, which every check begins with
        for beside in ({"note": A_PART}, {A_PART: [1]}, {"sent": MASKED}):
            provider.answers = answers(holds, beside)
            assert _ends(desk, EPL, NBA) == (said, {**facts, "Left out": "text that looks like the API key, in an earlier answer"})


def test_the_last_look_tells_it_as_well_when_it_ends_the_request(provider):  # noqa: F811
    """Nothing is paid or saved then, and the owner is told all the same."""
    clock = Clock()
    mine = W.BookingDesk(C.ManageBetCodes(FAKE), lambda: None, new_ledger(), clock)

    def moved(data):
        data["picks"][0]["outcome"]["odds"] = "1.70"

    def begun(data):
        clock.now = NOW + timedelta(days=30)
        data.update(expires_at="2031-01-05T12:00:00Z")
    for change, says in ((moved, "The odds have changed"), (begun, "One of the matches has started"),
                         (lambda data: data.update(expires_at="2030-01-05T12:00:00Z"), "more than 10 minutes old")):
        for beside in ({}, {"note": A_PART}):
            provider.answers, clock.now = {}, NOW
            review = _review(mine)
            _changed(provider, "/resolve", lambda data, change=change, beside=beside: (change(data), data.update(beside)))
            with pytest.raises(W.ReviewOutdated, match=says) as e:
                mine.generate(review, _yes(review), review.fingerprint)
            assert dict(e.value.details.rows()).get("Left out") == ("text that looks like the API key" if beside else None)
    assert "/book" not in provider.paths() and new_ledger().records() == []


# ---------------------------------------------------------------- what an earlier version of the app has saved
GOOD = L.Record("a", 1, BOOK, ("Over 2.5 · Arsenal vs Everton",), "3.61", NOW, "n", L.CREATED, code="TEST5", request_id=SAFE,
                operation_id="op_7", total_odds="3.61", warnings=(AFTERWARDS,))


@pytest.mark.parametrize("change", [
    {"request_id": f"req_{A_PART}"}, {"request_id": FAKE.upper()}, {"operation_id": f"op_{A_PART}"}, {"code": A_PART}, {"code": MASKED},
    {"code": "mbc_live_x"}, {"status": L.UNKNOWN, "code": "", "message": f"A sentence with {MASKED} in it."},
    {"total_odds": A_PART}, {"warnings": (AFTERWARDS, f"The provider gives combined odds of {A_PART}, not the 3.61 you confirmed.")},
    {"status": L.FAILED, "message": f"Manage Bet Codes answered with an error ({SECRET[:10].lower()})."}])
def test_an_old_record_with_a_part_of_the_key_says_so_when_it_is_opened(provider, change):  # noqa: F811
    old = replace(GOOD, **change)
    provider.github.versions[:] = [L._dump([old, replace(GOOD, booking="b")]).encode()]
    before = provider.github.text
    for _ in range(2):
        shown, other = W.saved(_desk(LATER))
        assert shown.warnings == (AFTERWARDS, IN_THE_FILE) and _traces(shown) == [] and other == replace(GOOD, booking="b")
        assert (shown.booking, shown.status, shown.picks, shown.odds) == (old.booking, old.status, old.picks, old.odds)
    assert provider.github.text == before and {m for m, *_ in provider.github.calls} == {"GET"}      # it is only shown differently


def test_what_is_shown_of_an_old_record_does_not_get_into_the_file(provider):  # noqa: F811
    """The page hands a record on as it shows it. A look-up and the end of a block write into the one that is saved."""
    old = replace(GOOD, status=L.UNKNOWN, code="", request_id=f"req_{A_PART}", operation_id="")
    provider.github.versions[:], provider.answers = [L._dump([old]).encode()], {"/operations": Answer(200, {"items": []})}
    later = _desk(LATER)
    [shown] = W.saved(later)
    assert shown.warnings == (AFTERWARDS, IN_THE_FILE) and later.look_up(shown)[0] == old
    assert len(provider.github.versions) == 1 and later.clear(shown, True)[0].status == L.CLEARED
    assert new_ledger().records()[0].warnings == (AFTERWARDS,) and W.saved(later)[0].warnings == (AFTERWARDS, IN_THE_FILE)


def test_an_old_record_without_it_brings_no_warning(provider):  # noqa: F811
    """A number in a form that the app would not take today is not shown, but there is nothing of the key in it."""
    for number in ("7f3e9a10-41c2-4b7d", "request_5d79b84082cb485f", "REQ_1", ""):
        old = replace(GOOD, request_id=number, operation_id=number)
        provider.github.versions[:] = [L._dump([old]).encode()]
        assert W.saved(_desk(LATER)) == [replace(old, request_id="", operation_id="")]


def _sentences(desk, provider) -> set[str]:  # noqa: F811
    """Everything that the app itself writes into a record, by letting it do so: each error, each odd answer, and each end of a look-up."""
    def of(record):
        return {record.message, *record.warnings}
    out = set()
    for code in C.MESSAGES:
        out |= of(_book(desk, provider, Answer(400, {"error": {"code": code}})))
    odd = {"bookmaker": {}, "failures": [1], "picks": [], "code": "a code", "note": A_PART}
    for answer in (requests.ReadTimeout("x"), Answer(201, {**PAID, **odd}), Answer(201, {**PAID, "request_id": f"req_{A_PART}"}),
                   Answer(201, {**PAID, "note": FAKE}), _wire(_deep(500)), _wire(f'"{"x" * 2_000_000}"')):
        out |= of(_book(desk, provider, answer))
    for body, _ in ((FINDS["a code"][1], 0), (FINDS["that it failed"][1], 0)):
        lost = _book(desk, provider, requests.ReadTimeout("x"))
        out |= of(_look(provider, lost, Answer(200, body(_row(lost))))[0])
    lost = _book(desk, provider, requests.ReadTimeout("x"))
    provider.answers = {"/operations": Answer(200, {"items": []})}
    out |= of(_desk(LATER).clear(lost, True)[0])
    clock, review = Clock(), _review(desk)
    slow = W.BookingDesk(C.ManageBetCodes(FAKE), lambda: None, new_ledger(), clock)
    provider.github.versions[:], provider.answers = [L._dump([]).encode()], {}
    provider.github.answers["PUT"] = [lambda answer: setattr(clock, "now", NOW + timedelta(minutes=2)) or answer]
    out |= of(slow.generate(review, _yes(review), review.fingerprint))
    provider.github.versions[:] = [L._dump([]).encode()]
    provider.github.answers["GET"] = [None, None, *[Answer(500, {})] * 3]      # the claim is saved, but nobody can see that it is
    with pytest.raises(L.LedgerUnavailable):
        desk.generate(review, _yes(review), review.fingerprint)
    out |= of(new_ledger().records()[0])
    return out - {""}


def test_no_sentence_of_the_app_itself_gets_lost_whatever_the_key_is(desk, provider):  # noqa: F811
    """A key can have some letters of one in it by chance, and "MBC_API_KEY" begins like a key. The app's own words are no secret."""
    sentences = _sentences(desk, provider)
    messages = {text for code, text in C.MESSAGES.items() if code not in C._UNDECIDED}       # after those the outcome is unknown
    assert len(sentences) >= 37 and {COMPARE, LEFT_OUT, UNUSED, AFTERWARDS, NOT_SAVED, C.UNKNOWN, *messages} <= sentences
    for text in sorted({*sentences, *C.FORMER}):
        letters = re.sub(r"[\W_]+", "", text)
        for key in (FAKE, f"mbc_test_x7{letters[:12]}Qw9z", f"mbc_test_x7{letters[-12:].upper()}Qw9z", f"mbc_live_{letters[8:40]}"):
            old = replace(GOOD, message=text, warnings=(text, AFTERWARDS), request_id="", operation_id="")
            provider.github.versions[:] = [L._dump([old]).encode()]
            [shown] = W.saved(W.BookingDesk(C.ManageBetCodes(key), lambda: None, new_ledger()))
            assert (shown.message, shown.warnings) == (text, old.warnings), key


# ---------------------------------------------------------------- an ordinary booking says nothing about it
def test_ordinary_answers_bring_no_such_warning(desk, provider):  # noqa: F811
    done = [_book(desk, provider, answer) for answer in (
        None, Answer(201, PAID), Headed(201, PAID, X_Request_ID=SAFE), Answer(201, {**PAID, "request_id": "7f3e9a10-41c2-4b7d"}),
        requests.ReadTimeout("x"), Answer(200, None), Answer(201, {}), Answer(201, {**PAID, "code": ""}), Answer(400, None),
        Answer(201, {**PAID, "code": None}),
        *(Answer(status, {"error": {"code": code, "message": "The key is missing. A key looks like mbc_live_...", "request_id": SAFE}})
          for code in (*C.MESSAGES, *C._UNDECIDED, "never_heard_of") for status in (400, 500)))]
    for record in done:
        assert _said(record.warnings) == []
    assert done[4].message == done[6].message == done[7].message == C.UNKNOWN
    assert {x.status for x in done} == {L.CREATED, L.FAILED, L.UNKNOWN}


# ---------------------------------------------------------------- on the page
def _told(at) -> list[str]:
    """The warnings of the page about the key."""
    assert not at.exception and _traces(_text(at)) == []
    return [x for x in _said(w.value for w in at.warning) if x != UNUSED]


@pytest.mark.parametrize(("answer", "says", "words"), [
    (lambda p: lambda body: Answer(201, {**p.book(body), "picks": [{"key": A_PART}, {}]}), COMPARE, "TEST5"),
    (lambda p: lambda body: Answer(201, {**p.book(body), "request_id": f"req_{A_PART}"}), LEFT_OUT, "TEST5"),
    (lambda p: lambda body: Answer(201, {**p.book(body), "sent": FAKE}), LEFT_OUT, UNUSED),
    (lambda p: Answer(401, {"error": {"code": "invalid_key", "message": MASKED}}), LEFT_OUT, "did not accept the API key"),
    (lambda p: Answer(504, {"error": {"code": "outcome_unknown", "message": A_PART}}), LEFT_OUT, "Outcome unknown")],
    ids=["beside a code", "in the number of a code", "all of it", "refused", "unknown"])
def test_the_page_says_it_and_says_it_again_after_a_restart(monkeypatch, fixtures, answer, says, words):  # noqa: F811
    at = _page(monkeypatch, fixtures, "/book", answer(fixtures))
    assert _told(at) == []
    _ask_for_the_code(at)
    for _ in range(3):
        assert _told(at) == [says] and words in _text(at)
        _restart()
        at = _open(monkeypatch, secrets=MINE)
    assert _told(_open(monkeypatch)) == [says] and fixtures.paths().count("/book") == 1      # and with another key


def test_it_is_still_on_the_page_after_a_look_up_and_the_end_of_the_block(monkeypatch, fixtures):  # noqa: F811
    at = _page(monkeypatch, fixtures, "/book", Answer(504, {"error": {"code": "outcome_unknown", "message": A_PART}}))
    _ask_for_the_code(at)
    _long_ago(monkeypatch, fixtures)
    at, fixtures.answers = _open(monkeypatch, secrets=MINE), {"/operations": Answer(200, {"items": []})}
    _button(at, "bc_look_").click().run()
    assert _told(at) == [LEFT_OUT] and "These picks stay blocked" in _text(at)
    _tick(at, "bc_risk_").check().run()
    _button(at, "bc_clear_").click().run()
    for _ in range(2):
        assert _told(at) == [LEFT_OUT] and "Block ended by you" in _text(at)
        _restart()
        at = _open(monkeypatch, secrets=MINE)


def test_an_error_of_a_look_up_is_with_the_booking_at_the_next_look(monkeypatch, fixtures):  # noqa: F811
    at = _page(monkeypatch, fixtures, "/book", requests.ReadTimeout("x"))
    _ask_for_the_code(at)
    _long_ago(monkeypatch, fixtures)
    at = _open(monkeypatch, secrets=MINE)
    fixtures.answers = {"/operations": Answer(429, {"error": {"code": "rate_limited", "key": A_PART}})}
    _button(at, "bc_look_").click().run()
    assert "Left out: text that looks like the API key" in _text(at) and "Too many requests in a short time" in _text(at)
    at.run()                                                  # not only when the page reads the record again by itself
    assert _told(at) == [LEFT_OUT] and "Outcome unknown" in _text(at)


def test_a_look_up_that_finds_the_code_says_it_with_the_code(monkeypatch, fixtures):  # noqa: F811
    at = _page(monkeypatch, fixtures, "/book", requests.ReadTimeout("x"))
    _ask_for_the_code(at)
    assert _told(at) == []
    _long_ago(monkeypatch, fixtures)
    at, [lost] = _open(monkeypatch, secrets=MINE), new_ledger().records()
    fixtures.answers = {"/operations": Answer(200, {"items": [{**_row(lost), "key": A_PART}]})}
    _button(at, "bc_look_").click().run()
    for _ in range(2):
        assert _told(at) == [LEFT_OUT] and [c.value for c in at.code] == ["TEST5"]
        _restart()
        at = _open(monkeypatch, secrets=MINE)


def test_a_check_that_passes_says_it_in_the_small_print(monkeypatch, fixtures):  # noqa: F811
    at = _page(monkeypatch, fixtures, "/resolve", lambda body: Answer(200, {**fixtures.resolve(body), "note": A_PART}))
    text = _text(at)
    assert "Details for support · Step: Resolve · HTTP status: 200 · Answer: valid JSON · Left out: text that looks like the API k" in text
    assert _traces(text) == [] and _button(at, "bc_generate_") is not None
    fixtures.answers = {}
    at.button(key="bc_check").click().run()
    assert _button(at, "bc_generate_") is not None and "Details for support" not in _text(at)


def test_the_booking_from_such_a_check_says_it_as_well(monkeypatch, fixtures):  # noqa: F811
    at = _page(monkeypatch, fixtures, "/events/search", lambda body: Answer(200, {**fixtures.search(body), "note": A_PART}))
    assert _told(at) == [] and "Left out: text that looks like the API key" in _text(at)
    fixtures.answers = {}
    _ask_for_the_code(at)
    for _ in range(2):
        assert _told(at) == [LEFT_OUT] and "TEST5" in _text(at)
        _restart()
        at = _open(monkeypatch, secrets=MINE)


def test_an_old_record_says_it_on_the_page(monkeypatch, fixtures):  # noqa: F811
    old = replace(GOOD, request_id=f"req_{A_PART}")
    fixtures.github.versions.append(L._dump([old]).encode())
    before = fixtures.github.text
    at = _open(monkeypatch, secrets=MINE)
    assert _told(at) == [IN_THE_FILE] and [c.value for c in at.code] == ["TEST5"] and fixtures.github.text == before
