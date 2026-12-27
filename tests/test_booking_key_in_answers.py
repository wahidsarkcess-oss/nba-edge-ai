"""Answers of the provider that repeat the API key (nba_edge/booking/answers.py, client.py): as it is, in other letters, in part, encoded,
and in numbers, names, messages and nested fields. Nothing of it may reach the page, a log, the session or the lasting record, while the
provider's own request numbers and error codes stay. The key is made up, and the provider is the stand-in of test_booking_codes: no test
uses the network.
"""

from __future__ import annotations

import base64
import codecs
import contextlib
import hashlib
import random
import re
from dataclasses import replace
from datetime import timedelta
from difflib import SequenceMatcher
from pathlib import Path

import pytest
import requests

from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import usage as U
from nba_edge.booking import workflow as W
from tests.test_booking_codes import BOOK, EPL, NBA, NOW, Answer, Clock, _pool, _review, _yes, new_ledger, provider  # noqa: F401
from tests.test_booking_errors import Headed
from tests.test_booking_nested_answers import CALLS, SAFE, _documented, _handed_on
from tests.test_booking_page import (SECRETS, _button, _long_ago, _open, _restart, _session, _started_anew, _text, _tick,  # noqa: F401
                                     fixtures)
from tests.test_booking_search_results import CITY, _check, _facts, _refused

SECRET = "hGtWkqzXvR7n2Lp9sJ4mYc8U6dTb"                       # the usual beginning of a key is in the provider's documentation
FAKE = f"mbc_test_{SECRET}"


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("ascii")).decode("ascii")


def _b32(text: str) -> str:
    return base64.b32encode(text.encode("ascii")).decode("ascii")


# what an answer can make of the key: all of it for a reader ...
WHOLE = {
    "as it is": FAKE, "in capitals": FAKE.upper(), "in small letters": FAKE.lower(), "with its letters turned round": FAKE.swapcase(),
    "in mixed letters": "".join(c.upper() if i % 3 else c.lower() for i, c in enumerate(FAKE)), "without its beginning": SECRET,
    "without its beginning, in capitals": SECRET.upper(), "with other signs between": re.sub("(....)", r"\1-", FAKE.replace("_", ".")),
    "with underscores between": re.sub("(...)", r"\1_", SECRET),
    "letter by letter": " ".join(FAKE), "in wide letters": "".join(chr(ord(c) + 0xFEE0) for c in FAKE),
    "with accents": "".join(f"{c}\u0301" for c in FAKE), "for a web address": "".join(f"%{ord(c):02X}" for c in FAKE),
    "for a web address, twice": "".join(f"%25{ord(c):02x}" for c in FAKE), "as HTML writes it": "".join(f"&#{ord(c)};" for c in FAKE),
    "as HTML can write it too": "".join(f"&#x{ord(c):X};" for c in FAKE), "as JSON can write it": "".join(f"\\u{ord(c):04x}" for c in FAKE),
    "as a program writes it": "".join(f"\\x{ord(c):02x}" for c in FAKE)}
# ... and a part of it, or another form
PART = {
    "its first half": FAKE[:18], "its second half": FAKE[18:], "a part of its middle": SECRET[8:20].lower(),
    "its last eight signs": SECRET[-8:], "six signs of it": SECRET[10:16], "a part without figures": SECRET[:10].lower(),
    "backwards": FAKE[::-1],
    "in hexadecimal": FAKE.encode().hex(), "in rot13": codecs.encode(FAKE, "rot13"),
    **{f"its {kind}": hashlib.new(kind, FAKE.encode()).hexdigest() for kind in ("md5", "sha1", "sha256")},
    **{f"in base64, {n} signs before it": _b64("a" * n + SECRET) for n in range(3)},
    **{f"in base32, {n} signs before it": _b32("a" * n + SECRET) for n in range(5)}}
FORMS = WHOLE | PART
every_form = pytest.mark.parametrize("form", FORMS.values(), ids=FORMS)

# written down once more, to find it again: (the form, how many of its signs stand for six of the key)
_TRACES = {"the key": (SECRET, 6), "backwards": (SECRET[::-1], 6), "rot13": (codecs.encode(SECRET, "rot13"), 6),
           "hexadecimal": (SECRET.encode().hex(), 12), **{name: (PART[name], 12) for name in ("its md5", "its sha1", "its sha256")},
           **{f"base64, {n}": (_b64("a" * n + SECRET)[4:], 8) for n in range(3)},
           **{f"base32, {n}": (_b32("a" * n + SECRET)[8:], 10) for n in range(5)},
           "HTML": ("".join(f"{ord(c)}" for c in SECRET), 15), "HTML too": ("".join(f"x{ord(c):x}" for c in SECRET), 18),
           "JSON": ("".join(f"u{ord(c):04x}" for c in SECRET), 30), "twice": ("".join(f"25{ord(c):02x}" for c in SECRET), 24)}


def _shared(text: str, form: str) -> int:
    """How many letters and digits in a row the two have in common, whatever the capitals and the signs between them."""
    a, b = (re.sub(r"[\W_]+", "", x).casefold() for x in (text, form))
    return SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size


def _traces(*things) -> list[str]:
    """In which forms a recognisable part of the key is in the text of these things."""
    text = " ".join(x if isinstance(x, str) else repr(x) for x in things)
    text = "".join(chr(ord(c) - 0xFEE0) if "\uff01" <= c <= "\uff5e" else c for c in text if c != "\u0301")
    return [*(name for name, (form, run) in _TRACES.items() if _shared(text, form) >= run),
            *(["its beginning"] if "mbc_" in text.casefold().replace("mbc_api_key", "") else [])]


def test_the_traces_are_found():
    """What the other tests rely on: every form of the key is found again, and nothing in an ordinary text."""
    assert [name for name, form in FORMS.items() if not _traces(f"a text with {form} in it")] == []
    assert _traces(SAFE, "req_01ab23cd45ef6789", "Copy the key into MBC_API_KEY in Streamlit Secrets again. Arsenal vs Everton, 1.90") == []


# ---------------------------------------------------------------- every call, every place
def _comes_out(provider, path, answer, key=FAKE) -> str:  # noqa: F811 - the imported fixture's name
    """All that a call gives to the rest of the app: the answer, or the error with its details."""
    provider.answers = {path: answer}
    try:
        got = CALLS[path](C.ManageBetCodes(key))
    except C.ApiError as e:
        return f"{e} {e!r} {e.next_step} {e.code} {e.request_id} {e.operation_id} {e.details!r} {e.details.rows()}"
    return f"{got!r} {C.about(got)!r} {C.about(got).rows()}"


def _answers(form: str) -> dict[str, Answer]:
    """Answers with this text at every kind of place."""
    good = {"request_id": SAFE, "success": True, "code": "TEST5", "bookmakers": [], "results": [], "picks": []}
    bad = {"code": "invalid_request", "message": "x", "request_id": SAFE, "details": {}}
    return {
        "a request number": Answer(400, {"error": {**bad, "request_id": form}}),
        "inside a request number": Answer(400, {"error": {**bad, "request_id": f"req_{form}"}}),
        "between other signs of a request number": Answer(500, {"error": {**bad, "request_id": f"req_7f{form}7f"}}),
        "the request number of a good answer": Answer(200, {**good, "request_id": f"req_{form}"}),
        "an operation number": Answer(504, {"error": {**bad, "code": "outcome_unknown", "details": {"operation_id": f"op_{form}"}}}),
        "the header": Headed(500, {}, X_Request_ID=form), "inside the header": Headed(503, None, X_Request_ID=f"req_{form}"),
        "an error code": Answer(400, {"error": {**bad, "code": form}}),
        "an error message": Answer(401, {"error": {**bad, "message": f"The key {form} is not valid."}}),
        "the name of a field": Answer(404, {form: 1, "status": 404}),
        "the name of a field of a good answer": Answer(200, {**good, form: 1}),
        "a nested field": Answer(200, {**good, "meta": [{"trace": {"sent": [["X-API-Key", form], {"again": form}]}}]}),
        "the name of a nested field": Answer(200, {**good, "meta": [{"trace": {"sent": [{form: "X-API-Key"}]}}]}),
        "a booking code": Answer(200, {**good, "code": form}),
        "many places at once": Headed(200, {
            **good, "request_id": form, "note": f"{form} {form}", "picks": [form, {"status": form, form: form}],
            "billing": {"price": 2, "key": form}}, X_Request_ID=form)}


@every_form
def test_the_key_comes_out_of_no_call_in_any_form(provider, form):  # noqa: F811
    left = {(path, place): traces for path in CALLS for place, answer in _answers(form).items()
            if (traces := _traces(_comes_out(provider, path, answer)))}
    assert left == {}


OTHERS = "mbc_test_QQ7zzK1x9PwE3vN5"                          # made up as well


def test_the_key_of_somebody_else_is_none_of_the_owners_business_either(provider):  # noqa: F811
    """Not the app's own key, so only its beginning tells what it is."""
    for form in (OTHERS, OTHERS.upper(), f"%6D{OTHERS[1:]}"):
        for path in CALLS:
            for place, answer in _answers(form).items():
                assert _shared(_comes_out(provider, path, answer), OTHERS[9:]) < 6, (path, place)
    assert (C.word("MBC_LIVE_QQ7zz"), C.name("Key Mbc_Live_QQ7zz")) == ("a text", "a text")


@pytest.mark.parametrize("figures", [8602345197, "8602345197", 0.8602345197, -8602345197, 86023451, 23451978602])
def test_a_figure_can_hold_a_part_of_the_key_too(provider, figures):  # noqa: F811
    sent = {"success": True, "code": "TEST5", "price": figures, "list": [figures, {"n": figures}]}
    for path in CALLS:
        got = _comes_out(provider, path, Answer(200, sent), key="mbc_test_8602345197xyz")
        assert "TEST5" in got and _shared(got, "8602345197") < 6


@pytest.mark.parametrize("key", ["a-key-without-the-usual-beginning", "Zq4!Kx8#Wm2", 'q"uo\\te-Zq4Kx8Wm', "mbc_live_x7", "%&/()=?$!+::"])
def test_a_short_key_or_one_of_another_form_is_found_as_well(provider, key):  # noqa: F811
    for form in (key, key.upper(), key.lower(), key.replace("_", ".")):
        for place, answer in _answers(form).items():
            for path in CALLS:
                assert form not in _comes_out(provider, path, answer, key=key).replace("\\\\", "\\"), (path, place)


def _read_names() -> set[str]:
    """The names of the fields that the app asks an answer for, out of its own code. Two of those found there are not of an answer."""
    code = "".join(Path(module.__file__).read_text(encoding="utf-8") for module in (C, W, U))
    names = {*re.findall(r'(?:\.get\(|_list\(data, )"(\w+)"', code), *W.NEEDS, *W.EVENT, *W.PICK} - {"competition", "warnings"}
    return {x for x in names if len(x.replace("_", "")) >= 6}


def test_the_names_of_the_fields_that_the_app_reads_stay_whatever_the_key_is(provider):  # noqa: F811
    """No random key has one in it. But a field that is gone counts as "not told" at some places, so these must never go."""
    names = _read_names()
    assert len(names) > 30
    for name in names:
        value = {"request_id": "req_1", "operation_id": "op_1"}.get(name, 1)
        sent = {"code": "TEST5", "a": {name: value}, "b": [{name: [value]}], name: value, "success": True}
        for path, call in CALLS.items():
            provider.answers = {path: Answer(200, sent)}
            assert call(C.ManageBetCodes(f"mbc_test_x7{name}Qw9z")) == sent, (path, name)


def test_a_key_with_any_other_word_of_an_answer_is_no_program_error(provider):  # noqa: F811
    """The answer may be refused then."""
    sent = _documented(provider)
    words = {str(x) for data in sent.values() for way in _fields(data) for x in (*way, _get(data, way))}
    words |= {"message", "warnings", "total_odds", "error", "X-Request-ID", "invalid_request"}
    record = L.Record("a", 1, BOOK, ("Over 2.5",), "3.61", NOW, "n", L.CREATED, code="TEST5", request_id=SAFE, operation_id="op_7",
                      message="A message.", warnings=("Compare every pick.",))
    tried = 0
    for word in sorted({re.sub(r"[^A-Za-z0-9]", "", x) for x in words}):
        if len(word) < 6:
            continue
        client, tried = C.ManageBetCodes(f"mbc_test_x7{word}Qw9z"), tried + 1
        error = {"error": {"code": "invalid_request", "request_id": SAFE}}
        for path, call in CALLS.items():
            for answer in (Answer(200, sent[path]), Headed(400, error, X_Request_ID=SAFE)):
                provider.answers = {path: answer}
                with contextlib.suppress(C.ApiError):
                    call(client)
        provider.github.versions[:] = [L._dump([record]).encode()]
        [shown] = W.saved(W.BookingDesk(client, lambda: None, new_ledger()))
        assert (shown.booking, shown.status, shown.picks) == (record.booking, record.status, record.picks)
    assert tried > 60


def test_five_signs_in_a_row_are_a_part_in_a_number_and_six_in_any_other_text(provider):  # noqa: F811
    """Fewer can be there by chance."""
    for i in range(len(SECRET) - 5):
        four, five, six = SECRET[i:i + 4].lower(), SECRET[i:i + 5].upper(), SECRET[i:i + 6].swapcase()
        for number, kept in ((f"req_0a{four}a0", True), (f"req_0a{five}a0", False)):
            provider.answers = {"/resolve": Answer(400, {"error": {"code": "plan_expired", "request_id": number}})}
            with pytest.raises(C.ApiError) as e:
                C.ManageBetCodes(FAKE).resolve(BOOK, [])
            assert (e.value.request_id, "Left out" in dict(e.value.details.rows())) == ((number, False) if kept else ("", True))
        provider.answers = {"/resolve": Answer(200, {"a": f"0{five}0", "b": [f"0{six}0"], f"0{five}0": 1, f"0{six}0": 1})}
        assert C.ManageBetCodes(FAKE).resolve(BOOK, []) == {"a": f"0{five}0", "b": [None], f"0{five}0": 1, "left out 1": 1}


def test_beside_a_part_of_the_key_nothing_is_told_that_only_the_provider_can_know(provider):  # noqa: F811
    """A number that looks harmless, an error code and names of fields that nobody documented: who repeats the key in one place may have put
    more of it in another. The app's own words and the documented codes stay."""
    error = {"code": "never_heard_of", "message": "x", "request_id": SAFE, "details": {"operation_id": "op_7", "code": "nor_of_that"}}
    for path, call in CALLS.items():
        for beside in ({"a": SECRET[:6]}, {SECRET[-6:]: 1}, {"a": [{"b": [f"key={SECRET[9:20]}"]}]}, {"operation_id": f"op_{SECRET[3:8]}"}):
            for body in ({"error": error, **beside}, {"error": {**error, **beside}}, {"error": error, "x": beside}):
                provider.answers = {path: Answer(400, body)}
                with pytest.raises(C.ApiError) as e:
                    call(C.ManageBetCodes(FAKE))
                assert (e.value.code, e.value.request_id, e.value.operation_id) == ("", "", "") and "(HTTP 400)" in str(e.value)
                assert path == "/book" or e.value.details.rows() == (("Step", e.value.details.stage), ("HTTP status", "400"), (
                    "Answer", "valid JSON"), ("Left out", "text that looks like the API key"))
        provider.answers = {path: Headed(400, {"error": error, "x": 1}, X_Request_ID=f"req_{SECRET[:9]}")}
        with pytest.raises(C.ApiError) as e:
            call(C.ManageBetCodes(FAKE))
        assert path == "/book" or (e.value.request_id, "never_heard_of" in str(e.value.details)) == ("", False)
    provider.answers = {"/resolve": Answer(200, {"items": [], "data": {}, "request_id": SAFE, "a": SECRET[:6]})}
    answer = C.ManageBetCodes(FAKE).resolve(BOOK, [])
    told = C.unusable(answer, "no picks.", **C.gaps([answer], ["picks"])).details
    assert (told.missing, told.others, told.request_id) == (("picks",), (), "") and SAFE not in repr(answer)


ODD = ["", " ", "%", "100%", "%zz", "%4", "%ff%fe", "&", "&#;", "&#0;", "&#9999999;", "&#99999999999999999999;", "&#x110000;", "&#xD800;",
       "&lt;b&gt;", "\\", "\\u", "\\uD800", "\\u12", "\\x", "\\xZZ", "\ud800", "\udfff%41", "\x00", "\u202e", "\ufdfa", "İıſß", "東京 vs 大阪",
       "🏀", "9" * 4_000, "-" * 5_000, 0, -0.0, 1e308, 10**4_000, float("inf"), True, None, [], {}, [[]], {"": ""}]


def test_odd_texts_and_numbers_come_through_unharmed(provider):  # noqa: F811
    sent = {"list": ODD, "object": {str(x): x for x in ODD}, "nested": [[{"x": x}] for x in ODD]}
    for path, call in CALLS.items():
        provider.answers = {path: Answer(200, {**sent, "success": True, "code": "TEST5"})}
        assert call(C.ManageBetCodes(FAKE)) == {**sent, "success": True, "code": "TEST5"}


# ---------------------------------------------------------------- what stays
@pytest.mark.parametrize("number", [SAFE, "req_653937e0e04d4167", "req_01ab23cd45ef6789", "req_1", "req_head", "req_A7-b9_c3",
                                    "req_7f3e9a10-41c2-4b7d-9e55-0c1d2e3f4a5b"])
def test_the_providers_own_request_numbers_stay(provider, number):  # noqa: F811
    error = {"code": "invalid_request", "message": "The key is missing. A key looks like mbc_live_...",
             "details": {"operation_id": "op_9f3c1d2a"}}
    for path, call in CALLS.items():
        for answer in (Answer(400, {"error": {**error, "request_id": number}}), Headed(500, None, X_Request_ID=number),
                       Headed(400, {"error": error}, X_Request_ID=number)):
            provider.answers = {path: answer}
            with pytest.raises(C.ApiError) as e:
                call(C.ManageBetCodes(FAKE))
            if path == "/book":                               # it has no such details: its number is in the answer or nowhere
                assert e.value.request_id == (number if "request_id" in str(answer._body) else "")
            else:
                assert ("Request number", number) in e.value.details.rows() and e.value.request_id == number
            assert answer._body is None or (e.value.code, e.value.operation_id) == ("invalid_request", "op_9f3c1d2a")


@pytest.mark.parametrize("number", ["7f3e9a1041c24b7d", "7f3e9a10-41c2-4b7d-9e55-0c1d2e3f4a5b", "request_5d79b84082cb485f", "REQ_1",
                                    "req-1", "req_", f"req_{'a' * 41}", "req_1 or req_2", "req_1\n", "timeout", 5, 1.5, ["req_1"],
                                    {"a": "req_1"}])
def test_a_number_in_another_form_than_the_documented_one_is_not_told(provider, number):  # noqa: F811
    """Nobody can tell what it is."""
    for path in CALLS:
        for answer in (Answer(400, {"error": {"code": "invalid_request", "request_id": number, "details": {"operation_id": number}}}),
                       Headed(400, {"error": {"code": "invalid_request"}}, X_Request_ID=number)):
            provider.answers = {path: answer}
            with pytest.raises(C.ApiError) as e:
                CALLS[path](C.ManageBetCodes(FAKE))
            assert (e.value.code, e.value.request_id, e.value.operation_id) == ("invalid_request", "", "")
            assert "Request number" not in dict(e.value.details.rows())


@pytest.mark.parametrize(("beginning", "signs", "n"), [("mbc_test_", "0123456789abcdef", 32), ("mbc_test_", "0123456789abcdef", 64), (
    "mbc_test_", "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_", 43), ("", "0123456789abcdefghijklmnopqrstuvwxyz", 40)])
def test_almost_no_ordinary_request_number_is_taken_for_a_part_of_the_key(provider, beginning, signs, n):  # noqa: F811
    """By chance a number can share some signs in a row with a key. That must stay rare, or the owner has nothing to give to support."""
    r = random.Random(65)
    client, kept = C.ManageBetCodes(beginning + "".join(r.choices(signs, k=n))), 0
    for _ in range(2000):
        number = f"req_{r.getrandbits(64):016x}"
        provider.answers = {"/events/search": Headed(500, None, X_Request_ID=number)}
        with pytest.raises(C.ApiError) as e:
            client.search(BOOK, "football", [])
        assert e.value.request_id in (number, "")
        kept += e.value.request_id == number
    assert kept >= 1990


def test_an_ordinary_answer_comes_through_as_it_is(provider):  # noqa: F811
    for path, sent in _documented(provider).items():
        for key in (FAKE, "mbc_test_0123456789abcdef", "mbc_test_9b1f4c7e2a6d8035", "a-key-without-the-usual-beginning"):
            provider.answers = {path: Answer(200, sent)}
            assert CALLS[path](C.ManageBetCodes(key)) == _handed_on(path, sent)


def test_an_error_that_shows_the_key_still_says_what_is_wrong(provider):  # noqa: F811
    """The provider's documented codes are words that the app knows. They stay, and so does the HTTP status."""
    for status, code, says in ((401, "invalid_key", "did not accept the API key"), (403, "keys_revoked", "was revoked"),
                               (429, "api_quota_exhausted", "not enough")):
        for form in (FAKE, SECRET[:12]):
            body = {"error": {"code": code, "message": f"{form.upper()} is not valid", "request_id": SAFE, "details": {"key": form}}}
            for path in CALLS:
                got = _comes_out(provider, path, Answer(status, body))
                assert says in got and code in got and _traces(got) == []


@pytest.mark.parametrize("path", [x for x in CALLS if x != "/book"])
def test_an_answer_that_shows_all_of_the_key_is_not_used_at_all(provider, path):  # noqa: F811
    sent = _documented(provider)[path]
    for form in WHOLE.values():
        got = _comes_out(provider, path, Answer(200, {**sent, "sent": [{"X-API-Key": form}]}))
        assert "repeats the API key, so nothing of it is used." in got and SAFE not in got and _traces(got) == []


# ---------------------------------------------------------------- the steps of a booking, and what they save
A_PART = SECRET[8:20]
SAYS = "The provider's answer for this pick has text that looks like the API key, so it is refused."


@pytest.fixture
def desk(provider) -> W.BookingDesk:  # noqa: F811
    return _desk()


def _desk(now=NOW) -> W.BookingDesk:
    clock = Clock()
    clock.now = now
    return W.BookingDesk(C.ManageBetCodes(FAKE), lambda: None, new_ledger(), clock)


def _book(desk, provider, answer) -> L.Record:  # noqa: F811
    """A paid request with this answer, from a new check to the record."""
    provider.github.versions[:] = [L._dump([]).encode()]
    provider.answers = {}
    review = _review(desk)
    provider.answers = {"/book": answer}
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert provider.paths().count("/book") == 1 and new_ledger().records() == [done]
    provider.calls.clear()
    return done


@every_form
def test_nothing_of_the_key_is_saved_with_a_paid_request(desk, provider, form):  # noqa: F811
    beside = {"request_id": f"req_{form}", "sent": {"X-API-Key": form}}
    paid = _book(desk, provider, lambda body: Answer(201, {**provider.book(body), **beside}))
    error = {"code": form, "message": form, "request_id": form, "details": {"operation_id": f"op_{form}", "key": form}}
    refused = _book(desk, provider, Answer(422, {"error": error}))
    lost = _book(desk, provider, Answer(504, {"error": {**error, "code": "outcome_unknown"}}))
    odd = _book(desk, provider, lambda body: Answer(201, provider.book(body, code=form)))
    # beside a part of the key the code that was paid for is used; an answer with all of it is not, and the free look-up finds the code
    assert (paid.status, paid.code) == ((L.UNKNOWN, "") if form in WHOLE.values() else (L.CREATED, "TEST5"))
    assert (refused.status, lost.status, odd.status) == (L.FAILED, L.UNKNOWN, L.UNKNOWN)
    assert (paid.request_id, refused.request_id, lost.request_id, lost.operation_id, odd.code) == ("",) * 5
    assert _traces(paid, refused, lost, odd, provider.github.calls, b" ".join(provider.github.versions).decode()) == []


@every_form
def test_nothing_of_the_key_is_told_or_kept_after_a_check(desk, provider, form):  # noqa: F811
    """In what the review shows, in the reasons why a pick is refused, and in the details."""
    def event(data):
        return data["results"][0]["events"][0]
    normal, told = {"/bookmakers": provider.bookmakers, "/events/search": provider.search, "/resolve": provider.resolve}, []
    for path, change in (
            ("/events/search", lambda data: event(data).update(league=form, score=form)),
            ("/events/search", lambda data: event(data).update(home=form)),
            ("/events/search", lambda data: event(data).update(event_id=form)),
            ("/events/search", lambda data: event(data).update(confidence=form)),
            ("/events/search", lambda data: data["results"][0].update(events=[{form: 1}])),
            ("/resolve", lambda data: data["picks"][0]["market"].update(display=f"Total {form}")),
            ("/resolve", lambda data: data["picks"][0]["event"].update(league=form)),
            ("/resolve", lambda data: data["picks"][0]["event"].update(home=form, id=form)),
            ("/resolve", lambda data: data["picks"][0].update(status=form)), ("/resolve", lambda data: data["picks"][0].update(index=form)),
            ("/resolve", lambda data: data["picks"][0]["outcome"].update(odds=form)), ("/resolve", lambda data: data.update(status=form)),
            ("/resolve", lambda data: data.update(plan_id=form)), ("/resolve", lambda data: data["bookmaker"].update(key=form)),
            ("/bookmakers", lambda data: data["bookmakers"][1].update(name=form, key=form))):
        def answer(body, change=change, normal=normal[path]):
            change(data := normal(body))
            return Answer(200, data)
        provider.answers = {path: answer}
        try:
            done = desk.prepare([EPL["key"], NBA["key"]], _pool(EPL, NBA), BOOK)
            told += [done, done.details.rows()]
        except C.ApiError as e:
            told += [str(e), e.next_step, e.details, e.details.rows()]
    assert _traces(*told) == [] and "/book" not in provider.paths() and new_ledger().records() == []


@pytest.mark.parametrize("form", [FAKE, FAKE.upper(), SECRET, SECRET[:9], SECRET[::-1], FAKE.encode().hex()])
def test_a_look_up_keeps_nothing_of_the_key_and_still_settles_the_request(desk, provider, form):  # noqa: F811
    lost = _book(desk, provider, requests.ReadTimeout("x"))
    row = {"operation_id": f"op_{form}", "request_id": form, "action": "book", "status": "pending", "target": {"key": BOOK, "name": form},
           "destination_code": None, "credits": 2, "created_at": (lost.at + timedelta(seconds=2)).isoformat()}
    later = _desk(NOW + timedelta(minutes=30))
    usable = {"status": "succeeded", "destination_code": "TEST5", "request_id": SAFE, "operation_id": "op_7", "target": {}}
    for change, status in (({}, L.UNKNOWN), ({"status": "succeeded", "destination_code": form}, L.UNKNOWN), (usable, L.CREATED)):
        provider.answers = {"/operations": Answer(200, {"items": [{**row, **change}]})}
        found, said = later.look_up(lost)
        assert found.status == status and _traces(found, said, provider.github.text) == []
    assert (found.code, found.operation_id) == ("TEST5", "op_7") and "/book" not in provider.paths()


@pytest.mark.parametrize("number", ["op_7", "5f0c-77"])            # the second one: saved before the app looked at the form of a number
def test_a_look_up_by_number_goes_on_beside_a_part_of_the_key(desk, provider, number):  # noqa: F811
    """A provider that names the key of each entry by its first signs: the entry still counts, because the app has asked for that number."""
    [lost] = [replace(_book(desk, provider, requests.ReadTimeout("x")), operation_id=number)]
    provider.github.versions.append(L._dump([lost]).encode())
    row = {"operation_id": number, "request_id": SAFE, "action": "book", "status": "succeeded", "destination_code": "TEST5",
           "key_prefix": FAKE[:17]}
    later = _desk(NOW + timedelta(minutes=30))
    provider.answers = {f"/operations/{number}": Answer(200, {**row, "operation_id": "op_8"})}
    assert later.look_up(lost) == (replace(lost, warnings=(W.NOTES["key"],)),
                                   "The provider's answer doesn't clearly belong to this request, so it is not used.")
    provider.answers = {f"/operations/{number}": Answer(200, row)}
    found, _said = later.look_up(lost)
    assert (found.status, found.code, found.operation_id) == (L.CREATED, "TEST5", number) and _traces(found, provider.github.text) == []


def test_an_undecided_request_stays_blocked_although_its_answer_shows_the_key(desk, provider):  # noqa: F811
    """What is left out must not turn "nobody knows" into a refusal: that would let the same picks be paid twice."""
    for status, code in ((409, "idempotency_conflict"), (504, "outcome_unknown"), (408, ""), (500, "internal_error"), (400, "timeout")):
        for form in (FAKE, FAKE.upper(), SECRET[4:16]):
            body = {"error": {"code": code, "message": form, "request_id": form, "details": {"operation_id": f"op_{form}", form: form}}}
            assert _book(desk, provider, Answer(status, body)).status == L.UNKNOWN
            provider.answers, review = {}, _review(desk)
            with pytest.raises(L.UnresolvedRequest):
                desk.generate(review, _yes(review), review.fingerprint)
            assert "/book" not in provider.paths()


# ---------------------------------------------------------------- a gap is no proof
def _changed(provider, path, change) -> None:  # noqa: F811
    normal = {"/events/search": provider.search, "/resolve": provider.resolve, "/book": provider.book}[path]

    def answer(body):
        change(data := normal(body))
        return Answer(200, data)
    provider.answers = {path: answer}


def _fields(x, path=()) -> list[tuple]:
    """The way to every value in an answer, and to a new field in each of its objects."""
    if isinstance(x, dict):
        return [*(way for name, y in x.items() for way in _fields(y, (*path, name))), (*path, "something new"), (*path, A_PART)]
    return [way for i, y in enumerate(x) for way in _fields(y, (*path, i))] if isinstance(x, list) and x else [path]


def _get(data, path):
    for name in path:
        data = data[name] if isinstance(data, list) else data.get(name)
    return data


def _put(data, path, value) -> None:
    for name in path[:-1]:
        data = data[name]
    data[path[-1]] = value


def test_a_key_with_letters_of_an_error_code_unblocks_no_picks(provider):  # noqa: F811
    """A code that says "nobody knows" must not get lost: the request would count as refused then, and the picks could be paid twice."""
    clock, tried = Clock(), 0
    clock.now = NOW
    for code in C._UNDECIDED:
        letters = code.replace("_", "")
        for piece in {x for i in range(len(letters) - 5) for x in (letters[i:i + 6], letters[i:i + 6].upper(), code)}:
            desk = W.BookingDesk(C.ManageBetCodes(f"mbc_test_x7{piece}Qw9z"), lambda: None, new_ledger(), clock)
            for status in (400, 409, 422):
                error = {"code": code, "message": "x", "request_id": "req_1", "details": {"operation_id": "op_1"}}
                lost, tried = _book(desk, provider, Answer(status, {"error": error})), tried + 1
                assert (lost.status, lost.request_id, lost.operation_id) == (L.UNKNOWN, "req_1", "op_1"), (piece, status)
            provider.answers, review = {}, _review(desk)
            with pytest.raises(L.UnresolvedRequest):
                desk.generate(review, _yes(review), review.fingerprint)
            assert "/book" not in provider.paths()
    assert tried > 100


@pytest.mark.parametrize("code", sorted({*C.MESSAGES, *C._UNDECIDED}))
def test_a_documented_error_code_is_told_whatever_the_key_is(provider, code):  # noqa: F811
    """The app decides by it and explains it. It is a word of the provider's documentation, so it says nothing about a key."""
    for path, call in CALLS.items():
        provider.answers = {path: Answer(400, {"error": {"code": code, "message": "x", "request_id": SAFE, "details": {"code": code}}})}
        with pytest.raises(C.ApiError) as e:
            call(C.ManageBetCodes(f"mbc_test_x7{code}Qw9z"))
        assert (e.value.code, e.value.request_id) == (code, SAFE)
        assert path == "/book" or dict(e.value.details.rows())["Error code"] == f"{code} / {code}"


def test_a_match_that_lost_something_is_no_match_for_a_pick(desk, provider):  # noqa: F811
    """What is gone may have been what speaks against it: another competition, another time, or a second match of the same teams."""
    sent = {"query": "Arsenal vs Everton", "events": [provider.event({"q": "Arsenal vs Everton"})] * 2, "has_more": False}
    ways = _fields(sent)
    assert len(ways) > 25
    for way in ways:
        for text in (A_PART, f"England. FA Cup {A_PART}", [{"a": A_PART}]):
            def change(data, way=way, text=text):
                [mine] = [r for r in data["results"] if r["query"] == "Arsenal vs Everton"]
                mine["events"].append(dict(mine["events"][0]))
                _put(mine, way, text)
            _changed(provider, "/events/search", change)
            refused = _refused(_check(desk, EPL, CITY))
            # without the names of the teams nobody can tell which of the two picks it was about
            assert refused in ({EPL["key"]: SAYS}, {EPL["key"]: SAYS, CITY["key"]: SAYS}), (way, text)
            assert (CITY["key"] in refused) == (way[-1] in ("home", "away") and isinstance(text, str)), (way, text)
    assert not {"/resolve", "/book"} & set(provider.paths())


def test_a_plan_that_lost_something_is_none_for_that_pick(desk, provider):  # noqa: F811
    review = _review(desk, EPL, CITY)
    sent = provider.item(0, {"event_id": "a", "home_team": "b", "away_team": "c", "league": "d", "kickoff": "e",
                             "key": "football:full:goals:total:any", "outcome": "over"})
    ways = [way for way in _fields(sent) if way != ("index",)]
    assert len(ways) > 30
    for way in ways:
        for text in (A_PART, f"England. FA Cup {A_PART}", [{"a": A_PART}]):
            _changed(provider, "/resolve", lambda data, way=way, text=text: _put(data["picks"][0], way, text))
            done = _check(desk, EPL, CITY)
            assert _refused(done) == {EPL["key"]: SAYS} and _traces(done, _facts(done)) == [], (way, text)
            assert dict(done.details.rows())["Left out"] == "text that looks like the API key"
        with pytest.raises(W.ReviewOutdated) as e:                        # the owner has said yes, and the plan is looked at once more
            desk.generate(review, _yes(review), review.fingerprint)
        assert str(e.value) == f"No code was requested. Arsenal vs Everton: {SAYS}"
    _changed(provider, "/resolve", lambda data: data["picks"][0].update(index=A_PART))
    with pytest.raises(C.ApiError, match="it is not clear which answer belongs to which pick"):
        _check(desk, EPL, CITY)
    assert "/book" not in provider.paths() and new_ledger().records() == []


def test_a_match_or_a_plan_with_such_a_name_of_a_field_is_refused_too(desk, provider):  # noqa: F811
    for place in (lambda r: r, lambda r: r["events"][0], lambda r: r["events"][0].setdefault("new", {})):
        _changed(provider, "/events/search", lambda data, place=place: place(data["results"][0]).update({A_PART: 1}))
        assert _refused(_check(desk, EPL, CITY)) == {EPL["key"]: SAYS}
    for place in (lambda p: p, lambda p: p["event"], lambda p: p["market"], lambda p: p["outcome"]):
        _changed(provider, "/resolve", lambda data, place=place: place(data["picks"][0]).update({A_PART: 1}))
        assert _refused(_check(desk, EPL, CITY)) == {EPL["key"]: SAYS}


def test_the_beginning_of_a_key_in_a_match_or_a_plan_is_enough(desk, provider):  # noqa: F811
    _changed(provider, "/events/search", lambda data: data["results"][0]["events"][0].update(league="England. FA Cup mbc_live_..."))
    assert _refused(_check(desk, EPL, CITY)) == {EPL["key"]: SAYS}
    _changed(provider, "/resolve", lambda data: data["picks"][1]["event"].update(league="England. FA Cup MBC_live_..."))
    assert _refused(_check(desk, EPL, CITY)) == {CITY["key"]: SAYS}


def test_beside_the_matches_it_stops_no_check(desk, provider):  # noqa: F811
    """What no check looks at is left out, and the check goes on."""
    for path in ("/events/search", "/resolve"):
        for beside in ({"request_id": f"req_{A_PART}"}, {"meta": {"key": A_PART}}, {A_PART: [1]}, {"billing": {"key": [A_PART]}},
                       {"a": A_PART}):
            _changed(provider, path, lambda data, beside=beside: data.update(beside))
            done = _check(desk, EPL, CITY)
            assert done.review and done.problems == () and _traces(done) == [], (path, beside)


@pytest.mark.parametrize("figures", ["203001", "200000", "0105T2", "030010520000", "20300105T200000Z"])
def test_a_key_with_the_figures_of_a_time_stops_nothing(provider, figures):  # noqa: F811
    """A time is never shown or saved as the provider wrote it, only what it stands for. So its figures are nobody's key."""
    key = f"mbc_test_x7Rk{figures}Qw9z"
    clock = Clock()
    clock.now = NOW
    desk = W.BookingDesk(C.ManageBetCodes(key), lambda: None, new_ledger(), clock)
    review = _review(desk, EPL, CITY)
    assert [f"{x.kickoff:%Y-%m-%d %H:%M}" for x in review.lines] == ["2030-01-05 20:00"] * 2
    provider.answers = {"/book": requests.ReadTimeout("x")}
    lost = desk.generate(review, _yes(review), review.fingerprint)
    row = {"operation_id": "op_7", "action": "book", "status": "succeeded", "target": {"key": BOOK}, "destination_code": "TEST5",
           "credits": 2, "created_at": "2030-01-05T12:00:02.030105Z"}
    provider.answers = {"/operations": Answer(200, {"items": [row]})}
    clock.now = NOW + timedelta(minutes=30)
    assert desk.look_up(lost)[0].status == L.CREATED
    # in another place or another form it is a text like any other
    clock.now = NOW
    for place, text in (("league", "2030-01-05T20:00:00Z"), ("kickoff", "20300105T200000Z"),
                        ("kickoff", f"2030-01-05T20:00:00Z {figures}")):
        _changed(provider, "/events/search", lambda data, new={place: text}: data["results"][0]["events"][0].update(new))
        assert _refused(_check(desk, EPL, CITY)) == {EPL["key"]: SAYS}, (place, text)


def test_a_paid_request_whose_answer_lost_something_says_so(desk, provider):  # noqa: F811
    """The code exists and is saved. But the app could not compare all of the answer with the picks, so the owner has to."""
    says = ("A text in the provider's answer that looks like the API key was left out, so the app could not compare all of it. "
            "Compare every pick before you use the code.")
    for change, warned in (({"failures": A_PART}, True), ({"total_odds": f"9.99 {A_PART}"}, True), ({"failures": {A_PART: 1}}, True),
                           ({"note": "mbc_live_..."}, True), ({}, False), ({"request_id": f"req_{A_PART}"}, False)):
        paid = _book(desk, provider, lambda body, change=change: Answer(201, provider.book(body, **change)))
        assert (paid.status, paid.code, says in paid.warnings) == (L.CREATED, "TEST5", warned), change
        assert _traces(paid, provider.github.text) == []


def test_a_look_up_still_sees_that_an_entry_is_for_another_bookmaker(provider):  # noqa: F811
    clock = Clock()
    clock.now = NOW
    desk = W.BookingDesk(C.ManageBetCodes("mbc_test_D9sVYyUsTARGETXeGo89DO"), lambda: None, new_ledger(), clock)
    lost = _book(desk, provider, requests.ReadTimeout("x"))
    clock.now, row = NOW + timedelta(minutes=30), {"action": "book", "status": "succeeded", "destination_code": "TEST5"}
    row["created_at"] = (NOW + timedelta(seconds=2)).isoformat()
    for target, status in (("sportybet", L.UNKNOWN), (BOOK, L.CREATED)):
        provider.answers = {"/operations": Answer(200, {"items": [{**row, "target": {"key": target}}]})}
        assert desk.look_up(lost)[0].status == status


def test_a_look_up_with_a_second_list_still_is_not_one_entry(desk, provider):  # noqa: F811
    lost = _book(desk, provider, requests.ReadTimeout("x"))
    row = {"operation_id": "op_7", "action": "book", "status": "succeeded", "target": {"key": BOOK}, "destination_code": "TEST5",
           "created_at": (lost.at + timedelta(seconds=2)).isoformat()}
    for name in ("more", A_PART, FAKE[:14]):
        provider.answers = {"/operations": Answer(200, {"items": [row], name: [{**row, "destination_code": "OTHER"}]})}
        found, said = _desk(NOW + timedelta(minutes=30)).look_up(lost)
        assert (found.status, said) == (L.UNKNOWN, "The provider's answer doesn't settle it.")


# ---------------------------------------------------------------- on the page
MINE = {**SECRETS, "MBC_API_KEY": FAKE}


def _page(monkeypatch, fixtures, path, answer):  # noqa: F811
    """The page after a tap on "Check", with this answer in one place."""
    fixtures.answers = {path: answer}
    at = _open(monkeypatch, secrets=MINE)
    at.button(key="bc_check").click().run()
    return at


def _ask_for_the_code(at) -> None:
    _tick(at, "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()


def _clean(at, fixtures, capfd, caplog) -> str:  # noqa: F811
    """The page's text, after a look for the key at all the places where it could have been left."""
    out = capfd.readouterr()
    assert not at.exception
    assert _traces(_text(at), _session(at), out.out, out.err, caplog.text, b" ".join(fixtures.github.versions).decode()) == []
    return _text(at)


@pytest.mark.parametrize("name", ["in capitals", "without its beginning", "its second half", "backwards", "in hexadecimal", "its sha256"])
def test_a_failed_check_shows_no_part_of_the_key(monkeypatch, fixtures, capfd, caplog, name):  # noqa: F811
    form = FORMS[name]
    error = {"code": "invalid_key", "message": f"Unknown key {form}", "request_id": f"req_{form}", "details": {form: form}}
    at = _page(monkeypatch, fixtures, "/events/search", Headed(401, {"error": error}, X_Request_ID=f"req_{form}"))
    text = _clean(at, fixtures, capfd, caplog)
    assert "did not accept the API key" in at.error[0].value and "/book" not in fixtures.paths()
    assert "Step: Event search · HTTP status: 401 · Answer: valid JSON · Error code: invalid_key" in text
    assert "Request number" not in text and "Left out: text that looks like the API key" in text


def test_a_failed_check_still_shows_the_providers_own_request_number(monkeypatch, fixtures, capfd, caplog):  # noqa: F811
    error = {"code": "invalid_key", "message": "Send a key: mbc_live_...", "request_id": SAFE, "details": {}}
    text = _clean(_page(monkeypatch, fixtures, "/resolve", Answer(401, {"error": error})), fixtures, capfd, caplog)
    assert f"Error code: invalid_key · Request number: {SAFE}" in text and "Left out" not in text


def test_a_pick_beside_a_part_of_the_key_is_refused_by_name(monkeypatch, fixtures, capfd, caplog):  # noqa: F811
    def resolve(body):
        data = fixtures.resolve(body)
        data["picks"][0]["market"]["display"], data["picks"][0]["event"]["league"] = f"Total {A_PART}", A_PART.upper()
        return Answer(200, data)
    at = _page(monkeypatch, fixtures, "/resolve", resolve)
    text = _clean(at, fixtures, capfd, caplog)
    assert SAYS.replace("'", "&#x27;") in text and "1 of 2 picks passed · Left out: text that looks like the API key" in text
    assert not [b for b in at.button if str(b.key).startswith("bc_generate_")] and "/book" not in fixtures.paths()


def test_the_review_and_the_code_show_no_part_of_the_key(monkeypatch, fixtures, capfd, caplog):  # noqa: F811
    """The provider repeats a part of the key beside all that the app needs: the booking goes on, without those texts."""
    def resolve(body):
        form = SECRET[3:19].upper()
        return Answer(200, {**fixtures.resolve(body), "request_id": f"req_{form}", "note": {form: form}, "summary": {"of": [form]}})

    def book(body):
        form = SECRET[5:25].upper()
        return Answer(201, {**fixtures.book(body), "request_id": f"req_{form}", "key": form, "billing": {"price": 2, "of": form}})
    at = _page(monkeypatch, fixtures, "/resolve", resolve)
    assert "The League" in _clean(at, fixtures, capfd, caplog)
    fixtures.answers["/book"] = book
    _ask_for_the_code(at)
    text = _clean(at, fixtures, capfd, caplog)
    assert [c.value for c in at.code] == ["TEST5"] and "request number" not in text and fixtures.paths().count("/book") == 1
    _restart()
    assert "TEST5" in _clean(_open(monkeypatch, secrets=MINE), fixtures, capfd, caplog)


def test_the_number_of_a_paid_request_is_shown_and_saved(monkeypatch, fixtures, capfd, caplog):  # noqa: F811
    at = _page(monkeypatch, fixtures, "/book", lambda body: Answer(201, {**fixtures.book(body), "request_id": SAFE}))
    _ask_for_the_code(at)
    assert f"request number: {SAFE}" in _clean(at, fixtures, capfd, caplog) and new_ledger().records()[0].request_id == SAFE


@pytest.mark.parametrize("form", [FAKE.upper(), SECRET, SECRET[:16], FAKE.encode().hex()])
def test_a_code_that_looks_like_the_key_is_not_shown_and_the_picks_stay_blocked(monkeypatch, fixtures, capfd, caplog, form):  # noqa: F811
    at = _page(monkeypatch, fixtures, "/book", lambda body: Answer(201, fixtures.book(body, code=form)))
    _ask_for_the_code(at)
    assert "Outcome unknown" in _clean(at, fixtures, capfd, caplog) and not at.code and at.button(key="bc_check").disabled
    _long_ago(monkeypatch, fixtures)
    at = _open(monkeypatch, secrets=MINE)
    fixtures.answers = {"/operations": Headed(500, {"error": {"code": "internal_error", "request_id": form}}, X_Request_ID=f"req_{form}")}
    _button(at, "bc_look_").click().run()
    text = _clean(at, fixtures, capfd, caplog)
    assert "This look-up changed nothing." in text and "Left out: text that looks like the API key" in text and "Outcome unknown" in text
    assert fixtures.paths().count("/book") == 1 and new_ledger().records()[0].status == L.UNKNOWN


def test_what_an_earlier_version_of_the_app_saved_is_not_shown_either(monkeypatch, fixtures, capfd):  # noqa: F811
    """The record itself is not changed by that."""
    good = L.Record("a", 1, BOOK, ("Over 2.5 · Arsenal vs Everton",), "3.61", NOW, "n", L.CREATED, code="TEST5", request_id=SAFE,
                    total_odds="3.61")
    old = [replace(good, booking=str(i), request_id=form, operation_id=f"op_{form}", code=f"CODE{i}", warnings=(form, "A warning."))
           for i, form in enumerate((FAKE.upper(), SECRET, f"req_{SECRET[2:10]}"))]
    told = replace(good, booking="b", status=L.FAILED, request_id="",
                   message=f"Manage Bet Codes answered with an error ({SECRET[:10].lower()}).")
    fixtures.github.versions.append(L._dump([good, *old, told]).encode())
    before = fixtures.github.text
    at = _open(monkeypatch, secrets=MINE)
    text = _text(at)
    assert not at.exception and sorted(c.value for c in at.code) == ["CODE0", "CODE1", "CODE2", "TEST5"]
    assert _traces(text, _session(at), *capfd.readouterr()) == [] and text.count("request number: ") == 1 and SAFE in text
    assert "A warning." in text and "No code" in text and fixtures.github.text == before
