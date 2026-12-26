"""What the app makes of a surprise after the payment (nba_edge/booking/client.py, workflow.py, ledger.py).

A code costs credits, and no real answer with a code has been seen yet. So whatever comes back, the owner has to learn of it: a code that
was paid for is shown, also if saving it goes wrong, and of an answer that does not clearly bring one the app tells what was in it. A
request whose outcome is not known stays blocked all the while.

Everything here is made up, and the provider and GitHub are the stand-ins of test_booking_codes: no test uses the network.
"""

from __future__ import annotations

import _pydecimal
import json
from datetime import timedelta
from decimal import Decimal
from unittest.mock import Mock

import pytest
import requests

from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import workflow as W
from tests.test_booking_codes import (BOOK, EPL, KEY, NBA, NOW, Answer, _review, _yes, desk, new_desk, new_ledger,  # noqa: F401
                                      provider)
from tests.test_booking_page import _button, _open, _restart, _started_anew, _text, _tick, fixtures  # noqa: F401
from tests.test_booking_search_results import _check, _plan, _refused

LATER = NOW + timedelta(minutes=30)
HALF = "\ud83c"                                               # of an emoji that was cut in two


def _pay(desk, provider, answer=None, after=0, **changes) -> L.Record:  # noqa: F811 - the imported fixtures' names
    """One paid request. ``changes``: to the answer that the provider's documentation shows; ``answer``: instead of it."""
    review = _review(desk)
    provider.answers["/book"] = answer or (lambda body: Answer(201, provider.book(body, **changes)))
    done = desk.generate(review, _yes(review, after_attempt=after), review.fingerprint)
    provider.answers.clear()
    return done


def _empty(provider) -> None:  # noqa: F811
    provider.github.versions[:] = [L._dump([]).encode()]


def _blocked(provider) -> None:  # noqa: F811
    """No second request for these picks, by this process or a new one."""
    paid, restarted = provider.paths().count("/book"), new_desk()
    review = _review(restarted)
    for yes in (_yes(review), _yes(review, after_attempt=1, another=True)):
        with pytest.raises(L.UnresolvedRequest):
            restarted.generate(review, yes, review.fingerprint)
    assert provider.paths().count("/book") == paid


@pytest.fixture(params=["as it is", "without the module in C"])
def python(request, monkeypatch) -> None:
    """Python's decimal numbers come from a module in C. A build without it takes one in Python: that of GitHub's tests does, and the live
    app's may. The two differ: only the second one gives up at 4300 digits, with an error that is not a decimal one."""
    if request.param != "as it is":
        for name in ("Decimal", "InvalidOperation"):
            monkeypatch.setattr(W, name, getattr(_pydecimal, name))


# ---------------------------------------------------------------- combined odds that nobody can work with
@pytest.mark.parametrize("total", ["1E+9999999", "-1E+9999999", "1E-9999999", "1E+400", 1e300, 10 ** 30, "0", -3.61, "3.5919", "3.6281"])
def test_a_code_is_shown_whatever_its_combined_odds_are(desk, provider, python, total):  # noqa: F811
    """The first one stopped the page with a program error: the code was paid for, and the record still said "sending"."""
    done = _pay(desk, provider, total_odds=total)
    assert (done.status, done.code, done.total_odds) == (L.CREATED, "TEST5", str(Decimal(str(total))))
    assert done.warnings == (f"The provider gives combined odds of {done.total_odds}, not the 3.61 you confirmed.",)
    assert new_ledger().records() == [done]


@pytest.mark.parametrize("total", ["3.61", 3.61, "3.610", "3.62", "3.62805", "3.59195"])
def test_combined_odds_that_fit_bring_no_warning(desk, provider, python, total):  # noqa: F811
    """Half a percent either way, as before: the provider may round in another way."""
    done = _pay(desk, provider, total_odds=total)
    assert (done.status, done.total_odds, done.warnings) == (L.CREATED, str(total), ())


@pytest.mark.parametrize("total", ["x", "", " ", None, "NaN", "sNaN", "-Infinity", True, [], {}])
def test_combined_odds_that_are_no_number_are_left_out(desk, provider, python, total):  # noqa: F811
    done = _pay(desk, provider, total_odds=total)
    assert (done.status, done.code, done.total_odds, done.warnings) == (L.CREATED, "TEST5", "", ())


@pytest.mark.parametrize(("total", "short"), [
    ("9" * 41, "1.00E+41"), (f"0.{'1' * 60}", "1.11E-1"), (f"7{'0' * 999}", "7.00E+999"), (f"-3.61{'0' * 60}", "-3.61E+0")],
    ids=["41 signs", "62 signs", "1000 signs", "65 signs"])
def test_combined_odds_with_a_lot_of_digits_are_told_in_short(desk, provider, python, total, short):  # noqa: F811
    """All of them would only fill the record, which GitHub no longer hands out when it is too long."""
    done = _pay(desk, provider, total_odds=total)
    assert (done.status, done.code, done.total_odds) == (L.CREATED, "TEST5", short) and len(provider.github.text) < 2_000
    assert done.warnings == (f"The provider gives combined odds of {short}, not the 3.61 you confirmed.",)
    for zeros in (60, 996):
        _empty(provider)
        done = _pay(desk, provider, total_odds=f"3.61{'0' * zeros}")
        assert (done.total_odds, done.warnings) == ("3.61E+0", ())


@pytest.mark.parametrize("total", [f"3.61{'0' * 997}", "9" * 4300, "9" * 4301, f"7{'0' * 1_000_000}", f"1E+{'9' * 4301}"],
                         ids=["1001 signs", "4300 digits", "4301 digits", "a million digits", "an exponent of 4301 digits"])
def test_a_total_of_more_than_a_thousand_signs_is_no_number(desk, provider, python, total):  # noqa: F811
    """The three last ones stopped the page with a program error on GitHub's build of Python, and the code that was paid for was gone."""
    done = _pay(desk, provider, total_odds=total)
    assert (done.status, done.code, done.total_odds, done.warnings) == (L.CREATED, "TEST5", "", ())
    assert new_ledger().records() == [done] and len(provider.github.text) < 2_000


@pytest.mark.parametrize("zeros", [998, 4299, 4300, 100_000])
def test_a_price_or_a_line_of_more_than_a_thousand_signs_refuses_the_pick(desk, provider, python, zeros):  # noqa: F811
    """In a check. A line is refused as well where the market has none (NBA): it must not count as "no line" because it can't be read."""
    for field, value in (("outcome", {"odds": f"1.9{'0' * zeros}"}), ("market", {"line": f"2.5{'0' * zeros}"})):
        _plan(provider, lambda data, field=field, value=value: [x[field].update(value) for x in data["picks"]])
        says = _refused(_check(desk, EPL, NBA))
        assert set(says) == {EPL["key"], NBA["key"]}
        assert all(("no usable odds" if field == "outcome" else "another market, line or selection") in x for x in says.values()), says
    _plan(provider, lambda data: data["picks"][0]["market"].update(line="2.5000"))                       # a normal one still counts
    assert _check(desk, EPL, NBA).problems == () and "/book" not in provider.paths()


# ---------------------------------------------------------------- a code that nobody can use
@pytest.mark.parametrize("code", [HALF, f"AB{HALF}CD", f"TEST5{HALF}", "\udde9TEST5", "A" * 101, "9" * 1_500_000])
def test_a_code_that_can_not_be_shown_leaves_the_outcome_unknown(desk, provider, code):  # noqa: F811
    """Half of a character can't be written, so saving it was a program error. A code of a million signs would have filled the record."""
    done = _pay(desk, provider, code=code)
    assert (done.status, done.code) == (L.UNKNOWN, "") and "may or may not have been created" in done.message
    assert new_ledger().records() == [done] and len(provider.github.text) < 2_000 and code[:60] not in repr(done)
    _blocked(provider)
    row = {"operation_id": "op_7", "action": "book", "status": "succeeded", "target": {"key": BOOK}, "credits": 2,
           "created_at": "2030-01-05T12:00:02Z"}
    provider.answers["/operations"] = Answer(200, {"items": [{**row, "destination_code": code}]})
    found, said = new_desk(now=LATER).look_up(done)                       # the same code again
    assert (found.status, found.code) == (L.UNKNOWN, "") and "destination_code: a text" in said.details.note
    provider.answers["/operations/op_7"] = Answer(200, {**row, "destination_code": " TEST5 "})
    assert new_desk(now=LATER).look_up(found)[0].code == "TEST5"          # by the number that the first look-up has brought


def test_an_unusual_code_is_shown_with_a_warning_as_before(desk, provider):  # noqa: F811
    for code in ("AB-12", "a code", "Łódź", "\U0001f1ec\U0001f1ed", "A" * 100, "x\u200b"):
        _empty(provider)
        done = _pay(desk, provider, code=code)
        assert (done.status, done.code, done.warnings) == (L.CREATED, code, (W.NOTES["code"],)), code


# ---------------------------------------------------------------- an answer that does not clearly bring a code
FACTS = "Details for support · Step: Booking · "


@pytest.mark.parametrize(("answer", "named", "facts"), [
    ({"success": False, "code": "TEST5"}, True, "HTTP status: 201 · Answer: valid JSON · Note: success: False, code: a text"),
    ({"code": "TEST5", "ok": True}, True,
     "HTTP status: 201 · Answer: valid JSON · Missing: success · Other fields: ok · Note: success: nothing, code: a text"),
    ({"success": "true", "code": "TEST5"}, True, "HTTP status: 201 · Answer: valid JSON · Note: success: true, code: a text"),
    ({"success": True, "booking_code": "TEST5"}, False,
     "HTTP status: 201 · Answer: valid JSON · Missing: code · Other fields: booking_code · Note: success: True, code: nothing"),
    ({"success": True, "code": 12345}, False, "HTTP status: 201 · Answer: valid JSON · Note: success: True, code: a number"),
    ({"success": True, "code": ["TEST5"]}, False, "HTTP status: 201 · Answer: valid JSON · Note: success: True, code: a list"),
    ({"success": None, "code": "raw <b>text</b>"}, False,
     "HTTP status: 201 · Answer: valid JSON · Missing: success · Note: success: nothing, code: a text"),
    ({}, False, "HTTP status: 201 · Answer: valid JSON · Missing: success, code · Note: success: nothing, code: nothing"),
    ([{"code": "TEST5"}], False, "HTTP status: 201 · Answer: valid JSON · Note: a list instead of an object"),
    (None, False, "HTTP status: 201 · Answer: not valid JSON")])
def test_an_unclear_answer_says_what_was_in_it(desk, provider, answer, named, facts):  # noqa: F811
    """One of the few codes of a free account may hang on it. It is no success, and the picks stay blocked, but the code that it names is
    not kept from the owner, and what was different is told, by the names of fields only."""
    done = _pay(desk, provider, Answer(201, answer))
    assert (done.status, done.code, done.message) == (L.UNKNOWN, "", C.UNKNOWN)
    says = ("The answer names the code TEST5, but does not say that it was made. Look it up before you use it.",) if named else ()
    assert done.warnings == (*says, f"{FACTS}{facts}")
    assert new_ledger().records() == [done] == W.saved(new_desk()) and "raw" not in repr(done)
    _blocked(provider)


def test_an_answer_that_is_a_plain_error_or_none_at_all_needs_no_facts(desk, provider):  # noqa: F811
    """Those are documented, or nothing is known about them."""
    for answer in (requests.ReadTimeout("x"), Answer(504, {"error": {"code": "outcome_unknown"}}), Answer(500, None), Answer(302, {}),
                   Answer(409, {"error": {"code": "idempotency_conflict"}}), Answer(422, {"error": {"code": "odds_changed"}})):
        _empty(provider)
        assert _pay(desk, provider, answer).warnings == ()


def test_beside_a_part_of_the_key_no_fact_is_told(desk, provider):  # noqa: F811
    """As for every other step: nobody can tell what else such an answer holds."""
    for answer in ({"code": "TEST5", "note": KEY}, {"success": True, "code": KEY}, {"code": "TEST5", "x": KEY[9:20]}):
        _empty(provider)
        done = _pay(desk, provider, Answer(201, answer))
        assert (done.status, done.message, done.warnings) == (L.UNKNOWN, C.UNUSED, (W.NOTES["key"],))
        assert KEY[9:15] not in repr(done) + provider.github.text and "TEST5" not in repr(done)


def test_the_named_code_can_be_looked_up_and_is_the_one_that_counts(desk, provider):  # noqa: F811
    done = _pay(desk, provider, Answer(201, {"code": "TEST5"}))
    row = {"action": "book", "status": "succeeded", "target": {"key": BOOK}, "credits": 2, "created_at": "2030-01-05T12:00:02",
           "destination_code": "TEST6"}
    provider.answers["/operations"] = Answer(200, {"items": [row]})
    found, _said = new_desk(now=LATER).look_up(done)
    assert (found.status, found.code) == (L.CREATED, "TEST6") and found.warnings == (*done.warnings, W.NOTES["found"])


# ---------------------------------------------------------------- when saving it goes wrong
NOT_SAVED = ("This outcome could not be saved in the booking record. Until you look it up, these picks stay blocked. Copy the code now.",)


class Deep(Answer):
    """An answer of GitHub that is nested so deeply that Python's reader gives up."""

    def json(self):
        return json.loads(f"{'[' * 100_000}{']' * 100_000}")


def _same(answer):
    return answer


def test_an_absurd_answer_of_github_before_the_request_sends_nothing(desk, provider):  # noqa: F811
    """It was a program error. Nothing had been sent then either."""
    for gets, puts in (([Deep()], []), ([], [lambda answer: Deep()]), ([_same, _same, *[Deep()] * 3], [])):
        _empty(provider)
        review = _review(desk)
        provider.github.answers.update(GET=list(gets), PUT=list(puts))
        try:
            done = desk.generate(review, _yes(review), review.fingerprint)
        except L.LedgerUnavailable as e:
            done = e
        provider.github.answers.update(GET=[], PUT=[])
        if puts:                                              # it was saved all the same, and the app has read it back
            assert done.status == L.CREATED
        else:
            assert "Nothing is paid without it" in str(done) or "no code was requested" in str(done)
            assert "/book" not in provider.paths()
        provider.calls.clear()


@pytest.mark.parametrize("gets", [[_same, _same, _same, Deep()], [_same, _same, _same, *[Deep()] * 5]], ids=["once", "always"])
def test_an_absurd_answer_of_github_after_the_payment_hides_no_code(desk, provider, gets):  # noqa: F811
    provider.github.answers["GET"] = list(gets)
    done = _pay(desk, provider)
    assert (done.status, done.code) == (L.CREATED, "TEST5") and done.warnings == (NOT_SAVED if len(gets) > 4 else ())
    [saved] = new_ledger().records()
    assert saved.status == (L.SENDING if len(gets) > 4 else L.CREATED) and provider.paths().count("/book") == 1


def test_a_record_that_is_nested_absurdly_can_not_be_read(provider):  # noqa: F811
    provider.github.versions.append(f"{'[' * 100_000}{']' * 100_000}".encode())
    with pytest.raises(L.LedgerUnavailable, match="can't be read, so nothing is paid"):
        new_ledger().records()


def test_whatever_goes_wrong_while_saving_the_code_is_shown(desk, provider, monkeypatch):  # noqa: F811
    """A program error there would have shown an error page instead of what was paid for."""
    for problem in (RuntimeError("a mistake"), TypeError("x"), RecursionError("x"), MemoryError("x"), L.LedgerUnavailable("x")):
        monkeypatch.setattr(desk.ledger, "finish", Mock(side_effect=problem))
        _empty(provider)
        done = _pay(desk, provider)
        assert (done.status, done.code, done.warnings) == (L.CREATED, "TEST5", NOT_SAVED)
        [saved] = new_ledger().records()
        assert saved.status == L.SENDING                      # and it blocks these picks until the look-up
        _blocked(provider)


@pytest.mark.parametrize("problem", [ValueError("x"), TypeError("x"), OverflowError("x"), RecursionError("x"), MemoryError("x")], ids=repr)
def test_whatever_goes_wrong_with_the_rest_of_the_answer_the_code_is_shown(desk, provider, monkeypatch, problem):  # noqa: F811
    """There is always one more surprise. It costs what is told beside the code, never the code: that is shown, saved, and counts."""
    monkeypatch.setattr(W, "_count", Mock(side_effect=problem))
    done = _pay(desk, provider)
    assert (done.status, done.code, done.verified, done.warnings) == (L.CREATED, "TEST5", None, (W.NOTES["rest"],))
    assert new_ledger().records() == [done] == W.saved(new_desk())
    review = _review(desk)
    with pytest.raises(L.AlreadyRequested, match="already"):
        desk.generate(review, _yes(review, after_attempt=1), review.fingerprint)
    assert provider.paths().count("/book") == 1
    _empty(provider)
    done = _pay(desk, provider, code=" TEST5 ", note=f"for {KEY[9:20]}")            # a part of the API key keeps its own warning
    assert (done.code, done.warnings) == ("TEST5", (W.NOTES["rest"], W.NOTES["key"])) and KEY[9:15] not in provider.github.text


def test_a_failure_that_can_not_be_saved_is_told_too(desk, provider, monkeypatch):  # noqa: F811
    monkeypatch.setattr(desk.ledger, "finish", lambda *a, **k: 1 / 0)
    done = _pay(desk, provider, Answer(422, {"error": {"code": "odds_changed"}}))
    assert done.status == L.FAILED and "odds have changed" in done.message and "Copy the code now" not in done.warnings[0]


# ---------------------------------------------------------------- on the page
def _generate(at) -> None:
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()


def test_the_page_shows_a_code_with_absurd_combined_odds(monkeypatch, fixtures):  # noqa: F811
    fixtures.answers["/book"] = lambda body: Answer(201, fixtures.book(body, total_odds="1E+9999999"))
    at = _open(monkeypatch)
    _generate(at)
    for _ in range(2):
        assert not at.exception and [c.value for c in at.code] == ["TEST5"]
        assert "The provider gives combined odds of 1E+9999999" in _text(at)
        _restart()
        at = _open(monkeypatch)
    assert fixtures.paths().count("/book") == 1


def test_the_page_names_the_code_of_an_unclear_answer_and_keeps_the_block(monkeypatch, fixtures):  # noqa: F811
    fixtures.answers["/book"] = Answer(201, {"code": "TEST5", "ok": True})
    at = _open(monkeypatch)
    _generate(at)
    for _ in range(2):                                        # also after a restart: it is in the record
        text = _text(at)
        assert not at.exception and not at.code and "Outcome unknown" in text and "These picks are blocked" in text
        assert "The answer names the code TEST5, but does not say that it was made" in text
        assert "Missing: success · Other fields: ok" in text and _button(at, "bc_look_") is not None
        _restart()
        at = _open(monkeypatch)
    assert fixtures.paths().count("/book") == 1


def test_the_page_stays_open_after_a_code_with_half_a_character(monkeypatch, fixtures):  # noqa: F811
    fixtures.answers["/book"] = lambda body: Answer(201, fixtures.book(body, code=f"TEST5{HALF}"))
    at = _open(monkeypatch)
    _generate(at)
    assert not at.exception and not at.code and "Outcome unknown" in _text(at) and "TEST5" not in _text(at)
