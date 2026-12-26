"""Times of the provider without a time zone: the end of its plan, and the start of a request that is looked up
(nba_edge/booking/workflow.py, client.py, answers.py).

On 2026-12-26 two checks with the real provider came to nothing although every pick had passed: "plan_id: a text, expires_at: a text". The
app could not read when the plan ends. The documentation writes that time with its zone ("2026-11-03T20:10:00Z") and says that a plan is
good for 10 minutes. So a time without a zone counts as UTC, which is Ghana time, if it lies within those minutes then, and in no other
case: every other time zone is a quarter of an hour off at least, so there is no second way to read it. A lost request has such a span
too: the provider got it when the app sent it. Whatever else can't be read is refused as before, and the details for support show how it
is written, without the time itself.

Everything here is made up, and the provider and GitHub are the stand-ins of test_booking_codes: no test uses the network.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest
import requests

from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import workflow as W
from tests.test_booking_codes import (BOOK, EPL, NBA, NOW, Answer, Clock, _refusal, _review, _yes, desk, new_desk,  # noqa: F401
                                      new_ledger, provider)
from tests.test_booking_page import _button, _long_ago, _open, _started_anew, _text, _tick, fixtures  # noqa: F401
from tests.test_booking_search_results import FOUR, _check, _plan, _refused, _results

LATER = NOW + timedelta(minutes=30)
ZONES = [n for n in range(-12 * 4, 14 * 4 + 1) if n]          # every other time zone there is, in quarters of an hour from UTC


def _no_plan(desk, provider, **change) -> C.Details:  # noqa: F811 - the imported fixtures' names
    """A plan with this change is refused, by the check and by the last look before a paid request. Nothing is asked for or saved."""
    provider.answers.clear()
    review = _review(desk)
    _plan(provider, lambda data: data.update(change))
    with pytest.raises(C.ApiError) as e:
        _check(desk, EPL, NBA)
    with pytest.raises(W.ReviewOutdated) as late:
        desk.generate(review, _yes(review), review.fingerprint)
    assert (str(late.value), late.value.details) == (str(e.value), e.value.details) and "No code was requested" in str(e.value)
    assert "/book" not in provider.paths() and new_ledger().records() == []
    return e.value.details


# ---------------------------------------------------------------- the end of a plan
@pytest.mark.parametrize(("end", "means"), [
    ("2030-01-05T12:10:00", "12:10:00"), ("2030-01-05 12:10:00", "12:10:00"), ("2030-01-05T12:09:58.765432", "12:09:58.765432"),
    ("2030-01-05 12:09:58.765432", "12:09:58.765432"), ("2030-01-05T12:09:58.7", "12:09:58.7"), ("2030-01-05T12:10", "12:10:00"),
    ("2030-01-05T12:09:58.765432109", "12:09:58.765432"),
    # with two zones: isoformat() of a time in UTC with a Z behind it
    ("2030-01-05T12:10:00+00:00Z", "12:10:00"), ("2030-01-05T12:09:58.765432+00:00Z", "12:09:58.765432")])
def test_an_end_without_a_time_zone_is_read_as_utc(desk, provider, end, means):  # noqa: F811
    """What stopped the two checks of 26 December. The last look before the paid request reads it in the same way."""
    provider.expires = end
    review = _review(desk)
    assert review.expires_at == pd.Timestamp(f"2030-01-05T{means}Z") and review.plan_id == "plan_1"
    assert "/book" not in provider.paths()                                # a check asks for no code, whatever it comes to
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.code, done.warnings) == (L.CREATED, "TEST5", ()) and provider.sent("/book")[0]["plan_id"] == "plan_2"


def test_the_two_checks_of_26_december_pass(desk, provider):  # noqa: F811
    """Four picks at 15:41 and two of them at 15:44, with the ten minutes counted from each check."""
    desk.now = clock = Clock()
    for minutes, rows in ((0, FOUR), (3, FOUR[:2])):
        clock.now = NOW + timedelta(minutes=minutes, seconds=2)
        provider.expires = f"{clock.now + timedelta(minutes=9, seconds=59):%Y-%m-%dT%H:%M:%S}.987654"
        done = _check(desk, *rows)
        assert done.problems == () and len(done.review.lines) == len(rows)
        assert clock.now + timedelta(minutes=9) < done.review.expires_at < clock.now + timedelta(minutes=10)


@pytest.mark.parametrize(("end", "good"), [
    ("12:00:00", True), ("12:00:01", True), ("12:11:00", True), ("12:11:00.000001", False), ("12:11:01", False), ("11:59:59.999999", False),
    ("11:59:00", False)])
def test_it_counts_from_now_to_eleven_minutes_from_now(desk, provider, end, good):  # noqa: F811
    """The ten minutes of the documentation, and one more for two clocks that differ."""
    for zone in ("", "+00:00Z"):
        if good:
            provider.answers.clear()
            provider.expires = f"2030-01-05T{end}{zone}"
            assert _review(desk).expires_at == pd.Timestamp(f"2030-01-05T{end}Z")
            provider.expires = "2030-01-05T12:10:00Z"
        else:
            assert "expires_at: a text like 0000-00-00T00:00:00" in _no_plan(desk, provider, expires_at=f"2030-01-05T{end}{zone}").note


def test_an_end_in_another_time_zone_is_never_taken_for_one_in_utc(desk, provider):  # noqa: F811
    """A plan with up to eleven minutes left, written in the local time of any place that is not on UTC and without saying so."""
    found = [_check(desk, EPL, NBA).review.found]
    for zone in ZONES:
        for left in (timedelta(seconds=1), timedelta(minutes=9, seconds=58), timedelta(minutes=11)):
            end = NOW + left + zone * timedelta(minutes=15)
            _plan(provider, lambda data, end=end: data.update(expires_at=f"{end:%Y-%m-%dT%H:%M:%S}"))
            with pytest.raises(C.ApiError) as e:
                desk._plan(BOOK, list(found[0]))
            minutes = (end - NOW).total_seconds() / 60
            assert e.value.details.note == ("plan_id: a text, expires_at: a text like 0000-00-00T00:00:00, in UTC "
                                            f"{minutes:+.0f} minutes from now"), (zone, left)
    assert "/book" not in provider.paths()


@pytest.mark.parametrize(("end", "told"), [
    ("2030-01-05T13:10:00", "a text like 0000-00-00T00:00:00, in UTC +70 minutes from now"),           # Nigeria's time
    ("2030-01-05 13:09:58.765432", "a text like 0000-00-00 00:00:00.000000, in UTC +70 minutes from now"),
    ("2030-01-05T11:50:00+00:00Z", "a text like 0000-00-00T00:00:00+00:00Z, in UTC -10 minutes from now"),
    ("2030-01-06T12:10:00", "a text like 0000-00-00T00:00:00, in UTC +1450 minutes from now"),
    ("0001-01-01T00:00:00", "a text like 0000-00-00T00:00:00"), ("9999-12-31T23:59:59", "a text like 0000-00-00T00:00:00"),
    ("0000-00-00T00:00:00", "a text like 0000-00-00T00:00:00"), ("2030-02-30T12:10:00", "a text like 0000-00-00T00:00:00"),
    ("2030-01-05T12:70:00", "a text like 0000-00-00T00:00:00"), ("2030-13-05T12:10:00Z", "a text like 0000-00-00T00:00:00Z"),
    ("2030-01-05T12:10:00+01:00Z", "a text like 0000-00-00T00:00:00+00:00Z"),                          # two zones that differ
    ("2030-01-05T12:10:00ZZ", "a text like 0000-00-00T00:00:00xx"), ("2030-01-05T12:10:00 WAT", "a text like 0000-00-00T00:00:00 xxx"),
    ("2030-01-05T12:10:00\n", "a text like 0000-00-00T00:00:00?"), (" 2030-01-05T12:10:00", "a text like  0000-00-00T00:00:00"),
    ("2030-01-05  12:10:00", "a text like 0000-00-00  00:00:00"), ("2030-01-05t12:10:00", "a text like 0000-00-00x00:00:00"),
    ("2030-01-05", "a text like 0000-00-00"), ("12:10:00", "a text like 00:00:00"), ("12:10", "a text like 00:00"),
    ("20300105T121000", "a text like 00000000T000000"), ("05/01/2030 12:10", "a text like 00/00/0000 00:00"),
    ("Sat, 05 Jan 2030 12:10:00", "a text like xxx, 00 xxx 0000 00:00:00"), ("1893845400", "a text like 0000000000"),
    ("2030-01-05 12:10:00.500000 +0000 UTC", "a text like 0000-00-00 00:00:00.000000 +0000 UTC"),      # as Go writes one: not read either
    ("2030-13-05 12:10 GMT", "a text like 0000-00-00 00:00 GMT"),
    ("2030-01-05T12:10:00+00:00ZZ", "a text like 0000-00-00T00:00:00+00:00xx"),
    ("in 10 minutes", "a text like xx 00 xxxxxxx"), ("PT10M", "a text like xx00x"), ("<b>10</b>", "a text like ?x?00?/x?"),
    (f"1{'a' * 39}", f"a text like 0{'x' * 39}"), (f"1{'a' * 40}", "a text"), ("ten minutes", "a text"), ("\u0661\u0660", "a text")])
def test_whatever_else_can_not_be_read_is_refused_and_told_by_its_form(desk, provider, end, told):  # noqa: F811
    """Without a figure of it or a word: only how it is written, and how far it would be from now in UTC."""
    details = _no_plan(desk, provider, expires_at=end)
    assert details.note == f"plan_id: a text, expires_at: {told}" and details.stage == C.RESOLVE and details.missing == ()


@pytest.mark.parametrize("end", [None, 1893845400, 1893845400.5, True, [], ["2030-01-05T12:10:00"], {"at": "2030-01-05T12:10:00"}])
def test_an_end_that_is_no_text_is_no_end(desk, provider, end):  # noqa: F811
    assert _no_plan(desk, provider, expires_at=end).note == f"plan_id: a text, expires_at: {C.kind(end)}"


def test_an_end_with_its_time_zone_is_what_it_says_wherever_it_lies(desk, provider):  # noqa: F811
    """As before: only a time that could be meant in several ways has to lie within the next minutes."""
    for end, utc in (("2030-01-05T13:10:00Z", "13:10"), ("2030-01-05T11:50:00+00:00", "11:50"), ("2030-01-05T13:10:00+01:00", "12:10"),
                     ("2030-01-05T12:10:00-01:00", "13:10")):
        provider.expires = end
        assert _review(desk).expires_at == pd.Timestamp(f"2030-01-05T{utc}Z")
    assert _no_plan(desk, provider, plan_id="plan\ud83c", expires_at="2030-01-05T12:10:00").note == (
        "plan_id: a text with a broken character, expires_at: a time")


def test_everything_that_is_wrong_with_a_plan_is_told_at_once(desk, provider):  # noqa: F811
    """One screenshot has to be enough: what comes behind the end has never been seen in a real answer either."""
    late, soon = "2030-01-05T13:10:00", "2030-01-05T12:10:00"
    end = "expires_at: a text like 0000-00-00T00:00:00, in UTC +70 minutes from now"
    name, status = {"name": "1xBet Ghana"}, "status: ok instead of ready"
    key = f"bookmaker.key: nothing instead of {BOOK}"
    for change, stage, note in (
            ({"expires_at": late, "status": "ok", "bookmaker": name}, C.RESOLVE, f"plan_id: a text, {end}, {status}, {key}"),
            ({"plan_id": 7, "status": "ok"}, C.RESOLVE, f"plan_id: a number, expires_at: a time, {status}"),
            ({"expires_at": late, "bookmaker": name}, C.RESOLVE, f"plan_id: a text, {end}, {key}"),
            ({"expires_at": soon, "status": "ok", "bookmaker": name}, C.VALIDATION, f"{status}, {key}"),
            ({"expires_at": soon, "status": "ok"}, C.VALIDATION, status), ({"expires_at": soon, "bookmaker": name}, C.VALIDATION, key)):
        details = _no_plan(desk, provider, **change)
        assert (details.stage, details.note) == (stage, note)


def test_an_end_that_comes_too_soon_makes_no_code(desk, provider):  # noqa: F811
    """A plan that is about to end is not used, with a time zone or without one."""
    review = _review(desk)
    for end in ("2030-01-05T12:01:00", "2030-01-05T12:00:00", "2030-01-05T12:01:00Z"):
        provider.expires = end
        with pytest.raises(W.ReviewOutdated, match="more than 10 minutes old"):
            desk.generate(review, _yes(review), review.fingerprint)
    assert "/book" not in provider.paths() and new_ledger().records() == []


def test_the_last_look_counts_from_its_own_time(desk, provider):  # noqa: F811
    """What is good at the check can be over, or too far away, when the owner has said yes."""
    provider.expires = "2030-01-05T12:10:00"
    review, clock = _review(desk), Clock()
    desk.now = clock
    for minutes, end, good in ((8, "2030-01-05T12:07:59", False), (8, "2030-01-05T12:19:01", False), (8, "2030-01-05T12:17:59", True)):
        clock.now, provider.expires = NOW + timedelta(minutes=minutes), end
        if good:
            assert desk.generate(review, _yes(review), review.fingerprint).status == L.CREATED
        else:
            with pytest.raises(W.ReviewOutdated, match="no usable plan"):
                desk.generate(review, _yes(review), review.fingerprint)
            assert "/book" not in provider.paths()


# ---------------------------------------------------------------- nothing else is read like that
def test_a_kick_off_still_needs_its_time_zone(desk, provider):  # noqa: F811
    """A match has no ten minutes to lie in: an hour off can be another match."""
    says = "The provider has this match without a kick-off the app can read, so it may be at another time. Refused."
    for text in ("2030-01-05T20:00:00", "2030-01-05 20:00:00", "2030-01-05T20:00:00+00:00Z"):
        _results(provider, lambda results, text=text: [r["events"][0].update(kickoff=text) for r in results] and None)
        assert _refused(_check(desk, EPL, NBA)) == {EPL["key"]: says, NBA["key"]: says}


@pytest.mark.parametrize(("figures", "time"), [
    ("203001", "2030-01-05 12:10:00"), ("121000", "2030-01-05 12:10:00"), ("0105T12", "2030-01-05T12:10:00"),
    ("5T1210", "2030-01-05T12:10"), ("20300105T121000", "2030-01-05T12:10:00"), ("058765", "2030-01-05T12:09:05.8765"),
    ("121000", "2030-01-05T12:10:00+00:00Z")])
def test_a_key_with_the_figures_of_such_a_time_stops_nothing(provider, figures, time):  # noqa: F811
    """These times, too, are never shown or saved as the provider wrote them, so their figures are nobody's key."""
    provider.expires, clock = time, Clock()
    own = W.BookingDesk(C.ManageBetCodes(f"mbc_test_x7Rk{figures}Qw9z"), lambda: None, new_ledger(), clock)
    review = _review(own)
    provider.answers["/book"] = requests.ReadTimeout("x")
    lost = own.generate(review, _yes(review), review.fingerprint)
    assert (lost.status, lost.warnings) == (L.UNKNOWN, ())
    row = {"action": "book", "status": "succeeded", "target": {"key": BOOK}, "destination_code": "TEST5", "credits": 2,
           "created_at": time}
    provider.answers, clock.now = {"/operations": Answer(200, {"items": [row]})}, LATER
    found, _said = own.look_up(lost)
    assert (found.status, found.code) == (L.CREATED, "TEST5") and not [x for x in found.warnings if "API key" in x]


# ---------------------------------------------------------------- the start of a request that is looked up
def _lost(desk, provider) -> L.Record:  # noqa: F811
    provider.answers["/book"] = requests.ReadTimeout("x")
    review = _review(desk)
    lost = desk.generate(review, _yes(review), review.fingerprint)
    provider.answers.clear()
    assert (lost.status, lost.at) == (L.UNKNOWN, NOW)
    return lost


def _row(**changes) -> dict:
    return {"operation_id": "op_7", "request_id": "req_1", "action": "book", "status": "succeeded", "target": {"key": BOOK},
            "destination_code": "TEST5", "credits": 2, "created_at": "2030-01-05T12:00:02Z", **changes}


def _look(provider, lost, answer, now=LATER):  # noqa: F811
    provider.answers["/operations"] = answer
    return new_desk(now=now).look_up(lost)


@pytest.mark.parametrize(("time", "good"), [
    ("12:00:02", True), ("12:00:02.587654", True), ("11:58:00", True), ("12:10:00", True), ("11:57:59.999999", False),
    ("12:10:00.000001", False), ("13:00:02", False), ("11:00:02", False), ("12:15:02", False), ("11:45:02", False)])
def test_a_lost_request_is_found_by_a_time_without_a_zone(desk, provider, time, good):  # noqa: F811
    """From two minutes before the app sent it to ten minutes after: every other time zone would lie elsewhere. The list of entries is that
    of the request's own key, and still an entry of another time settles nothing, with a time zone or without one."""
    lost = _lost(desk, provider)
    for form in (f"2030-01-05T{time}", f"2030-01-05 {time}", f"2030-01-05T{time}+00:00Z", f"2030-01-05T{time}Z"):
        provider.github.versions[:] = [L._dump([lost]).encode()]
        done, said = _look(provider, lost, Answer(200, {"items": [_row(created_at=form)]}))
        if good:
            assert (done.status, done.code) == (L.CREATED, "TEST5") and said == "The code had been created."
        else:
            assert done == lost and said == "The provider's answer doesn't clearly belong to this request, so it is not used."
            assert ("in UTC " in said.details.note) == (form != f"2030-01-05T{time}Z") and "minutes from the request" in said.details.note
    assert provider.paths().count("/book") == 1


def test_a_request_that_failed_is_found_in_the_same_way(desk, provider):  # noqa: F811
    lost = _lost(desk, provider)
    done, said = _look(provider, lost, Answer(200, {"items": [
        _row(status="failed", destination_code=None, created_at="2030-01-05T12:00:02.123987")]}))
    assert (done.status, said) == (L.FAILED, "No code had been created.")
    review = _review(desk)                                                # and only now a new request is possible, with a new yes
    assert desk.generate(review, _yes(review, after_attempt=1), review.fingerprint).status == L.CREATED


@pytest.mark.parametrize("time", [
    "0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-12:00", "0000-01-01T00:00:00Z", "0001-01-01T00:00:00Z", "0001-01-01T00:00:00",
    "9999-12-31T23:59:59", "0000-00-00T00:00:00", "2030-02-30T12:00:02", "+200000-01-01T00:00:00Z", "soon", "", " ", None, 0, 1893844802,
    True, [], {}, ["2030-01-05T12:00:02"]], ids=repr)
def test_a_time_that_no_request_can_have_settles_nothing(desk, provider, time):  # noqa: F811
    """The first two stopped the page with a program error: in Ghana time they lie outside the years that can be compared."""
    lost = _lost(desk, provider)
    done, said = _look(provider, lost, Answer(200, {"items": [_row(created_at=time)]}))
    assert done == lost and said == "The provider's answer doesn't clearly belong to this request, so it is not used."
    done, said = _look(provider, lost, Answer(200, {"items": [{k: x for k, x in _row().items() if k != "created_at"}]}))
    assert done == lost and "created_at: nothing" in said.details.note and said.details.missing == ("created_at",)


@pytest.mark.parametrize(("change", "note"), [
    ({"created_at": "2030-01-05T13:00:02"}, "created_at: a text like 0000-00-00T00:00:00, in UTC +60 minutes from the request"),
    ({"created_at": "2030-01-05T13:00:02Z"}, "created_at: +60 minutes from the request"),
    ({"created_at": "0001-01-01T00:00:00+14:00"}, "created_at: a time in the year 0"),
    ({"created_at": 1893844802}, "created_at: a number"), ({"created_at": "at 12"}, "created_at: a text like xx 00"),
    ({"action": "convert"}, "action: convert instead of book"), ({"target": {"key": "bet9ja"}}, f"target.key: bet9ja instead of {BOOK}"),
    ({"action": None, "target": {"key": 5}, "created_at": None},
     f"action: nothing instead of book; target.key: 5 instead of {BOOK}; created_at: nothing")])
def test_an_entry_that_is_not_this_request_is_told_by_what_differs(desk, provider, change, note):  # noqa: F811
    lost = _lost(desk, provider)
    done, said = _look(provider, lost, Answer(200, {"items": [_row(**change)], "request_id": "req_5"}))
    assert done == lost and said == "The provider's answer doesn't clearly belong to this request, so it is not used."
    assert (said.details.stage, said.details.status, said.details.note, said.details.request_id) == (C.EARLIER, 200, note, "req_5")


def test_a_request_with_a_number_is_known_by_that_and_needs_no_time(desk, provider):  # noqa: F811
    provider.answers["/book"] = _refusal(504, "outcome_unknown", operation_id="op_7")
    review = _review(desk)
    lost = desk.generate(review, _yes(review), review.fingerprint)
    assert (lost.status, lost.operation_id, lost.warnings) == (L.UNKNOWN, "op_7", ())
    for number, time in (("op_7", "2030-01-05T13:00:02"), ("op_7", None), ("op_7", "0001-01-01T00:00:00+14:00"),
                         ("op_8", "2030-01-05T12:00:02Z")):
        provider.github.versions[:] = [L._dump([lost]).encode()]
        provider.answers = {"/operations/op_7": Answer(200, _row(operation_id=number, created_at=time))}
        done, said = new_desk(now=LATER).look_up(lost)
        if number == "op_7":
            assert (done.status, done.code, said) == (L.CREATED, "TEST5", "The code had been created.")
        else:
            assert done == lost and said.details.note == "operation_id: op_8 instead of op_7"


def test_a_look_up_that_settles_nothing_says_what_the_answer_was(desk, provider):  # noqa: F811
    lost = _lost(desk, provider)
    for answer, words, details in (
            (Answer(200, {"items": [_row(status="completed")]}), "doesn't know the outcome yet",
             {"Note": "status: completed, destination_code: a text", "HTTP status": "200"}),
            (Answer(200, {"items": [_row(destination_code=None, code="TEST5")]}), "doesn't know the outcome yet",
             {"Note": "status: succeeded, destination_code: nothing", "Missing": "destination_code"}),
            (Answer(200, {"items": [_row(), _row()]}), "doesn't settle it", {"Note": "a list of 2", "Missing": None}),
            (Answer(200, {"items": [_row()], "more": []}), "doesn't settle it", {"Note": "a list of 1, a list of 0"}),
            (Answer(200, {"data": {"items": [_row()]}}), "doesn't settle it",
             {"Note": "no list", "Missing": "items", "Other fields": "data"}),
            (Answer(200, None), "doesn't settle it", {"Answer": "not valid JSON"}),
            (Answer(404, {"error": {"code": "operation_not_found"}}), "doesn't settle it", {"Error code": "operation_not_found"})):
        provider.github.versions[:] = [L._dump([lost]).encode()]          # without the number that a look-up may have brought
        done, said = _look(provider, lost, answer)
        rows = dict(said.details.rows())
        assert (done.status, done.code) == (L.UNKNOWN, "") and words in said and rows["Step"] == C.EARLIER
        assert {name: rows.get(name) for name in details} == details
        assert "TEST5" not in str(rows)
    for status in ("outcome_unknown", "pending"):                         # as documented, so there is nothing to tell
        provider.github.versions[:] = [L._dump([lost]).encode()]
        done, said = _look(provider, lost, Answer(200, {"items": [_row(status=status, destination_code=None)]}))
        assert done.status == L.UNKNOWN and "doesn't know the outcome yet" in said and not isinstance(said, W.Said)


# ---------------------------------------------------------------- on the page
def _soon(minutes=9.98, form="%Y-%m-%dT%H:%M:%S.%f") -> str:
    return f"{pd.Timestamp.now(tz='UTC') + pd.Timedelta(minutes=minutes):{form}}"


def test_the_page_shows_the_review_and_makes_the_code(monkeypatch, fixtures):  # noqa: F811
    """The screen of 26 December: it ended with "no usable plan for a code"."""
    fixtures.expires = _soon()
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    text = _text(at)
    assert not at.exception and "no usable plan" not in text and "Compare with your picks" in text and "Details for support" not in text
    assert f"This check is good until {fixtures.expires[11:19]} (Ghana time)" in text and "/book" not in fixtures.paths()
    _tick(at, "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()
    assert not at.exception and [c.value for c in at.code] == ["TEST5"] and fixtures.paths().count("/book") == 1


def test_the_page_tells_how_an_end_is_written_that_it_can_not_read(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch)
    fixtures.expires = _soon(70.45)                                       # right before the check, so that a slow machine tells +70 too
    at.button(key="bc_check").click().run()
    text = _text(at)
    assert "no usable plan for a code. No code was requested." in text and _button(at, "bc_generate_") is None
    assert "Note: plan_id: a text, expires_at: a text like 0000-00-00T00:00:00.000000, in UTC +70 minutes from now" in text
    assert fixtures.expires[:16] not in text and fixtures.expires[11:16] not in text


def test_the_page_tells_why_a_look_up_settles_nothing(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    fixtures.answers["/book"] = requests.ReadTimeout("x")
    _button(at, "bc_generate_").click().run()
    sent, fixtures.answers = _long_ago(monkeypatch, fixtures), {}
    at = _open(monkeypatch)
    row = _row(created_at=f"{sent + pd.Timedelta(minutes=60, seconds=2):%Y-%m-%dT%H:%M:%S}")
    fixtures.answers["/operations"] = Answer(200, {"items": [row]})
    _button(at, "bc_look_").click().run()
    text = _text(at)
    assert not at.exception and not at.code and "so it is not used. These picks stay blocked." in text
    assert "Step: Look-up of an earlier request" in text and "a text like 0000-00-00T00:00:00, in UTC +60 minutes from the request" in text
    row["created_at"] = f"{sent + pd.Timedelta(seconds=2):%Y-%m-%d %H:%M:%S.%f}"
    fixtures.answers["/operations"] = Answer(200, {"items": [row]})
    _button(at, "bc_look_").click().run()
    assert not at.exception and [c.value for c in at.code] == ["TEST5"] and "Details for support" not in _text(at)
    assert fixtures.paths().count("/book") == 1
