"""What the app says when a call to the provider fails, or an answer can't be used (nba_edge/booking, app_pages/booking_codes.py): the
step, the HTTP status, the error code, whether it was JSON, the names of missing fields and the request number, and what to do. Never the
key, the picks in the details, or the provider's own text. The provider is the stand-in of test_booking_codes: no test uses the network.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass

import pandas as pd
import pytest
import requests
from requests.structures import CaseInsensitiveDict

from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import workflow as W
from tests.test_booking_codes import BOOK, EPL, KEY, NBA, TOKEN, Answer, _pool, _refusal, _review, _yes, desk, new_ledger, provider  # noqa: F401
from tests.test_booking_owner import HASH, PASSWORD
from tests.test_booking_page import EPL as SOON_EPL
from tests.test_booking_page import NBA as SOON_NBA
from tests.test_booking_page import _button, _long_ago, _lost, _open, _session, _started_anew, _text, fixtures  # noqa: F401

STEPS = {"/bookmakers": "Bookmaker lookup", "/events/search": "Event search", "/resolve": "Resolve"}
every_step = pytest.mark.parametrize(("path", "step"), STEPS.items())
RAW = "<b>raw provider text</b> https://evil.example/ "


class Headed(Answer):
    """An answer with headers, as requests has them."""

    def __init__(self, status=200, body=None, **headers):
        super().__init__(status, body)
        self.headers = CaseInsensitiveDict({k.replace("_", "-"): v for k, v in headers.items()})


def _fails(desk, provider, path, answer, *rows) -> C.ApiError:  # noqa: F811 - the imported fixtures' names
    """The error of a check in which one step gets this answer. It is asked for once, and nothing is booked."""
    provider.calls.clear()
    provider.answers = {path: answer}
    rows = rows or (EPL,)
    with pytest.raises(C.ApiError) as e:
        desk.prepare([r["key"] for r in rows], _pool(*rows), BOOK)
    assert provider.paths() == list(STEPS)[:list(STEPS).index(path) + 1]
    assert "No code was requested." in str(e.value) and e.value.next_step
    return e.value


# ---------------------------------------------------------------- errors that the provider reports
@every_step
def test_a_key_that_is_not_accepted(desk, provider, path, step):  # noqa: F811
    e = _fails(desk, provider, path, _refusal(401, "invalid_key"))
    assert e.details == C.Details(step, 401, True, "invalid_key", request_id="req_9")
    assert "did not accept the API key" in str(e) and "MBC_API_KEY in Streamlit Secrets" in e.next_step and "Never send it" in e.next_step
    assert e.details.rows() == (("Step", step), ("HTTP status", "401"), ("Answer", "valid JSON"), ("Error code", "invalid_key"),
                                ("Request number", "req_9"))


@every_step
@pytest.mark.parametrize(("wait", "says"), [
    ("37", "37 seconds"), ("120", "120 seconds"), (None, "a minute"), ("0", "a minute"), ("Fri, 25 Dec 2026 20:00:00 GMT", "a minute"),
    (f"5{RAW}", "a minute")])
def test_too_many_requests(desk, provider, path, step, wait, says):  # noqa: F811
    """The provider says how long to wait, and nothing on the page says another time."""
    body = _refusal(429, "rate_limited").json()
    e = _fails(desk, provider, path, Headed(429, body, **({"Retry_After": wait} if wait else {})))
    assert (e.details.stage, e.details.status, e.details.code) == (step, 429, "rate_limited") and "Too many requests" in str(e)
    assert e.next_step == f"Wait {says}, then try once more." and ("Wait a minute" in str(e)) == (says == "a minute")


@pytest.mark.parametrize(("status", "code", "inner", "says"), [
    (403, "free_trial_exhausted", None, "dashboard"), (403, "plan_required", "free_trial_exhausted", "dashboard"),
    (403, "api_terms_not_accepted", None, "dashboard"), (429, "api_quota_exhausted", None, "dashboard"),
    (429, "search_quota_exhausted", None, "try again tomorrow"), (429, "plan_quota_exhausted", None, "Wait for the new credits"),
    (403, "keys_revoked", None, "MBC_API_KEY"),
    (401, "", None, "MBC_API_KEY"), (502, "bookmaker_unavailable", None, "in a few minutes"),
    (500, "internal_error", None, "in a few minutes"),
    (400, "invalid_request", None, "the same answer"), (422, "never_heard_of", None, "the same answer")])
def test_the_next_step_fits_the_error(desk, provider, status, code, inner, says):  # noqa: F811
    details = {"code": inner} if inner else {}
    e = _fails(desk, provider, "/events/search", Answer(status, {"error": {"code": code, "message": RAW, "details": details}}))
    assert says in e.next_step and e.details.code == " / ".join(x for x in (code, inner) if x) and e.details.status == status
    assert ("screenshot" in e.next_step) == (says in ("in a few minutes", "the same answer"))


def test_the_providers_words_for_every_error_the_app_can_meet():
    """Its documentation has more codes, for calls that this app never makes."""
    for code in ("invalid_request", "invalid_key", "account_blocked", "plan_required", "free_trial_exhausted", "regular_data_cap_reached",
                 "email_unverified", "keys_revoked", "api_terms_not_accepted", "plan_expired", "plan_used", "plan_not_found",
                 "too_many_queries", "unsupported_bookmaker", "rate_limited", "api_quota_exhausted", "plan_quota_exhausted",
                 "search_quota_exhausted",
                 "bookmaker_unavailable", "timeout", "internal_error"):
        assert C.MESSAGES[code][-1] == "."


def test_credits_are_not_said_to_come_back_tomorrow_on_every_plan(desk, provider):  # noqa: F811
    """The free ones are given once. The app used to say "Today's credits are used up" and "try again tomorrow" to everybody."""
    said = ("There are not enough Manage Bet Codes credits left. A plan with daily credits has new ones at midnight, Ghana time. "
            "The free credits are given only once.")
    e = _fails(desk, provider, "/events/search", _refusal(429, "plan_quota_exhausted"))
    assert str(e) == f"{said} No code was requested." and "tomorrow" not in e.next_step and "choose a plan" in e.next_step
    provider.answers.clear()
    review = _review(desk)
    provider.answers["/book"] = _refusal(429, "plan_quota_exhausted")                       # where it comes up: lookups cost no credits
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.message, done.warnings) == (L.FAILED, said, ()) and new_ledger().records() == [done]


# ---------------------------------------------------------------- answers that are no answers
@every_step
@pytest.mark.parametrize(("answer", "status", "valid", "says"), [
    (Answer(200), 200, False, "did not answer in the agreed format"), (Answer(204), 204, False, "did not answer in the agreed format"),
    (Answer(403), 403, False, "answered with an error (HTTP 403)"), (Answer(502), 502, False, "answered with an error (HTTP 502)"),
    (Answer(302, {}), 302, True, "answered with an error (HTTP 302)"), (Answer(200, {}), 200, True, "is empty"),
    (Answer(200, []), 200, True, "built differently"), (Answer(200, RAW), 200, True, "built differently")])
def test_an_answer_that_is_not_the_documented_json(desk, provider, path, step, answer, status, valid, says):  # noqa: F811
    e = _fails(desk, provider, path, answer)
    assert (e.details.stage, e.details.status, e.details.valid_json) == (step, status, valid) and says in str(e)
    assert ("Answer", "valid JSON" if valid else "not valid JSON") in e.details.rows() and "raw provider" not in f"{e} {e.details}"


@every_step
def test_no_answer_at_all(desk, provider, path, step):  # noqa: F811
    for problem, says in ((requests.Timeout(f"{KEY}"), "took too long"), (requests.ConnectionError(f"{KEY}"), "can't be reached")):
        e = _fails(desk, provider, path, problem)
        assert says in str(e) and (e.details.stage, e.details.status, e.details.valid_json) == (step, None, None)
        assert ("Answer", "none") in e.details.rows() and "Try again" in e.next_step and KEY not in repr(e.details) + str(e)


def test_an_answer_that_is_nested_absurdly_deep_or_holds_an_endless_number(desk, provider):  # noqa: F811
    for text in ('{"results": ' + "[" * 200_000 + "]" * 200_000 + "}", '{"results": ' + "9" * 5_000 + "}"):
        answer = requests.Response()
        answer.status_code, answer._content = 200, text.encode()
        assert "did not answer in the agreed format" in str(_fails(desk, provider, "/events/search", answer))
    e = _fails(desk, provider, "/resolve", lambda body: Answer(200, {**provider.resolve(body), "status": int("9" * 4_000)}))
    assert e.details.note == f"status: {'9' * 20} instead of ready"


@every_step
def test_an_error_in_another_form_names_the_fields_it_has(desk, provider, path, step):  # noqa: F811
    e = _fails(desk, provider, path, Answer(404, {"detail": RAW, "status": 404}))
    assert (e.details.missing, e.details.others) == (("error",), ("detail", "status")) and "HTTP 404" in str(e)


# ---------------------------------------------------------------- answers with other fields
LISTS = {"/bookmakers": "bookmakers", "/events/search": "results", "/resolve": "picks"}


@every_step
@pytest.mark.parametrize(("instead", "kind"), [(None, "nothing"), ({"a": 1}, "an object"), (RAW, "a text"), (5, "a number"),
                                               (True, "yes or no")])
def test_a_missing_list_is_named_with_the_fields_that_came_instead(desk, provider, path, step, instead, kind):  # noqa: F811
    name = LISTS[path]
    e = _fails(desk, provider, path, Answer(200, {name: instead, "items": [], "request_id": "req_5"}))
    assert str(e).startswith(f"{step} failed: the answer of Manage Bet Codes has no list of {name}.")
    assert e.details.note == f"{name}: {kind} instead of a list" and e.details.request_id == "req_5" and e.details.valid_json is True
    assert (e.details.missing, e.details.others) == (((name,), ("items", "request_id")) if instead is None else ((), ()))
    assert "raw provider" not in f"{e} {e.details}" and "screenshot" in e.next_step


def test_results_without_matches_name_their_fields(desk, provider):  # noqa: F811
    e = _fails(desk, provider, "/events/search", Answer(200, {"results": [{"query": "a", "fixtures": []}, {"query": "b", "fixtures": []}]}))
    assert (e.details.missing, e.details.others) == (("results[].events",), ("results[].query", "results[].fixtures"))


def test_a_renamed_field_of_the_events_is_told_beside_the_refused_pick(desk, provider):  # noqa: F811
    def answer(body):
        data = provider.search(body)
        for r in data["results"]:
            for event in r["events"]:
                event["home_team"] = event.pop("home")
        return Answer(200, data)
    provider.answers["/events/search"] = answer
    done = desk.prepare([EPL["key"]], _pool(EPL), BOOK)
    assert done.review is None and done.details.missing == ("events[].home",) and "events[].home_team" in done.details.others
    assert (done.details.stage, done.details.status, done.details.request_id) == ("Event search", 200, "req_1")


@pytest.mark.parametrize(("items", "says"), [
    ([], "1 asked, 0 answered; index: nothing"), ([{"index": 1}], "1 asked, 1 answered; index: 1"), ([{"index": "0"}], "index: 0"),
    ([{"index": 0}, {"index": 0}], "1 asked, 2 answered; index: 0, 0"), ([{"number": 0}], "index: nothing"), ([RAW], "index: nothing"),
    ([{"index": RAW}], "index: a text"), ([{"index": i} for i in range(300)], "1 asked, 300 answered; index: 0, 1, 2")])
def test_answers_that_belong_to_no_pick_are_told_by_their_numbers(desk, provider, items, says):  # noqa: F811
    e = _fails(desk, provider, "/resolve", lambda body: Answer(200, {**provider.resolve(body), "picks": items}))
    assert "not clear which answer belongs to which pick" in str(e) and says in e.details.note and len(e.details.note) < 200
    assert (e.details.missing == ("picks[].index",)) == (items in ([{"number": 0}], [RAW]))


@pytest.mark.parametrize(("change", "stage", "note"), [
    ({"status": "partial"}, "Validation", "status: partial instead of ready"),
    ({"status": RAW}, "Validation", "status: a text instead of ready"),
    ({"bookmaker": {"key": "onexbet"}}, "Validation", f"bookmaker.key: onexbet instead of {BOOK}"),
    ({"bookmaker": BOOK}, "Validation", f"bookmaker.key: nothing instead of {BOOK}"),
    ({"expires_at": "soon"}, "Resolve", "plan_id: a text, expires_at: a text"),
    ({"plan_id": 7}, "Resolve", "plan_id: a number, expires_at: a time")])
def test_a_plan_that_can_not_be_used_says_why(desk, provider, change, stage, note):  # noqa: F811
    e = _fails(desk, provider, "/resolve", lambda body: Answer(200, {**provider.resolve(body), **change}))
    assert (e.details.stage, e.details.note) == (stage, note) and "raw" not in f"{e}{e.details}"
    assert str(e).startswith(f"{stage} failed: the ")


def test_a_bookmaker_that_is_not_offered_says_what_is_missing(desk, provider):  # noqa: F811
    listed = provider.bookmakers(None)
    next(x for x in listed["bookmakers"] if x["key"] == BOOK)["supports_search"] = False
    e = _fails(desk, provider, "/bookmakers", Answer(200, listed))
    assert e.details.note == f"not offered for {BOOK}: supports_search" and e.details.stage == "Bookmaker lookup"
    assert _fails(desk, provider, "/bookmakers", Answer(200, {"bookmakers": []})).details.note == f"{BOOK} is not in the list"


# ---------------------------------------------------------------- the request number
@pytest.mark.parametrize(("body", "header", "shown"), [
    ({"request_id": "req_body"}, "req_head", "req_body"), ({"error": {"code": "x", "request_id": "req_error"}}, "req_head", "req_error"),
    ({}, "req_head", "req_head"), (None, "req_head", "req_head"), ({"request_id": RAW}, "req_head", "req_head"), ({}, None, ""),
    ({}, RAW, ""), ({}, KEY, ""), ({}, "mbc_live_another", ""), ({}, "x" * 129, "")])
def test_the_request_number_comes_from_the_answer_or_its_header(desk, provider, body, header, shown):  # noqa: F811
    e = _fails(desk, provider, "/events/search", Headed(500, body, **({"X_Request_ID": header} if header else {})))
    assert e.details.request_id == e.request_id == shown


def test_a_key_of_any_form_is_never_taken_for_a_request_number(provider):  # noqa: F811
    key = "a-key-without-the-usual-beginning"
    provider.answers["/events/search"] = Headed(500, {}, X_Request_ID=key)
    with pytest.raises(C.ApiError) as e:
        C.ManageBetCodes(key).search(BOOK, "football", [])
    assert e.value.request_id == "" and key not in f"{e.value} {e.value.details}"


# ---------------------------------------------------------------- what is never told
@every_step
def test_an_error_holds_neither_the_key_nor_a_pick_nor_the_providers_text(desk, provider, path, step, capfd, caplog):  # noqa: F811
    name, holds = LISTS[path], {"message": RAW, "docs": RAW, "note": KEY}
    details = {"code": RAW, "query": "Arsenal vs Everton"}
    for answer in (Answer(200, holds), Answer(200, {name: KEY}), Answer(200, {KEY: []}), Answer(200, {name: [{KEY: RAW}]}),
                   Answer(500, {"error": KEY}),
                   Answer(400, {"error": {"code": RAW, "message": RAW, "request_id": RAW, "details": details}}),
                   Answer(400, {"error": {"code": "x", "message": KEY, "request_id": KEY, "details": {"code": KEY}}}),
                   Answer(422, {"error": {"code": "invalid_request", "message": f"Arsenal {RAW}"}, "query": "Arsenal vs Everton"}),
                   Answer(200, {RAW: 1, "Arsenal vs Everton": 2, "f" * 41: 3, "a1": 4, "ok": 5}),
                   Headed(429, {"error": {"code": "rate_limited"}}, Retry_After=KEY, X_Request_ID=KEY),
                   requests.ConnectionError(f"{KEY} {RAW}")):
        e = _fails(desk, provider, path, answer)
        told = f"{e} {e!r} {e.next_step} {e.details!r} {e.details.rows()} {e.code} {e.request_id}"
        assert not [x for x in (KEY, "raw provider", "<b>", "evil", "Arsenal", "Everton", "X-API-Key", "f" * 41) if x in told], told
        assert e.__cause__ is None and e.details.stage == step
    out = capfd.readouterr()
    assert KEY not in out.out + out.err + caplog.text and "raw provider" not in out.out + out.err + caplog.text


def test_at_most_twelve_names_are_told_and_the_rest_is_counted():
    many = {**{chr(97 + i) * 3: i for i in range(20)}, RAW: 1, "a1": 2}
    told = C.gaps([many], ["wanted"], "x.")
    assert told["missing"] == ("x.wanted",)
    assert len(told["others"]) == 13 and (told["others"][0], told["others"][-1]) == ("x.aaa", "10 more")
    assert C.gaps([many], ["aaa"]) == {} and C.gaps([], ["wanted"]) == {}
    assert C.gaps(["x", None], ["wanted"]) == {"missing": ("wanted",), "others": ()}


@pytest.mark.parametrize(("value", "word", "name"), [
    ("ready", "ready", "ready"), ("football:full:goals:total:any", "football:full:goals:total:any", "football full goals total any"),
    ("a whole sentence", "a text", "a whole sentence"), ("Bodø/Glimt & Co. (W)", "a text", "Bodø Glimt & Co. (W)"),
    (RAW, "a text", "b raw provider text b https evil.example"), ("", "a text", "a text"), ("***", "a text", "a text"),
    ("mbc_live_1234", "a text", "a text"), ("x" * 70, "a text", "x" * 60), (None, "nothing", "nothing"), (2.5, "2.5", "a number"),
    (7, "7", "a number"), (True, "True", "yes or no"), ({"a": RAW}, "an object", "an object"), ([RAW], "a list", "a list")])
def test_what_a_message_shows_of_a_value(value, word, name):
    assert (C.word(value), C.name(value)) == (word, name)


# ---------------------------------------------------------------- the last look before a paid request, and earlier requests
def test_an_error_at_the_last_look_pays_nothing_and_keeps_its_details(desk, provider):  # noqa: F811
    review = _review(desk)
    provider.answers["/resolve"] = Headed(503, None, X_Request_ID="req_last")
    with pytest.raises(W.ReviewOutdated) as e:
        desk.generate(review, _yes(review), review.fingerprint)
    assert (e.value.details.stage, e.value.details.status, e.value.details.request_id) == ("Resolve", 503, "req_last") and e.value.next_step
    for change, says, note in (({"bookable": False}, "can't take this pick", "0 of 2 picks passed"),
                               ({"confidence": "fuzzy"}, "to another fixture, or not exactly", "confidence: fuzzy instead of exact")):
        provider.answers["/resolve"] = lambda body, change=change: Answer(200, provider.resolve(body, **change))
        with pytest.raises(W.ReviewOutdated, match=says) as e:
            desk.generate(review, _yes(review), review.fingerprint)
        assert (e.value.details.stage, e.value.details.note) == ("Validation", note)
    assert "/book" not in provider.paths() and new_ledger().records() == []


@pytest.mark.parametrize(("answer", "says"), [
    (Answer(503), "answered with an error (HTTP 503)"), (Answer(200), "did not answer in the agreed format"),
    (requests.Timeout(), "took too long"), (requests.ConnectionError(), "can't be reached")])
def test_a_failed_look_up_says_that_it_changed_nothing(provider, answer, says):  # noqa: F811
    """It is about a request that was sent earlier, so "No code was requested" would be wrong."""
    provider.answers.update({"/operations": answer, "/operations/op_1": answer})
    for ask in (lambda c: c.operations("a key"), lambda c: c.operation("op_1")):
        with pytest.raises(C.ApiError) as e:
            ask(C.ManageBetCodes(KEY))
        assert says in str(e.value) and str(e.value).endswith("This look-up changed nothing.")
        assert e.value.details.stage == "Look-up of an earlier request" and e.value.next_step


def test_errors_and_results_can_be_kept_in_the_pages_session(desk, provider):  # noqa: F811
    e = _fails(desk, provider, "/resolve", Answer(200))
    assert pickle.loads(pickle.dumps(e.details)) == e.details and json.dumps(e.details.rows())
    provider.answers = {"/events/search": Answer(200, {"results": [{"query": "x", "events": []}]})}
    done = desk.prepare([EPL["key"]], _pool(EPL), BOOK)
    assert done.problems and pickle.loads(pickle.dumps(done)) == done


# ---------------------------------------------------------------- on the page
def _checked(monkeypatch, fixtures, path=None, answer=None, **page):  # noqa: F811
    """The page after a tap on "Check"; the owner is signed in. ``page``: other picks, see _open()."""
    if path:
        fixtures.answers[path] = answer
    at = _open(monkeypatch, **page)
    at.button(key="bc_check").click().run()
    assert not at.exception and "/book" not in fixtures.paths()
    return at


def _secret_free(at) -> str:
    text = _text(at) + repr(_session(at))
    assert not [x for x in (KEY, TOKEN, HASH, PASSWORD, "raw provider", "evil.example", "X-API-Key", "Authorization") if x in text]
    return _text(at)


@every_step
def test_the_page_says_what_failed_and_what_to_do(monkeypatch, fixtures, path, step):  # noqa: F811
    at = _checked(monkeypatch, fixtures, path, Headed(503, {"error": {"code": "internal_error", "message": RAW, "request_id": "req_page"}}))
    [error] = at.error
    assert "Manage Bet Codes had a problem of its own. No code was requested." in error.value
    assert "**What to do:** Try again in a few minutes." in error.value and "screenshot" in error.value
    text = _secret_free(at)
    assert (f"Details for support · Step: {step} · HTTP status: 503 · Answer: valid JSON · Error code: internal_error · "
            "Request number: req_page") in text
    assert _button(at, "bc_generate_") is None and _button(at, "bc_check") is not None      # it can be checked again
    fixtures.answers.clear()
    at.button(key="bc_check").click().run()
    assert not at.error and "Details for support" not in _text(at) and _button(at, "bc_generate_") is not None


def test_the_page_names_every_pick_without_a_result(monkeypatch, fixtures):  # noqa: F811
    """The answer that the documentation shows for two matches: it has a result for one of them."""
    other = {**SOON_EPL, "key": "serie_a:7:o25", "match_key": "serie_a:7", "match": "AC Milan vs Juventus", "competition": "Serie A"}
    fixtures.answers["/events/search"] = lambda body: Answer(200, {**(data := fixtures.search(body)), "results": data["results"][:1]})
    at = _open(monkeypatch, rows=(SOON_EPL, other, SOON_NBA), legs=(SOON_EPL["key"], other["key"]))
    at.button(key="bc_check").click().run()
    assert not at.exception
    text = _secret_free(at)
    assert "1 pick did not pass" in text and "AC Milan vs Juventus" in text and "sent no search result for this match" in text
    assert ("Details for support · Step: Event search · HTTP status: 200 · Answer: valid JSON · "
            "Note: football: 2 asked, 1 answered") in text
    assert "/resolve" not in fixtures.paths() and _button(at, "bc_generate_") is None
    at.multiselect(key="bc_picks").set_value([SOON_EPL["key"]]).run()      # without that pick the check passes
    at.button(key="bc_check").click().run()
    assert not at.error and _button(at, "bc_generate_") is not None


def test_the_names_of_fields_stand_below_the_sentence_and_not_in_it(monkeypatch, fixtures):  # noqa: F811
    at = _checked(monkeypatch, fixtures, "/resolve", lambda body: Answer(200, fixtures.resolve(body, confidence="<i>fuzzy")))
    shown = _secret_free(at)
    assert "matched this pick to another fixture, or not exactly. Refused." in shown and "confidence: a text instead of exact" in shown
    fixtures.answers["/resolve"] = lambda body: Answer(200, fixtures.resolve(body, confidence="fuzzy"))
    at.button(key="bc_check").click().run()
    refused = [x for x in (e.proto.body for e in at.get("html")) if "to another fixture, or not exactly. Refused.</div>" in x]
    assert len(refused) == 2 and all('<div class="edge-meta">confidence: fuzzy instead of exact</div>' in x for x in refused)


def test_a_renamed_field_is_on_the_page(monkeypatch, fixtures):  # noqa: F811
    at = _checked(monkeypatch, fixtures, "/resolve", lambda body: Answer(200, {"plan": "x", "selections": [{RAW: 1}]}))
    assert "Resolve failed: the answer of Manage Bet Codes has no list of picks. No code was requested." in at.error[0].value
    assert "Missing: picks · Other fields: plan, selections · Note: picks: nothing instead of a list" in _secret_free(at)


def test_an_error_at_the_last_look_is_on_the_page_with_its_details(monkeypatch, fixtures):  # noqa: F811
    at = _checked(monkeypatch, fixtures)
    next(c for c in at.checkbox if c.key.startswith("bc_yes_")).check().run()
    fixtures.answers["/resolve"] = Headed(502, None, X_Request_ID="req_last")
    _button(at, "bc_generate_").click().run()
    assert not at.exception and "answered with an error (HTTP 502)" in at.error[0].value and "What to do" in at.error[0].value
    assert "Step: Resolve · HTTP status: 502 · Answer: not valid JSON · Request number: req_last" in _secret_free(at)
    assert "/book" not in fixtures.paths() and new_ledger().records() == []
    at.run()
    assert not at.error and "Details for support" not in _text(at)         # said once


def test_a_kick_off_in_the_year_1_is_a_refused_pick_on_the_page_and_no_program_error(monkeypatch, fixtures):  # noqa: F811
    """So some systems write a time they don't know: here in the search, and at the last look before a paid request."""
    def year_1(answer, events):
        def changed(body):
            for event in events(data := answer(body)):
                event["kickoff"] = "0001-01-01T00:00:00Z"
            return Answer(200, data)
        return changed
    at = _checked(monkeypatch, fixtures, "/events/search", year_1(fixtures.search, lambda d: [r["events"][0] for r in d["results"]]))
    text = _secret_free(at)
    assert "2 picks did not pass" in text and "without a kick-off the app can read, so it may be at another time. Refused." in text
    fixtures.answers.clear()                                               # the picks were kept: the next check passes
    at.button(key="bc_check").click().run()
    next(c for c in at.checkbox if c.key.startswith("bc_yes_")).check().run()
    fixtures.answers["/resolve"] = year_1(fixtures.resolve, lambda d: [x["event"] for x in d["picks"]])
    _button(at, "bc_generate_").click().run()
    assert not at.exception and "No code was requested." in at.error[0].value and "at another time now. Refused." in at.error[0].value
    assert "/book" not in fixtures.paths() and new_ledger().records() == [] and _secret_free(at)


def _over_the_line(data) -> requests.Response:
    """An answer in the bytes in which it would arrive, for the reader of every real one."""
    answer = requests.Response()
    answer.status_code, answer._content = 200, json.dumps(data).encode("ascii")
    return answer


def _told_in_words(monkeypatch, fixtures, change, *says, **page) -> None:  # noqa: F811
    """A check whose plan has this change: the page says what is wrong and goes on, and with the same picks the next normal check passes."""
    def answer(body):
        change(data := fixtures.resolve(body))
        return _over_the_line(data)
    at = _checked(monkeypatch, fixtures, "/resolve", answer, **page)
    text = _secret_free(at)
    assert [x for x in says if x not in text] == [] and "No code" in at.error[0].value and _button(at, "bc_generate_") is None
    fixtures.answers.clear()
    at.button(key="bc_check").click().run()
    assert not at.exception and not at.error and _button(at, "bc_generate_") is not None
    assert "/book" not in fixtures.paths() and new_ledger().records() == []


@pytest.mark.parametrize("end", ["0000-12-31T23:59:59Z", "0001-01-01T00:00:00Z", "9999-12-31T23:59:59-00:01"])
def test_an_impossible_end_of_a_check_is_no_program_error_on_the_page(monkeypatch, fixtures, end):  # noqa: F811
    _told_in_words(monkeypatch, fixtures, lambda data: data.update(expires_at=end), "has no usable plan for a code.",
                   "Step: Resolve", "expires_at: a time in the year ")


@pytest.mark.parametrize("zone", ["UTC", "Asia/Tokyo", "America/New_York"])
def test_the_page_shows_the_end_of_a_check_in_ghana_time(monkeypatch, fixtures, zone):  # noqa: F811
    end = pd.Timestamp(fixtures.expires)
    fixtures.expires = end.tz_convert(zone).isoformat()
    at = _checked(monkeypatch, fixtures)
    assert f"This check is good until {end.tz_convert('Africa/Accra'):%H:%M:%S} (Ghana time)." in _text(at)


@pytest.mark.parametrize("odds", [10 ** 30, 1e300, "1E+9999999"])
def test_absurd_odds_are_no_program_error_on_the_page(monkeypatch, fixtures, odds):  # noqa: F811
    _told_in_words(monkeypatch, fixtures, lambda data: data["picks"][0]["outcome"].update(odds=odds), "1 pick did not pass",
                   "The bookmaker shows no usable odds for this pick. Refused.", f"outcome.odds: {C.word(odds)}")


def test_odds_that_are_too_large_together_are_no_program_error_on_the_page(monkeypatch, fixtures):  # noqa: F811
    rows = [{**SOON_EPL, "key": f"epl:{i}:o25", "match_key": f"epl:{i}", "match": f"Home {i} vs Away {i}"} for i in range(5)]
    _told_in_words(monkeypatch, fixtures, lambda data: [x["outcome"].update(odds="1000000") for x in data["picks"]],
                   "The combined odds of these picks are too large to be worked out.", "Remove a few picks above", "Step: Validation",
                   rows=rows, legs=[r["key"] for r in rows])


@pytest.mark.parametrize("part", ["plan_id", "event.home", "event.away", "event.league", "market.display"])
def test_half_of_a_character_is_no_program_error_on_the_page(monkeypatch, fixtures, part):  # noqa: F811
    """An emoji that was cut in two: the reader of the answers lets it pass, but it can't be written on a page."""
    def change(data):
        where, _, name = part.rpartition(".")
        spot = data["picks"][0][where] if where else data
        spot[name] = f"{spot[name]} \ud83c"
    says = ("has no usable plan for a code.",) if part == "plan_id" else ("1 pick did not pass", "be read, so it is refused.")
    _told_in_words(monkeypatch, fixtures, change, *says, f"{part}: a text with a broken character")


def test_a_failed_look_up_is_on_the_page_with_its_details(monkeypatch, fixtures):  # noqa: F811
    _lost(monkeypatch, fixtures)
    _long_ago(monkeypatch, fixtures)
    at = _open(monkeypatch)
    fixtures.answers["/operations"] = Headed(503, None, X_Request_ID="req_look")
    _button(at, "bc_look_").click().run()
    assert not at.exception and any("This look-up changed nothing." in x.value and "What to do" in x.value for x in at.error)
    assert ("Step: Look-up of an earlier request · HTTP status: 503 · Answer: not valid JSON · "
            "Request number: req_look") in _secret_free(at)
    assert "Outcome unknown" in _text(at) and fixtures.paths().count("/book") == 1


def test_draw_or_away_stands_on_the_page_in_the_providers_words_and_in_plain_ones(monkeypatch, fixtures):  # noqa: F811
    row = {**SOON_EPL, "key": "epl:2:dcx2", "side": "dcx2", "market": "Double chance X2 (away or draw)"}
    at = _open(monkeypatch, rows=(row,), legs=(row["key"],))
    at.button(key="bc_check").click().run()
    assert "2X (draw or away)" in _text(at) and "Double chance X2 (away or draw)" in _text(at) and _button(at, "bc_generate_")


@dataclass(frozen=True)
class _BeforeTheUpdate:
    """A result of a check as the app kept it before it knew about details."""
    review: None
    problems: tuple


@dataclass(frozen=True)
class _OldProblem:
    key: str
    title: str
    message: str


@pytest.mark.parametrize("kept", [{"done": None, "error": "An old error."},
                                  {"done": _BeforeTheUpdate(None, (_OldProblem("a", "A match", "An old reason."),)), "error": ""}])
def test_what_a_running_session_kept_before_an_update_is_still_shown(monkeypatch, fixtures, kept):  # noqa: F811
    at = _checked(monkeypatch, fixtures)
    at.session_state["bc_prepared"] = {**{k: v for k, v in at.session_state["bc_prepared"].items() if k != "more"}, **kept}
    at.run()
    assert not at.exception and "An old" in _text(at) and "Details for support" not in _text(at)
    at.session_state["bc_notice"] = ("error", "An old notice.")
    at.run()
    assert not at.exception and "An old notice." in at.error[0].value
