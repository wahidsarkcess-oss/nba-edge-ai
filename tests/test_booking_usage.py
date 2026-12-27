"""What is left at the provider (nba_edge/booking/usage.py and the panel on the Booking Codes page): asked only with a tap of its own and
for no credits, told as the provider tells it and never worked out, and nothing of whose account it is. The provider is the stand-in of
test_booking_codes: no test uses the network.
"""

from __future__ import annotations

import pickle
import random
import re
from dataclasses import fields
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
import requests

from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import owner as O
from nba_edge.booking import usage as U
from tests.test_booking_browser import MIXED, _place
from tests.test_booking_codes import KEY, NOW, Answer, _refusal, desk, new_desk, new_ledger, provider  # noqa: F401
from tests.test_booking_key_in_answers import FAKE, ODD, SECRET, WHOLE
from tests.test_booking_nested_answers import UNREAD, _deep, _wire, _with
from tests.test_booking_page import _button, _closed, _enter, _open, _session, _started_anew, _text, _tick, fixtures  # noqa: F401

FREE = {"source": "free", "period": "lifetime", "used": 3, "limit": 5, "remaining": 2, "resets_at": None}
DAILY = {"source": "starter", "period": "daily", "used": 4, "limit": 28, "remaining": 24, "resets_at": "2030-01-06T00:00:00"}
TRIAL = {"trial_units_used": 57, "trial_units_limit": 300, "trial_daily_cap": 100, "trial_days": 14,
         "trial_started_at": "2029-12-26T08:00:00", "grandfathered": False}
PLAN = {"search_daily_limit": 250, "search_monthly_limit": 2000, "search_units_used": 0, "grandfathered": False}
API = {"plan": {"used": 120, "limit": 1000}, "packs": {"balance": 40}, "total_remaining": 920}
WHOSE = ("Test Person", "te***", "example.com", "ba_7", "key_7", "Key of the app", KEY[:13], "OLD77", "op_7")      # of the stand-in


def _left(provider, **parts) -> U.Left:  # noqa: F811 - the imported fixture's name
    """What the app makes of an ordinary answer with these parts changed."""
    provider.answers = {"/usage": Answer(200, provider.usage(None, **parts))}
    return new_desk().usage()


# ---------------------------------------------------------------- the question
def test_it_is_one_look_up_that_costs_nothing_and_writes_nothing(desk, provider):  # noqa: F811
    left = desk.usage()
    [(method, path, sent, headers)] = provider.calls
    assert (method, path, sent) == ("GET", "/usage", {"charges_limit": 1}) and headers["X-API-Key"] == KEY
    assert left.at == NOW and provider.github.calls == [] and new_ledger().records() == []


def test_only_the_owner_can_ask(provider):  # noqa: F811
    def nobody():
        raise O.NotOwner("Only the owner.")
    with pytest.raises(O.NotOwner):
        new_desk(nobody).usage()
    assert provider.calls == []


@pytest.mark.parametrize("name", UNREAD["/usage"])
def test_whose_account_it_is_stays_with_the_client(provider, name):  # noqa: F811
    """Dropped before anything looks at it, so whatever is in there counts neither as the key nor as a reason to refuse the rest."""
    client = C.ManageBetCodes(FAKE)
    plain = provider.usage(None)
    for held in (plain[name], None, FAKE, [{"key": x} for x in WHOLE.values()], {SECRET: SECRET[:9]}, "Test Person", [], 7):
        provider.answers = {"/usage": Answer(200, {**plain, name: held})}
        answer = client.usage()
        assert set(answer) == set(plain) - {*UNREAD["/usage"]} and not [x for x in WHOSE if x in repr(answer)]
        assert not C.about(answer).withheld and U.read(answer, NOW).credits.left == 2
        told = U.read({**plain, name: held}, NOW)             # and nothing would come of it, should the client ever hand it on
        assert told == U.read(answer, NOW) and not [x for x in WHOSE if x in repr(told)]
    provider.answers = {"/usage": _wire(_with(plain, _deep(500), name))}      # but no part of an answer may be nested absurdly deep
    with pytest.raises(C.ApiError, match="nested too deeply") as e:
        client.usage()
    assert not [x for x in WHOSE if x in f"{e.value} {e.value.next_step} {e.value.details!r}"]


# ---------------------------------------------------------------- the credits
@pytest.mark.parametrize(("part", "told", "codes"), [
    (FREE, (2, 5, U.ONCE), 1), ({**FREE, "used": 5, "remaining": 0}, (0, 5, U.ONCE), 0), ({**FREE, "remaining": 5}, (5, 5, U.ONCE), 2),
    (DAILY, (24, 28, U.DAILY), 12), ({**DAILY, "remaining": 1}, (1, 28, U.DAILY), 0),
    ({**DAILY, "limit": 190, "remaining": 190}, (190, 190, U.DAILY), 95)])
def test_the_credits_are_told_as_documented(provider, part, told, codes):  # noqa: F811
    left = _left(provider, regular_credits=part)
    assert (left.credits, left.codes) == (U.Pot(*told), codes) and left.details == C.Details() and not left.api.told


@pytest.mark.parametrize("value", [None, "2", "two", 2.0, True, False, -1, 10**9, 10**4_000, float("nan"), float("inf"), [2], [], {},
                                   {"left": 2}])
def test_a_number_that_is_not_told_as_documented_is_not_worked_out(provider, value):  # noqa: F811
    """3 of 5 are used, so it could be 2. But that would be the app's own number, and it may be wrong."""
    left = _left(provider, regular_credits={**FREE, "remaining": value})
    assert (left.credits.left, left.credits.limit, left.codes) == (None, None, None) and left.credits.told and left.lookups.told
    assert {("used", "3"), ("limit", "5")} <= set(left.credits.others)
    assert "regular_credits.remaining" in " ".join(x for row in left.details.rows() for x in row)
    gone = {k: x for k, x in FREE.items() if k != "remaining"}
    left = _left(provider, regular_credits=gone)
    assert left.credits.left is None and left.codes is None and left.details.missing == ("regular_credits.remaining",)


@pytest.mark.parametrize("limit", [None, "5", True, 1, -5, 2.5, [5], 10**9])
def test_of_how_many_is_only_told_if_that_can_be(provider, limit):  # noqa: F811
    left = _left(provider, regular_credits={**FREE, "limit": limit})
    assert (left.credits.left, left.credits.limit, left.codes) == (2, None, 1)


@pytest.mark.parametrize("period", [None, "weekly", "LIFETIME", "", 1, ["daily"], {"daily": 1}, True])
def test_when_new_ones_come_is_only_told_for_a_documented_period(provider, period):  # noqa: F811
    left = _left(provider, regular_credits={**FREE, "period": period})
    assert (left.credits.left, left.credits.period) == (2, "")


def test_without_the_credits_the_rest_is_still_told(provider):  # noqa: F811
    for part in (None, [], {}, "x" * 50):
        left = _left(provider, regular_credits=part)
        assert left.credits.left is None and left.codes is None and left.lookups.told and left.details.rows()
    left = _left(provider, regular_credits=None)
    assert not left.credits.told and left.details.missing == ("regular_credits",) and left.details.stage == C.USAGE
    assert "account" not in left.details.others and "keys" not in left.details.others      # not even that there is something


# ---------------------------------------------------------------- the lookups of a free account
def test_what_is_left_of_the_free_lookups_is_told(provider):  # noqa: F811
    """As in the first real answer, whether the names there are those of one object or of one in the other: the page can't show that."""
    inner = {"units_used": 57, "units_limit": 300, "daily_cap": 100, "days": 14, "started_at": "2029-12-26T08:00:00"}
    for part in (provider.usage(None)["data_metering"], TRIAL, {"trial": inner, "grandfathered": False}, {"trial": inner}):
        left = _left(provider, data_metering=part)
        assert left.lookups == U.Pot(243, 300) and left.terms == U.Terms(100, ends=datetime(2030, 1, 9, 8, tzinfo=UTC))
        assert left.details == C.Details() and left.credits.left == 2


@pytest.mark.parametrize(("used", "count"), [(0, 300), (1, 299), (299, 1), (300, 0), (305, 0)])
def test_the_free_lookups_that_are_left_are_all_without_the_used_ones(provider, used, count):  # noqa: F811
    left = _left(provider, data_metering={**TRIAL, "trial_units_used": used})
    assert (left.lookups.left, left.lookups.limit) == (count, 300) and left.lookups.told and not left.details.rows()


@pytest.mark.parametrize("change", [
    *({"trial_units_used": x} for x in (None, "57", 57.0, True, -1, 10**9, [57], {})),
    *({"trial_units_limit": x} for x in (None, "300", 300.0, True, -300, 0, 10**9, [300])),
    *({"grandfathered": x} for x in (True, None, "no", 0, 1)), {"trial": {"units_used": 58}}, {"trial": {"units_limit": 250}}])
def test_free_lookups_that_are_told_otherwise_are_not_worked_out(provider, change):  # noqa: F811
    left = _left(provider, data_metering={**TRIAL, **change})
    assert (left.lookups.left, left.lookups.limit, left.terms) == (None, None, None) and left.lookups.others


def test_free_lookups_are_only_those_of_a_free_account(provider):  # noqa: F811
    """With a plan the figures of the trial are still there, but they no longer count."""
    for credits in (DAILY, {**FREE, "period": "weekly"}, {**FREE, "period": None}, None):
        left = _left(provider, regular_credits=credits)
        assert (left.lookups.left, left.terms) == (None, None)
        assert left.lookups.others == (("units per credit", "50"), ("search daily limit", "100"), ("search monthly limit", "0"),
                                       ("search units used", "0"), ("pack search units used", "0"), ("trial units used", "57"),
                                       ("and more", ""))
    left = _left(provider, api_credits=API)                   # a plan of another kind
    assert (left.credits.period, left.lookups.left, left.terms) == (U.ONCE, None, None) and left.lookups.others
    left = _left(provider, data_metering={**TRIAL, "remaining": 40, "limit": 100})            # said plainly, that comes first
    assert (left.lookups.left, left.lookups.limit, left.terms) == (40, 100, None)


@pytest.mark.parametrize(("begun", "ends"), [
    ("2029-12-26T08:00:00", datetime(2030, 1, 9, 8, tzinfo=UTC)), ("2029-12-26T08:00:00Z", datetime(2030, 1, 9, 8, tzinfo=UTC)),
    ("2029-12-26T00:30:00+01:00", datetime(2030, 1, 8, 23, 30, tzinfo=UTC)), ("2029-12-26", datetime(2030, 1, 9, tzinfo=UTC)),
    (None, None), ("soon", None), (1892966400, None), ("0001-01-01T00:00:00Z", None), ("9999-12-31T23:59:59Z", None), ([], None)])
def test_when_the_free_lookups_end_is_only_told_with_a_beginning(provider, begun, ends):  # noqa: F811
    left = _left(provider, data_metering={**TRIAL, "trial_started_at": begun})
    assert left.terms == U.Terms(100, ends=ends) and left.lookups == U.Pot(243, 300)
    assert ends is None or left.terms.ends.tzinfo is UTC                                      # its day is shown, and that is Ghana's


@pytest.mark.parametrize("value", [None, "14", 14.0, True, 0, -14, 367, 10**9])
def test_when_the_free_lookups_end_is_only_told_with_a_number_of_days(provider, value):  # noqa: F811
    assert _left(provider, data_metering={**TRIAL, "trial_days": value}).terms == U.Terms(100)
    if value != 14:                                           # 367 a day is as good as 100
        a_day = value if type(value) is int and 0 < value < 10**9 else None
        assert _left(provider, data_metering={**TRIAL, "trial_daily_cap": value}).terms.a_day == a_day


def test_after_their_time_no_free_lookups_are_left(provider):  # noqa: F811
    """The provider refuses then, however many have not been used."""
    for seconds, count in ((1, 243), (0, 0), (-1, 0), (-86_400, 0)):
        begun = NOW + timedelta(seconds=seconds) - timedelta(days=14)
        left = _left(provider, data_metering={**TRIAL, "trial_started_at": begun.isoformat()})
        assert left.lookups == U.Pot(count, 300) and left.terms.ends == NOW + timedelta(seconds=seconds)


# ---------------------------------------------------------------- the lookups of a plan
@pytest.mark.parametrize(("used", "others"), [
    (0, ()), (43, (("search units used", "43"),)), (2_500, (("search units used", "2,500"),)), (None, ()), ("43", ()), (4.5, ())])
def test_a_plan_says_how_many_lookups_it_allows_and_not_how_many_are_left(provider, used, others):  # noqa: F811
    """As in the first real answer with one. Nobody knows since when "search units used" counts, so nothing is taken from anything."""
    plain = provider.usage(None)["data_metering"]             # the figures of the free trial are still there
    for part in ({**plain, **PLAN, "search_units_used": used}, {"search": {"daily_limit": 250, "monthly_limit": 2000, "units_used": used}}):
        left = _left(provider, regular_credits=DAILY, data_metering=part)
        assert left.lookups == U.Pot(others=others) and left.terms == U.Terms(250, 2000) and left.details == C.Details()
        assert (left.credits, left.codes) == (U.Pot(24, 28, U.DAILY), 12)
    part = {"search_daily_limit": 7, "search_monthly_limit": 9}
    assert _left(provider, regular_credits=DAILY, data_metering=part).terms == U.Terms(7, 9)


@pytest.mark.parametrize("change", [
    *({name: x} for name in ("search_daily_limit", "search_monthly_limit") for x in (None, "250", 250.0, True, -250, 0, 10**9, [250], {})),
    *({"grandfathered": x} for x in (True, None, "no", 0, 1)), {"search": {"daily_limit": 100}}, {"search": {"monthly_limit": 100}}])
def test_a_plan_that_is_told_otherwise_comes_in_the_providers_own_words(provider, change):  # noqa: F811
    left = _left(provider, regular_credits=DAILY, data_metering={**PLAN, **change})
    assert (left.lookups.left, left.lookups.limit, left.terms) == (None, None, None) and len(left.lookups.others) >= 3


def test_what_a_plan_allows_is_only_told_with_daily_credits(provider):  # noqa: F811
    for credits in (FREE, {**DAILY, "period": "weekly"}, {**DAILY, "period": None}, None):
        left = _left(provider, regular_credits=credits, data_metering=PLAN)
        assert (left.lookups.left, left.terms) == (None, None) and len(left.lookups.others) == 4
    left = _left(provider, regular_credits=DAILY, data_metering=PLAN, api_credits=API)        # those are taken for lookups too
    assert left.terms is None and len(left.lookups.others) == 4 and left.api.left == 920
    left = _left(provider, regular_credits=DAILY, data_metering={**PLAN, "remaining": 207, "limit": 250})      # said plainly
    assert (left.lookups.left, left.lookups.limit, left.terms) == (207, 250, None)


# ---------------------------------------------------------------- the list of all figures
def test_the_list_has_every_figure(provider):  # noqa: F811
    """Under the provider's names and in its order, as the owner's pictures of the first real answers had them."""
    assert _left(provider).figures == (
        ("plan source", "regular"), ("plan key", "free"), ("plan name", "Free"), ("units per credit", "50"), ("search daily limit", "100"),
        ("search monthly limit", "0"), ("search units used", "0"), ("pack search units used", "0"), ("trial units used", "57"),
        ("trial units limit", "300"), ("trial daily cap", "100"), ("trial days", "14"), ("trial track grace hours", "24"),
        ("trial started at", "Wed Dec 26 8:00 (time zone not told)"), ("grandfathered", "no"), ("grandfathered until", "–"),
        ("today date", "Sat Jan 5"), ("today credits", "0"), ("rate limits minute used", "1"), ("rate limits minute limit", "10"),
        ("rate limits hour used", "2"), ("rate limits hour limit", "100"), ("rate limits day used", "14"), ("rate limits day limit", "500"),
        ("regular credits source", "free"), ("regular credits period", "lifetime"), ("regular credits used", "3"),
        ("regular credits limit", "5"), ("regular credits remaining", "2"), ("regular credits resets at", "–"), ("api credits plan", "–"),
        ("api credits packs balance", "0"), ("api credits total remaining", "0"), ("tracks active", "0"), ("tracks limit", "1"),
        ("jobs active", "0"), ("jobs limit", "0"))
    new = _left(provider, plan={"key": "free", "renews_at": "2030-02-01"}, tracks=7, jobs=[{"kind": "quote"}]).figures      # and new ones
    assert {("plan renews at", "Fri Feb 1"), ("tracks", "7"), ("jobs 1 kind", "quote")} < {*new}


@pytest.mark.parametrize(("rows", "shown"), [
    ([{"date": "2030-01-04", "credits": 2}, {"date": "2030-01-05", "credits": 4}], (("today date", "Sat Jan 5"), ("today credits", "4"))),
    ([{"date": "2030-01-05", "credits": 10**4_000, "of": {"book": 4}}, {"date": "2030-01-06", "credits": 1}], (
        ("today date", "Sat Jan 5"), ("today credits", "a number"), ("today of book", "4"))),
    ([{"date": "2030-01-04", "credits": 2}], ()), ([{"date": ["2030-01-05"], "credits": 2}, {"credits": 2}], ()), ([27, "2030-01-05"], ()),
    ([["2030-01-05", 27]], ()), ([None, None], ()), ([], ()), (None, ()), ({"date": "2030-01-05"}, ()), ("2030-01-05", ()), (27, ())])
def test_of_the_days_the_list_has_only_today(provider, rows, shown):  # noqa: F811
    figures = _left(provider, daily=rows).figures
    assert tuple(x for x in figures if x[0].startswith(("today", "daily"))) == shown
    assert figures == (*figures[:16], *shown, *_left(provider, daily=None).figures[16:])


def test_a_part_that_is_not_there_leaves_no_line(provider):  # noqa: F811
    left = _left(provider, plan="free", data_metering=None, api_credits=None, rate_limits=None, tracks=None, jobs=None, daily=None)
    assert left.figures[0] == ("plan", "free") and len(left.figures) == 7


def test_the_list_of_all_figures_has_an_end(provider):  # noqa: F811
    for n in (59, 60, 61, 5_000):
        figures = _left(provider, data_metering=list(range(n)), **dict.fromkeys(
            ("plan", "regular_credits", "api_credits", "rate_limits", "tracks", "jobs", "daily"))).figures
        assert len(figures) == min(n, 61) and (figures[-1] == ("and more", "")) == (n > 60) and ("59", "58") in figures


def test_lookups_that_are_left_are_called_so_only_with_the_documented_names(provider):  # noqa: F811
    left = _left(provider, data_metering={"used": 34, "limit": 250, "remaining": 216, "period": "daily", "month": {"remaining": 1590}})
    assert (left.lookups.left, left.lookups.limit, left.lookups.period) == (216, 250, U.DAILY)
    assert left.lookups.others == (("used", "34"), ("period", "daily"), ("month remaining", "1,590"))
    for part in ({"units_remaining": 216, "limit": 250}, {"day": {"remaining": 216, "limit": 250}}, [{"remaining": 216, "limit": 250}],
                 {"used": 34, "limit": 250}):
        left = _left(provider, data_metering=part)
        assert left.lookups.left is None and len(left.lookups.others) == 2
    left = _left(provider, data_metering={"remaining": 300, "limit": 250})                      # more than all of them can't be left
    assert (left.lookups.left, left.lookups.limit, left.lookups.others) == (300, None, (("limit", "250"),))


@pytest.mark.parametrize(("value", "shown"), [
    (0, "0"), (20_000, "20,000"), (-3, "-3"), (12.5, "12.5"), (1234.0, "1,234"), (0.02, "0.02"), (10**9, "a number"), (1e300, "a number"),
    (float("nan"), "a number"), (True, "yes"), (False, "no"), (None, "–"), ("regular_plan", "regular plan"), ("daily", "daily"),
    ("2030-01-06T00:00:00Z", "Sun Jan 6 0:00"), ("2030-01-06T01:30:00+01:00", "Sun Jan 6 0:30"), ("2030-01-06", "Sun Jan 6"),
    ("2030-01-06T07:05:00", "Sun Jan 6 7:05 (time zone not told)"), ("0001-01-01T00:00:00Z", "a text like 0000-00-00T00:00:00Z"),
    ("9999-12-31T23:59:59-23:59", "a text like 0000-00-00T00:00:00-00:00"), ("2030-13-45T00:00:00Z", "a text like 0000-00-00T00:00:00Z"),
    ("20300106", "a text like 00000000"), ("A sentence of the provider.", "a text"), ("te***@example.com", "a text"), ("", "a text"),
    ("<b>no</b>", "a text"), ("https://example.com/x", "a text"), ("\ud800", "a text"), ("x" * 5_000, "a text"),
    ("mbc_live_QQ7zz", "–")])                                 # the key of anybody: it is taken out before this
def test_a_value_is_shown_as_a_figure_a_time_or_a_word_and_a_text_only_as_one(provider, value, shown):  # noqa: F811
    left = _left(provider, data_metering={"units": value})
    assert left.lookups.others == (("units", shown),)


def test_names_are_shown_only_if_they_look_like_names(provider):  # noqa: F811
    part = {"per_day": 1, "<b>x</b>": 2, "day 1": 3, "x" * 41: 4, "Müller": 5, "": 6, "a": {"b_c": {"d": 7}}, "list": [8, [9]],
            "mbc_live_QQ7zz": 10}
    left = _left(provider, data_metering=part, plan=None)
    assert left.figures[:10] == (("per day", "1"), *(("another field", str(n)) for n in range(2, 7)), ("a b c d", "7"),
                                 ("list 1", "8"), ("list 2 1", "9"), ("another field", "10"))
    assert left.lookups.others == (*left.figures[:6], ("and more", ""))
    assert _left(provider, data_metering={"a" * 40: {"b" * 40: 1}}).lookups.others == ((f"{'a' * 40} {'b' * 19}", "1"),)
    assert _left(provider, data_metering=88).lookups.others == (("", "88"),)


def test_a_long_list_is_cut_and_says_so(provider):  # noqa: F811
    for n in (5, 6, 7, 5_000):
        others = _left(provider, data_metering={"units": list(range(n))}).lookups.others
        assert len(others) == min(n, 7) and (others[-1] == ("and more", "")) == (n > 6) and ("units 5", "4") in others


# ---------------------------------------------------------------- the credits of an API plan
def test_the_credits_of_an_api_plan_are_told_if_there_are_any(provider):  # noqa: F811
    """They pay for codes too, so the regular ones no longer say for how many there is enough."""
    for part in (None, {}, [], {"plan": None, "packs": {"balance": 0}, "total_remaining": 0}, {"plan": None, "packs": []},
                 {"plan": {"used": 0, "limit": 0}, "total_remaining": 0}, {"active": False}, "none"):
        left = _left(provider, api_credits=part)
        assert left.api == U.Pot() and left.codes == 1
    left = _left(provider, api_credits=API)
    assert left.api == U.Pot(920, others=(("plan used", "120"), ("plan limit", "1,000"), ("packs balance", "40")))
    assert (left.credits.left, left.codes) == (2, None)
    left = _left(provider, api_credits={"packs": [{"credits": 500}]})
    assert left.api == U.Pot(others=(("packs 1 credits", "500"),)) and left.codes is None


# ---------------------------------------------------------------- answers that are not as documented
def test_everything_that_is_missing_is_named_at_once(provider):  # noqa: F811
    """One picture of the page has to be enough for support."""
    def details(**parts) -> dict:
        return dict(_left(provider, **parts).details.rows())
    first = {"Step": C.USAGE, "HTTP status": "200", "Answer": "valid JSON"}
    assert details(regular_credits={"left": 2}, data_metering=None) == {
        **first, "Missing": "data_metering, regular_credits.remaining",
        "Other fields": "charge_order, plan, api_credits, rate_limits, daily, jobs, tracks, regular_credits.left"}
    assert details(regular_credits={"remaining": "2"}, data_metering={}) == {
        **first, "Note": "regular_credits.remaining: a text, data_metering: empty"}
    assert details(regular_credits=[2]) == {**first, "Missing": "regular_credits.remaining"}


@pytest.mark.parametrize("answer", [{"usage": {"left": 2}}, {"regular_credits": None, "data_metering": None}, {"regular_credits": {}},
                                    {"data": {"regular_credits": FREE}}, {"regular_credits": [], "data_metering": {}, "api_credits": 0}])
def test_an_answer_without_credits_and_lookups_is_refused_in_words(desk, provider, answer):  # noqa: F811
    provider.answers = {"/usage": Answer(200, answer)}
    with pytest.raises(C.ApiError) as e:
        desk.usage()
    assert str(e.value) == ("Look-up of your credits failed: the answer of Manage Bet Codes has nothing about credits or lookups. This "
                            "look-up changed nothing.")
    assert e.value.code == "bad_response" and e.value.next_step and "regular_credits" in str(e.value.details.rows())


@pytest.mark.parametrize(("answer", "says"), [
    (_refusal(401, "invalid_key"), "did not accept the API key"), (_refusal(403, "plan_required"), "plan"),
    (_refusal(429, "rate_limited"), "Wait a minute"), (Answer(500, None), "HTTP 500"), (Answer(200, None), "agreed format"),
    (Answer(200, [FREE]), "built differently than documented"), (Answer(200, {}), "is empty"), (Answer(302, {}), "HTTP 302"),
    (requests.ConnectionError("x"), "can't be reached"), (requests.ReadTimeout("x"), "took too long")])
def test_whatever_goes_wrong_it_says_that_nothing_was_changed(desk, provider, answer, says):  # noqa: F811
    """Not that no code was requested: nobody wanted one."""
    provider.answers = {"/usage": answer}
    with pytest.raises(C.ApiError) as e:
        desk.usage()
    assert says in str(e.value) and str(e.value).endswith("This look-up changed nothing.") and e.value.details.stage == C.USAGE
    assert provider.paths() == ["/usage"]                     # asked once


def test_a_text_that_looks_like_the_key_is_left_out_and_that_is_told(provider):  # noqa: F811
    parts = {"data_metering": {"units": 12, "trace": SECRET[:9]}, "plan": SECRET[4:12]}
    provider.answers = {"/usage": Answer(200, provider.usage(None, **parts))}
    left = U.read(C.ManageBetCodes(FAKE).usage(), NOW)
    assert left.lookups.others == (("units", "12"), ("trace", "–")) and left.credits.left == 2
    assert dict(left.details.rows())["Left out"] == "text that looks like the API key"


def _anything(r: random.Random, depth: int = 0):
    """A JSON value that nobody would expect."""
    names = ("remaining", "limit", "period", "used", "resets_at", "units", "daily_cap", "x y", "", SECRET[:7], "<i>", *TRIAL, *PLAN, *API)
    if depth < 4 and r.random() < .45:
        held = [_anything(r, depth + 1) for _ in range(r.randrange(5))]
        return held if r.random() < .4 else {r.choice(names): x for x in held}
    return r.choice([*ODD, 0, 1, 2, 5, 28, 250, -4, 2.5, "daily", "lifetime", "2030-01-06T00:00:00Z", "2030-01-06", "a text", SECRET[:7]])


def test_no_answer_is_a_program_error_and_nothing_else_of_it_comes_out(provider):  # noqa: F811
    """What is shown of any answer: figures, times and words, never a sentence, a sign of HTML or a part of the key."""
    r, client, told, free, plans = random.Random(70), C.ManageBetCodes(FAKE), 0, 0, 0
    for _ in range(3_000):
        answer = {name: _anything(r) for name in ("regular_credits", "data_metering", "api_credits", "plan", "daily", "account", "keys")
                  if r.random() < .9}
        if r.random() < .5:                                   # and those that are nearly as usual
            credits, lookups = r.choice([(FREE, TRIAL), (DAILY, PLAN)])
            answer |= {"regular_credits": credits, "data_metering": {**lookups, r.choice(list(lookups)): _anything(r, 3)}}
        provider.answers = {"/usage": Answer(200, answer)}
        try:
            left = U.read(client.usage(), NOW)
        except C.ApiError as e:
            assert e.code == "bad_response"
            continue
        told += 1
        for pot in (left.credits, left.lookups, left.api):
            assert pot.left is None or type(pot.left) is int and 0 <= pot.left < 10**9
            assert pot.limit is None or type(pot.limit) is int and pot.limit >= pot.left
            assert pot.period in ("", U.ONCE, U.DAILY) and len(pot.others) <= 7
        assert len(left.figures) <= 61
        for text in (x for pair in (*left.credits.others, *left.lookups.others, *left.api.others, *left.figures) for x in pair):
            assert re.fullmatch("[A-Za-z0-9 ,.:+()–?/_-]{0,70}", text) and SECRET[:7].casefold() not in text.casefold(), text
        if left.terms and left.credits.period == U.DAILY:
            plans += 1
            assert (left.lookups.left, left.terms.ends) == (None, None) and 0 < min(left.terms.a_day, left.terms.a_month)
        elif left.terms:
            free += 1
            assert left.credits.period == U.ONCE and 0 <= left.lookups.left <= left.lookups.limit and left.terms.a_month is None
            assert left.terms.ends is None or left.terms.ends > NOW or left.lookups.left == 0
        assert left.codes is None or left.codes == left.credits.left // 2
        assert pickle.loads(pickle.dumps(left)) == left and left.details.rows() == tuple(left.details.rows())
    assert told > 1_000 and free > 200 and plans > 200


# ---------------------------------------------------------------- the page
def _ask(at):
    """Tap the button of the panel."""
    at.button(key="bc_usage_ask").click().run()
    assert not at.exception, at.exception
    return at


def test_after_signing_in_nothing_is_asked_and_the_panel_offers_it(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch)
    text = _text(at)
    assert "Credits and lookups" in text and at.button(key="bc_usage_ask").label == "Show what is left (free)"
    assert "Credits left" not in text and "Ghana time. After" not in text and fixtures.calls == []
    fixtures.github.calls.clear()
    at.pools.clear()
    at.button(key="bc_logout").click().run()
    assert "Credits" not in _closed(at, fixtures)


def test_one_tap_is_one_question_and_the_numbers_stay(monkeypatch, fixtures):  # noqa: F811
    at = _ask(_open(monkeypatch))
    assert fixtures.paths() == ["/usage"] and at.button(key="bc_usage_ask").label == "Refresh" and not at.error
    for _ in range(2):
        text = _text(at)
        for says in ("Credits left", "2 of 5", "enough for 1 code</div>", "free ones, given only once</div>", "Data lookups left",
                     "243 of 300", f"free trial until {_day(11)}, at most 100 a day", "Ghana time. After a check or a code, tap Refresh."):
            assert says in text, says
        assert "Names in small letters" not in text and "API plan credits" not in text and "Details for support" not in text
        at.button(key="bc_check").click().run()               # another tap asks for other things, and not for this
        assert "/usage" not in fixtures.paths()[1:]
    kept = repr(_session(at)) + _text(at)
    assert not [x for x in (*WHOSE, KEY) if x in kept] and pickle.dumps(_session(at))


def _day(days: int) -> str:
    t = pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=days)
    return f"{t:%a %b} {t.day}"


def test_the_other_figures_are_in_a_list_that_opens(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch)
    assert not at.expander
    [box] = _ask(at).expander
    [html] = box.get("html")
    assert box.label == "All figures of Manage Bet Codes" and not box.proto.expanded
    for says in ("search daily limit <b>100</b>", "trial units used <b>57</b>", "grandfathered <b>no</b>", "regular credits used <b>3</b>"):
        assert says in html.value and _text(at).count(says) == 1, says


@pytest.mark.parametrize(("change", "count", "says"), [
    ({"trial_units_used": 300}, "0 of 300", "the free trial is used up, so a check needs a plan now"),
    ({"trial_started_at": "2026-01-02T08:00:00"}, "0 of 300", "the free trial ended on Fri Jan 16, so a check needs a plan now"),
    ({"trial_started_at": "2026-01-02T08:00:00", "trial_units_used": 300}, "0 of 300", "the free trial ended on Fri Jan 16"),
    ({"trial_started_at": None}, "243 of 300", "free trial, at most 100 a day"),
    ({"trial_daily_cap": None}, "243 of 300", "free trial until"),
    ({"trial_started_at": None, "trial_daily_cap": 0}, "243 of 300", "free trial</div>")])
def test_why_no_free_lookups_are_left_is_told(monkeypatch, fixtures, change, count, says):  # noqa: F811
    plain = fixtures.usage(None)["data_metering"]
    fixtures.answers["/usage"] = Answer(200, fixtures.usage(None, data_metering={**plain, **change}))
    text = _text(_ask(_open(monkeypatch)))
    assert count in text and says in text and ("needs a plan" in text) == count.startswith("0")
    assert ("a day" in text) == ("a day" in says) and "Not available" not in text


def _cards(at) -> str:
    """The cards of the panel, without the list below them."""
    [html] = [x.value for x in at.get("html") if "glass-stat-card" in x.value]
    return html


def test_a_plan_says_what_it_allows_and_that_the_rest_is_not_told(monkeypatch, fixtures):  # noqa: F811
    plain = fixtures.usage(None)["data_metering"]
    fixtures.answers["/usage"] = Answer(200, fixtures.usage(None, regular_credits=DAILY, data_metering={**plain, **PLAN}))
    at = _ask(_open(monkeypatch))
    cards, theirs = _cards(at), "Names in small letters are those of Manage Bet Codes."
    for says in ("24 of 28</div>", "enough for 12 codes</div>", "new ones at midnight, Ghana time</div>", "Data lookups</div>",
                 "250 a day</div>", "at most 2,000 a month</div>", "how many are left is not told</div>"):
        assert says in cards, says
    assert "search" not in cards and "trial" not in cards and "Not available" not in cards and theirs not in _text(at)
    used = {**plain, **PLAN, "search_units_used": 43}
    fixtures.answers["/usage"] = Answer(200, fixtures.usage(None, regular_credits=DAILY, data_metering=used))
    more = _cards(_ask(at))
    assert more == cards.replace("is not told</div>", 'is not told</div><div class="edge-meta">search units used <b>43</b></div>')
    assert theirs in _text(at)


def test_the_lookups_of_an_unknown_plan_come_in_the_providers_own_words(monkeypatch, fixtures):  # noqa: F811
    """No line can begin with the dot between two of them, however narrow the card is: it stays with what stands before it."""
    fixtures.answers["/usage"] = Answer(200, fixtures.usage(None, regular_credits=DAILY))
    at = _ask(_open(monkeypatch))
    cards = _cards(at)
    for says in ("24 of 28", "Data lookups</div>", "search daily limit <b>100</b>\u00a0· search monthly limit <b>0</b>",
                 "\u00a0· and more <b></b></div>"):
        assert says in cards, says
    assert "Data lookups left" not in cards and "of 300" not in cards and "free trial" not in cards and " ·" not in cards
    assert "Names in small letters are those of Manage Bet Codes." in _text(at)


def test_refresh_brings_the_new_numbers(monkeypatch, fixtures):  # noqa: F811
    at = _ask(_open(monkeypatch))
    fixtures.answers["/usage"] = Answer(200, fixtures.usage(None, regular_credits=DAILY, data_metering={"remaining": 1216, "limit": 2000}))
    text = _text(_ask(at))
    for says in ("24 of 28", "enough for 12 codes</div>", "new ones at midnight, Ghana time</div>", "Data lookups left", "1,216 of 2,000"):
        assert says in text, says
    assert "2 of 5" not in text and "Names in small letters" not in text and fixtures.paths() == ["/usage"] * 2
    fixtures.answers["/usage"] = Answer(200, fixtures.usage(None, regular_credits={**DAILY, "remaining": 1}, api_credits=API))
    text = _text(_ask(at))
    assert "1 of 28" in text and "API plan credits left" in text and "enough for" not in text      # those pay for codes too
    fixtures.answers["/usage"] = Answer(200, fixtures.usage(None, regular_credits={**DAILY, "remaining": 1}))
    assert "not enough for a code</div>" in _cards(_ask(at)) and "new ones at midnight, Ghana time</div>" in _cards(at)


@pytest.mark.parametrize("period", ["weekly", None])
def test_new_ones_are_only_promised_for_a_documented_period(monkeypatch, fixtures, period):  # noqa: F811
    fixtures.answers["/usage"] = Answer(200, fixtures.usage(None, regular_credits={**DAILY, "period": period}))
    text = _text(_ask(_open(monkeypatch)))
    assert "24 of 28" in text and "enough for 12 codes" in text and "midnight" not in text and "only once" not in text


def test_what_is_not_told_is_not_available(monkeypatch, fixtures):  # noqa: F811
    fixtures.answers["/usage"] = Answer(200, {"regular_credits": {"period": "lifetime", "left": 2}, "data_metering": None})
    text = _text(_ask(_open(monkeypatch)))
    assert text.count("Not available") == 1 and "Credits left" not in text and "enough for" not in text and "left <b>2</b>" in text
    assert "Details for support · Step: Look-up of your credits · HTTP status: 200 · Answer: valid JSON · Missing: data_metering, " \
           "regular_credits.remaining · Other fields: regular_credits.period, regular_credits.left" in text


def test_if_it_fails_the_page_says_why_and_the_old_numbers_stay(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch)
    fixtures.answers["/usage"] = _refusal(401, "invalid_key")
    [error] = _ask(at).error
    assert "did not accept the API key" in error.value and "This look-up changed nothing." in error.value and "What to do" in error.value
    text = _text(at)
    assert "Error code: invalid_key" in text and "raw provider text" not in text and "Credits left" not in text
    assert at.button(key="bc_usage_ask").label == "Show what is left (free)" and at.multiselect
    fixtures.answers.clear()
    assert not _ask(at).error and "2 of 5" in _text(at)
    fixtures.answers["/usage"] = requests.ConnectionError("x")
    [error] = _ask(at).error
    assert "can't be reached" in error.value and "2 of 5" in _text(at) and at.button(key="bc_usage_ask").label == "Refresh"
    fixtures.answers["/usage"] = Answer(200, {"usage": 2})
    assert "nothing about credits or lookups" in _ask(at).error[0].value and "2 of 5" in _text(at)
    fixtures.answers.clear()
    assert not _ask(at).error


def test_who_is_signed_out_meanwhile_asks_nothing(monkeypatch, fixtures):  # noqa: F811
    """The guard of every step, should the page ever let someone through."""
    at = _open(monkeypatch)

    def nobody():
        raise O.NotOwner("Only the owner can use this.")
    monkeypatch.setattr(O, "require", nobody)
    assert "Only the owner can use this." in _ask(at).error[0].value and fixtures.calls == []


def test_the_check_and_the_tick_stay_as_they_are(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    asked, picks = fixtures.paths(), at.multiselect[0].value
    _ask(at)
    assert fixtures.paths() == [*asked, "/usage"] and at.multiselect[0].value == picks and _tick(at, "bc_yes_").value is True
    assert fixtures.github.calls and {method for method, *_ in fixtures.github.calls} == {"GET"}      # nothing was written down
    button = _button(at, "bc_generate_")
    assert not button.disabled
    button.click().run()
    assert [c.value for c in at.code] == ["TEST5"] and fixtures.paths().count("/book") == 1 and fixtures.paths().count("/usage") == 1


def test_numbers_from_before_a_code_say_so(monkeypatch, fixtures):  # noqa: F811
    at = _ask(_open(monkeypatch))
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    assert "before your last request" not in _text(at)
    _button(at, "bc_generate_").click().run()
    text = _text(at)
    assert [c.value for c in at.code] == ["TEST5"] and "2 of 5" in text and "/usage" not in fixtures.paths()[1:]
    assert "Ghana time: **before your last request for a code**. Tap Refresh." in text and "After a check or a code" not in text
    fixtures.answers["/usage"] = Answer(200, fixtures.usage(None, regular_credits={**FREE, "used": 5, "remaining": 0}))
    text = _text(_ask(at))
    assert "0 of 5" in text and "not enough for a code</div>" in text and "before your last request" not in text


def test_the_list_of_matches_keeps_its_place(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch, rows=MIXED, legs=())
    place = _place(at)
    assert _place(_ask(at)) == place
    fixtures.answers["/usage"] = Answer(200, {})
    assert _place(_ask(at)) == place and at.error
    at.session_state["bc_notice"] = ("error", "Something went wrong.")
    text = _text(at.run())
    assert _place(at) == place and text.index("Something went wrong.") < text.index("Credits and lookups") < text.index("1. Your picks")


def test_an_update_or_a_restart_of_the_app_forgets_the_numbers(monkeypatch, fixtures):  # noqa: F811
    """Both end the sign-in, so the page never meets what another version of the app has kept."""
    at = _ask(_open(monkeypatch))
    for asked in (fixtures.calls, fixtures.github.calls, at.pools):
        asked.clear()
    monkeypatch.setattr(O, "_STAMP_KEY", b"another process")
    _closed(at.run(), fixtures)
    assert "bc_told" not in _session(at)
    _enter(at)
    assert at.button(key="bc_usage_ask").label == "Show what is left (free)" and fixtures.calls == []


def test_the_panel_writes_every_text_as_a_text(monkeypatch, fixtures):  # noqa: F811
    """No name or value gets this far that could be HTML. Should one ever do, it must be nothing but a text."""
    at = _open(monkeypatch)
    others = (("<img src=x>", "<i>1</i>"),)
    pot = U.Pot(others=others)
    at.session_state["bc_told"] = {"told": U.Left(NOW, pot, U.Pot(3, 5, "", others), api=pot, figures=others)}
    text = _text(at.run())
    assert text.count("&lt;img src=x&gt; <b>&lt;i&gt;1&lt;/i&gt;</b>") == 4 and "<img" not in text and "<i>1" not in text
    assert "Data lookups left" in text and "3 of 5" in text and "Credits left" not in text


def test_signing_out_forgets_the_numbers(monkeypatch, fixtures):  # noqa: F811
    at = _ask(_open(monkeypatch))
    assert "bc_told" in _session(at)
    at.button(key="bc_logout").click().run()
    assert "bc_told" not in _session(at) and "2 of 5" not in _text(at)


def test_beside_the_check_there_is_a_way_to_the_numbers(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch)
    [says] = [c.value for c in at.caption if c.value.startswith("Checking makes no code.")]
    assert says.endswith("[See what you have left](#credits-and-lookups)")
    assert [m.value for m in at.markdown if "Credits and lookups" in m.value] == ["###### Credits and lookups"]      # where that leads


def test_a_blocked_booking_stays_blocked(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    fixtures.answers["/book"] = requests.ReadTimeout("x")
    _button(at, "bc_generate_").click().run()
    [record] = new_ledger().records()
    assert record.status == L.UNKNOWN
    _ask(at)
    assert at.button(key="bc_check").disabled and new_ledger().records() == [record] and fixtures.paths().count("/book") == 1


def test_there_is_no_place_for_whose_account_it_is():
    """A new field here needs a second thought: what is in it can reach the page and the session."""
    assert {f.name for f in fields(U.Left)} == {"at", "credits", "lookups", "terms", "api", "figures", "details"}
    assert {f.name for f in fields(U.Pot)} == {"left", "limit", "period", "others"}
    assert {f.name for f in fields(U.Terms)} == {"a_day", "a_month", "ends"}
