"""Booking codes with more than 20 and up to 50 picks (nba_edge/booking/workflow.py and app_pages/booking_codes.py). The provider takes 50 picks
for one code, four questions with their whole lists in one request and, with the plan Starter, 20 requests a minute (its documentation, read
2026-12-25). So a check of so many picks is longer, and more can happen on the way: what it has found by then is not lost. A check of up to 20
new picks asks what it asked before, and every pick is checked as before.

The provider and GitHub are the stand-ins of test_booking_codes: no test uses the network, a real key or a credit. All matches are made up.
"""
# ruff: noqa: F811 - the fixtures come from other files

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace

import pandas as pd
import pytest
import requests
import streamlit as st

from nba_edge import accumulator as A
from nba_edge import mixed_slip_store as S
from nba_edge import share
from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import workflow as W
from nba_edge.ui import slip
from tests.test_accumulator import mem_store  # noqa: F401 - the saved accumulators, in memory
from tests.test_booking_browser import BUILDER, _app, _chosen, _go, _pick
from tests.test_booking_codes import BOOK, KEY, NOW, SPORTY, Answer, _pool, _refusal, _row, _yes, new_ledger, provider  # noqa: F401
from tests.test_booking_fewer_lookups import _check, _code, _desk, _football, _lookups, _memory, _ok, _plan, _searched
from tests.test_booking_long_lists import CHANGED, TOO_MANY, Index, _many, _others, _with
from tests.test_booking_next_steps import _generate, _links, _message, _save, slips  # noqa: F401
from tests.test_booking_page import SOON, _button, _open, _started_anew, _text, _tick, fixtures  # noqa: F401
from tests.test_booking_sportybet import _choose
from tests.test_booking_usage import _ask

MOST, CALLS = 50, 17                # picks of a code, and search requests of a check of more than 20 new matches
BEFORE = 9                          # search requests of every other check, as it was
UNFINISHED = "This check had no request left to look further for this match. Check again: the app goes on with it."
SPORTS = [("Soccer",), ("Soccer", "NBA"), ("NBA", "Soccer", "Soccer")]


def _refused(done: W.Preparation) -> dict[str, str]:
    assert done.review is None and done.problems
    return {p.key: p.message for p in done.problems}


def _question(r: dict) -> str:
    """What the provider is asked for this pick."""
    away, at, home = r["match"].partition(" @ ")
    return f"{home} vs {away}" if at else r["match"]


def _keys(rows) -> list[str]:
    return [r["key"] for r in rows]


def _lines(review: W.Review) -> list[str]:
    return [x.leg.key for x in review.lines]


def _remembered(desk: W.BookingDesk, rows, bookmaker=SPORTY) -> list[str]:
    """The picks that the next check will not search for."""
    legs, _ = W._legs(_keys(rows), _pool(*rows), bookmaker, NOW)
    return [x.key for x in legs if W._recall(desk.memory, bookmaker, x, NOW)]


def _whole(provider, n: int) -> None:
    """The answer to a request for a code names all ``n`` picks, and their odds."""
    provider.answers["/book"] = lambda body: Answer(201, provider.book(body, picks=[{}] * n, total_odds=None))


def _breaks(index: Index, at: int, fault) -> None:
    """The ``at``-th search request from now on goes wrong."""
    index.asked.clear()

    def change(data, start):
        if len(index.asked) != at:
            return data
        if isinstance(fault, Exception):
            raise fault
        return fault
    index.change = change


def _works_again(index: Index) -> None:
    index.asked.clear()
    index.change = lambda data, start: data


# ---------------------------------------------------------------- how many
def test_a_code_has_fifty_picks_at_most(provider):
    rows = _many(51)
    done = _check(_desk(_memory()), *rows)
    assert _refused(done) == {"": "A booking code can have 50 picks at most here."} and provider.calls == []
    assert W.MAX_LEGS == MOST and _lines(_ok(_desk(_memory()), *rows[:50])) == _keys(rows[:50])


@pytest.mark.parametrize("bookmaker", [SPORTY, BOOK])
@pytest.mark.parametrize("sports", SPORTS)
@pytest.mark.parametrize("n", [21, 37, 50])
def test_from_the_check_to_the_code(provider, n, sports, bookmaker):
    """Every pick is looked for, found and in the code, in the order of the slip. Check and code together stay within the 20 requests that
    Starter allows in one minute."""
    Index(provider)
    _whole(provider, n)
    rows, desk = _many(n, sports), _desk(_memory())
    review = _ok(desk, *rows, bookmaker=bookmaker)
    assert _lines(review) == _keys(rows) and [x.home for x in review.lines] == [f"Home {i} City" for i in range(n)]
    record = _code(desk, review)
    assert len(record.picks) == n == len(set(record.picks)) and record.warnings == () and W.sound(record)
    with_key = [path for _, path, _, headers in provider.calls if "X-API-Key" in headers]
    assert len(with_key) <= 20 and with_key[-3:] == ["/resolve", "/resolve", "/book"] and with_key.count("/book") == 1
    assert _lookups(provider) == 3 * n and [len(body["picks"]) for body in provider.sent("/resolve")] == [n, n]


@pytest.mark.parametrize("sports", SPORTS)
@pytest.mark.parametrize("n", [21, 36, 49, 50])
def test_a_long_check_asks_for_every_match_and_never_more_than_seventeen_times(provider, n, sports):
    """Here every list is longer than the app reads."""
    index, rows = Index(provider, 250, 0), _many(n, sports)
    done = _check(_desk(_memory()), *rows)
    assert _refused(done) == dict.fromkeys(_keys(rows), TOO_MANY) and len(index.asked) == CALLS
    asked = [(start, q) for start, names in index.asked for q in names]
    assert len(set(asked)) == len(asked) and sorted(q for start, q in asked if start == 0) == sorted(map(_question, rows))
    assert "/resolve" not in provider.paths()


@pytest.mark.parametrize("n", [1, 4, 13, 20])
def test_up_to_twenty_new_matches_are_looked_for_as_before(provider, n):
    """Only those count that are not remembered: of 50 picks it can be one."""
    index, rows, desk = Index(provider), _many(50), _desk(_memory())
    _ok(desk, *rows[n:])
    index.lists = {_question(r): _others(250) for r in rows[:n]}
    index.asked.clear()
    done = _check(desk, *rows)
    first = -(-n // 4)
    assert set(_refused(done)) == set(_keys(rows[:n])) and len(index.asked) == min(first * 4, BEFORE)
    assert {q for _, names in index.asked for q in names} == set(map(_question, rows[:n]))


def test_the_odds_of_a_long_slip_may_take_longer(provider, monkeypatch):
    """The provider's own time-out should come first: what it has found out by then would be lost."""
    waits, post = [], requests.post
    monkeypatch.setattr(requests, "post", lambda url, **k: waits.append((url.rpartition("/")[2], k["timeout"])) or post(url, **k))
    for n, wait in ((20, C.TIMEOUT), (21, C.BOOK_TIMEOUT), (50, C.BOOK_TIMEOUT)):
        waits.clear()
        _ok(_desk(_memory()), *_many(n))
        assert waits[-1] == ("resolve", wait) and {t for what, t in waits if what == "search"} == {C.TIMEOUT}


# ---------------------------------------------------------------- long lists and other names
def test_what_no_request_was_left_for_comes_with_the_next_check(provider):
    """50 picks take 13 requests, and four are left: 16 long lists are read to their end, and the 17th is not. The owner is told to check again,
    and then the app asks for that one alone."""
    index, rows, desk = Index(provider), _many(50), _desk(_memory())
    for r in rows[:17]:
        index.lists[r["match"]] = _with(_others(60), (55, index.right({"q": r["match"]})))
    done = _check(desk, *rows)
    assert _refused(done) == {rows[16]["key"]: UNFINISHED} and len(index.asked) == CALLS and [p.again for p in done.problems] == [True]
    assert done.problems[0].facts.startswith("The provider's list: more than 50 matches") and "/resolve" not in provider.paths()
    index.asked.clear()
    assert _lines(_ok(desk, *rows)) == _keys(rows)
    assert index.asked == [(0, [rows[16]["match"]]), (50, [rows[16]["match"]])]


def test_sixteen_long_lists_beside_thirty_four_short_ones_are_read_at_once(provider):
    index, rows = Index(provider), _many(50)
    for r in rows[:16]:
        index.lists[r["match"]] = _with(_others(60), (55, index.right({"q": r["match"]})))
    assert _lines(_ok(_desk(_memory()), *rows)) == _keys(rows) and len(index.asked) == CALLS


def test_another_name_of_a_team_is_tried_as_long_as_requests_are_left(provider):
    """17 of 50 matches are only found by the app's own name of the team, not by SportyBet's. 16 of them are found now, one the next time."""
    index, desk = Index(provider, 3), _desk(_memory())
    rows = [_football(300 + i, match=f"Home {i} vs Manchester United") for i in range(17)] + _many(33)
    index.whole = lambda q, whole=index.whole: [] if "Man Utd" in q["q"] else whole(q)
    done = _check(desk, *rows)
    assert _refused(done) == {rows[16]["key"]: UNFINISHED} and done.problems[0].again and len(index.asked) == CALLS
    index.asked.clear()
    assert _lines(_ok(desk, *rows)) == _keys(rows)
    assert index.asked == [(0, ["Home 16 vs Man Utd"]), (0, ["Home 16 vs Manchester United"])]


def test_another_name_in_a_second_sport_waits_as_well(provider):
    """The other names of 16 football teams take the four requests that are left. So an NBA match with two names waits for the next check."""
    index, desk = Index(provider, 3), _desk(_memory())
    late = _row("nba:400:pick", "NBA", "LAL @ BOS", "Boston Celtics to win", "home", competition="NBA")
    rows = [*(_football(300 + i, match=f"Home {i} vs Manchester United") for i in range(16)), *_many(32, ("Soccer", "NBA")), late]
    index.whole = lambda q, whole=index.whole: [] if "Man Utd" in q["q"] or "Lakers" in q["q"] else whole(q)
    done = _check(desk, *rows)
    assert _refused(done) == {late["key"]: UNFINISHED} and done.problems[0].again and len(index.asked) == CALLS
    index.asked.clear()
    assert _lines(_ok(desk, *rows)) == _keys(rows)
    assert index.asked == [(0, ["Boston Celtics vs Los Angeles Lakers"]), (0, ["BOS vs LAL"])]


def test_nobody_is_told_to_check_again_if_that_changes_nothing(provider):
    """Without a memory the next check begins at the start, and if this one has found nothing new, the next one won't either."""
    index, rows = Index(provider), _many(50)
    for r in rows[:17]:
        index.lists[r["match"]] = _with(_others(60), (55, index.right({"q": r["match"]})))
    done = _check(_desk(), *rows)
    assert _refused(done) == {rows[16]["key"]: TOO_MANY} and not done.problems[0].again
    Index(provider, 190, 180)
    desk = _desk(_memory())
    for _ in range(2):
        done = _check(desk, *rows)
        assert set(_refused(done).values()) == {TOO_MANY} and not any(p.again for p in done.problems) and _remembered(desk, rows) == []


def test_a_list_that_is_too_long_or_was_changed_stays_refused(provider):
    """More than 200 matches for two teams: none is chosen, however often the owner checks. So it is no case for the next check."""
    index, rows, desk = Index(provider), _many(50), _desk(_memory())
    index.lists[rows[0]["match"]] = _with(_others(250), (3, index.right({"q": rows[0]["match"]})))
    index.lists[rows[1]["match"]] = _others(60)
    index.change = lambda data, start: _refusal(409, "page_expired") if len(index.asked) == 14 else data      # the second page of both
    done = _check(desk, *rows)
    assert _refused(done) == {rows[0]["key"]: CHANGED, rows[1]["key"]: CHANGED} and not any(p.again for p in done.problems)
    _works_again(index)
    done = _check(desk, *rows)
    assert _refused(done) == {rows[0]["key"]: TOO_MANY, rows[1]["key"]: W.LOOSE} and [s for s, _ in index.asked] == [0, 50, 100, 150]
    assert not any(p.again for p in done.problems)


def test_a_match_that_is_too_early_is_still_called_so(provider):
    """SportyBet's list reaches a week ahead. For a match after that no other name of a team helps, so the owner is not sent round in circles."""
    index, desk = Index(provider, 3), _desk(_memory())
    late = [_football(300 + i, t=pd.Timestamp(NOW) + timedelta(days=9), match=f"Home {i} vs Manchester United") for i in range(17)]
    rows = [*late, *_many(33)]
    index.whole = lambda q, whole=index.whole: [] if "Man" in q["q"] else whole(q)
    done = _check(desk, *rows)
    assert set(_refused(done)) == set(_keys(late)) and len(index.asked) == CALLS
    assert {p.message for p in done.problems} == {W.NO_MATCH + W.TOO_FAR.format("SportyBet Ghana", 7)} and not any(p.again for p in done.problems)


# ---------------------------------------------------------------- a check that breaks off on the way
GOES_ON = " The app has remembered {} of your {} matches, so the next check goes on from there."
ONLY_ODDS = " The app has remembered every match, so the next check only asks for the odds."
FAULTS = {
    "too many requests": (lambda: _refusal(429, "rate_limited"), "Wait a minute, then try once more."),
    "no answer": (lambda: requests.Timeout(), "Try again in a few minutes."),
    "no connection": (lambda: requests.ConnectionError(), "Try again in a few minutes."),
    "a fault there": (lambda: _refusal(500, "internal_error"), f"Try again in a few minutes. If it stays like this, {C._SCREENSHOT}"),
    "busy": (lambda: Answer(503), f"Try again in a few minutes. If it stays like this, {C._SCREENSHOT}"),
    "no JSON": (lambda: Answer(200), f"Try once more in a few minutes. If it stays like this, {C._SCREENSHOT}")}


@pytest.mark.parametrize("fault", FAULTS)
def test_what_a_broken_check_has_found_is_not_lost(provider, fault):
    """The sixth request fails: 20 matches have been found by then. The next check asks for the other 30 only, and then every pick is there."""
    index, rows, desk, (made, then) = Index(provider), _many(50), _desk(_memory()), FAULTS[fault]
    _breaks(index, 6, made())
    with pytest.raises(C.ApiError) as e:
        _check(desk, *rows)
    assert e.value.next_step == then + GOES_ON.format(20, 50) and "No code was requested." in str(e.value)
    assert _remembered(desk, rows) == _keys(rows[:20]) and len(index.asked) == 6 and "/resolve" not in provider.paths()
    _works_again(index)
    assert _lines(_ok(desk, *rows)) == _keys(rows)
    assert [q for _, names in index.asked for q in names] == [r["match"] for r in rows[20:]]


@pytest.mark.parametrize("n", [3, 12, 21, 50])
def test_wherever_it_breaks_off_the_next_check_has_the_same_result(provider, n):
    """Some of the lists have a second page. Whichever request fails: every match whose list was read to its end is kept, and the next check
    asks for the others only. Its result is that of a check which never broke off."""
    index, rows = Index(provider), _many(n, ("Soccer", "NBA"))
    for r in rows[::7]:
        index.lists[_question(r)] = _with(_others(60), (55, index.right({"q": _question(r)})))
    whole = _ok(_desk(_memory()), *rows)
    requests_sent = len(index.asked)
    assert requests_sent <= (CALLS if n > 20 else BEFORE)
    for at in range(1, requests_sent + 1):
        desk = _desk(_memory())
        _breaks(index, at, requests.Timeout())
        with pytest.raises(C.ApiError) as e:
            _check(desk, *rows)
        ended = {q for start, names in index.asked[:-1] for q in names if start + 50 >= len(index.lists[q])}
        before = _remembered(desk, rows)
        assert before == [r["key"] for r in rows if _question(r) in ended] and len(before) < n
        assert ("remembered" in e.value.next_step) == bool(before)
        _works_again(index)
        assert _ok(desk, *rows).lines == whole.lines
        asked = [q for start, names in index.asked for q in names if start == 0]
        assert sorted(asked) == sorted(_question(r) for r in rows if r["key"] not in before)


def test_a_match_is_only_kept_from_a_list_that_was_read_to_its_end(provider):
    """The right match stands on the first page of the first list. Its next page is asked for last, and that request fails: there could have been
    the same match once more."""
    index, rows, desk = Index(provider), _many(50), _desk(_memory())
    index.lists[rows[0]["match"]] = _with(_others(60), (2, index.right({"q": rows[0]["match"]})))
    _breaks(index, 14, requests.Timeout())
    with pytest.raises(C.ApiError) as e:
        _check(desk, *rows)
    assert _remembered(desk, rows) == _keys(rows[1:]) and GOES_ON.format(49, 50) in e.value.next_step


def test_a_match_that_is_only_in_another_picks_list_is_not_kept(provider):
    """The sixth match stands in the list of the first as well. Its own list, in which it could be twice, was not read any more."""
    index, rows, desk = Index(provider), _many(50), _desk(_memory())
    index.lists[rows[0]["match"]] = [index.right({"q": rows[i]["match"]}) for i in (0, 5)]
    _breaks(index, 2, requests.Timeout())
    with pytest.raises(C.ApiError):
        _check(desk, *rows)
    assert _remembered(desk, rows) == _keys(rows[:4])
    _works_again(index)
    assert _lines(_ok(desk, *rows)) == _keys(rows)


def test_a_list_that_was_changed_on_the_way_is_not_kept(provider):
    """The next page of the first lists was refused, because the provider has other lists by now. After that the check breaks off."""
    index, rows, desk = Index(provider), _many(50), _desk(_memory())
    for r in rows[:8]:
        index.lists[r["match"]] = _with(_others(60), (2, index.right({"q": r["match"]})))
    faults = {14: _refusal(409, "page_expired"), 15: _refusal(429, "rate_limited")}
    index.change = lambda data, start: faults.get(len(index.asked), data)
    with pytest.raises(C.ApiError) as e:
        _check(desk, *rows)
    assert e.value.code == "rate_limited" and _remembered(desk, rows) == _keys(rows[8:])


@pytest.mark.parametrize("wrong", [
    {"live": True}, {"confidence": "fuzzy"}, {"kickoff": "2030-01-06T20:00:00Z"}, {"kickoff": None}, {"bookable": False}, {"event_id": None},
    {"away": "Away 1 Women"}, {"league": "League Cup"}])
def test_what_would_be_refused_is_not_kept_either(provider, wrong):
    """The same careful rules as at the end of a check."""
    index, rows, desk = Index(provider, 1), _many(50), _desk(_memory())
    index.lists[rows[1]["match"]] = [index.right({"q": rows[1]["match"]}, **wrong)]
    _breaks(index, 3, requests.Timeout())
    with pytest.raises(C.ApiError):
        _check(desk, *rows)
    assert _remembered(desk, rows) == _keys([rows[0], *rows[2:8]])


def test_nothing_is_kept_from_an_answer_with_a_part_of_the_key(provider):
    index, rows, desk = Index(provider), _many(50), _desk(_memory())

    def change(data, start):
        if len(index.asked) == 4:
            raise requests.Timeout
        return {**data, "debug": KEY[9:20]} if len(index.asked) == 2 else data
    index.change = change
    with pytest.raises(C.ApiError) as e:
        _check(desk, *rows)
    assert _remembered(desk, rows) == _keys([*rows[:4], *rows[8:12]]) and GOES_ON.format(8, 50) in e.value.next_step
    assert e.value.details.earlier and KEY[9:20] not in repr(desk.memory._kept) + repr(e.value.details) + e.value.next_step


@pytest.mark.parametrize(("status", "code"), [
    (429, "search_quota_exhausted"), (401, "invalid_key"), (403, "account_blocked"), (403, "plan_required"), (429, "regular_data_cap_reached"),
    (400, "invalid_request"), (422, "too_many_queries")])
def test_where_checking_again_soon_does_not_help_nobody_is_told_so(provider, status, code):
    """The matches are kept all the same: that costs nothing and saves lookups if the owner settles it within three hours."""
    index, rows, desk = Index(provider), _many(50), _desk(_memory())
    _breaks(index, 6, _refusal(status, code))
    with pytest.raises(C.ApiError) as e:
        _check(desk, *rows)
    assert e.value.next_step and "remembered" not in e.value.next_step and _remembered(desk, rows) == _keys(rows[:20])


def test_without_a_memory_or_a_match_nothing_is_said_about_it(provider):
    index, rows = Index(provider), _many(50)
    for desk, at in ((_desk(), 6), (_desk(_memory()), 1)):
        _breaks(index, at, requests.Timeout())
        with pytest.raises(C.ApiError) as e:
            _check(desk, *rows)
        assert e.value.next_step == "Try again in a few minutes."


def test_if_only_the_odds_fail_every_match_is_kept(provider):
    index, rows, desk = Index(provider), _many(50), _desk(_memory())
    provider.answers["/resolve"] = [requests.Timeout()]
    with pytest.raises(C.ApiError) as e:
        _check(desk, *rows)
    assert e.value.next_step == "Try again in a few minutes." + ONLY_ODDS
    _works_again(index)
    _ok(desk, *rows)
    assert index.asked == []


def test_a_mistake_in_the_slip_itself_is_not_called_a_broken_check(provider):
    """Two picks that are one match at the bookmaker, and odds that are too large: to check again changes nothing."""
    rows = _many(50)
    normal = provider.event
    provider.event = lambda q, **k: normal(q, **{"event_id": "ev-1" if q["q"].startswith(("Home 1 ", "Home 2 ")) else q["q"], **k})
    with pytest.raises(C.ApiError) as e:
        _check(_desk(_memory()), *rows)
    assert e.value.code == "same_match" and "remembered" not in e.value.next_step
    provider.event = normal
    provider.odds = {f"ev-Home {i} City": "20.0" for i in range(50)}
    with pytest.raises(C.ApiError) as e:
        _check(_desk(_memory()), *rows)
    assert e.value.code == "odds_too_large" and e.value.next_step == "Remove a few picks above, then check again."


def test_somebody_who_is_signed_out_half_way_is_not_asked_for(provider):
    calls = []

    def guard():
        calls.append(1)
        if provider.paths().count("/events/search") == 5:
            raise PermissionError("signed out")
    Index(provider)
    desk = _desk(_memory(), guard=guard)
    with pytest.raises(PermissionError):
        _check(desk, *_many(50))
    assert provider.paths().count("/events/search") == 5 and "/resolve" not in provider.paths() and len(calls) >= 6


# ---------------------------------------------------------------- lookups, odds and the record
def test_what_a_long_check_needs(provider):
    index, rows, desk = Index(provider), _many(50), _desk(_memory())
    pool = _pool(*rows)
    assert W.lookups(_keys(rows), pool, SPORTY, desk.memory, NOW) == 100
    _breaks(index, 6, requests.Timeout())
    with pytest.raises(C.ApiError):
        _check(desk, *rows)
    assert W.lookups(_keys(rows), pool, SPORTY, desk.memory, NOW) == 80 and desk.memory.used(NOW) == 24       # the lost request counts as well
    _works_again(index)
    _code(desk, _ok(desk, *rows))
    assert desk.memory.used(NOW) == 24 + 80 + 50 and W.lookups(_keys(rows), pool, SPORTY, desk.memory, NOW) == 50


def test_the_odds_of_fifty_picks_together(provider):
    """Worked out to the cent, rounded down, and written in the record as before."""
    rows, desk = _many(50), _desk(_memory())
    provider.odds = {f"ev-Home {i} City": "1.30" if i % 2 else "1.285" for i in range(50)}
    review = _ok(desk, *rows)
    exact = Decimal("1.30") ** 25 * Decimal("1.285") ** 25
    assert exact - Decimal("0.01") < review.combined_odds <= exact and review.combined_odds == Decimal("372530.64")
    _whole(provider, 50)
    record = _code(desk, review)
    assert record.odds == "372530.64" and new_ledger().records()[0] == record


def test_the_record_never_grows_too_long_for_github(provider):
    """GitHub gives a file of up to 1 MB. Settled requests of more than 30 days ago go when there are 300 of them, or fewer with more picks."""
    long = "Wolverhampton Wanderers or Brighton & Hove Albion (12) · Wolverhampton Wanderers vs Brighton & Hove Albion"

    def made(i: int, n: int, days: float, status=L.CREATED) -> L.Record:
        return L.Record(f"{i:024d}", 1, SPORTY, tuple(f"{long} {j}" for j in range(n)), "1.50", NOW - timedelta(days=days), f"{i:032d}", status)
    old, new = made(0, 50, 31), made(1, 50, 29)
    for n, size in ((300, 20), (120, 50)):
        rows = [made(i, size, 40) for i in range(n)]
        assert len(L._dump(rows).encode()) < 1_000_000                                     # the longest that it gets
        assert L._pruned(rows[1:], NOW) == rows[1:] and L._pruned(rows, NOW) == []
    rows = [old, new, made(2, 50, 400, L.UNKNOWN), made(3, 50, 400, L.SENDING), *(made(i, 50, 1) for i in range(4, 130))]
    assert L._pruned(rows, NOW) == rows[1:]                                                # a block never goes, and nothing of the last 30 days
    assert L._pruned(rows[:100], NOW) == rows[:100]


# ---------------------------------------------------------------- the message for WhatsApp
def test_a_long_message_has_no_kick_offs():
    rows = [(f"Over 1.5 · Home {i} vs Away {i}", "Sat Jan 5 15:00") for i in range(21)]
    said = share.picks(rows[:20], .0123)
    assert said.count("\n   Sat Jan 5 15:00") == 20 and "\n\nKick-offs in Ghana time. Chance that all of them win: 1.2%" in said
    said = share.picks(rows, "1 in 808")
    assert said == ("My 21 picks\n\n" + "\n".join(f"{i}. {pick}" for i, (pick, _) in enumerate(rows, 1))
                    + "\n\nChance that all of them win: 1 in 808, by the app's own estimate. Informational only, not betting advice.")


def test_the_longest_slip_of_fifty_fits_in_an_address(monkeypatch, fixtures, slips):
    rows = [{**_football(i, SOON, f"Wolverhampton Wanderers {i} vs Brighton & Hove Albion {i}"), "key": f"epl:{i}:dc1x", "side": "dc1x",
             "market": f"Wolverhampton Wanderers {i} or draw (1X)", "prob": .8} for i in range(50)]
    at = _go(_app(monkeypatch, _keys(rows), rows=rows), BUILDER)
    [link] = _links(at)["WhatsApp"]
    said = _message(link.url)
    assert said.count("Brighton") == 50 and len(link.url) < 8000 and f"all of them win: {A.chance(.8 ** 50, 1)}," in said
    code = share.code("SportyBet Ghana", "K4M8QT", [f"{r['market']} · {r['match']}" for r in rows], "372,530.64", slip.address("K4M8QT"))
    assert len(share.whatsapp(code)) < 8000


# ---------------------------------------------------------------- the page
SLIP = [_football(i, SOON) for i in range(53)]


def _checked(at):
    at.button(key="bc_check").click().run()
    assert not at.exception, at.exception
    return at


def _caption(at) -> str:
    return "\n".join(c.value for c in at.caption)


def test_fifty_picks_on_the_page_from_the_builder_to_the_code(monkeypatch, db_path, fixtures, slips):
    fixtures.odds = {f"ev-Home {i}": "1.30" for i in range(53)}
    _whole(fixtures, 50)
    at = _app(monkeypatch, _keys(SLIP[:50]), rows=SLIP)
    assert _chosen(at) == _keys(SLIP[:50]) and "**50 picks chosen**, the most a code can have" in _text(at)
    assert fixtures.calls == [] and len([b for b in at.button if (b.key or "").startswith("bc_drop_")]) == 50
    _checked(at)
    review = at.session_state["bc_prepared"]["done"].review
    text = _text(at)
    assert _lines(review) == _keys(SLIP[:50]) and text.count("Matched</span>") == 50
    assert "497,929.22</span>" in text and "Combined odds 497,929.22: the prices above" in _caption(at)
    yes = _tick(at, "bc_yes_")
    assert yes.label == "I compared all 50 picks and I want to spend 2 credits on one SportyBet Ghana code."
    assert _button(at, "bc_generate_").disabled and "/book" not in fixtures.paths()
    yes.check().run()
    _button(at, "bc_generate_").click().run()
    assert not at.exception and fixtures.paths().count("/book") == 1 and _lookups(fixtures) == 150
    [record] = new_ledger().records()
    assert (record.status, record.code, len(record.picks), record.odds) == (L.CREATED, "TEST5", 50, "497929.22")
    text = _text(at)
    assert "Create the code" not in text and all(f"Home {i} vs Away {i}" in text for i in range(50))
    said = _message(_links(at)["WhatsApp"][0].url)
    assert all(f"\n{i + 1}. Over 2.5 · Home {i} vs Away {i}" in said for i in range(50))
    never = "No code with more than 20 picks has been tried here yet."                         # not true any more, but still for 1xBet
    count = "Count the picks in the {} app before you bet."
    assert count.format("SportyBet Ghana") in _caption(at) and never not in _caption(at)
    _choose(at, BOOK)
    assert f"{never} {count.format('1xBet Ghana')}" in _caption(at)


def test_a_code_of_fifty_is_saved_in_my_slips(monkeypatch, db_path, fixtures, slips):
    _whole(fixtures, 50)
    at = _app(monkeypatch, _keys(SLIP[:50]), rows=SLIP)
    _tick(_checked(at), "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()
    assert not _save(at).run().exception
    [saved] = S.load()
    assert saved["booking_code"] == "TEST5" and [x["key"] for x in saved["legs"]] == _keys(SLIP[:50])


def test_there_is_no_fifty_first_pick(monkeypatch, db_path, fixtures):
    at = _app(monkeypatch, _keys(SLIP[:50]), rows=SLIP)
    assert at.multiselect(key="bc_picks").proto.max_selections == MOST
    at.button(key="bc_drop_epl:0:o25").click().run()
    assert len(_chosen(at)) == 49 and "the most a code can have" not in _text(at)
    at.text_input(key="bc_find").set_value("Home 5").run()
    _pick(at, "epl:51").click().run()
    assert len(_chosen(at)) == 50 and _pick(at, "epl:52").disabled and not _pick(at, "epl:51").disabled


def test_legs_beyond_fifty_wait_for_room(monkeypatch, db_path, fixtures):
    at = _app(monkeypatch, _keys(SLIP), rows=SLIP)
    assert len(_chosen(at)) == 50 and "3 more from your Accumulator Builder come in when there is room." in _text(at)
    at.button(key="bc_drop_epl:0:o25").click().run()
    assert _chosen(at) == _keys(SLIP[1:51]) and "2 more from your Accumulator Builder come in when there is room." in _text(at)


def test_what_a_long_slip_costs_is_said_before_the_check(monkeypatch, fixtures):
    """A short one reads as before."""
    for n, more in ((20, ""), (21, "With 21 picks a check can take a minute, and the code itself needs about 21 more lookups. "),
                    (50, "With 50 picks a check can take a minute, and the code itself needs about 50 more lookups. ")):
        st.cache_data.clear()
        at = _open(monkeypatch, rows=SLIP, legs=_keys(SLIP[:n]), bookmaker=SPORTY)
        said = next(c.value for c in at.caption if c.value.startswith("Checking makes no code."))
        assert said == (f"Checking makes no code. It uses about {2 * n} of the provider's data lookups, and a few more if its lists are long: "
                        f"free up to your plan's limit. Only the Developer and Scale plans charge 1 credit per 50. {more}"
                        "[See what you have left](#credits-and-lookups)")
        assert ("No code with more than 20 picks has been tried here yet. Count the picks in the SportyBet Ghana app before you bet."
                in _caption(at)) == (n > 20)


def test_lookups_that_reach_for_the_check_but_not_for_the_code_are_warned_of(monkeypatch, fixtures):
    """A check of 50 picks uses 100 of a day's 250, and the code another 50. It is a warning: nothing is stopped."""
    says = ("Today's lookups reach for this check, but most likely not for the code: that needs about 50 more, because the odds are checked "
            "again first, and about {} of today's {} are left now. Take fewer picks, or try again tomorrow.")
    for a_day, warned in ((150, []), (149, [says.format(149, 149)]), (100, [says.format(100, 100)])):
        st.cache_data.clear()
        st.cache_resource.clear()
        _plan(fixtures, search_daily_limit=a_day)
        at = _ask(_open(monkeypatch, rows=SLIP, legs=_keys(SLIP[:50]), bookmaker=SPORTY))
        assert [w.value for w in at.warning] == warned and not at.button(key="bc_check").disabled
    _plan(fixtures, search_daily_limit=99)
    [said] = [w.value for w in _ask(at).warning]
    assert said.startswith("This check needs about 100 lookups, but only about 99 of today's 99 are left.")
    _plan(fixtures, search_daily_limit=150)                                                # checked, and the other 50 are for the code
    assert not [w.value for w in _checked(_ask(at)).warning if "lookups" in w.value] and _lookups(fixtures) == 100
    for a_day in (40, 59):                                                                 # a slip of up to 20 picks: as before
        st.cache_data.clear()
        st.cache_resource.clear()
        _plan(fixtures, search_daily_limit=a_day)
        assert not _ask(_open(monkeypatch, rows=SLIP, legs=_keys(SLIP[:20]), bookmaker=SPORTY)).warning


def test_a_broken_check_says_on_the_page_that_it_goes_on(monkeypatch, fixtures):
    index = Index(fixtures, 1)
    _breaks(index, 6, _refusal(429, "rate_limited"))
    at = _checked(_open(monkeypatch, rows=SLIP, legs=_keys(SLIP[:50]), bookmaker=SPORTY))
    text = _text(at)
    assert "Too many requests in a short time." in text and "Wait a minute, then try once more. The app has remembered 20 of your 50 matches, " \
        "so the next check goes on from there." in text
    assert "It uses about 80 of the provider's data lookups" in _caption(at) and _button(at, "bc_generate_") is None
    _works_again(index)
    assert len(_checked(at).session_state["bc_prepared"]["done"].review.lines) == 50 and len(index.asked) == 8


def test_a_check_that_is_not_finished_is_no_mistake_of_the_picks(monkeypatch, fixtures):
    """What only needs another check is not to be removed. If others did not pass, both is said."""
    index = Index(fixtures, 1)
    for i in range(18):
        index.lists[SLIP[i]["match"]] = _with(_others(60), (55, index.right({"q": SLIP[i]["match"]})))
    at = _checked(_open(monkeypatch, rows=SLIP, legs=_keys(SLIP[:50]), bookmaker=SPORTY))
    assert [e.value for e in at.error] == [] and [i.value for i in at.info] == [
        "The check is not finished: 2 picks are left. Wait a minute, then tap \"Check selections\" again: the app goes on with them."]
    assert _text(at).count(UNFINISHED) == 2 and _button(at, "bc_generate_") is None
    st.cache_resource.clear()
    index.lists[SLIP[40]["match"]] = []
    at = _checked(_open(monkeypatch, rows=SLIP, legs=_keys(SLIP[:50]), bookmaker=SPORTY))
    assert [e.value for e in at.error] == [
        "No code can be made yet: 1 pick did not pass. Remove it above and check again. 2 more are not finished: the next check goes on with them."]
    at.button(key="bc_drop_epl:40:o25").click().run()
    assert len(_checked(at).session_state["bc_prepared"]["done"].review.lines) == 49


def test_the_list_of_codes_stays_short(monkeypatch, fixtures):
    """A long code shows its first twenty picks, and the others with a tap. All of them are in the message and in the record."""
    _whole(fixtures, 50)
    at = _checked(_open(monkeypatch, rows=SLIP, legs=_keys(SLIP[:50]), bookmaker=SPORTY))
    _tick(at, "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()
    first = next(h.proto.body for h in at.get("html") if "50 picks · " in h.proto.body)
    assert first.count("Over 2.5 · Home") == 20 and "Home 19 vs Away 19" in first and "Home 20 vs" not in first
    [rest] = [e for e in at.expander if e.label == "The other 30 picks"]
    assert "Home 20 vs Away 20<br>" in "".join(h.proto.body for h in rest.get("html")) and "Home 49 vs Away 49" in _text(at)


def test_the_large_odds_of_a_code_have_commas(monkeypatch, fixtures, slips):
    """In its record, those of the provider and those the owner confirmed, and in the message."""
    fixtures.odds = {f"ev-Home {i}": "1.30" for i in range(50)}
    at = _open(monkeypatch, rows=SLIP, legs=_keys(SLIP[:50]), bookmaker=SPORTY)
    record = "".join(h.proto.body for h in _generate(at, fixtures, picks=[{}] * 50, total_odds="497930.5").get("html"))
    assert '<div class="k">Combined odds</div><div class="v">497,930.5</div>' in record
    assert '<div class="k">Odds you confirmed</div><div class="v">497,929.22</div>' in record
    assert "497,930.5" in _message(_links(at)["WhatsApp"][0].url) and not at.warning


def test_only_a_long_code_ends_the_note_that_none_was_tried(monkeypatch, fixtures, slips):
    """A code of 20 picks says nothing about one of 21, and neither does a request that made no code."""
    def visit(n):
        st.cache_data.clear()
        return _open(monkeypatch, rows=SLIP, legs=_keys(SLIP[:n]), bookmaker=SPORTY)

    never = "No code with more than 20 picks has been tried here yet."
    _whole(fixtures, 20)
    _generate(visit(20), fixtures)
    at = visit(21)
    assert never in _caption(at)
    fixtures.answers["/book"] = _refusal(422, "odds_changed")
    _generate(at, fixtures)
    assert [(len(r.picks), r.status) for r in new_ledger().records()] == [(21, L.FAILED), (20, L.CREATED)]
    at = visit(21)
    assert never in _caption(at)
    _whole(fixtures, 21)
    _generate(at, fixtures)
    assert never not in _caption(at) and "Count the picks in the SportyBet Ghana app before you bet." in _caption(at)


def test_a_refusal_from_before_the_update_is_still_shown(monkeypatch, fixtures):
    """An update of the app finds the result of a check in an open visit. Its picks don't say yet whether they only need another check."""
    index = Index(fixtures, 1)
    index.lists[SLIP[1]["match"]] = []
    at = _checked(_open(monkeypatch, rows=SLIP, legs=_keys(SLIP[:3]), bookmaker=SPORTY))
    kept = at.session_state["bc_prepared"]
    [old] = [SimpleNamespace(key=p.key, title=p.title, message="Not at this bookmaker.") for p in kept["done"].problems]
    at.session_state["bc_prepared"] = {**kept, "done": replace(kept["done"], problems=(old,))}
    at.run()
    assert not at.exception and [e.value for e in at.error] == [
        "No code can be made yet: 1 pick did not pass. Remove it above and check again."] and old.message in _text(at)


def test_every_question_of_a_long_slip_is_asked_once(provider):
    rows = _many(50)
    _ok(_desk(_memory()), *rows)
    assert _searched(provider) == [r["match"] for r in rows] and json.dumps(provider.sent("/resolve")).count("event_id") == 50
