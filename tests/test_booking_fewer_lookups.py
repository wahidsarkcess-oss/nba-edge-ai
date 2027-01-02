"""Fewer data lookups for a booking code: picks that are too early for SportyBet's list are marked before anything is asked, a match that
was found is not searched for again, and the page says how many lookups were used today (nba_edge/booking/memory.py, workflow.py,
app_pages/booking_codes.py and the Builder's hint in app_pages/accumulator.py).

One lookup is used for each question of a search request and for each pick of a request for the odds. The provider and GitHub are the
stand-ins of test_booking_codes: no test uses the network, a real key or a credit. All matches are made up.
"""

from __future__ import annotations

import json
import pickle
import threading
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import requests
import streamlit as st

from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import memory as R
from nba_edge.booking import workflow as W
from tests.test_booking_browser import BOOKING, BUILDER, _app, _chosen, _data, _go, _late, _marked, _tap, _waits
from tests.test_booking_codes import (BOOK, EPL, KEY, NBA, NHL, NOW, SPORTY, T, Answer, Clock, _pool, _refusal, _row, _yes,
                                      new_ledger, provider)  # noqa: F401
from tests.test_booking_key_in_answers import FAKE
from tests.test_booking_page import _button, _open, _session, _started_anew, _text, _tick, fixtures  # noqa: F401
from tests.test_booking_page import EPL as SOON_EPL
from tests.test_booking_page import SOON
from tests.test_booking_usage import DAILY, PLAN, _ask

AGAIN = "This match was remembered from an earlier check. Check again: the app looks it up anew."
EARLY = ("Too early: SportyBet Ghana's list may reach only 7 days ahead, and this match is later. Remove it, or keep it to ask anyway.")
BOTH = [SPORTY, BOOK]


def _football(i: int, t=T, match: str = "", **new) -> dict:
    return _row(f"epl:{i}:o25", "Soccer", match or f"Home {i} vs Away {i}", "Over 2.5", "o25", t=t, competition="Premier League") | new


TEN = [_football(i) for i in range(10)]
FIVE = TEN[:5]
# three with a second spelling: a match that SportyBet's list doesn't have yet was asked for under both
FAR = ["Manchester United vs Everton", "Manchester City vs Chelsea", "Newcastle United vs Brentford"]


def _desk(memory=None, now=NOW, guard=lambda: None) -> W.BookingDesk:
    clock = Clock()
    clock.now = now
    return W.BookingDesk(C.ManageBetCodes(KEY), guard, new_ledger(), clock, memory)


def _memory(now=NOW) -> R.Memory:
    return R.Memory(R.fresh(now))


def _check(desk, *rows, bookmaker=SPORTY) -> W.Preparation:
    return desk.prepare([r["key"] for r in rows], _pool(*rows), bookmaker)


def _ok(desk, *rows, bookmaker=SPORTY) -> W.Review:
    done = _check(desk, *rows, bookmaker=bookmaker)
    assert done.problems == () and done.review
    return done.review


def _refused(desk, *rows, bookmaker=SPORTY) -> dict[str, str]:
    done = _check(desk, *rows, bookmaker=bookmaker)
    assert done.review is None and done.problems
    return {p.key: p.message for p in done.problems}


def _code(desk, review) -> L.Record:
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.code) == (L.CREATED, "TEST5")
    return done


def _searched(provider) -> list[str]:  # noqa: F811 - the imported fixture's name
    """Every question that was asked, in its order."""
    return [q["q"] for body in provider.sent("/events/search") for q in body["queries"]]


def _lookups(provider) -> int:  # noqa: F811
    """What all requests so far have used, as the provider counts it."""
    return len(_searched(provider)) + sum(len(body["picks"]) for body in provider.sent("/resolve"))


def _not_listed(provider, *matches) -> None:  # noqa: F811
    """SportyBet's list doesn't have these matches, under neither spelling."""
    normal, away = provider.search, {m.partition(" vs ")[2] for m in matches}
    provider.answers["/events/search"] = lambda body: Answer(200, {"results": [
        {**r, "events": [e for e in r["events"] if e["away"] not in away]} for r in normal(body)["results"]]})


def _no_odds(provider, *homes, **change) -> None:  # noqa: F811
    """The odds step refuses the picks of these home teams."""
    provider.answers["/resolve"] = lambda body: Answer(200, {**(data := provider.resolve(body)), "picks": [
        {**x, **(change or {"status": "market_missing"})} if x["event"]["home"] in homes else x for x in data["picks"]]})


# ---------------------------------------------------------------- the three examples, counted at the stand-in
def test_the_way_from_check_to_code_costs_as_much_as_before(provider):  # noqa: F811
    for memory in (None, _memory()):
        provider.calls.clear()
        desk = _desk(memory)
        review = _ok(desk, *FIVE)
        assert _lookups(provider) == 10
        before = provider.paths().count("/book")
        record = desk.generate(review, _yes(review, after_attempt=len(desk.ledger.records()), another=True), review.fingerprint)
        assert record.code == "TEST5" and _lookups(provider) == 15 and provider.paths().count("/book") == before + 1


def test_the_same_picks_checked_again_cost_half(provider):  # noqa: F811
    for memory, second in ((None, 10), (_memory(), 5)):
        desk = _desk(memory)
        first = _ok(desk, *FIVE)
        provider.calls.clear()
        again = _ok(desk, *FIVE)
        assert _lookups(provider) == second and provider.paths().count("/resolve") == 1
        same = [[(x.event_id, x.home, x.odds, x.kickoff) for x in r.lines] for r in (first, again)]
        assert same[0] == same[1]
        assert again.fingerprint == first.fingerprint and again.plan_id != first.plan_id


def test_ten_picks_of_which_three_are_too_early(provider):  # noqa: F811
    """Before: they were asked for under both spellings and refused, and then the other seven were searched for once more. Now the page
    marks them first (see below), and only the seven are ever asked for."""
    far = [_football(20 + i, T + pd.Timedelta(days=9), match) for i, match in enumerate(FAR)]
    _not_listed(provider, *FAR)
    desk = _desk()
    assert len(_refused(desk, *TEN[:7], *far)) == 3 and _lookups(provider) == 13
    _code(desk, _ok(desk, *TEN[:7]))
    assert _lookups(provider) == 34
    provider.calls.clear()
    provider.github.versions = [L._dump([]).encode()]
    desk = _desk(_memory())
    _code(desk, _ok(desk, *TEN[:7]))
    assert _lookups(provider) == 21


@pytest.mark.parametrize(("remembers", "total"), [(False, 47), (True, 38)])
def test_ten_picks_of_which_the_odds_step_refuses_one(provider, remembers, total):  # noqa: F811
    desk = _desk(_memory() if remembers else None)
    _no_odds(provider, "Home 4")
    assert list(_refused(desk, *TEN)) == ["epl:4:o25"] and _lookups(provider) == 20
    _code(desk, _ok(desk, *TEN[:4], *TEN[5:]))
    assert _lookups(provider) == total


# ---------------------------------------------------------------- what is remembered
def test_without_a_memory_everything_is_asked_as_before(provider):  # noqa: F811
    desk = _desk()
    for _ in range(3):
        _ok(desk, EPL, NBA)
    assert _searched(provider) == ["Arsenal vs Everton", "Boston Celtics vs New York Knicks"] * 3 and desk.memory is None


def test_every_other_pick_of_the_match_uses_it_too(provider):  # noqa: F811
    desk = _desk(_memory())
    _ok(desk, EPL)
    both = {**EPL, "key": "epl:2:btts", "side": "btts", "market": "Both teams to score"}
    [line] = _ok(desk, both).lines
    assert len(_searched(provider)) == 1 and line.leg.side == "btts" and line.market == "btts"
    assert provider.sent("/resolve")[1]["picks"][0]["key"] == "football:full:goals:btts:any"


def test_what_was_found_beside_a_refused_pick_is_remembered(provider):  # noqa: F811
    desk = _desk(_memory())
    _not_listed(provider, NBA["match"].partition(" @ ")[2], "x vs New York Knicks")
    assert list(_refused(desk, EPL, NBA)) == [NBA["key"]] and "/resolve" not in provider.paths()
    assert _searched(provider) == ["Arsenal vs Everton", "Boston Celtics vs New York Knicks"]
    provider.answers.clear()
    provider.calls.clear()
    _ok(desk, EPL, NBA)                                                   # what was missed is asked for again, and only that
    assert _searched(provider) == ["Boston Celtics vs New York Knicks"]


def test_a_match_that_was_not_found_is_never_remembered(provider):  # noqa: F811
    desk = _desk(_memory())
    _not_listed(provider, EPL["match"])
    for n in (1, 2, 3):
        assert _refused(desk, EPL) and len(_searched(provider)) == n
    assert desk.memory._kept["matches"] == {}


def test_only_the_new_pick_is_searched_for(provider):  # noqa: F811
    desk = _desk(_memory())
    _ok(desk, *FIVE)
    provider.calls.clear()
    review = _ok(desk, TEN[7], *FIVE)
    assert _searched(provider) == ["Home 7 vs Away 7"] and [x.home for x in review.lines] == ["Home 7", *(f"Home {i}" for i in range(5))]
    assert len(provider.sent("/resolve")[0]["picks"]) == 6


def test_a_new_pick_without_any_answer_is_named(provider):  # noqa: F811
    """"No result for any of your picks" would be wrong: the others are known."""
    desk = _desk(_memory())
    _ok(desk, *FIVE)
    provider.answers["/events/search"] = Answer(200, {"results": []})
    assert _refused(desk, *FIVE, TEN[7]) == {TEN[7]["key"]: W.NO_RESULT}
    with pytest.raises(C.ApiError, match="sent no result for your pick"):
        _check(desk, TEN[8])


@pytest.mark.parametrize("bookmaker", BOTH)
def test_all_matches_remembered_means_no_search_at_all(provider, bookmaker):  # noqa: F811
    desk = _desk(_memory())
    _ok(desk, EPL, NBA, bookmaker=bookmaker)
    provider.calls.clear()
    provider.answers["/events/search"] = Answer(200, {"results": []})      # it would end in "no result for any of your 2 picks"
    review = _ok(desk, EPL, NBA, bookmaker=bookmaker)
    assert provider.paths() == ["/bookmakers", "/resolve"]
    _code(desk, review)
    assert provider.paths() == ["/bookmakers", "/resolve", "/resolve", "/book"]      # the odds are asked again before paying
    assert [p["odds"] for p in provider.sent("/resolve")[1]["picks"]] == ["1.90", "1.90"]


# ---------------------------------------------------------------- when a match is searched for again
@pytest.mark.parametrize("change", [
    {"t": T + pd.Timedelta(minutes=5)}, {"competition": "Some Cup"}, {"match": "Arsenal vs Everton Town"},
    {"match": "Everton vs Arsenal"}, {"key": "epl:2:o25", "match_key": "epl:2"}, {"key": "nba:2:pick", "sport": "NBA", "side": "home"}])
def test_a_match_that_is_another_one_in_the_app_is_searched_for(provider, change):  # noqa: F811
    desk, row = _desk(_memory()), {**EPL, "key": "xx:2:o25", "match_key": "xx:2"}      # a league that the app has no other name for
    _ok(desk, row)
    _check(desk, {**row, **change})
    assert len(_searched(provider)) == 2
    _ok(desk, row)                                                         # and the first one is still known
    assert len(_searched(provider)) == 2


def test_the_other_bookmaker_is_asked_anew(provider):  # noqa: F811
    desk = _desk(_memory())
    for bookmaker, n in ((SPORTY, 1), (BOOK, 2), (SPORTY, 2), (BOOK, 2)):
        _ok(desk, EPL, bookmaker=bookmaker)
        assert len(_searched(provider)) == n
    assert [b["bookmaker"] for b in provider.sent("/resolve")] == [SPORTY, BOOK, SPORTY, BOOK]


@pytest.mark.parametrize(("later", "searches"), [
    (timedelta(0), 1), (timedelta(hours=2, minutes=59, seconds=59), 1), (timedelta(hours=3), 2), (timedelta(days=1), 2),
    (timedelta(seconds=-1), 2)])
def test_it_is_remembered_for_three_hours(provider, later, searches):  # noqa: F811
    row, normal = {**EPL, "t": T + pd.Timedelta(days=3)}, provider.event
    provider.event = lambda q, **k: normal(q, **{"kickoff": row["t"].isoformat(), **k})
    desk = _desk(_memory())
    _ok(desk, row)
    desk.now.now = NOW + later
    provider.expires = (desk.now.now + timedelta(minutes=10)).isoformat()
    _ok(desk, row)
    assert len(_searched(provider)) == searches


def test_using_it_does_not_make_it_last_longer(provider):  # noqa: F811
    desk = _desk(_memory())
    for hours, searches in ((0, 1), (2, 1), (3.5, 2)):
        desk.now.now = NOW + timedelta(hours=hours)
        provider.expires = (desk.now.now + timedelta(minutes=10)).isoformat()
        _ok(desk, EPL)
        assert len(_searched(provider)) == searches


def test_a_match_that_has_started_is_not_used(provider):  # noqa: F811
    """At the bookmaker it can begin some minutes before the time that the app has."""
    row, normal = {**EPL, "t": pd.Timestamp(NOW + timedelta(minutes=30))}, provider.event
    provider.event = lambda q, **k: normal(q, **{"kickoff": (NOW + timedelta(minutes=10)).isoformat(), **k})
    desk = _desk(_memory())
    _ok(desk, row)
    provider.calls.clear()
    desk.now.now = NOW + timedelta(minutes=10)
    _check(desk, row)
    assert len(_searched(provider)) == 1                                   # for the bookmaker it has started: so not from the memory
    provider.calls.clear()
    desk.now.now = NOW + timedelta(minutes=30)
    assert _refused(desk, row) == {row["key"]: W.REASONS["expired"]} and provider.calls == []


# ---------------------------------------------------------------- a remembered match gets no easier through the odds step
MOVED = {"id": "ev-Arsenal", "home": "Arsenal", "away": "Everton", "league": "The League", "kickoff": "2030-01-05T21:30:00Z"}


@pytest.mark.parametrize(("change", "words"), [
    ({"event": MOVED}, "at another time now"),
    ({"event": {k: x for k, x in MOVED.items() if k != "kickoff"}}, "no kick-off"),
    ({"event": {**MOVED, "kickoff": "2030-01-05T20:00:00"}}, "no kick-off"), ({"event": {**MOVED, "kickoff": None}}, "no kick-off"),
    ({"event": {**MOVED, "kickoff": "0001-01-01T00:00:00Z"}}, "at another time now"),
    ({"event": {**MOVED, "id": "ev-other", "kickoff": "2030-01-05T20:00:00Z"}}, "another fixture"),
    ({"event": {**MOVED, "home": "Chelsea", "away": "Fulham", "id": "ev-other"}}, "another fixture"),
    ({"event": {**MOVED, "home": "Everton", "away": "Arsenal", "kickoff": "2030-01-05T20:00:00Z"}}, "another fixture"),
    ({"status": "not_found"}, "can't find this pick"), ({"status": "odds_changed"}, "odds have changed"),
    ({"market": {"key": "football:h1:goals:total:any", "line": "2.5"}}, "another market"), ({"bookable": False}, "can't take this pick"),
    ({"outcome": {"canonical": "over", "odds": None}}, "no usable odds"), ({"confidence": "fuzzy"}, "Ambiguous")])
def test_a_remembered_match_that_is_refused_is_forgotten(provider, change, words):  # noqa: F811
    desk = _desk(_memory())
    _ok(desk, EPL, NBA)
    _no_odds(provider, "Arsenal", **change)
    said = _refused(desk, EPL, NBA)
    assert list(said) == [EPL["key"]] and words in said[EPL["key"]] and said[EPL["key"]].endswith(f" {AGAIN}")
    provider.answers.clear()
    provider.calls.clear()
    assert _ok(desk, EPL, NBA) and _searched(provider) == ["Arsenal vs Everton"]      # looked up anew, and only this one


def test_a_kick_off_missing_in_the_answer_is_only_missed_for_a_remembered_match(provider):  # noqa: F811
    """A match that was just found has its kick-off from the search a moment ago, as before. Then the same answer is not enough."""
    desk = _desk(_memory())
    _no_odds(provider, "Arsenal", event={k: x for k, x in MOVED.items() if k != "kickoff"})
    assert _ok(desk, EPL).lines[0].kickoff == T
    assert _refused(desk, EPL)[EPL["key"]].endswith(AGAIN) and len(_searched(provider)) == 1
    assert _ok(desk, EPL) and len(_searched(provider)) == 2


def test_a_match_that_is_refused_right_after_it_was_found_is_not_kept(provider):  # noqa: F811
    desk = _desk(_memory())
    _no_odds(provider, "Arsenal")
    for n in (1, 2):
        said = _refused(desk, EPL)[EPL["key"]]
        assert said == W.PICK_STATUS["market_missing"] and len(_searched(provider)) == n


def test_no_answer_for_a_remembered_pick(provider):  # noqa: F811
    desk = _desk(_memory())
    _ok(desk, EPL, NBA)
    provider.answers["/resolve"] = lambda body: Answer(200, {**(data := provider.resolve(body)), "picks": data["picks"][1:]})
    assert _refused(desk, EPL, NBA) == {EPL["key"]: f"The provider sent no answer for this pick. Refused. {AGAIN}"}


def test_two_picks_of_one_match_are_refused_although_remembered(provider):  # noqa: F811
    """The app has the match under two names, so it can't see it. At the bookmaker it has one number."""
    twin = _football(9, match="Arsenal FC vs Everton FC")
    normal = provider.event
    provider.event = lambda q, **k: normal(q, **{"event_id": "ev-1", **k})
    desk = _desk(_memory())
    _ok(desk, EPL)
    for _ in range(2):                                                     # one of them is remembered, then both
        with pytest.raises(C.ApiError, match="Two of your picks are one match at the bookmaker") as e:
            _check(desk, EPL, twin)
        assert e.value.code == "same_match"
    assert len(_searched(provider)) == 2 and len(provider.sent("/resolve")) == 1 and "/book" not in provider.paths()


# ---------------------------------------------------------------- right before paying
@pytest.mark.parametrize("change", [{"status": "odds_changed"}, {"event": MOVED}, {"status": "not_bookable"},
                                    {"event": {k: x for k, x in MOVED.items() if k != "kickoff"}}])
def test_a_remembered_match_refused_right_before_paying(provider, change):  # noqa: F811
    desk = _desk(_memory())
    _ok(desk, EPL, NBA)
    review = _ok(desk, EPL, NBA)
    _no_odds(provider, "Arsenal", **change)
    with pytest.raises(W.ReviewOutdated) as e:
        desk.generate(review, _yes(review), review.fingerprint)
    assert str(e.value).startswith("No code was requested. Arsenal vs Everton: ") and str(e.value).endswith(AGAIN)
    assert "/book" not in provider.paths() and new_ledger().records() == []
    provider.answers.clear()
    provider.calls.clear()
    _ok(desk, EPL, NBA)
    assert _searched(provider) == ["Arsenal vs Everton"]


def test_odds_that_moved_right_before_paying(provider):  # noqa: F811
    desk = _desk(_memory())
    fresh = _ok(desk, EPL, NBA)
    provider.odds["ev-Arsenal"] = "1.95"
    with pytest.raises(W.ReviewOutdated) as e:                             # a match from this very check: said as before
        desk.generate(fresh, _yes(fresh), fresh.fingerprint)
    assert str(e.value) == C.MESSAGES["odds_changed"]
    _ok(desk, EPL, NBA)                                                    # looked up anew: Arsenal only
    review = _ok(desk, EPL, NBA)
    assert _searched(provider)[2:] == ["Arsenal vs Everton"]
    provider.odds["ev-Arsenal"] = "1.90"
    with pytest.raises(W.ReviewOutdated) as e:
        desk.generate(review, _yes(review), review.fingerprint)
    assert str(e.value) == f"{C.MESSAGES['odds_changed']} Arsenal vs Everton: {AGAIN}"
    assert "/book" not in provider.paths() and new_ledger().records() == []


@pytest.mark.parametrize("status", [400, 404, 409, 422])
def test_odds_refused_for_all_picks_at_once_forget_them_too(provider, status):  # noqa: F811
    """Else a number that the provider doesn't know any more would keep these picks from being checked for three hours."""
    desk = _desk(_memory())
    _ok(desk, EPL, NBA)
    provider.answers["/resolve"] = _refusal(status, "invalid_request")
    with pytest.raises(C.ApiError) as e:
        _check(desk, EPL, NBA)
    assert "remembered from an earlier check. Check again: the app looks them up anew." in str(e.value)
    assert "Checking again will most likely" not in e.value.next_step
    with pytest.raises(C.ApiError) as e:                                   # nothing was remembered this time, so nothing is said about it
        _check(desk, EPL, NBA)
    assert "remembered" not in str(e.value) and len(_searched(provider)) == 4


@pytest.mark.parametrize("problem", [_refusal(429, "search_quota_exhausted"), _refusal(401, "invalid_key"), _refusal(500, "internal_error"),
                                     requests.Timeout("x")])
def test_a_request_that_failed_says_nothing_about_the_matches(provider, problem):  # noqa: F811
    desk = _desk(_memory())
    _ok(desk, EPL, NBA)
    provider.answers["/resolve"] = problem
    with pytest.raises(C.ApiError) as e:
        _check(desk, EPL, NBA)
    assert "remembered" not in str(e.value)
    provider.answers.clear()
    _ok(desk, EPL, NBA)
    assert len(_searched(provider)) == 2


# ---------------------------------------------------------------- a part of the key in an answer
def _with_key(provider, *homes) -> None:  # noqa: F811
    """The search answers that are about these home teams have a part of the key beside the matches."""
    normal = provider.search
    provider.answers["/events/search"] = lambda body: Answer(200, {
        **normal(body), **({"debug": KEY[9:20]} if any(h in q["q"] for h in homes for q in body["queries"]) else {})})


def test_nothing_is_remembered_from_an_answer_with_a_part_of_the_key(provider):  # noqa: F811
    desk = _desk(_memory())
    _with_key(provider, "Arsenal")
    review = _ok(desk, EPL, NBA)                                           # football and basketball are two requests
    assert review.warnings == (W.NOTES["key"],)
    kept = desk.memory._kept
    assert [e["home"] for e, _ in kept["matches"].values()] == ["Boston Celtics"]
    provider.answers.clear()
    provider.calls.clear()
    assert _ok(desk, EPL, NBA).warnings == () and _searched(provider) == ["Arsenal vs Everton"]


def test_a_later_page_with_a_part_of_the_key_counts_as_well(provider):  # noqa: F811
    from tests.test_booking_long_lists import CARDIFF, THREE, Index
    index = Index(provider, 80, 60)                                        # every match is on the second page
    index.change = lambda data, start: {**data, "debug": KEY[9:20]} if start else data
    desk = _desk(_memory())
    _ok(desk, *THREE, bookmaker=BOOK)
    assert len(index.asked) == 2 and desk.memory._kept["matches"] == {} and CARDIFF in THREE


def test_the_key_is_never_in_the_memory(provider):  # noqa: F811
    desk = _desk(_memory())
    normal = provider.event
    for place in ("event_id", "home", "away", "league", "kickoff"):
        for text in (KEY, KEY[9:20], FAKE):
            provider.event = lambda q, place=place, text=text, **k: normal(q, **{place: text, **k})
            try:
                _check(desk, EPL)
            except C.ApiError:
                pass
    assert KEY[9:20] not in repr(desk.memory._kept) and KEY not in repr(desk.memory) + str(desk.memory)


# ---------------------------------------------------------------- the memory itself
EVENT = {"event_id": 1, "home": "a", "away": "b", "league": "c", "kickoff": "2030-01-05T20:00:00Z"}


def test_it_holds_plain_values_and_five_hundred_matches():
    memory = _memory()
    for i in range(620):
        memory.remember(("x", i), EVENT, NOW + timedelta(seconds=i))
    kept = memory._kept["matches"]
    assert len(kept) == 500 == R.MOST and list(kept)[0] == ("x", 120) and memory.find(("x", 119), NOW + timedelta(seconds=620)) is None
    memory.remember(("x", 120), EVENT, NOW + timedelta(seconds=700))       # found again: now it is the newest
    memory.remember(("x", 1000), EVENT, NOW + timedelta(seconds=701))
    assert ("x", 120) in kept and ("x", 121) not in kept
    memory.forget(("x", 120))
    memory.forget(("never", 0))
    assert ("x", 120) not in kept
    plain = {k: v for k, v in memory._kept.items() if k != "lock"}
    assert pickle.loads(pickle.dumps(plain)) == plain
    types = {type(x).__module__ for x in (*plain.values(), *(y for e, at in kept.values() for y in (*e.values(), at)))}
    assert types <= {"builtins", "datetime"}


def test_what_a_check_puts_into_it_is_plain_too(provider):  # noqa: F811
    desk = _desk(_memory())
    _ok(desk, EPL, NBA)
    for key, (event, at) in desk.memory._kept["matches"].items():
        assert set(event) == set(EVENT) and {type(x) for x in event.values()} <= {str, int} and type(at) is datetime
        assert all(type(x) in (str, tuple) for x in key)


def test_nothing_of_it_is_written_anywhere(provider, capsys, caplog, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    desk = _desk(_memory())
    _ok(desk, EPL, NBA)
    record = _code(desk, _ok(desk, EPL, NBA))
    out = capsys.readouterr()
    assert out.out + out.err + caplog.text == "" and list(tmp_path.iterdir()) == []
    text = provider.github.text
    assert "ev-Arsenal" not in text and "lookup" not in text and "remember" not in text
    assert set(json.loads(text)["records"][0]) == {
        "booking", "attempt", "bookmaker", "picks", "odds", "at", "nonce", "status", "message", "code", "verified", "total_odds", "credits",
        "request_id", "operation_id", "warnings"} and record.warnings == ()


def test_two_checks_at_the_same_time(provider):  # noqa: F811
    """Two tabs, one memory. Each check gets its own right matches, and every lookup is counted once."""
    memory, meet, out = _memory(), threading.Barrier(2, timeout=20), {}
    normal = provider.search

    def search(body):
        meet.wait()                                # both have looked in the empty memory before either has an answer
        return Answer(200, normal(body))
    provider.answers["/events/search"] = search

    def run(name, rows):
        out[name] = [_ok(_desk(memory), *rows) for _ in range(2)]
    tabs = [threading.Thread(target=run, args=x) for x in (("one", TEN[:4]), ("two", TEN[2:6]))]
    for t in tabs:
        t.start()
    for t in tabs:
        t.join(30)
    assert [[x.home for x in r.lines] for r in out["one"]] == [[f"Home {i}" for i in range(4)]] * 2
    assert [[x.home for x in r.lines] for r in out["two"]] == [[f"Home {i}" for i in range(2, 6)]] * 2
    assert len(_searched(provider)) == 8 and memory.used(NOW) == _lookups(provider) == 24 and len(memory._kept["matches"]) == 6


def test_many_threads_leave_no_half_change():
    memory = _memory()

    def run(n):
        for i in range(400):
            memory.remember(("x", n, i), EVENT, NOW)
            memory.find(("x", n, i - 1), NOW)
            memory.forget(("x", n, i - 2))
            memory.count(1, NOW)
    threads = [threading.Thread(target=run, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert memory.used(NOW) == 3200 and len(memory._kept["matches"]) <= 500


# ---------------------------------------------------------------- how many lookups were used
def test_every_question_and_every_pick_is_counted(provider):  # noqa: F811
    desk = _desk(_memory())
    assert desk.memory.used(NOW) == 0
    review = _ok(desk, *TEN)
    assert desk.memory.used(NOW) == 20 == _lookups(provider)
    _code(desk, review)
    assert desk.memory.used(NOW) == 30 == _lookups(provider)
    desk.usage()
    desk.check_bookmaker(SPORTY)
    assert desk.memory.used(NOW) == 30


def test_further_pages_and_other_spellings_are_counted(provider):  # noqa: F811
    from tests.test_booking_long_lists import THREE, Index, _others
    index = Index(provider, 120, 75)
    desk = _desk(_memory())
    _ok(desk, *THREE)
    assert len(index.asked) == 3 and desk.memory.used(NOW) == _lookups(provider) == 9 + 3
    index = Index(provider)
    index.lists["Cardiff vs Millwall"] = _others(60)
    desk = _desk(_memory())
    provider.calls.clear()
    _ok(desk, *THREE)
    assert desk.memory.used(NOW) == _lookups(provider) == 3 + 1 + 1 + 3


@pytest.mark.parametrize(("problem", "counts"), [
    (requests.Timeout("x"), True), (requests.ConnectionError("x"), True), (_refusal(500, "internal_error"), True),
    (_refusal(503, ""), True), (Answer(200), True), (Answer(200, {"x": 1}), True), (Answer(302, {}), True),
    (_refusal(400, "invalid_request"), False), (_refusal(401, "invalid_key"), False), (_refusal(429, "search_quota_exhausted"), False),
    (_refusal(429, "rate_limited"), False), (_refusal(422, "x"), False)])
def test_a_request_counts_unless_it_was_refused(provider, problem, counts):  # noqa: F811
    desk = _desk(_memory())
    provider.answers["/events/search"] = problem
    with pytest.raises(C.ApiError):
        _check(desk, *TEN[:3])
    assert desk.memory.used(NOW) == (3 if counts else 0)
    provider.answers = {"/resolve": problem}
    with pytest.raises(C.ApiError):
        _check(desk, *TEN[:3])
    assert desk.memory.used(NOW) == (3 if counts else 0) + 3 + (3 if counts else 0)


def test_a_request_that_is_cut_off_counts(provider):  # noqa: F811
    """Streamlit ends a run in its middle if something else is tapped: nobody knows what the provider did."""
    class Stop(BaseException):
        pass

    def stop(body):
        raise Stop
    desk = _desk(_memory())
    provider.answers["/events/search"] = stop
    with pytest.raises(Stop):
        _check(desk, *TEN[:3])
    assert desk.memory.used(NOW) == 3


def test_the_day_ends_at_midnight_utc(provider):  # noqa: F811
    late = datetime(2030, 1, 5, 23, 59, 59, tzinfo=UTC)
    rows = [{**r, "t": T + pd.Timedelta(days=2)} for r in FIVE]
    normal = provider.event
    provider.event = lambda q, **k: normal(q, **{"kickoff": rows[0]["t"].isoformat(), **k})
    desk = _desk(_memory(late), late)
    provider.expires = "2030-01-06T00:09:00Z"
    _ok(desk, *rows)
    desk.memory.refuse(late)
    assert desk.memory.used(late) == 10 and desk.memory.refused(late) == late
    midnight = desk.now.now = late + timedelta(seconds=1)
    assert desk.memory.used(midnight) == 0 and desk.memory.refused(midnight) is None
    _ok(desk, *rows)                                                       # the matches are still remembered
    assert desk.memory.used(midnight) == 5 and len(_searched(provider)) == 5
    assert desk.memory.used(midnight.astimezone(ZoneInfo("Asia/Tokyo"))) == 5      # the same moment, told by another clock


def test_an_answer_that_comes_after_midnight_belongs_to_its_own_day():
    memory, late = _memory(), datetime(2030, 1, 5, 23, 59, 59, tzinfo=UTC)
    today = late + timedelta(seconds=2)
    memory.count(3, today)
    memory.count(20, late)
    assert memory.used(today) == 3
    memory.count(1, today)
    assert memory.used(today) == 4 and memory.used(late) == 0


def _record(at, picks=5, booking="b") -> L.Record:
    return L.Record(booking, 1, SPORTY, ("x",) * picks, "2.00", at, status=L.CREATED)


def test_after_a_restart_the_codes_of_today_are_counted_from_the_record(provider):  # noqa: F811
    first = _desk(_memory())
    _code(first, _ok(first, *FIVE))
    assert first.memory.used(NOW, first.ledger.records()) == 15            # it counted them itself, so the record adds nothing
    later = NOW + timedelta(hours=1)
    memory = _memory(later)                                                # the app has restarted
    calls = len(provider.github.calls)
    records = new_ledger().records()
    assert memory.used(later) == 0 and memory.used(later, records) == 15 and memory.used(later + timedelta(minutes=1), records) == 15
    assert {m for m, *_ in provider.github.calls[calls:]} == {"GET"}
    second = _desk(memory, later)
    provider.expires = (later + timedelta(minutes=10)).isoformat()
    _ok(second, *FIVE)
    assert memory.used(later, second.ledger.records()) == 25
    assert memory.used(later + timedelta(days=1), records) == 0


def test_only_requests_of_today_from_before_the_count_are_added():
    memory = _memory(NOW)
    midnight = NOW.replace(hour=0)
    records = [_record(midnight - timedelta(seconds=1), 7), _record(midnight, 2), _record(NOW - timedelta(seconds=1), 3), _record(NOW, 11),
               _record(NOW + timedelta(minutes=1), 13)]
    assert memory.used(NOW, records) == 3 * (2 + 3)
    memory.count(4, NOW)
    assert memory.used(NOW, records) == 19
    assert memory.used(NOW + timedelta(days=1), records) == 0              # a count that began yesterday has all of today


def test_a_used_up_day_is_remembered_with_its_time(provider):  # noqa: F811
    for path in ("/events/search", "/resolve"):
        desk = _desk(_memory())
        provider.answers = {path: _refusal(429, "search_quota_exhausted")}
        with pytest.raises(C.ApiError, match="Today's Manage Bet Codes data limit is reached"):
            _check(desk, EPL)
        assert desk.memory.refused(NOW + timedelta(hours=11)) == NOW
        assert desk.memory.refused(NOW + timedelta(hours=12)) is None      # midnight
    desk = _desk(_memory())
    provider.answers = {"/events/search": _refusal(429, "rate_limited")}
    with pytest.raises(C.ApiError):
        _check(desk, EPL)
    assert desk.memory.refused(NOW) is None


def test_what_a_check_will_need(provider):  # noqa: F811
    desk = _desk(_memory())
    keys, pool = [r["key"] for r in TEN], _pool(*TEN, NHL)

    def need(keys, bookmaker=SPORTY, now=NOW, memory=desk.memory):
        return W.lookups(keys, pool, bookmaker, memory, now)
    assert need(keys) == need(keys, memory=None) == 20 and need([]) == 0
    for bookmaker in BOTH:
        _ok(desk, *TEN[:4], bookmaker=bookmaker)
        provider.calls.clear()
        said = need(keys[:6], bookmaker)
        assert said == 8
        _ok(desk, *TEN[:6], bookmaker=bookmaker)
        assert _lookups(provider) == said
    assert need(keys[:6]) == 6 and need([*keys[:6], NHL["key"]]) == 8 and need(keys[:6], now=NOW + timedelta(hours=3)) == 12


def test_the_limit_of_requests_is_the_same_with_a_memory(provider):  # noqa: F811
    from tests.test_booking_long_lists import Index
    many = [_football(100 + i) for i in range(16)]
    index = Index(provider, 100, 70)
    desk = _desk(_memory())
    _ok(desk, *TEN[:4])
    index.asked.clear()
    provider.calls.clear()
    _ok(desk, *TEN[:4], *many)
    assert len(index.asked) == 8 and len([p for p in provider.paths() if p != "/bookmakers"]) <= W.SEARCH_CALLS + 1
    index = Index(provider, 200, 190)
    provider.calls.clear()
    _check(desk, *[_football(200 + i) for i in range(20)])
    assert len(index.asked) == W.SEARCH_CALLS
    from tests.test_booking_long_lists import _many
    index = Index(provider, 200, 190)
    provider.calls.clear()
    _check(desk, *TEN[:4], *_many(16, ("Soccer", "NBA")))                  # both sports together have no more than that either
    assert len(index.asked) == W.SEARCH_CALLS and "Home 0 vs Away 0" not in _searched(provider)


# ---------------------------------------------------------------- the page: picks that are too early
NOW_ISH = pd.Timestamp.now(tz="UTC")
LATE = (NOW_ISH + pd.Timedelta(days=9)).floor("h")
NEAR = [_football(i, SOON) for i in range(7)]
AWAY = [_football(20 + i, LATE + pd.Timedelta(hours=i), match) for i, match in enumerate(FAR)]
KEYS = [r["key"] for r in (*NEAR, *AWAY)]


def _page(monkeypatch, *rows, bookmaker=None, legs=None):
    st.cache_data.clear()                                                  # the pool of an earlier page
    return _open(monkeypatch, rows=rows, legs=[r["key"] for r in rows] if legs is None else legs, bookmaker=bookmaker)


def _at_their_times(fixtures, *rows) -> None:  # noqa: F811
    """The provider has every match at the app's kick-off."""
    normal, times = fixtures.event, {r["match"].partition(" vs ")[2]: r["t"].isoformat() for r in rows}
    fixtures.event = lambda q, **k: normal(q, **{"kickoff": times[q["q"].partition(" vs ")[2]], **k})


def _checked(at):
    at.button(key="bc_check").click().run()
    assert not at.exception, at.exception
    return at


def _pay(at):
    _tick(at, "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()
    assert not at.exception and [c.value for c in at.code] == ["TEST5"]
    return at


def test_three_picks_that_are_too_early_go_with_one_tap(monkeypatch, fixtures):  # noqa: F811
    _not_listed(fixtures, *FAR)
    at = _page(monkeypatch, *NEAR, *AWAY)
    assert _marked(at) == {r["key"]: EARLY for r in AWAY} and _waits(at, 3) and fixtures.calls == []
    text = _text(at)
    assert "3 of your picks start more than 7 days from now. They are marked below." in text
    assert "3 picks start more than 7 days from now:" in text
    assert [_button(at, f"bc_early_{x}").label for x in ("Remove", "Keep")] == ["Remove all 3", "Keep all 3"]
    _button(at, "bc_early_Remove").click().run()
    assert _chosen(at) == KEYS[:7] and _marked(at) == {} and not _waits(at, 0) and fixtures.calls == []      # removing costs nothing
    _pay(_checked(at))
    assert _lookups(fixtures) == 21


def test_a_pick_that_is_kept_is_asked_about_as_before(monkeypatch, fixtures):  # noqa: F811
    _at_their_times(fixtures, *NEAR, *AWAY)
    at = _page(monkeypatch, *NEAR[:2], *AWAY[:2])
    _button(at, "bc_early_Keep").click().run()
    assert _marked(at) == {} and len(_chosen(at)) == 4 and not _waits(at, 0) and fixtures.calls == []
    assert "Man Utd vs Everton" in _searched(_checked(at) and fixtures) and at.session_state["bc_prepared"]["done"].review
    _pay(at)
    fixtures.answers.clear()
    _not_listed(fixtures, *FAR)
    at = _page(monkeypatch, AWAY[2])
    at.button(key=next(b.key for b in at.button if (b.key or "").startswith(f"bc_keep_{AWAY[2]['key']}"))).click().run()
    text = _text(_checked(at))                                             # the provider doesn't have it, and the page says so as before
    assert "No code can be made yet" in text and "may reach only 7 days ahead, and this match is later. Check it again closer" in text


def test_one_pick_has_its_own_two_buttons(monkeypatch, fixtures):  # noqa: F811
    at = _page(monkeypatch, NEAR[0], AWAY[0])
    key = AWAY[0]["key"]
    assert _marked(at) == {key: EARLY} and _waits(at, 1) and _button(at, "bc_early_") is None
    assert "1 of your picks starts more than 7 days from now. It is marked below." in _text(at)
    keep = _button(at, f"bc_keep_{key}")
    assert keep.label == "Keep" and at.button(key=f"bc_drop_{key}").label == "Remove"
    _tap(keep)
    assert _marked(at) == {} and _chosen(at) == [NEAR[0]["key"], key]
    at.button(key=f"bc_drop_{key}").click().run()
    assert _chosen(at) == [NEAR[0]["key"]]
    next(b for b in at.button if b.key == "bc_add_epl:20").click().run()
    assert _marked(at) == {key: EARLY}                                     # removed and chosen again: a new decision


def test_keep_counts_until_the_pick_is_removed(monkeypatch, db_path, fixtures):  # noqa: F811
    rows = [SOON_EPL, *AWAY]
    at = _app(monkeypatch, [r["key"] for r in rows], rows=rows)
    assert _marked(at) == {r["key"]: EARLY for r in AWAY}
    _button(at, "bc_early_Keep").click().run()
    where = at.segmented_control(key="bc_bookmaker")
    for name in (BOOK, SPORTY):
        where.set_value(name).run()
        assert _marked(at) == {}
    assert _marked(_go(at, BUILDER, BOOKING)) == {}
    moved = [{**r, "t": r["t"] + pd.Timedelta(hours=1)} if r is AWAY[0] else r for r in rows]
    _data(monkeypatch, *moved)
    assert list(_marked(at.run()).values()) == [f"Changed: It was {W.M.kickoff_gh(AWAY[0]['t'])}"]
    _button(at, f"bc_keep_{AWAY[0]['key']}").click().run()
    assert _marked(at) == {}                                               # it was told already that it is too early


def test_the_mark_is_for_sportybet_only(monkeypatch, db_path, fixtures):  # noqa: F811
    rows = [SOON_EPL, AWAY[0]]
    at = _app(monkeypatch, [r["key"] for r in rows], rows=rows)            # nothing chosen yet: it starts with SportyBet Ghana
    assert _marked(at) == {AWAY[0]["key"]: EARLY}
    at.segmented_control(key="bc_bookmaker").set_value(BOOK).run()
    assert _marked(at) == {} and not _waits(at, 0) and "7 days from now" not in _text(at)
    for pages in ([BUILDER, BOOKING], [BOOKING]):                          # the choice outlasts a visit to another page, and so does this
        assert _marked(_go(at, *pages)) == {} and at.segmented_control(key="bc_bookmaker").value == BOOK
    at.segmented_control(key="bc_bookmaker").set_value(SPORTY).run()
    assert _marked(at) == {AWAY[0]["key"]: EARLY} and fixtures.calls == []


@pytest.mark.parametrize(("minutes", "marked"), [(-3, False), (3, True)])
def test_the_line_is_seven_days_from_now(monkeypatch, fixtures, minutes, marked):  # noqa: F811
    row = _football(1, pd.Timestamp.now(tz="UTC") + W.AHEAD[SPORTY] + pd.Timedelta(minutes=minutes))
    assert bool(_marked(_page(monkeypatch, row))) == marked


def test_a_bigger_problem_is_told_first(monkeypatch, fixtures):  # noqa: F811
    """Gone, under 50% and changed come before it, "Not in your Builder" after it."""
    at = _page(monkeypatch, *AWAY)
    _data(monkeypatch, {**AWAY[0], "prob": .4}, {**AWAY[1], "t": AWAY[1]["t"] + pd.Timedelta(hours=1)})
    at.session_state["acc_legs"] = []
    assert [x.partition(":")[0] for x in _marked(at.run()).values()] == ["Under 50%", "Changed", "Not available"]
    _data(monkeypatch, *AWAY)
    assert set(_marked(at.run()).values()) == {EARLY}
    _button(at, "bc_early_Keep").click().run()
    assert {x.partition(":")[0] for x in _marked(at).values()} == {"Not in your Builder"} and _waits(at, 3)


def test_a_tap_for_all_is_only_for_those_it_was_shown_for(monkeypatch, fixtures):  # noqa: F811
    at = _page(monkeypatch, *AWAY)
    remove = _button(_late(at), "bc_early_Remove")
    _tap(at.button(key=f"bc_drop_{AWAY[0]['key']}"))
    assert len(_marked(at)) == 2 and _button(at, "bc_early_Remove").key != remove.key
    _tap(remove)
    assert _chosen(at) == []


def test_signing_out_forgets_what_was_kept(monkeypatch, fixtures):  # noqa: F811
    from tests.test_booking_page import _enter
    at = _page(monkeypatch, *AWAY)
    _button(at, "bc_early_Keep").click().run()
    at.button(key="bc_logout").click().run()
    assert len(_marked(_enter(at))) == 3


# ---------------------------------------------------------------- the page: remembered matches and the count
def _caption(at) -> str:
    [says] = [c.value for c in at.caption if c.value.startswith("Checking makes no code.")]
    return says


def test_the_page_remembers_for_every_visit_until_the_app_restarts(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch)
    assert "It uses about 4 of the provider's data lookups" in _caption(at) and "used today" not in _text(at)
    _checked(at)
    assert "It uses about 2 of the provider's data lookups" in _caption(at) and "About 4 used today." in _caption(at)
    assert _caption(at).endswith("[See what you have left](#credits-and-lookups)")
    other = _open(monkeypatch)                                             # another tab
    assert "It uses about 2 of" in _caption(other) and "About 4 used today." in _caption(other)
    _checked(other)
    assert len(_searched(fixtures)) == 2 and _lookups(fixtures) == 6 and "About 6 used today." in _caption(other)
    other.segmented_control(key="bc_bookmaker").set_value(SPORTY).run()
    assert "It uses about 4 of" in _caption(other)
    st.cache_resource.clear()                                              # a restart, or an update of the app
    at = _open(monkeypatch)
    assert "It uses about 4 of" in _caption(at) and "used today" not in _caption(at)
    _checked(at)
    assert len(_searched(fixtures)) == 4


def test_the_memory_is_not_in_the_session(monkeypatch, fixtures):  # noqa: F811
    at = _checked(_open(monkeypatch))
    kept = {k: v for k, v in _session(at).items() if k != "bc_prepared"}
    assert "ev-Arsenal" not in repr(kept) and pickle.dumps(_session(at)) and "ev-Arsenal" not in _text(at)


def test_a_remembered_match_that_is_refused_says_what_to_do(monkeypatch, fixtures):  # noqa: F811
    at = _checked(_open(monkeypatch))
    _no_odds(fixtures, "Arsenal")
    text = _text(_checked(at))
    assert "No code can be made yet" in text and AGAIN in text
    fixtures.answers.clear()
    assert _checked(at).session_state["bc_prepared"]["done"].review and len(_searched(fixtures)) == 3


def _cards(at) -> str:
    """The cards of what is left; a finished code further down has some too."""
    return next(x.value for x in at.get("html") if "glass-stat-card" in x.value)


def _plan(fixtures, **more) -> None:  # noqa: F811
    plain = type(fixtures).usage(fixtures, None)["data_metering"]
    fixtures.answers["/usage"] = Answer(200, fixtures.usage(None, regular_credits=DAILY, data_metering={**plain, **PLAN, **more}))


def test_the_card_says_how_many_were_used_today(monkeypatch, fixtures):  # noqa: F811
    _plan(fixtures)
    at = _ask(_open(monkeypatch))
    assert "how many are left is not told</div>" in _cards(at) and "used today" not in _cards(at)      # nothing counted
    _pay(_checked(at))
    cards = _cards(at)
    assert "about 6 used today, counted by this app</div>" in cards and "is not told" not in cards and "250 a day</div>" in cards
    assert "at most 2,000 a month</div>" in cards and fixtures.paths().count("/usage") == 1


def test_a_free_account_keeps_its_own_card(monkeypatch, fixtures):  # noqa: F811
    at = _checked(_ask(_open(monkeypatch)))
    assert "243 of 300" in _cards(at) and "counted by this app" not in _cards(at) and "About 4 used today." in _caption(at)


def test_after_a_restart_todays_codes_are_in_the_count(monkeypatch, fixtures):  # noqa: F811
    _pay(_checked(_open(monkeypatch)))
    before = fixtures.github.text
    assert "About 6 used today." in _caption(_open(monkeypatch))
    st.cache_resource.clear()
    st.cache_data.clear()
    fixtures.github.calls.clear()
    at = _open(monkeypatch)
    assert "About 6 used today." in _caption(at) and fixtures.github.text == before
    assert {m for m, *_ in fixtures.github.calls} == {"GET"}
    assert "About 10 used today." in _caption(_checked(at))                # two searches and two odds, now that nothing is remembered


NOT_ENOUGH = ("This check needs about {} lookups, but only about {} of today's {} are left. It will most likely be refused. Take fewer "
              "picks, or try again tomorrow.")


def test_a_check_that_goes_over_the_limit_is_warned_of_and_not_stopped(monkeypatch, fixtures):  # noqa: F811
    _plan(fixtures, search_daily_limit=17)
    at = _open(monkeypatch, rows=TEN_SOON, legs=[r["key"] for r in TEN_SOON[:5]], bookmaker=SPORTY)
    _checked(at)
    _button(at, "bc_drop_epl:0").click().run()
    assert not at.warning                                                  # the limit is not known yet
    _ask(at)
    assert not at.warning                                                  # 4 needed, 7 left
    for i in (5, 6):
        next(b for b in at.button if b.key == f"bc_add_epl:{i}").click().run()
    assert [w.value for w in at.warning] == [NOT_ENOUGH.format(8, 7, 17)] and not at.button(key="bc_check").disabled
    _checked(at)                                                           # it asks all the same
    assert at.session_state["bc_prepared"]["done"].review and _lookups(fixtures) == 18
    assert NOT_ENOUGH.format(6, 0, 17) in [w.value for w in at.warning]


TEN_SOON = [_football(i, SOON) for i in range(10)]


def test_exactly_enough_is_enough(monkeypatch, fixtures):  # noqa: F811
    _plan(fixtures, search_daily_limit=4)
    at = _ask(_open(monkeypatch))
    assert not at.warning
    _plan(fixtures, search_daily_limit=3)
    assert [w.value for w in _ask(at).warning] == [NOT_ENOUGH.format(4, 3, 3)]


def test_a_used_up_day_is_said_until_midnight(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch)
    fixtures.answers["/resolve"] = _refusal(429, "search_quota_exhausted")
    _checked(at)
    kept = _kept_by_the_page(monkeypatch)
    when = kept["refused"]
    says = (f"Manage Bet Codes said at {when:%H:%M} that today's lookups are used up. New ones most likely come at midnight, Ghana time.")
    assert says in [w.value for w in at.warning] and not at.button(key="bc_check").disabled
    asked = len(fixtures.calls)
    at = _open(monkeypatch)                                                # on every visit, and without asking for anything
    assert says in [w.value for w in at.warning] and len(fixtures.calls) == asked and "About 2 used today." in _caption(at)
    kept["refused"] -= timedelta(days=1)
    kept["day"] = str(date.fromisoformat(kept["day"]) - timedelta(days=1))
    assert not at.run().warning and "used today" not in _caption(at)


def _kept_by_the_page(monkeypatch) -> dict:
    """The one memory of the app, as the page has it."""
    seen = []
    normal = R.Memory.__init__
    monkeypatch.setattr(R.Memory, "__init__", lambda self, kept: seen.append(kept) or normal(self, kept))
    _open(monkeypatch)
    monkeypatch.setattr(R.Memory, "__init__", normal)
    assert all(x is seen[0] for x in seen)
    return seen[0]


def test_opening_the_page_asks_for_nothing(monkeypatch, fixtures):  # noqa: F811
    _checked(_ask(_open(monkeypatch)))
    asked = len(fixtures.calls)
    at = _open(monkeypatch)
    at.run()
    at.segmented_control(key="bc_bookmaker").set_value(SPORTY).run()
    assert len(fixtures.calls) == asked


# ---------------------------------------------------------------- the Builder
HINT = "SportyBet's list reaches about 7 days ahead."


def _builder(monkeypatch, db_path, *rows, **state):
    from nba_edge import accumulator as A
    from tests.test_sportybet_names_shown import _open as open_page
    st.cache_data.clear()
    monkeypatch.setattr(A, "pool", lambda *a, **k: _pool(*rows))
    return open_page("accumulator", **state)


def _week(at):
    return next((b for b in at.button if b.key == "acc_week"), None)


def test_the_builder_offers_the_next_seven_days(monkeypatch, db_path):
    rows = [{**r, "price": 1.5} for r in (*NEAR[:3], *AWAY)]
    at = _builder(monkeypatch, db_path, *rows)
    order = [getattr(e, "key", None) or getattr(e, "value", "") for e in at.main]
    places = [next(i for i, x in enumerate(order) if what in str(x)) for what in ("acc_fill_10", HINT, "acc_week", "acc_add_")]
    assert places == sorted(places) and _week(at).label == "Only the next 7 days"
    listed = [b.key for b in at.button if (b.key or "").startswith("acc_add_")]
    assert len(listed) == 6 and at.select_slider(key="acc_days").value == 30
    _week(at).click().run()
    assert not at.exception and at.select_slider(key="acc_days").value == 7 and _week(at) is None and HINT not in _text(at)
    assert [b.key for b in at.button if (b.key or "").startswith("acc_add_")] == [k for k in listed if int(k.split(":")[1]) < 20]
    at.select_slider(key="acc_days").set_value(30).run()
    assert [b.key for b in at.button if (b.key or "").startswith("acc_add_")] == listed and _week(at) is not None


def test_the_builder_says_nothing_without_a_later_match(monkeypatch, db_path):
    near = [{**r, "price": 1.5} for r in NEAR[:3]]
    assert _week(at := _builder(monkeypatch, db_path, *near)) is None and HINT not in _text(at)
    hidden = {**AWAY[0], "prob": .55}                                      # there is one, but not in this list
    assert _week(_builder(monkeypatch, db_path, *near, hidden)) is None
    assert _week(_builder(monkeypatch, db_path, *near, {**AWAY[0], "price": 1.5}, acc_days=7)) is None


def test_the_builder_and_the_booking_steps_mean_the_same_days():
    from nba_edge.ui import slip
    from nba_edge.ui import terminal_view as V
    assert timedelta(days=slip.LISTED_DAYS) == W.AHEAD[SPORTY] and slip.LISTED_DAYS in V.DAYS
