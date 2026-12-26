"""Long lists of the provider (nba_edge/booking/workflow.py). A search for "Cardiff City vs Millwall" also brings the matches of every other
"City", so a list can be longer than one answer. The app reads it to its end before it takes a match from it. If it can't, the pick is
refused: the right match could be missing, or be there twice.

The provider is the stand-in of test_booking_codes with an ``Index``. That keeps to the limits and the paging of the documentation
(https://managebetcodes.app/docs, GET /v1/capabilities, read 2026-12-25) and ends the test if the app doesn't. No test uses the network, a key
or a credit.
"""

from __future__ import annotations

import random
import re

import pandas as pd
import pytest
import requests

from nba_edge.booking import client as C
from nba_edge.booking import workflow as W
from nba_edge.mixed_slip import kickoff_gh
from tests.test_booking_codes import BOOK, EPL, KEY, NBA, Answer, _pool, _refusal, _row, _yes, desk, new_desk, provider  # noqa: F401
from tests.test_booking_page import EPL as SOON_EPL
from tests.test_booking_page import NBA as SOON_NBA
from tests.test_booking_page import _open, _started_anew, _text, fixtures  # noqa: F401
from tests.test_booking_search_results import CITY, FOUR, UNITED, _check, _each_has_its_own, _facts, _football, _refused

TOO_MANY = "Ambiguous: the provider has too many matches for these teams, so none is chosen."
CHANGED = "The provider's list of matches changed while the app was reading it, so none is chosen. Check again."
KICKOFF = "2030-01-05T20:00:00Z"
# The check of 26 December 2026 that showed this: 1xBet had more than ten matches for each of these questions.
THREE = [_football(i, match, league="championship", competition="Championship") for i, match in enumerate((
    "Blackburn Rovers vs Birmingham City", "Cardiff City vs Millwall", "Charlton Athletic vs Southampton"), 1)]
BLACKBURN, CARDIFF, CHARLTON = THREE
# ... and what was played in England and Scotland around that day, with a word of these names in it
_AROUND = """
    Hull City v Liverpool; Newcastle United v Manchester City; Coventry City v Chelsea; Lincoln City v West Bromwich Albion;
    Queens Park Rangers v Bristol City; Stoke City v Wrexham; West Ham United v Norwich City; Wolverhampton Wanderers v Swansea City;
    Bradford City v Stockport County; Doncaster Rovers v Wigan Athletic; Leicester City v AFC Wimbledon; Bristol Rovers v Walsall;
    Exeter City v Newport County; Oldham Athletic v York City; Salford City v Grimsby Town; Tranmere Rovers v Accrington Stanley;
    Kidderminster Harriers v Forest Green Rovers; Dunfermline Athletic v Raith Rovers"""
AROUND = [match.strip().split(" v ") for match in _AROUND.split(";")]


def _others(n: int, first: int = 5000) -> list[dict]:
    """``n`` other matches in which one side has a word of ours. Each has its own number."""
    return [{"event_id": first + i, "home": home, "away": away, "league": "England. League", "kickoff": KICKOFF, "live": False, "score": "",
             "confidence": "fuzzy", "bookable": True} for i in range(n) for home, away in [AROUND[i % len(AROUND)]]]


def _with(events: list[dict], *placed: tuple[int, dict]) -> list[dict]:
    """The events, and others put in so that they stand at these places in the end."""
    events = list(events)
    for place, event in sorted(placed, key=lambda x: x[0]):
        events.insert(place, event)
    return events


class Index:
    """POST /events/search as documented: at most 20 questions, 50 matches for each and 200 in all. A longer list goes on at "next_offset",
    for the same question with the "snapshot" of its list. ``size`` and ``place``: how many matches the list of a question has, and where in it
    the right one stands. ``most``: how many it sends at once. ``change`` does something to an answer before it is sent."""

    def __init__(self, provider, size=23, place=0):  # noqa: F811
        self.provider, self.size, self.place = provider, size, place
        self.lists, self.asked, self.most, self.change = {}, [], 50, lambda data, start: data
        provider.answers["/events/search"] = self

    def right(self, q: dict, **changes) -> dict:
        return self.provider.event(q, **changes)

    def whole(self, q: dict) -> list[dict]:
        """The whole list for a question."""
        if q["q"] not in self.lists:
            self.lists[q["q"]] = _with(_others(self.size - 1), (self.place, self.right(q)))
        return self.lists[q["q"]]

    def mark(self, q: dict) -> str:
        return "list_" + re.sub(r"\W", "_", q["q"])

    def __call__(self, body: dict) -> Answer:
        questions, start = body["queries"], body.get("offset", 0)
        assert 1 <= len(questions) <= 20 and all(1 <= q["limit"] <= 50 for q in questions) and sum(q["limit"] for q in questions) <= 200
        assert all(q.get("snapshot") == (self.mark(q) if start else None) for q in questions)
        self.asked.append((start, [q["q"] for q in questions]))
        results = []
        for q in questions:
            whole, end = self.whole(q), start + min(q["limit"], self.most)
            results.append({"query": q["q"].replace(" vs ", " "), "events": whole[start:end], "has_more": end < len(whole),
                            "next_offset": end if end < len(whole) else None, "snapshot": self.mark(q)})
        data = self.change({"results": results, "request_id": "req_1"}, start)
        return data if isinstance(data, Answer) else Answer(200, data)


def _nothing_more_was_sent(provider) -> None:  # noqa: F811
    assert "/resolve" not in provider.paths() and "/book" not in provider.paths()


# ---------------------------------------------------------------- the whole list
def test_the_check_of_26_december_passes(desk, provider):  # noqa: F811
    """Three picks with 23 matches in their lists, and one with nothing but its own. This was refused as "too many matches"."""
    index = Index(provider)
    index.lists["Arsenal vs Everton"] = [index.right({"q": "Arsenal vs Everton"})]
    rows = (*THREE, EPL)
    _each_has_its_own(_check(desk, *rows), rows)
    assert index.asked == [(0, [r["match"] for r in rows])]                # one request, so four data lookups as before
    assert provider.paths() == ["/bookmakers", "/events/search", "/resolve"]


@pytest.mark.parametrize(("size", "place"), [
    (1, 0), (10, 9), (11, 0), (11, 10), (23, 22), (50, 0), (50, 49), (51, 0), (51, 50), (100, 99), (101, 100), (120, 75), (200, 150)])
def test_the_match_is_found_wherever_it_stands(desk, provider, size, place):  # noqa: F811
    index = Index(provider, size, place)
    _each_has_its_own(_check(desk, *THREE), THREE)
    names = [r["match"] for r in THREE]
    assert index.asked == [(start, names) for start in range(0, size, 50)]        # every page once, and none that is not there


def test_the_questions_and_the_next_pages_are_asked_as_documented(desk, provider):  # noqa: F811
    index = Index(provider)
    index.lists[CARDIFF["match"]] = _with(_others(130), (0, index.right({"q": CARDIFF["match"]})))
    _each_has_its_own(_check(desk, *THREE), THREE)
    first, second, third = provider.sent("/events/search")
    asked = {"from": "2030-01-04", "to": "2030-01-06", "limit": 50}
    rest = {"bookmaker": BOOK, "sport": "football", "include_markets": False, "include_unbookable": False, "detail": "agent"}
    assert first == {**rest, "queries": [{"q": r["match"], **asked} for r in THREE]}
    later = [{"q": "Cardiff City vs Millwall", **asked, "snapshot": "list_Cardiff_City_vs_Millwall"}]     # only the list that goes on
    assert second == {**rest, "queries": later, "offset": 50} and third == {**rest, "queries": later, "offset": 100}


def test_lists_of_different_lengths_are_not_mixed_up(desk, provider):  # noqa: F811
    index = Index(provider)
    for row, size, place in ((BLACKBURN, 160, 155), (CARDIFF, 60, 55), (CHARLTON, 5, 2), (EPL, 110, 3)):
        index.lists[row["match"]] = _with(_others(size, 1000 * size), (place, index.right({"q": row["match"]})))
    index.change = lambda data, start: {**data, "results": data["results"][::-1]}       # and their order means nothing
    rows = (*THREE, EPL)
    _each_has_its_own(_check(desk, *rows), rows)
    b, ca, _, e = (r["match"] for r in rows)
    assert index.asked == [(0, [r["match"] for r in rows]), (50, [e, ca, b]), (100, [b, e]), (150, [b])]


def test_the_mark_of_the_list_may_stand_beside_the_results(desk, provider):  # noqa: F811
    """The documentation speaks of "the snapshot from the first response" and does not show where it is."""
    index = Index(provider, 70, 60)
    index.mark = lambda q: "one-mark-for-all"

    def beside(data, start):
        for r in data["results"]:
            del r["snapshot"]
        return {**data, "snapshot": "one-mark-for-all"} if start == 0 else data        # and later answers need not repeat it
    index.change = beside
    _each_has_its_own(_check(desk, *THREE), THREE)


@pytest.mark.parametrize("later", [{"snapshot": "another"}, {"snapshot": None}])
def test_the_mark_of_the_first_page_is_the_one_that_counts(desk, provider, later):  # noqa: F811
    index = Index(provider, 160, 155)
    index.change = lambda data, start: {**data, "results": [{**r, **(later if start else {})} for r in data["results"]]}
    _each_has_its_own(_check(desk, *THREE), THREE)                         # the stand-in would not take another mark
    assert [start for start, _ in index.asked] == [0, 50, 100, 150]


def test_the_next_page_begins_where_the_provider_says(desk, provider):  # noqa: F811
    """It may send fewer matches at once than it was asked for."""
    index = Index(provider, 70, 65)
    index.most = 30
    _each_has_its_own(_check(desk, *THREE), THREE)
    assert [start for start, _ in index.asked] == [0, 30, 60]


def test_a_list_that_has_ended_is_not_asked_for_again(desk, provider):  # noqa: F811
    index = Index(provider, 50, 49)
    index.change = lambda data, start: {**data, "results": [{**r, "next_offset": 50} for r in data["results"]]}      # but "has_more" is false
    _each_has_its_own(_check(desk, *THREE), THREE)
    assert len(index.asked) == 1


def test_another_name_of_a_team_is_tried_only_after_the_whole_list(desk, provider):  # noqa: F811
    index = Index(provider)
    index.lists["Manchester United vs Liverpool"] = _others(70)
    index.lists["Man Utd vs Liverpool"] = _with(_others(70), (65, index.right({"q": "Man Utd vs Liverpool"})))
    review = _check(desk, UNITED, CITY).review
    assert [x.home for x in review.lines] == ["Man Utd", "Manchester City"]
    assert index.asked == [(0, ["Manchester United vs Liverpool", "Manchester City vs Chelsea"]), (50, ["Manchester United vs Liverpool"]),
                           (0, ["Man Utd vs Liverpool"]), (50, ["Man Utd vs Liverpool"])]


# ---------------------------------------------------------------- what a later page is for
@pytest.mark.parametrize("places", [(0, 10), (0, 49), (0, 50), (50, 0), (3, 120), (60, 120)])
def test_a_second_match_of_the_same_teams_is_seen_on_every_page(desk, provider, places):  # noqa: F811
    index, q = Index(provider), {"q": CARDIFF["match"]}
    one, two = places
    index.lists[CARDIFF["match"]] = _with(_others(150), (one, index.right(q)), (two, index.right(q, event_id="another")))
    assert _refused(_check(desk, *THREE)) == {CARDIFF["key"]: "Ambiguous: the bookmaker lists this match 2 times, so none is chosen."}
    _nothing_more_was_sent(provider)


@pytest.mark.parametrize("place", [2, 70])
def test_a_second_match_is_seen_in_the_list_of_any_other_pick(desk, provider, place):  # noqa: F811
    """More than four picks are asked for in several requests. An entry for one of them counts, whichever answer it stands in."""
    index, rows = Index(provider, 5), [*THREE, *_many(3)]
    index.lists[rows[5]["match"]] = _with(_others(80), (0, index.right({"q": rows[5]["match"]})),
                                          (place, index.right({"q": CARDIFF["match"]}, event_id="second")))
    assert _refused(_check(desk, *rows)) == {CARDIFF["key"]: "Ambiguous: the bookmaker lists this match 2 times, so none is chosen."}
    _nothing_more_was_sent(provider)


@pytest.mark.parametrize(("change", "says"), [
    ({"kickoff": "2030-01-05T21:00:00Z"}, "at another time (Sat Jan 5 21:00, Ghana time)"), ({"live": True}, "as already started"),
    ({"league": "England. FA Cup"}, "in another competition (England. FA Cup)"), ({"bookable": False}, "can't take this pick"),
    ({"confidence": "fuzzy"}, "only found similar names"), ({"league": "England. Championship. Women"}, "another side or another kind"),
    ({"event_id": None}, "without its number")])
def test_every_check_of_a_match_also_counts_on_a_later_page(desk, provider, change, says):  # noqa: F811
    index = Index(provider)
    index.lists[BLACKBURN["match"]] = _with(_others(150), (110, index.right({"q": BLACKBURN["match"]}, **change)))
    assert says in _refused(_check(desk, *THREE))[BLACKBURN["key"]]
    _nothing_more_was_sent(provider)


# ---------------------------------------------------------------- a list that can't be read to its end
def _in_the_list(**changes):
    """An answer in which the list of Cardiff says something else."""
    def change(data, start):
        for r in data["results"]:
            if "Cardiff" in r["query"]:
                r.update(changes)
        return data
    return change


CUT_OFF = {                                            # why, how many requests are sent before the app gives up, what the provider answers
    "no place to go on": (1, _in_the_list(next_offset=None)), "no mark": (1, _in_the_list(snapshot=None)),
    "neither": (1, _in_the_list(next_offset=None, snapshot=None)), "the same place again": (1, _in_the_list(next_offset=0)),
    "a place before": (1, _in_the_list(next_offset=-50)), "a text": (1, _in_the_list(next_offset="50")),
    "yes": (1, _in_the_list(next_offset=True)), "a broken number": (1, _in_the_list(next_offset=50.5)),
    "a list": (1, _in_the_list(next_offset=[50])), "a place far away": (1, _in_the_list(next_offset=10 ** 30)),
    "an empty mark": (1, _in_the_list(snapshot="")), "a number as the mark": (1, _in_the_list(snapshot=7)),
    "a mark that is too long": (1, _in_the_list(snapshot="x" * 65)),
    "it never ends": (4, lambda data, start: _in_the_list(has_more=True, next_offset=start + 50)(data, start)),
    "it goes on one by one": (9, lambda data, start: _in_the_list(has_more=True, next_offset=start + 1)(data, start)),
    "the page is missing": (2, lambda data, start: data if not start else {**data, "results": []}),
    "the page is not about it": (2, lambda data, start: data if not start else {
        **data, "results": [{"query": "x", "events": [], "has_more": False}, {"events": [], "has_more": False}]}),
    "stuck": (2, lambda data, start: data if not start else _in_the_list(has_more=True, next_offset=start)(data, start)),
}


@pytest.mark.parametrize("why", CUT_OFF)
def test_a_list_that_is_not_seen_to_its_end_gives_no_match(desk, provider, why):  # noqa: F811
    """The right match stands at the top, so it would be easy to take it. But nobody knows what else there is."""
    index, (requests_sent, answer) = Index(provider, 5), CUT_OFF[why]
    index.lists[CARDIFF["match"]] = _with(_others(80), (0, index.right({"q": CARDIFF["match"]})))
    index.change = answer
    done = _check(desk, *THREE)
    assert _refused(done) == {CARDIFF["key"]: TOO_MANY} and done.details.stage == "Event search"
    assert len(index.asked) == requests_sent
    _nothing_more_was_sent(provider)


@pytest.mark.parametrize("long", [64, 65])
def test_a_mark_has_64_signs_at_most(desk, provider, long):  # noqa: F811
    index = Index(provider, 80, 60)
    index.mark = lambda q: "m" * long                                      # so says the documentation: "maxLength": 64
    done = _check(desk, *THREE)
    assert bool(done.review) == (long == 64) and len(index.asked) == (2 if long == 64 else 1)


def test_a_page_of_nobody_does_not_end_the_list_of_a_pick(desk, provider):  # noqa: F811
    """One result doesn't say what it answers, and neither does one on the next page. That doesn't make them one list."""
    index = Index(provider, 80, 0)

    def change(data, start):
        if start:
            return {**data, "results": [*data["results"], {"events": [], "has_more": False}]}
        del data["results"][2]["query"]
        return data
    index.change = change
    assert _refused(_check(desk, *THREE)) == {CHARLTON["key"]: TOO_MANY}
    assert index.asked[1:] == [(50, [BLACKBURN["match"], CARDIFF["match"]])]


def test_a_page_with_the_question_of_another_pick_is_of_no_use(desk, provider):  # noqa: F811
    index = Index(provider, 5)
    for row in (BLACKBURN, CARDIFF):
        index.lists[row["match"]] = _with(_others(80), (0, index.right({"q": row["match"]})))

    def change(data, start):
        for r in data["results"]:
            r.update({"query": "Blackburn Rovers Birmingham City"} if start else {"snapshot": None} if "Blackburn" in r["query"] else {})
        return data
    index.change = change
    assert _refused(_check(desk, *THREE)) == {BLACKBURN["key"]: TOO_MANY, CARDIFF["key"]: TOO_MANY}
    assert index.asked[1:] == [(50, [CARDIFF["match"]])]


def test_two_picks_with_the_same_question_can_not_tell_their_long_lists_apart(desk, provider):  # noqa: F811
    """The same two teams a few days later. The provider repeats the question without its dates, so the next page could be of either list."""
    index = Index(provider, 5)
    replay = _football(9, CARDIFF["match"], league="championship", competition="Championship", t=pd.Timestamp("2030-01-09T20:00:00Z"))
    first, second = index.right({"q": CARDIFF["match"]}), index.right({"q": CARDIFF["match"]}, event_id="replay", kickoff="2030-01-09T20:00:00Z")

    def lists(n):
        return lambda q: _with(_others(n), (n // 2, first if q["from"] == "2030-01-04" else second))
    index.whole = lists(9)
    assert [x.event_id for x in _check(desk, CARDIFF, replay).review.lines] == [first["event_id"], "replay"]
    index.asked.clear()
    index.whole = lists(80)
    assert set(_refused(_check(desk, CARDIFF, replay)).values()) == {TOO_MANY} and len(index.asked) == 1


def test_a_pick_without_a_list_of_its_own_can_be_in_that_of_another_pick(desk, provider):  # noqa: F811
    """As before: what a result is about is seen from its matches. But then it has to be read to its end for that pick as well."""
    index = Index(provider, 5)
    long = _with(_others(120), (0, index.right({"q": CHARLTON["match"]})), (70, index.right({"q": CARDIFF["match"]})))
    index.lists[CARDIFF["match"]] = long
    index.change = lambda data, start: {**data, "results": [r for r in data["results"] if "Charlton" not in r["query"]]}
    _each_has_its_own(_check(desk, *THREE), THREE)
    index.lists[CARDIFF["match"]] = [*long, *_others(200, 9000)]
    assert _refused(_check(desk, *THREE)) == {CARDIFF["key"]: TOO_MANY, CHARLTON["key"]: TOO_MANY}


def test_a_list_is_read_as_far_as_200_matches(desk, provider):  # noqa: F811
    """Every page is one of the owner's data lookups, so there has to be an end. The list with 200 is whole, the one with 201 is not."""
    index = Index(provider, 5)
    for row, size in ((BLACKBURN, 200), (CARDIFF, 201), (CHARLTON, 5000)):
        index.lists[row["match"]] = _with(_others(size - 1), (0, index.right({"q": row["match"]})))
    done = _check(desk, *THREE)
    assert _refused(done) == {CARDIFF["key"]: TOO_MANY, CHARLTON["key"]: TOO_MANY}
    assert [start for start, _ in index.asked] == [0, 50, 100, 150]
    assert [p.facts for p in done.problems] == ["The provider's list: more than 200 matches, 1 with both teams"] * 2


def test_a_long_list_of_one_pick_does_not_stop_the_others(desk, provider):  # noqa: F811
    """A search for one "City" also brings the match of another pick. That one has a list of its own, and the app saw all of it."""
    index = Index(provider)
    also = [index.right({"q": row["match"]}, confidence="fuzzy") for row in (CARDIFF, CHARLTON)]
    index.lists[BLACKBURN["match"]] = _with(_others(5000), (0, index.right({"q": BLACKBURN["match"]})), (1, also[0]), (2, also[1]))
    done = _check(desk, *THREE)
    assert _refused(done) == {BLACKBURN["key"]: TOO_MANY}
    _nothing_more_was_sent(provider)
    _each_has_its_own(_check(desk, CARDIFF, CHARLTON), (CARDIFF, CHARLTON))      # the owner removes that pick

    def no_question(data, start):
        for r in data["results"]:
            del r["query"]
        return data
    index.change = no_question                                             # nobody knows whose list is the long one
    assert _refused(_check(desk, *THREE)) == {r["key"]: TOO_MANY for r in THREE}


@pytest.mark.parametrize(("status", "code", "shown", "says"), [
    (409, "page_expired", "page_expired", CHANGED), (422, "invalid_request", "invalid_request", TOO_MANY),
    (400, "invalid_request", "invalid_request", TOO_MANY), (404, "Not Found!", "404", TOO_MANY)])
def test_a_page_that_the_provider_refuses_concerns_only_the_picks_with_that_list(desk, provider, status, code, shown, says):  # noqa: F811
    """409 page_expired: the list changed on the way, so what was read before may lack a match. The other picks are not touched by it."""
    index = Index(provider, 5)
    for row in (CARDIFF, CHARLTON):
        index.lists[row["match"]] = _with(_others(80), (0, index.right({"q": row["match"]})))
    index.change = lambda data, start: _refusal(status, code) if start else data
    done = _check(desk, *THREE)
    assert _refused(done) == {CARDIFF["key"]: says, CHARLTON["key"]: says} and len(index.asked) == 2      # and it is not asked for again
    assert done.details.note == f"football: 3 asked, 3 answered, next page refused ({shown})"
    _nothing_more_was_sent(provider)
    index.change = lambda data, start: data
    _each_has_its_own(_check(desk, *THREE), THREE)                         # the next check begins anew


def test_a_list_that_is_said_to_have_changed_at_its_first_page_ends_the_check(desk, provider):  # noqa: F811
    provider.answers["/events/search"] = _refusal(409, "page_expired")
    with pytest.raises(C.ApiError) as e:
        _check(desk, *THREE)
    assert str(e.value) == "The provider's list of matches changed during the check. No code was requested."
    assert provider.paths() == ["/bookmakers", "/events/search"]


def test_only_the_list_that_changed_says_so(desk, provider):  # noqa: F811
    index = Index(provider, 5)
    index.lists[CARDIFF["match"]] = _with(_others(5000), (0, index.right({"q": CARDIFF["match"]})))
    index.lists[CHARLTON["match"]] = _with(_others(120), (0, index.right({"q": CHARLTON["match"]})))
    later = [_football(20 + i, f"Home {i} City vs Away {i}") for i in range(2)]      # the lists of one request go on at different places
    index.lists[later[1]["match"]] = _with(_others(60), (0, index.right({"q": later[1]["match"]})))
    index.lists[BLACKBURN["match"]] = _with(_others(120), (0, index.right({"q": BLACKBURN["match"]})))

    def change(data, start):
        for r in data["results"]:
            if "Blackburn" in r["query"]:
                r["next_offset"] = None                                    # this one is too long for another reason
        return _refusal(409, "page_expired") if start == 100 else data
    index.change = change
    assert _refused(_check(desk, *THREE, *later)) == {BLACKBURN["key"]: TOO_MANY, CARDIFF["key"]: CHANGED, CHARLTON["key"]: CHANGED}


def test_every_list_that_has_changed_says_so(desk, provider):  # noqa: F811
    """The next pages of five lists take two requests, and both are refused."""
    index, rows = Index(provider, 80, 0), _many(5)
    index.change = lambda data, start: _refusal(409, "page_expired") if start else data
    assert _refused(_check(desk, *rows)) == {r["key"]: CHANGED for r in rows} and [start for start, _ in index.asked] == [0, 0, 50, 50]


@pytest.mark.parametrize(("sent", "whole"), [({}, False), ({"has_more": None}, False), ({"has_more": "false"}, False), ({"has_more": 0}, False),
                                                                                      ({"has_more": False}, True)])
def test_a_full_page_counts_as_whole_only_if_the_provider_says_so(desk, provider, sent, whole):  # noqa: F811
    index = Index(provider, 50, 3)

    def change(data, start):
        for r in data["results"]:
            del r["has_more"]
            r.update(sent, next_offset=None)
        return data
    index.change = change
    done = _check(desk, *THREE)
    assert bool(done.review) == whole and (whole or set(_refused(done).values()) == {TOO_MANY})


@pytest.mark.parametrize(("sent", "whole"), [({}, True), ({"has_more": None}, True), ({"has_more": False}, True), ({"has_more": 1}, False),
                                             ({"has_more": "true"}, False), ({"has_more": "no"}, False), ({"has_more": []}, False)])
def test_what_is_no_clear_answer_to_whether_there_is_more_counts_as_yes(desk, provider, sent, whole):  # noqa: F811
    """A short list. Without the field it can't be a longer one, but something else than the documented yes or no can mean anything."""
    index = Index(provider, 4, 3)

    def change(data, start):
        for r in data["results"]:
            del r["has_more"]
            r.update(sent)
        return data
    index.change = change
    done = _check(desk, *THREE)
    assert bool(done.review) == whole and (whole or set(_refused(done).values()) == {TOO_MANY})


def test_a_repeated_result_does_not_hide_that_a_list_goes_on(desk, provider):  # noqa: F811
    index = Index(provider, 80, 0)
    index.change = lambda data, start: {**data, "results": [*data["results"], *data["results"]]}
    _each_has_its_own(_check(desk, *THREE), THREE)
    assert index.asked == [(start, [r["match"] for r in THREE]) for start in (0, 50)]      # and no page is asked for twice
    index.change = lambda data, start: {**data, "results": [*data["results"], *data["results"]]} if start == 0 else data
    assert set(_refused(_check(desk, *THREE)).values()) == {TOO_MANY}                       # one of the two was never read to its end
    index = Index(provider, 5)
    index.change = lambda data, start: {**data, "results": [*({**r, "has_more": True} for r in data["results"]), *data["results"]]}
    assert set(_refused(_check(desk, *THREE)).values()) == {TOO_MANY} and len(index.asked) == 1      # and one says that it isn't whole


# ---------------------------------------------------------------- how much a check may ask
def _many(n: int, sports=("Soccer",)) -> list[dict]:
    """``n`` picks of clubs that the app doesn't know, taking turns between the sports."""
    rows = []
    for i in range(n):
        if sports[i % len(sports)] == "Soccer":
            rows.append(_football(100 + i, f"Home {i} City vs Away {i}"))
        else:
            rows.append(_row(f"nba:{100 + i}:pick", "NBA", f"Away {i} @ Home {i} City", f"Home {i} City to win", "home", competition="NBA"))
    return rows


@pytest.mark.parametrize("sports", [("Soccer",), ("Soccer", "NBA"), ("NBA", "Soccer", "Soccer")])
@pytest.mark.parametrize("n", [1, 4, 5, 12, 13, 20])
def test_no_check_sends_more_than_ten_requests(desk, provider, n, sports):  # noqa: F811
    """The provider's smallest plan allows ten in a minute, and one of them is for the odds. Here every list goes on for ever."""
    index, rows = Index(provider, 10_000, 0), _many(n, sports)
    done = _check(desk, *rows)
    first = sum(-(-sum(r["sport"] == s for r in rows) // 4) for s in set(sports))
    assert _refused(done) == {r["key"]: TOO_MANY for r in rows} and first <= len(index.asked) <= 9
    asked = [(start, q) for start, names in index.asked for q in names]
    assert len(set(asked)) == len(asked) and {start for start, _ in asked} <= {0, 50, 100, 150}
    assert sorted(q for start, q in asked if start == 0) == sorted(f"Home {i} City vs Away {i}" for i in range(n))      # none goes without
    assert len(index.asked) == 9 or len(asked) == 4 * n                    # either no request was left, or all was read
    _nothing_more_was_sent(provider)


def test_twenty_picks_with_long_lists_pass(desk, provider):  # noqa: F811
    index, rows = Index(provider, 30, 25), _many(20)
    _each_has_its_own(_check(desk, *rows), rows)
    assert [len(names) for _, names in index.asked] == [4] * 5 and len(provider.calls) == 7       # with the bookmakers and the odds
    for r in rows[:16]:
        index.lists[r["match"]] = _with(_others(60), (55, index.right({"q": r["match"]})))
    index.asked.clear()
    _each_has_its_own(_check(desk, *rows), rows)
    assert [(start, len(names)) for start, names in index.asked] == [(0, 4)] * 5 + [(50, 4)] * 4


def test_what_is_beyond_the_ten_requests_is_refused_by_name(desk, provider):  # noqa: F811
    index, rows = Index(provider, 60, 0), _many(20)
    done = _check(desk, *rows)
    assert _refused(done) == {r["key"]: TOO_MANY for r in rows[16:]} and len(index.asked) == 9
    provider.calls.clear()
    index.asked.clear()
    _each_has_its_own(_check(desk, *rows[:16]), rows[:16])                # the owner removes those four
    assert len(provider.sent("/events/search")) == 8


def test_the_lists_of_every_sport_come_before_another_name_of_a_team(desk, provider):  # noqa: F811
    """Of 20 picks one of the first sport is not found by its first name, and one of the other sport has a long list. There is a request left
    for each page of that list only if no other name was tried before."""
    index, rows = Index(provider, 3), [NBA, *_many(19)]
    clippers = _row("nba:7:pick", "NBA", "Los Angeles Clippers @ Miami Heat", "Miami Heat to win", "home", competition="NBA")
    index.lists["Miami Heat vs Los Angeles Clippers"] = []
    index.lists["Miami Heat vs LA Clippers"] = [index.right({"q": "Miami Heat vs LA Clippers"})]
    index.lists[rows[5]["match"]] = _with(_others(170), (160, index.right({"q": rows[5]["match"]})))
    rows = [clippers, *rows[:19]]
    done = _check(desk, *rows)
    assert _refused(done) == {clippers["key"]: W.NO_MATCH} and len(index.asked) == 9
    assert done.details.note == "basketball: 2 asked, 2 answered; football: 18 asked, 18 answered, 3 more pages"
    assert [start for start, _ in index.asked] == [0] * 6 + [50, 100, 150]
    index.asked.clear()
    lines = _check(desk, *rows[:9]).review.lines                           # with fewer picks there is a request for the other name, too
    assert [x.leg.key for x in lines] == [r["key"] for r in rows[:9]] and lines[0].away == "LA Clippers"
    assert index.asked[-1] == (0, ["Miami Heat vs LA Clippers"]) and len(index.asked) == 7


def test_the_other_names_of_teams_count_as_well(desk, provider):  # noqa: F811
    """Twenty picks that are only found by another name of a team: five requests for the first names, and four are left for the others."""
    index, rows = Index(provider, 3), [_football(200 + i, f"Home {i} vs Manchester United") for i in range(20)]
    index.whole = lambda q, whole=index.whole: [] if "Manchester United" in q["q"] else whole(q)
    done = _check(desk, *rows)
    assert _refused(done) == {r["key"]: W.NO_MATCH for r in rows[16:]} and len(index.asked) == 9
    assert index.asked[-1] == (0, [f"Home {i} vs Man Utd" for i in range(12, 16)])
    index.asked.clear()
    assert [x.away for x in _check(desk, *rows[:16]).review.lines] == ["Man Utd"] * 16 and len(index.asked) == 8


def test_the_owner_is_asked_for_before_every_page(provider):  # noqa: F811
    calls = []

    def guard():
        calls.append(len(provider.calls))
        if provider.paths().count("/events/search") == 2:
            raise PermissionError("signed out")
    index = Index(provider, 150, 0)
    with pytest.raises(PermissionError):
        _check(new_desk(guard), *THREE)
    assert len(index.asked) == 2 and calls == [0, 0, 1, 2, 3]
    _nothing_more_was_sent(provider)


# ---------------------------------------------------------------- when a later page fails
@pytest.mark.parametrize(("answer", "says"), [
    (_refusal(429, "rate_limited"), "Too many requests in a short time"), (_refusal(429, "search_quota_exhausted"), "data limit is reached"),
    (_refusal(401, "invalid_key"), "did not accept the API key"), (_refusal(403, "plan_required"), "plan limit is used up"),
    (_refusal(500, "internal_error"), "a problem of its own"), (Answer(200, None), "agreed format"), (Answer(200, {}), "is empty"),
    (Answer(200, {"results": None}), "no list of results"), (Answer(200, {"results": [{"query": "x"}]}), "no list of matches"),
    (requests.Timeout("raw"), "took too long"), (requests.ConnectionError("raw"), "can't be reached")])
def test_a_failed_page_ends_the_check_with_the_usual_words(desk, provider, answer, says):  # noqa: F811
    index = Index(provider, 80, 0)

    def change(data, start):
        if start and isinstance(answer, Exception):
            raise answer
        return answer if start else data
    index.change = change
    with pytest.raises(C.ApiError, match=says) as e:
        _check(desk, *THREE)
    assert "No code was requested." in str(e.value) and e.value.details.stage == "Event search" and "raw" not in str(e.value)
    _nothing_more_was_sent(provider)


# ---------------------------------------------------------------- a part of the API key in a later page
@pytest.mark.parametrize("where", ["mark", "name", "league", "number", "beside"])
def test_a_part_of_the_key_on_any_page_is_left_out_and_told(desk, provider, where):  # noqa: F811
    part = KEY[9:20]
    for page in (0, 50):
        index = Index(provider, 80, 60)

        def change(data, start, page=page):
            if start == page:
                event = {**data["results"][1]["events"][3]}
                event.update({"name": {"home": f"{part} City"}, "league": {"league": part}, "number": {"event_id": part}}.get(where, {}))
                data["results"][1]["events"] = [*data["results"][1]["events"][:3], event, *data["results"][1]["events"][4:]]
                data["results"][1].update({"snapshot": part} if where == "mark" else {"debug": part} if where == "beside" else {})
            return data
        index.change = change
        done = _check(desk, *THREE)
        assert index.asked[1:] == [(50, [r["match"] for r in (THREE if page else (BLACKBURN, CHARLTON))])]      # no lookup for a lost list
        # without the name of a team nobody knows which pick the list is about
        assert _refused(done) == {r["key"]: W.LEFT_OUT for r in (THREE if where == "name" else [CARDIFF])}
        assert done.details.withheld or done.details.earlier
        assert part not in f"{done} {done.details.rows()}"
        _nothing_more_was_sent(provider)


def test_without_the_name_of_a_team_a_match_could_be_that_of_any_pick(desk, provider):  # noqa: F811
    """Also of one that was asked for in another request: it could be the second entry of its match."""
    index, rows = Index(provider, 5), [*THREE, *_many(3)]

    def change(data, start):
        if "Blackburn" in data["results"][0]["query"]:
            data["results"][0]["events"][2]["home"] = KEY[9:20]
        return data
    index.change = change
    assert _refused(_check(desk, *rows)) == {r["key"]: W.LEFT_OUT for r in rows}
    _nothing_more_was_sent(provider)


def test_a_part_of_the_key_in_a_refused_page_is_told(desk, provider):  # noqa: F811
    index = Index(provider, 5)
    index.lists[CARDIFF["match"]] = _with(_others(80), (0, index.right({"q": CARDIFF["match"]})))
    index.change = lambda data, start: Answer(409, {"error": {
        "code": "page_expired", "message": KEY[9:20], "request_id": "req_9", "details": {}}}) if start else data
    done = _check(desk, *THREE)
    assert _refused(done) == {CARDIFF["key"]: CHANGED}
    assert dict(done.details.rows())["Left out"] == "text that looks like the API key, in an earlier answer"


def test_a_part_of_the_key_in_one_of_two_results_for_a_list_is_told(desk, provider):  # noqa: F811
    index = Index(provider, 80, 60)
    index.change = lambda data, start: data if start else {**data, "results": [{**data["results"][1], "debug": KEY[9:20]}, *data["results"]]}
    assert _refused(_check(desk, *THREE)) == {CARDIFF["key"]: W.LEFT_OUT}
    _nothing_more_was_sent(provider)


# ---------------------------------------------------------------- what the owner reads
def test_a_refused_pick_says_how_long_its_list_was(desk, provider):  # noqa: F811
    index = Index(provider, 23)
    cardiff = {"q": CARDIFF["match"]}
    for events, says in (
            (_others(7), "The provider's list: 7 matches, none with both teams"),
            ([], "The provider's list: empty"),
            (_with(_others(7), (0, index.right(cardiff, kickoff="2030-01-05T21:00:00Z"))), "The provider's list: 8 matches, 1 with both teams"),
            (_with(_others(60), (0, index.right(cardiff, live=True)), (55, index.right(cardiff, live=True, event_id="b"))),
             ("The provider's list: 62 matches, 2 with both teams: Cardiff City vs Millwall, The League, Sat Jan 5 20:00, a text; "
              "Cardiff City vs Millwall, The League, Sat Jan 5 20:00, b")),
            (_with(_others(1), (0, index.right(cardiff, bookable=False))), "The provider's list: 2 matches, 1 with both teams")):
        index.lists[CARDIFF["match"]] = events
        index.lists["Cardiff vs Millwall"] = events
        assert _facts(_check(desk, *THREE)) == says
    index.lists[CARDIFF["match"]] = _with(_others(10_000), (0, index.right(cardiff)))
    assert _facts(_check(desk, *THREE)) == "The provider's list: more than 200 matches, 1 with both teams"


def test_the_size_counts_every_match_once_and_only_those_of_the_picks_own_list(desk, provider):  # noqa: F811
    index, cardiff = Index(provider, 9), {"q": CARDIFF["match"]}
    late = index.right(cardiff, live=True)
    index.lists[CARDIFF["match"]] = [*_others(6), late, late]
    index.lists[BLACKBURN["match"]] = _with(_others(30, 9000), (0, index.right({"q": BLACKBURN["match"]})), (1, {**late, "confidence": "fuzzy"}))
    index.change = lambda data, start: {**data, "results": [*data["results"], *data["results"]]}
    assert _facts(_check(desk, *THREE)) == "The provider's list: 7 matches, 1 with both teams"
    # an entry of its own in the list of another pick, which goes on for ever, is told as well: it can be why there is no match
    index.change = lambda data, start: data
    index.lists[CARDIFF["match"]] = [*_others(6), index.right(cardiff, event_id=5)]
    index.lists[BLACKBURN["match"]] = _with(_others(5000, 9000), (1, index.right(cardiff, event_id=6)))
    done = _check(desk, *THREE)
    assert _refused(done) == {BLACKBURN["key"]: TOO_MANY,
                              CARDIFF["key"]: "Ambiguous: the bookmaker lists this match 2 times, so none is chosen."}
    entries = "; ".join(f"Cardiff City vs Millwall, The League, Sat Jan 5 20:00, {n}" for n in (6, 5))
    assert [p.facts for p in done.problems] == ["The provider's list: more than 200 matches, none with both teams",
                                                f"The provider's list: 7 matches, 2 with both teams: {entries}"]


def test_nothing_is_said_about_a_list_that_did_not_come(desk, provider):  # noqa: F811
    index = Index(provider)
    index.change = lambda data, start: {**data, "results": [r for r in data["results"] if "Cardiff" not in r["query"]]}
    done = _check(desk, *THREE)
    assert _refused(done) == {CARDIFF["key"]: W.NO_RESULT} and _facts(done) == ""


def test_two_matches_of_the_same_teams_say_what_tells_them_apart(desk, provider):  # noqa: F811
    index, q = Index(provider), {"q": CARDIFF["match"]}
    corners = index.right(q, event_id=77, league="England. Championship. Corners", kickoff="2030-01-05T20:05:00Z")
    index.lists[CARDIFF["match"]] = _with(_others(5), (0, index.right(q)), (3, corners))
    assert _facts(_check(desk, *THREE)) == (
        "The provider's list: 7 matches, 2 with both teams: "
        "Cardiff City vs Millwall, The League, Sat Jan 5 20:00, a text; "
        "Cardiff City vs Millwall, England. Championship. Corners, Sat Jan 5 20:05, 77")


def test_the_details_say_how_many_pages_were_read(desk, provider):  # noqa: F811
    index = Index(provider, 9)
    index.lists[BLACKBURN["match"]] = _others(9)
    for size, says in ((40, "football: 3 asked, 3 answered"), (60, "football: 3 asked, 3 answered, 1 more page"),
                       (120, "football: 3 asked, 3 answered, 2 more pages")):
        index.lists[CARDIFF["match"]] = _with(_others(size), (0, index.right({"q": CARDIFF["match"]})))
        done = _check(desk, *THREE)
        assert set(_refused(done)) == {BLACKBURN["key"]} and dict(done.details.rows())["Note"] == says
    index.change = lambda data, start: _refusal(409, "page_expired") if start == 100 else data
    assert _check(desk, *THREE).details.note == "football: 3 asked, 3 answered, 1 more page, next page refused (page_expired)"


def test_a_list_without_its_mark_names_the_fields_that_are_there(desk, provider):  # noqa: F811
    """If the provider calls it something else than documented, a screenshot shows what."""
    index = Index(provider, 80, 0)

    def change(data, start):
        for r in data["results"]:
            r["page_mark"] = r.pop("snapshot")
        return data
    index.change = change
    done = _check(desk, *THREE)
    assert set(_refused(done).values()) == {TOO_MANY}
    assert done.details.missing == ("results[].snapshot",) and "results[].page_mark" in done.details.others


def test_only_what_is_really_missing_is_named(desk, provider):  # noqa: F811
    """A list that ends says nothing about a next page, and one mark is enough, wherever it stands on the first page."""
    index = Index(provider, 120, 60)
    index.lists[BLACKBURN["match"]] = _others(3)                           # refused, so there are details
    index.mark = lambda q: "one-mark"

    def once(data, start):
        for r in data["results"]:
            del r["snapshot"]
        return data if start else {**data, "snapshot": "one-mark"}

    def first_page_only(data, start):
        for r in data["results"] if start else ():
            del r["snapshot"]
        return data
    for change in (lambda data, start: data, once, first_page_only):
        index.change = change
        done = _check(desk, *THREE)
        assert set(_refused(done)) == {BLACKBURN["key"]} and done.details.missing == done.details.others == ()
    index.change = _in_the_list(next_offset=None)
    assert _check(desk, *THREE).details.missing == ("results[].next_offset",)
    assert _check(desk, *THREE, *_many(4)).details.missing == ("results[].next_offset",)      # also if a later answer has everything


def test_the_request_number_is_that_of_the_last_answer(desk, provider):  # noqa: F811
    index = Index(provider, 80, 0)
    index.lists[BLACKBURN["match"]] = _others(3)
    index.change = lambda data, start: {**data, "request_id": f"req_page{start}"}
    assert dict(_check(desk, *THREE).details.rows())["Request number"] == "req_page50"


def test_the_page_says_it_under_the_refused_pick(monkeypatch, fixtures):  # noqa: F811
    index, arsenal = Index(fixtures, 1), {"q": "Arsenal vs Everton"}
    index.lists[arsenal["q"]] = [*_others(3), index.right(arsenal, event_id=5), index.right(arsenal, event_id=6, league="England. <b>Corners</b>")]
    at = _open(monkeypatch, rows=(SOON_EPL, SOON_NBA), legs=(SOON_EPL["key"], SOON_NBA["key"]))
    assert "uses about 4 of the provider's data lookups, and a few more if its lists are long: free up to your plan's limit." in _text(at)
    at.button(key="bc_check").click().run()
    assert not at.exception
    [shown] = [x for x in (e.proto.body for e in at.get("html")) if "the bookmaker lists this match 2 times" in x]
    at_eight = kickoff_gh(SOON_EPL["t"])
    assert ("<div class=\"edge-meta\">The provider&#x27;s list: 5 matches, 2 with both teams: "
            f"Arsenal vs Everton, The League, {at_eight}, 5; Arsenal vs Everton, England. b Corners b, {at_eight}, 6</div>") in shown


@pytest.mark.parametrize("time", ["0001-01-01T00:00:00Z", "9999-12-31T23:59:59-00:01", "1970-01-01T00:00:00Z", "soon", "", None, 7])
def test_a_time_that_can_not_be_is_no_time(desk, provider, time):  # noqa: F811
    index, q = Index(provider), {"q": CARDIFF["match"]}
    index.lists[CARDIFF["match"]] = [index.right(q, event_id=n, kickoff=time) for n in (1, 2)]
    done = _check(desk, *THREE)
    assert "without a kick-off the app can read" in _refused(done)[CARDIFF["key"]]
    assert _facts(done) == ("The provider's list: 2 matches, 2 with both teams: Cardiff City vs Millwall, The League, no time, 1; "
                            "Cardiff City vs Millwall, The League, no time, 2")


def test_every_text_about_a_list_can_be_shown(desk, provider):  # noqa: F811
    """Whatever the provider calls a match: no line break, no web page and nothing endless reaches the page."""
    index, q = Index(provider), {"q": CARDIFF["match"]}
    odd = "<script>alert(1)</script>\n" + "x" * 500
    index.lists[CARDIFF["match"]] = [index.right(q, event_id=n, league=odd) for n in (1, 2, odd, *range(3, 30))]
    facts = _facts(_check(desk, *THREE))
    assert "\n" not in facts and "<" not in facts and len(facts) < 700 and facts.endswith("; and 27 more")
    index.lists[CARDIFF["match"]] = [index.right(q, event_id=n) for n in (1, 2, 3)]
    assert _facts(_check(desk, *THREE)).endswith("3 with both teams: " + "; ".join(
        f"Cardiff City vs Millwall, The League, Sat Jan 5 20:00, {n}" for n in (1, 2, 3)))


# ---------------------------------------------------------------- the same answer, however many pages it comes in
def test_pages_change_nothing_about_what_is_found(provider):  # noqa: F811
    """Random lists with doubles, other times and other sides, once in one piece and once page by page: always the same outcome."""
    rng = random.Random(26)
    changes = [{}, {}, {"event_id": None}, {"kickoff": "2030-01-05T21:00:00Z"}, {"kickoff": "2030-01-05T20:10:00Z"}, {"live": True},
               {"league": "England. Championship. Women"}, {"league": "England. FA Cup"}, {"bookable": False}, {"confidence": "fuzzy"}]
    seen = set()
    for _ in range(60):
        lists = {}
        for row in THREE:
            others = _others(rng.choice([0, 3, 20, 49, 50, 51, 99, 100, 130]))
            q = {"q": row["match"]}
            lists[row["match"]] = _with(others, *((rng.randint(0, len(others)), provider.event(q, **{
                "event_id": f"{rng.choice('aab')}-{row['key']}", **rng.choice(changes)})) for _ in range(rng.choice([0, 1, 1, 1, 2]))))
        lists["Cardiff vs Millwall"] = []                                  # the other name finds nothing
        outcomes = []
        for whole in (True, False):
            index = Index(provider)
            index.lists = lists
            if whole:
                provider.answers["/events/search"] = lambda body, lists=lists: Answer(200, {"results": [
                    {"query": q["q"], "events": lists[q["q"]], "has_more": False} for q in body["queries"]]})
            done = _check(new_desk(), *THREE)
            outcomes.append((_refused(done) if done.problems else [(x.leg.key, x.event_id) for x in done.review.lines],
                             [p.facts for p in done.problems]))
        assert outcomes[0] == outcomes[1]
        seen.update(_refused(done).values() if done.problems else ["passed"])
    assert len(seen) >= 6 and "passed" in seen


def test_a_code_is_still_made_only_after_the_owners_yes(desk, provider):  # noqa: F811
    index = Index(provider, 120, 70)
    review = _check(desk, *FOUR).review
    assert "/book" not in provider.paths() and len(index.asked) == 3
    with pytest.raises(W.ConfirmationRequired):
        desk.generate(review, None, review.fingerprint)
    assert "/book" not in provider.paths()
    record = desk.generate(review, _yes(review), review.fingerprint)
    assert record.code == "TEST5" and provider.paths().count("/book") == 1 and len(index.asked) == 3      # no new search for the code


def test_basketball_lists_are_read_the_same_way(desk, provider):  # noqa: F811
    index = Index(provider, 70, 66)
    index.whole = lambda q, whole=index.whole: [e if e["confidence"] == "exact" else {**e, "home": "Chicago Bulls", "away": "Miami Heat"}
                                                for e in whole(q)]
    tomorrow = {**NBA, "key": "nba:2:pick", "match_key": "nba:2", "match": "Denver Nuggets @ Los Angeles Lakers",
                "t": pd.Timestamp(KICKOFF)}
    review = _check(desk, NBA, tomorrow, EPL).review
    assert [x.home for x in review.lines] == ["Boston Celtics", "Los Angeles Lakers", "Arsenal"]
