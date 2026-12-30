"""Which answer of the provider belongs to which pick (nba_edge/booking/workflow.py): a search result is taken for its match, never for
its place or because the numbers of results and picks agree, and a plan only if it names every pick's own fixture, market and line.

The provider is the stand-in of test_booking_codes: no test uses the network, a key or a credit. DOCUMENTED_* and CATALOGUE are from
the provider's public pages (https://managebetcodes.app/docs and GET /v1/markets, read 2026-12-25), with this app's bookmaker and times.
"""

from __future__ import annotations

import copy
import itertools
import random
import re

import pandas as pd
import pytest

from nba_edge import booking_markets as B
from nba_edge.booking import client as C
from nba_edge.booking import workflow as W
from nba_edge.leagues import goals
from nba_edge.mixed_slip import kickoff_gh
from tests.test_booking_codes import BOOK, EPL, KEY, NBA, NOW, Answer, T, _pool, _row, _yes, desk, provider  # noqa: F401


def _football(n, match, side="o25", t=T, league="epl", competition="Premier League") -> dict:
    return _row(f"{league}:{n}:{side}", "Soccer", match, "Over 2.5", side, t=t, competition=competition)


CITY = _football(5, "Manchester City vs Chelsea")
UNITED = _football(6, "Manchester United vs Liverpool")
MILAN = _football(7, "AC Milan vs Juventus", league="serie_a", competition="Serie A")
FOUR = (EPL, CITY, UNITED, MILAN)


def _check(desk, *rows) -> W.Preparation:  # noqa: F811 - the imported fixture's name
    return desk.prepare([r["key"] for r in rows], _pool(*rows), BOOK)


def _results(provider, change) -> None:  # noqa: F811
    """``change`` does something to the results of every search. What it returns, if anything, takes their place."""
    normal = provider.search

    def answer(body):
        data = normal(body)
        new = change(data["results"])
        return Answer(200, data if new is None else {**data, "results": new})
    provider.answers["/events/search"] = answer


def _event(provider, **changes) -> None:  # noqa: F811
    """Every search finds the right event with some changes."""
    _results(provider, lambda results: [r["events"][0].update(changes) for r in results] and None)


def _refused(done: W.Preparation) -> dict[str, str]:
    assert done.review is None and done.problems
    return {p.key: p.message for p in done.problems}


def _facts(done: W.Preparation) -> str:
    """What the refused pick's answer says, by the names of its fields."""
    [problem] = done.problems
    return problem.facts


def _each_has_its_own(done: W.Preparation, rows) -> None:
    """The review has every pick, in the order of the picks, with the event of its own two teams."""
    assert done.problems == () and [x.leg.key for x in done.review.lines] == [r["key"] for r in rows]
    for x in done.review.lines:
        assert (x.home, x.away) == x.leg.names[0] and x.event_id == f"ev-{x.home}" and x.leg.market_key and x.odds > 1


# ---------------------------------------------------------------- the provider's documented answers, as they are
CHELSEA = _football(8, "Arsenal vs Chelsea")
DOCUMENTED_SEARCH = {
    "results": [{
        "query": "Arsenal Chelsea",
        "events": [{
            "event_id": "sr:match:123", "home": "Arsenal", "away": "Chelsea", "league": "Premier League",
            "kickoff": "2030-01-05T20:00:00Z", "live": False, "score": "", "confidence": "exact", "bookable": True,
            "markets": [{"key": "football:full:goals:total:any", "display": "Over/Under", "sport": "football", "period": "full",
                         "stat": "goals", "kind": "total", "subject": "any", "variant": "plain", "combo": None, "canonical": True,
                         "line": "2.5", "outcomes": [{"canonical_outcome": "over", "odds": "1.90", "available": True,
                                                      "key": "q8Xb2mK1p9Qz"}]}]}],
        "has_more": False, "next_offset": None}],
    "request_id": "req_..."}
DOCUMENTED_PLAN = {
    "plan_id": "plan_abc", "expires_at": "2030-01-05T12:10:00Z", "status": "ready", "bookmaker": {"key": BOOK, "name": "1xBet Ghana"},
    "picks": [{"index": 0, "status": "resolved", "requested": "Arsenal vs Chelsea",
               "event": {"id": "sr:match:123", "home": "Arsenal", "away": "Chelsea", "league": "Premier League", "kickoff": "..."},
               "market": {"key": "football:full:goals:total:any", "display": "Over/Under", "sport": "football", "period": "full",
                          "stat": "goals", "kind": "total", "subject": "any", "variant": "plain", "combo": None, "line": "2.5"},
               "canonical": True, "outcome": {"canonical": "over", "odds": "1.90"}, "confidence": "exact", "bookable": True,
               "next_action": "book"}],
    "summary": {"resolved": 1, "ambiguous": 0, "failed": 0}, "billing": {"action": "resolve", "price": 0}}


def test_the_documented_answers_make_a_review(desk, provider):  # noqa: F811
    provider.answers.update({"/events/search": Answer(200, DOCUMENTED_SEARCH), "/resolve": Answer(200, DOCUMENTED_PLAN)})
    [line] = _check(desk, CHELSEA).review.lines
    assert (line.event_id, line.home, line.away, line.league, str(line.odds)) == (
        "sr:match:123", "Arsenal", "Chelsea", "Premier League", "1.90")


def test_two_questions_with_one_result_as_in_the_documentation_name_the_other_pick(desk, provider):  # noqa: F811
    """The documentation shows this very answer to a request for two matches. The app used to refuse all of it as unreadable."""
    provider.answers["/events/search"] = Answer(200, DOCUMENTED_SEARCH)
    for rows in ((CHELSEA, MILAN), (MILAN, CHELSEA)):                     # wherever the missing one stands
        done = _check(desk, *rows)
        assert _refused(done) == {MILAN["key"]: W.NO_RESULT}
        assert done.details.stage == "Event search" and done.details.note == "football: 2 asked, 1 answered"
    assert "/resolve" not in provider.paths() and "/book" not in provider.paths()


# ---------------------------------------------------------------- one pick, many picks, any order
@pytest.mark.parametrize("rows", [(EPL,), (NBA,), (EPL, NBA), FOUR, (*FOUR, NBA)])
def test_every_pick_gets_the_result_of_its_own_match(desk, provider, rows):  # noqa: F811
    _each_has_its_own(_check(desk, *rows), rows)
    assert "/book" not in provider.paths()


def test_twenty_picks_pass_and_one_more_is_refused_before_any_request(desk, provider):  # noqa: F811
    many = [_football(100 + i, f"Home {i} vs Away {i}") for i in range(1, 22)]
    _results(provider, lambda results: results[::-1])
    _each_has_its_own(_check(desk, *many[:20]), many[:20])
    provider.calls.clear()
    assert "20 picks at most" in _refused(_check(desk, *many))[""] and provider.calls == []


def test_the_order_of_the_results_means_nothing(desk, provider):  # noqa: F811
    for order in itertools.permutations(range(4)):
        _results(provider, lambda results, order=order: [results[i] for i in order])
        _each_has_its_own(_check(desk, *FOUR), FOUR)


@pytest.mark.parametrize("change", [
    lambda results: [{**results[0], "events": [e for r in results for e in r["events"]]}],               # all in one result
    lambda results: [*results, {**results[0], "query": "x", "events": []}],                             # one more than asked for
    lambda results: [{**r, "query": q} for r, q in zip(results, ["", None, "x", 5], strict=True)],      # no usable question
    lambda results: [{**r, "query": s["query"]} for r, s in zip(results, results[1:] + results[:1], strict=True)],
    lambda results: [{**r, "query": r["query"].replace(" vs ", " ")} for r in results],                 # as the documentation writes it
    lambda results: [{**r, "events": [*r["events"], *results[i - 1]["events"]]} for i, r in enumerate(results)]],
    ids=["one result", "one more", "no question", "wrong questions", "other words", "with another match"])
def test_an_event_counts_for_the_pick_whose_match_it_is(desk, provider, change):  # noqa: F811
    _results(provider, change)
    _each_has_its_own(_check(desk, *FOUR), FOUR)


def test_the_same_two_teams_on_two_days_each_get_their_own_match(desk, provider):  # noqa: F811
    tomorrow = {**NBA, "key": "nba:2:pick", "match_key": "nba:2", "t": T + pd.Timedelta(days=1)}

    def both(results):
        first = results[0]["events"][0]
        events = [first, {**first, "event_id": "next", "kickoff": "2030-01-06T20:00:00Z"}]
        return [{**r, "events": events[::-1]} for r in results]
    _results(provider, both)
    review = _check(desk, NBA, tomorrow).review
    assert [(x.leg.key, x.event_id) for x in review.lines] == [(NBA["key"], "ev-Boston Celtics"), (tomorrow["key"], "next")]


# ---------------------------------------------------------------- a result that is missing
@pytest.mark.parametrize("gone", range(4))
def test_a_pick_without_a_result_is_named_and_the_others_are_not(desk, provider, gone):  # noqa: F811
    def answer(results):
        return [r for r in results if FOUR[gone]["match"].split(" vs ")[1] not in r["query"]]
    _results(provider, answer)
    done = _check(desk, *FOUR)
    assert _refused(done) == {FOUR[gone]["key"]: W.NO_RESULT} and done.problems[0].title == W.legs_from_pool(
        [FOUR[gone]["key"]], _pool(FOUR[gone]), NOW)[0][0].match
    assert "/resolve" not in provider.paths()                             # never a slip with fewer picks than were chosen


def test_only_the_missing_pick_is_asked_for_again_and_only_in_its_other_spelling(desk, provider):  # noqa: F811
    _results(provider, lambda results: [r for r in results if "Manchester United" not in r["query"]])
    done = _check(desk, *FOUR)
    asked = [[q["q"] for q in body["queries"]] for body in provider.sent("/events/search")]
    assert [len(x) for x in asked] == [4, 1] and asked[1] == ["Man Utd vs Liverpool"]
    assert done.review and next(x for x in done.review.lines if x.leg.key == UNITED["key"]).home == "Man Utd"


def test_no_result_at_all_is_an_error_of_the_search(desk, provider):  # noqa: F811
    _results(provider, lambda results: [])
    with pytest.raises(C.ApiError, match="Event search failed: Manage Bet Codes sent no result for any of your 2 picks. No code was"):
        _check(desk, MILAN, NBA)
    with pytest.raises(C.ApiError, match="sent no result for your pick"):
        _check(desk, MILAN)


def test_a_result_is_about_the_pick_whose_two_teams_its_question_names(desk, provider):  # noqa: F811
    """This matters where a result has no event that fits: what it says concerns its own pick, and the reason given is the right one."""
    united, city = _football(1, "Manchester United vs Arsenal"), _football(2, "Manchester City vs Arsenal")
    _results(provider, lambda results: [r for r in results if "City" in r["query"]])
    assert _refused(_check(desk, united, city)) == {united["key"]: W.NO_RESULT}      # though City's has two of its three words

    def empty(results):
        for r in results:
            if "Arsenal" in r["query"]:
                r.update(events=[], has_more=True)
            elif "Chelsea" in r["query"]:
                r.update(events=[])
    _results(provider, empty)
    assert _refused(_check(desk, *FOUR)) == {CITY["key"]: W.NO_MATCH, EPL["key"]: (
        "Ambiguous: the provider has too many matches for these teams, so none is chosen.")}
    _results(provider, lambda results: [*results, {"query": "Arsenal", "events": [], "has_more": True}])     # only one of the teams
    _each_has_its_own(_check(desk, *FOUR), FOUR)


def test_with_one_pick_every_result_is_about_it(desk, provider):  # noqa: F811
    _results(provider, lambda results: [{"events": [{**results[0]["events"][0], "home": "Aston Villa"}]}])
    assert _refused(_check(desk, EPL)) == {EPL["key"]: f"{W.LOOSE} It has Aston Villa vs Everton at that time."}


def test_a_result_without_its_list_of_matches_is_none(desk, provider):  # noqa: F811
    def change(results):
        if len(results) > 1:
            del results[1]["events"]
        else:
            results.clear()
    _results(provider, change)
    done = _check(desk, *FOUR)
    assert _refused(done) == {CITY["key"]: W.NO_RESULT} and done.details.missing == ("results[].events",)


def test_a_result_that_names_no_pick_does_not_stop_the_picks_that_were_found(desk, provider):  # noqa: F811
    _results(provider, lambda results: [{"query": "?", "events": [], "has_more": True}, *results[1:]])
    assert _refused(_check(desk, *FOUR)) == {EPL["key"]: "Ambiguous: the provider has too many matches for these teams, so none is chosen."}
    _results(provider, lambda results: [{"query": "?", "events": []}, *results[1:]])
    assert _refused(_check(desk, *FOUR)) == {EPL["key"]: W.NO_MATCH}


# ---------------------------------------------------------------- twice, or not clear
def test_the_same_result_twice_is_one_and_two_numbers_for_one_match_are_ambiguous(desk, provider):  # noqa: F811
    _results(provider, lambda results: [*results, *copy.deepcopy(results)])
    _each_has_its_own(_check(desk, *FOUR), FOUR)
    twin = {"event_id": "another"}
    for change in (lambda results: [*results, {**results[1], "events": [{**results[1]["events"][0], **twin}]}],      # in two results
                   lambda results: results[1]["events"].append({**results[1]["events"][0], **twin})):               # in one
        _results(provider, change)
        assert _refused(_check(desk, *FOUR)) == {CITY["key"]: "Ambiguous: the bookmaker lists this match 2 times, so none is chosen."}
    assert "/resolve" in provider.paths() and provider.paths().count("/resolve") == 1


@pytest.mark.parametrize("twin", [{"kickoff": "2030-01-05T20:05:00Z"}, {"bookable": False}, {"home": "Arsenal FC"},
                                  {"league": "England. FA Cup", "event_id": "b"}])
def test_two_versions_of_one_match_are_ambiguous_whatever_tells_them_apart(desk, provider, twin):  # noqa: F811
    _results(provider, lambda results: results[0]["events"].append({**results[0]["events"][0], **twin}))
    assert "Ambiguous: the bookmaker lists this match 2 times" in _refused(_check(desk, EPL))[EPL["key"]]


def test_two_picks_that_are_one_match_at_the_bookmaker_are_both_named(desk, provider):  # noqa: F811
    again = _football(9, "Arsenal FC vs Everton FC", side="btts")
    _results(provider, lambda results: [{**r, "events": results[0]["events"]} for r in results])
    with pytest.raises(C.ApiError) as e:
        _check(desk, EPL, again)
    assert "Two of your picks are one match at the bookmaker: Arsenal vs Everton and Arsenal FC vs Everton FC" in str(e.value)
    assert "No code was requested" in str(e.value) and "Remove one" in e.value.next_step and "/resolve" not in provider.paths()


def test_a_provider_that_is_not_sure_is_quoted_and_refused(desk, provider):  # noqa: F811
    for said, shown in (("fuzzy", "fuzzy"), (None, "nothing"), ("we think so", "a text"), ({"a": 1}, "an object"), (0.9, "0.9")):
        _event(provider, confidence=said)
        done = _check(desk, EPL)
        assert _refused(done) == {EPL["key"]: W.LOOSE} and _facts(done) == f"confidence: {shown} instead of exact"


# ---------------------------------------------------------------- another match
@pytest.mark.parametrize(("row", "home", "away"), [
    (UNITED, "Manchester City", "Liverpool"), (CITY, "Manchester United", "Chelsea"), (CITY, "Manchester", "Chelsea"),
    (MILAN, "Inter Milan", "Juventus"), (EPL, "Arsenal", "Aston Villa"), (EPL, "Arsenal", ""),
    (NBA, "Boston Celtics", "Brooklyn Nets"),
    (_row("nba:3:pick", "NBA", "Denver Nuggets @ Los Angeles Lakers", "Lakers", "home", competition="NBA"), "Los Angeles Clippers",
     "Denver Nuggets"),
    (_row("ncaab:4:pick", "NCAAB", "Duke Blue Devils @ Kansas Jayhawks", "Kansas", "home", competition="NCAAB"), "Kansas State", "Duke")])
def test_wrong_team_names_are_refused_even_if_the_provider_calls_them_exact(desk, provider, row, home, away):  # noqa: F811
    _event(provider, home=home, away=away)
    done = _check(desk, row)
    assert _refused(done)[row["key"]].startswith(W.LOOSE)
    assert not home or not away or f"It has {home} vs {away} at that time." in done.problems[0].message
    assert "/resolve" not in provider.paths()


@pytest.mark.parametrize("change", [
    {"league": "England. Premier League. Women"}, {"home": "Arsenal U21"}, {"away": "Everton (W)"}, {"away": "Everton Women"},
    {"league": "FIFA. Cyber League"}, {"league": "Short Football 4x4. Premier League"}, {"league": "Mini-Football"}])
def test_another_side_or_another_kind_of_game_under_the_same_names_is_another_match(desk, provider, change):  # noqa: F811
    _event(provider, **change)
    e = {"home": "Arsenal", "away": "Everton", "league": "The League", **change}
    assert _refused(_check(desk, EPL)) == {EPL["key"]: W.OTHER_SIDE.format(f"{e['home']} vs {e['away']}, {e['league']}")}
    _results(provider, lambda results: results[0]["events"].append({**results[0]["events"][0], "event_id": "other", **change}))
    assert _check(desk, EPL).review                                       # the real one beside it is found


def test_a_wrong_event_beside_the_right_ones_reaches_no_pick(desk, provider):  # noqa: F811
    """The event of one pick is replaced: that pick is refused, and no other pick lends or gets anything."""
    def change(results):
        for r in results:
            if "Liverpool" in r["query"]:
                r["events"][0].update(home="Manchester City", away="Liverpool", event_id="wrong")
    _results(provider, change)
    assert set(_refused(_check(desk, *FOUR))) == {UNITED["key"]}


def test_home_and_away_stay_apart_where_one_name_is_a_part_of_the_other(desk, provider):  # noqa: F811
    row = _football(9, "Alpha Rovers vs Alpha")                          # no clubs of the app, so nothing else is known about them
    assert _check(desk, row).review
    _event(provider, home="Alpha", away="Alpha Rovers")
    assert _refused(_check(desk, row)) == {row["key"]: W.OTHER_ORDER}


@pytest.mark.parametrize("league", ["England. FA Cup", "England. Championship", "Club Friendlies", "Wales. Premier League",
                                    "Spain. LaLiga"])
def test_the_same_teams_in_another_competition_are_refused(desk, provider, league):  # noqa: F811
    _event(provider, league=league)
    assert _refused(_check(desk, EPL))[EPL["key"]] == (
        f"The bookmaker has these teams in another competition ({league}), so it may be another match. Refused.")


@pytest.mark.parametrize("league", ["England. Premier League", "Premier League", "English Premier League. Round 20", "EPL", "The League",
                                    "", None])
def test_other_names_of_the_competition_and_none_are_accepted(desk, provider, league):  # noqa: F811
    _event(provider, league=league)
    assert _check(desk, EPL).review


@pytest.mark.parametrize(("kickoff", "says"), [
    ("2030-01-05T19:30:00Z", None), ("2030-01-05T20:30:00Z", None), ("2030-01-05T22:30:00+02:00", None),
    ("2030-01-05T20:31:00Z", "Sat Jan 5 20:31, Ghana time"), ("2030-01-05T19:29:00Z", "Sat Jan 5 19:29, Ghana time"),
    ("2030-01-06T20:00:00Z", "Sun Jan 6 20:00, Ghana time"), ("2030-01-05T20:00:00+02:00", "Sat Jan 5 18:00, Ghana time"),
    ("2030-01-05T20:00:00", "without a kick-off the app can read"), (None, "without a kick-off the app can read"),
    (1893873600, "without a kick-off the app can read")])
def test_another_kick_off_is_another_match(desk, provider, kickoff, says):  # noqa: F811
    _event(provider, kickoff=kickoff)
    done = _check(desk, EPL)
    assert done.review if says is None else says in _refused(done)[EPL["key"]] and "another time" in done.problems[0].message


# Times that can be read and that no match has. Some systems write the start of the year 1 for a time they don't know. In Ghana time, which
# was behind UTC then, that falls before the first year that can be written: the sentence with it ended the check with a program error.
NEVER = ("0001-01-01T00:00:00Z", "0001-01-01T00:00:00+00:00", "0001-01-01T00:00:51Z", "0001-01-01T00:00:52Z", "0001-01-01T00:00:00-05:00",
         "0001-01-01T00:00:00+02:00", "0000-01-01T00:00:00Z", "1700-01-01T00:00:00.123456789Z", "1970-01-01T00:00:00Z",
         "1999-12-31T23:59:59Z", "2100-01-01T00:00:00Z", "9999-12-31T23:59:59Z", "9999-12-31T23:59:59-12:00")
INVALID = (None, "", " ", "0", "soon", "0000-00-00T00:00:00Z", "2030-02-30T20:00:00Z", "2030-01-05", 0, -1, True, [], {})


@pytest.mark.parametrize("sent", [{}, *({"kickoff": x} for x in (*INVALID, *NEVER))], ids=str)
def test_a_kick_off_that_is_missing_invalid_or_of_no_match_is_refused_in_words(desk, provider, sent):  # noqa: F811
    def change(results):
        for r in results:
            del r["events"][0]["kickoff"]
            r["events"][0].update(sent)
    _results(provider, change)
    says = "The provider has this match without a kick-off the app can read, so it may be at another time. Refused."
    assert _refused(_check(desk, EPL, NBA)) == {EPL["key"]: says, NBA["key"]: says}
    assert "/resolve" not in provider.paths() and "/book" not in provider.paths()


def test_a_match_without_a_usable_time_changes_nothing_for_the_one_beside_it(desk, provider):  # noqa: F811
    for never in NEVER:
        def beside(never=never, **right) -> W.Preparation:
            def change(results):
                [event] = results[0]["events"]
                results[0]["events"] = [{**event, "event_id": "x", "kickoff": never}, {**event, **right}]
            _results(provider, change)
            return _check(desk, EPL)
        assert beside().review.lines[0].event_id == "ev-Arsenal"
        assert "at another time (Sun Jan 6 20:00, Ghana time)" in _refused(beside(kickoff="2030-01-06T20:00:00Z"))[EPL["key"]]


# ---------------------------------------------------------------- the provider's plan
OTHER_MATCH, OTHER_MARKET = "to another fixture, or not exactly. Refused.", "to another market, line or selection. Refused."


def _plan(provider, change) -> None:  # noqa: F811
    normal = provider.resolve

    def answer(body):
        data = normal(body)
        change(data)
        return Answer(200, data)
    provider.answers["/resolve"] = answer


def test_the_order_of_the_answers_in_a_plan_means_nothing(desk, provider):  # noqa: F811
    _plan(provider, lambda data: data["picks"].reverse())
    _each_has_its_own(_check(desk, *FOUR), FOUR)


def test_answers_that_changed_places_are_refused(desk, provider):  # noqa: F811
    def change(data):
        a, b = data["picks"][:2]
        a["event"], b["event"] = b["event"], a["event"]
    _plan(provider, change)
    done = _check(desk, *FOUR)
    assert set(_refused(done)) == {EPL["key"], CITY["key"]} and all("another fixture" in x for x in _refused(done).values())
    city = {"onexbet_gh": "Manchester City", "sportybet_gh": "Man City"}[BOOK]      # in the spelling that is asked for first
    assert done.problems[1].facts == (f"event.id: ev-Arsenal instead of a text; event.home: Arsenal instead of {city}; "
                                      "event.away: Everton instead of Chelsea")      # a number of the stand-in with a space is no number


def test_a_plan_with_another_competition_or_kick_off_is_refused(desk, provider):  # noqa: F811
    def changed(**changes) -> W.Preparation:
        _plan(provider, lambda data: data["picks"][0]["event"].update(changes))
        return _check(desk, EPL)
    done = changed(league="England. FA Cup")
    assert OTHER_MATCH in _refused(done)[EPL["key"]] and _facts(done) == "event.league: England. FA Cup instead of The League"
    assert changed(kickoff="2030-01-05T20:30:00Z").review and changed(kickoff="...").review      # as the documentation's example has it
    for kickoff, shown in (("2030-01-05T20:31:00Z", "Sat Jan 5 20:31"), ("2030-01-06T20:00:00Z", "Sun Jan 6 20:00")):
        assert _refused(changed(kickoff=kickoff)) == {
            EPL["key"]: f"The provider has this match at another time now ({shown}, Ghana time). Refused."}


@pytest.mark.parametrize("kickoff", NEVER)
def test_a_plan_at_a_time_of_no_match_is_refused_in_words_and_nothing_is_paid(desk, provider, kickoff):  # noqa: F811
    review = _check(desk, EPL, NBA).review
    _plan(provider, lambda data: data["picks"][0]["event"].update(kickoff=kickoff))
    says = "The provider has this match at another time now. Refused."
    assert _refused(_check(desk, EPL, NBA)) == {EPL["key"]: says}
    with pytest.raises(W.ReviewOutdated) as e:                            # the owner has said yes, and the plan is looked at once more
        desk.generate(review, _yes(review), review.fingerprint)
    assert str(e.value) == f"No code was requested. Arsenal vs Everton: {says}"
    assert "/book" not in provider.paths() and desk.ledger.records() == []


def test_a_pick_without_an_answer_in_the_plan_is_named(desk, provider):  # noqa: F811
    _plan(provider, lambda data: data["picks"].pop(2))
    done = _check(desk, *FOUR)
    assert _refused(done) == {UNITED["key"]: "The provider sent no answer for this pick. Refused."}
    assert (done.details.stage, done.details.note) == ("Resolve", "3 of 4 picks passed")


def _without(part: str):
    """Drops a field: "event.home" of every pick."""
    *way, last = part.split(".")

    def change(data):
        for x in data["picks"]:
            for step in way:
                x = x[step]
            del x[last]
    return change


@pytest.mark.parametrize(("part", "says", "facts", "missing"), [
    ("status", "answer for this pick can't be read", "status: nothing instead of resolved", "picks[].status"),
    ("confidence", OTHER_MATCH, "confidence: nothing instead of exact", "picks[].confidence"),
    ("event", OTHER_MATCH, "event.id: nothing instead of ev-Arsenal; event.home: nothing instead of Arsenal; "
                           "event.away: nothing instead of Everton", "picks[].event"),
    ("event.id", OTHER_MATCH, "event.id: nothing instead of ev-Arsenal", "event.id"),
    ("event.home", OTHER_MATCH, "event.home: nothing instead of Arsenal", "event.home"),
    ("event.away", OTHER_MATCH, "event.away: nothing instead of Everton", "event.away"),
    ("market", OTHER_MARKET, "market.key: nothing instead of football:full:goals:total:any; market.line: nothing instead of 2.5",
     "picks[].market"),
    ("market.key", OTHER_MARKET, "market.key: nothing instead of football:full:goals:total:any", "market.key"),
    ("market.line", OTHER_MARKET, "market.line: nothing instead of 2.5", None),
    ("outcome", OTHER_MARKET, "outcome.canonical: nothing instead of over", "picks[].outcome"),
    ("outcome.canonical", OTHER_MARKET, "outcome.canonical: nothing instead of over", "outcome.canonical"),
    ("outcome.odds", "no usable odds for this pick. Refused.", "outcome.odds: nothing", "outcome.odds"),
    ("bookable", "can't take this pick", "", "picks[].bookable")])
def test_a_plan_with_a_missing_field_is_refused_and_the_field_is_named(desk, provider, part, says, facts, missing):  # noqa: F811
    _plan(provider, _without(part))
    done = _check(desk, EPL)
    assert says in _refused(done)[EPL["key"]] and _facts(done) == facts and done.details.missing == ((missing,) if missing else ())
    assert "/book" not in provider.paths()


@pytest.mark.parametrize("name", ["plan_id", "expires_at", "status", "bookmaker", "picks"])
def test_a_plan_without_one_of_its_own_fields_is_no_plan(desk, provider, name):  # noqa: F811
    def change(data):
        data[f"{name}_renamed"] = data.pop(name)
    _plan(provider, change)
    with pytest.raises(C.ApiError) as e:
        _check(desk, EPL)
    assert e.value.details.missing == (name,) and f"{name}_renamed" in e.value.details.others and "No code was requested" in str(e.value)
    assert e.value.details.stage in (C.RESOLVE, C.VALIDATION)


# ---------------------------------------------------------------- the end of a check
NO_PLAN = "Resolve failed: the answer of Manage Bet Codes has no usable plan for a code. No code was requested."


def _no_plan(desk, provider, change) -> str:  # noqa: F811
    """A plan with this change is refused as a whole, by the check and by the last look before a paid request. Returns what the details
    for support say about it."""
    review = _check(desk, EPL, NBA).review
    _plan(provider, change)
    with pytest.raises(C.ApiError) as e:
        _check(desk, EPL, NBA)
    assert str(e.value) == NO_PLAN and e.value.next_step
    with pytest.raises(W.ReviewOutdated) as late:                         # the owner has said yes, and the plan is looked at once more
        desk.generate(review, _yes(review), review.fingerprint)
    assert str(late.value) == NO_PLAN and late.value.details == e.value.details
    assert "/book" not in provider.paths() and desk.ledger.records() == []
    return e.value.details.note


@pytest.mark.parametrize("end", NEVER)
def test_an_end_in_a_year_that_no_check_can_have_is_no_end(desk, provider, end):  # noqa: F811
    """The start of the year 1 can't be written in Ghana time, so the page stopped with a program error, and the end of the year 9999 was
    taken as a good one."""
    note, _, year = _no_plan(desk, provider, lambda data: data.update(expires_at=end)).rpartition(" ")
    assert note == "plan_id: a text, expires_at: a time in the year" and not 2000 <= int(year) < 2100


@pytest.mark.parametrize("end", [*INVALID, "2030-01-05T13:10:00", "10000-01-01T00:00:00Z", 1893845400, {"at": "2030-01-05T12:10:00Z"}])
def test_an_end_that_is_missing_or_invalid_is_never_taken_for_another_time(desk, provider, end):  # noqa: F811
    """One without a time zone is read only if it fits (test_booking_plan_end.py). This one would be an hour too late."""
    note = _no_plan(desk, provider, lambda data: data.update(expires_at=end))
    written = f"a text like {re.sub('[0-9]', '0', end)}" if isinstance(end, str) and re.search("[0-9]", end) else C.kind(end)
    assert note == f"plan_id: a text, expires_at: {written}{', in UTC +70 minutes from now' if end == '2030-01-05T13:10:00' else ''}"


@pytest.mark.parametrize(("end", "utc"), [
    ("2000-01-01T00:00:00Z", "2000-01-01T00:00:00Z"), ("2099-12-31T23:59:59Z", "2099-12-31T23:59:59Z"),
    ("2030-01-05T14:10:00+02:00", "2030-01-05T12:10:00Z"), ("2030-01-05T07:10:00-05:00", "2030-01-05T12:10:00Z")])
def test_every_other_end_stays_the_moment_that_it_is(desk, provider, end, utc):  # noqa: F811
    _plan(provider, lambda data: data.update(expires_at=end))
    assert _check(desk, EPL, NBA).review.expires_at == pd.Timestamp(utc)


def test_an_end_that_is_over_makes_no_code(desk, provider):  # noqa: F811
    _plan(provider, lambda data: data.update(expires_at="2000-01-01T00:00:00Z"))
    review = _check(desk, EPL, NBA).review
    with pytest.raises(W.ReviewOutdated, match="more than 10 minutes old"):
        desk.generate(review, _yes(review), review.fingerprint)
    assert "/book" not in provider.paths() and desk.ledger.records() == []


# ---------------------------------------------------------------- odds that nobody can work with
NO_ODDS = "The bookmaker shows no usable odds for this pick. Refused."
FIVE = [_football(100 + i, f"Home {i} vs Away {i}") for i in range(1, 6)]


def _priced(provider, *odds) -> None:  # noqa: F811
    """Every plan has these odds, in the order of the picks."""
    _plan(provider, lambda data: [x["outcome"].update(odds=o) for x, o in zip(data["picks"], odds, strict=True)])


@pytest.mark.parametrize("odds", ["1000000.01", 1000001, "1E+26", 10 ** 30, 1e300, "1E+999999", "1E+9999999"])
def test_odds_far_beyond_any_real_price_are_none(desk, provider, odds):  # noqa: F811
    """They passed as a price, and the page stopped with a program error when it multiplied them: the result has more digits than the
    calculation holds."""
    review = _check(desk, EPL, NBA).review
    _priced(provider, "1.90", odds)
    done = _check(desk, EPL, NBA)
    assert _refused(done) == {NBA["key"]: NO_ODDS} and _facts(done) == f"outcome.odds: {C.word(odds)}"
    with pytest.raises(W.ReviewOutdated) as e:
        desk.generate(review, _yes(review), review.fingerprint)
    assert str(e.value).endswith(f": {NO_ODDS}") and "/book" not in provider.paths() and desk.ledger.records() == []


@pytest.mark.parametrize("odds", [None, "", "x", "1,90", "NaN", "sNaN", "Infinity", "-Infinity", float("inf"), float("nan"), True, [], {},
                                  0, 1, "1.00", "-1.90", -10 ** 30])
def test_odds_that_are_missing_or_invalid_are_none_either(desk, provider, odds):  # noqa: F811
    _priced(provider, odds, "1.90")
    assert _refused(_check(desk, EPL, NBA)) == {EPL["key"]: NO_ODDS} and "/book" not in provider.paths()


def test_high_odds_are_a_price_and_are_multiplied_as_before(desk, provider):  # noqa: F811
    for odds, combined in ((("1000000", "1.01"), "1010000.00"), ((1000000, 1000000), "1000000000000.00"), ((51, "1.0001"), "51.00"),
                           ((1.45, "1.90"), "2.75")):
        _priced(provider, *odds)
        assert str(_check(desk, EPL, NBA).review.combined_odds) == combined


def test_odds_that_are_too_large_together_are_refused_in_words(desk, provider):  # noqa: F811
    """Each of them is a price, but their product can't be worked out to the cent."""
    _priced(provider, *["1000000"] * 4, "99.99")
    assert str(_check(desk, *FIVE).review.combined_odds) == "99990000000000000000000000.00"      # as many digits as it holds
    twenty = [_football(200 + i, f"Home {i} vs Away {i}") for i in range(20)]
    for rows, odds in ((FIVE, [*["1000000"] * 4, "100"]), (FIVE, ["1000000"] * 5), (twenty, ["20.0"] * 20)):
        _priced(provider, *odds)
        with pytest.raises(C.ApiError) as e:
            _check(desk, *rows)
        assert str(e.value) == "The combined odds of these picks are too large to be worked out. No code was requested."
        assert "Remove" in e.value.next_step and e.value.details.stage == C.VALIDATION
    assert "/book" not in provider.paths()


# ---------------------------------------------------------------- texts with half of a character
HALF = "\ud83c"                                                           # of an emoji that was cut in two
NOT_READ = "The provider's answer for this pick can't be read, so it is refused."
WHOLE = "Premier League \U0001f1ec\U0001f1ed Łódź Bodø 東京 \ud7ff\ue000"      # the last two stand right beside the halves


@pytest.mark.parametrize("half", [HALF, chr(0xD800), chr(0xDFFF)], ids=ascii)      # the first and the last there is
@pytest.mark.parametrize("part", ["event.home", "event.away", "event.league", "market.display"])
def test_a_text_that_can_not_be_written_refuses_its_pick(desk, provider, part, half):  # noqa: F811
    """It passed, because the names are compared by their letters, and the page stopped with a program error when it showed the review."""
    review, (where, name) = _check(desk, EPL, NBA).review, part.split(".")
    _plan(provider, lambda data: data["picks"][0][where].update({name: f"{data['picks'][0][where][name]} {half}"}))
    done = _check(desk, EPL, NBA)
    assert _refused(done) == {EPL["key"]: NOT_READ} and _facts(done) == f"{part}: a text with a broken character"
    with pytest.raises(W.ReviewOutdated) as e:
        desk.generate(review, _yes(review), review.fingerprint)
    assert str(e.value) == f"No code was requested. Arsenal vs Everton: {NOT_READ}"
    assert "/book" not in provider.paths() and desk.ledger.records() == []


@pytest.mark.parametrize("plan", [HALF, f"plan_1{HALF}", "\udde9plan_1", f"\udde9{HALF}"], ids=ascii)
def test_the_number_of_a_plan_that_can_not_be_written_is_no_plan(desk, provider, plan):  # noqa: F811
    note = _no_plan(desk, provider, lambda data: data.update(plan_id=plan))
    assert note == "plan_id: a text with a broken character, expires_at: a time"


def test_a_broken_competition_in_the_search_counts_only_if_it_would_be_shown(desk, provider):  # noqa: F811
    _event(provider, league=f"Premier League {HALF}")
    done = _check(desk, EPL)                                              # the plan repeats it
    assert _refused(done) == {EPL["key"]: NOT_READ} and _facts(done) == "event.league: a text with a broken character"
    _plan(provider, lambda data: data["picks"][0]["event"].pop("league"))
    assert _refused(_check(desk, EPL)) == {EPL["key"]: NOT_READ}          # the plan has none, so that of the search would be shown
    _plan(provider, lambda data: data["picks"][0]["event"].update(league="Premier League"))
    assert [x.league for x in _check(desk, EPL).review.lines] == ["Premier League"]


def test_half_of_a_character_where_the_app_reads_nothing_changes_nothing(desk, provider):  # noqa: F811
    def change(data):
        data["bookmaker"]["name"] = data["summary"][HALF] = data["picks"][0]["requested"] = data["picks"][1]["next_action"] = HALF
    _event(provider, score=HALF)
    _plan(provider, change)
    _each_has_its_own(_check(desk, EPL, NBA), (EPL, NBA))


def test_whole_characters_of_any_language_are_shown_as_they_are(desk, provider):  # noqa: F811
    _plan(provider, lambda data: (data["picks"][0]["event"].update(league=WHOLE), data["picks"][0]["market"].update(display=WHOLE)))
    [line] = _check(desk, EPL).review.lines
    assert line.league == line.market == WHOLE


# ---------------------------------------------------------------- whatever passes can be shown
ODD = (None, True, 0, -1, 10 ** 30, 1e300, "", "x", "NaN", "1E+9999999", HALF, f"Arsenal {HALF}", "0001-01-01T00:00:00Z",
       "9999-12-31T23:59:59-12:00", [], {}, {"a": HALF})


def _as_on_the_page(review: W.Review) -> None:
    """Writes all that the page shows of a review. What can't be written is a program error there."""
    texts = [f"{x.market} {x.outcome} {x.line} {x.home} {x.away} {x.league} {x.odds} {kickoff_gh(x.kickoff)}" for x in review.lines]
    texts.append(f"{review.combined_odds} {review.expires_at.tz_convert('Africa/Accra'):%H:%M:%S}")
    assert "\n".join(texts).encode("utf-8")


@pytest.mark.parametrize("odd", ODD, ids=ascii)
def test_an_odd_value_in_any_field_is_refused_or_can_be_shown(desk, provider, odd):  # noqa: F811
    """One field of the three answers of a check after the other holds it."""
    _check(desk, EPL)
    asked = {path: body for _, path, body, _ in provider.calls}
    for path, normal in (("/bookmakers", provider.bookmakers), ("/events/search", provider.search), ("/resolve", provider.resolve)):
        for i in range(len(_spots(normal(asked[path])))):
            def answer(body, normal=normal, i=i):
                where, k = _spots(data := normal(body))[i]
                where[k] = copy.deepcopy(odd)
                return Answer(200, data)
            provider.answers = {path: answer}
            try:
                done = _check(desk, EPL)
            except C.ApiError as e:
                assert "No code was requested" in str(e)
            else:
                assert (done.review is None) == bool(done.problems)
                if done.review:
                    _as_on_the_page(done.review)
    assert "/book" not in provider.paths()


# ---------------------------------------------------------------- Draw or Away, and every other market
CATALOGUE = {                                                             # key: its outcomes, of the 906 entries those the app uses
    "football:full:goals:result_3way:any": {"home", "draw", "away"}, "football:full:goals:double_chance:any": {"12", "1X", "2X"},
    "football:full:goals:total:any": {"over", "under"}, "football:full:goals:btts:any": {"yes", "no"},
    "football:h1:goals:total:any": {"over", "under"}, "basketball:full_incl_ot:points:result_2way:any": {"home", "away"},
    "basketball:full_incl_ot:points:total:any": {"over", "under"}}
DOUBLE = {"dc1x": "1X", "dc12": "12", "dcx2": "2X"}


def test_every_market_and_selection_of_the_app_is_in_the_providers_catalogue():
    college = {("NCAAB", side): W._market("NCAAB", side) for side in ("over141.5", "under141.5")}
    for (sport, side), (key, outcome, line) in {**W.MARKETS, **college}.items():
        if side in B.NAMES:                                               # see test_booking_more_markets
            continue
        assert outcome in CATALOGUE[key], (sport, side)
        assert (line is not None) == (":total:" in key), (sport, side)


def test_all_other_markets_are_as_before():
    assert {k: v for k, v in W.MARKETS.items() if k != ("Soccer", "dcx2") and k[1] not in B.NAMES} == {
        **{("Soccer", x): ("football:full:goals:result_3way:any", x, None) for x in ("home", "draw", "away")},
        ("Soccer", "dc1x"): ("football:full:goals:double_chance:any", "1X", None),
        ("Soccer", "dc12"): ("football:full:goals:double_chance:any", "12", None),
        **{("Soccer", f"{x[0]}{n}5"): ("football:full:goals:total:any", x, f"{n}.5")
           for x, n in (("over", 0), ("over", 1), ("over", 2), ("under", 3), ("under", 4), ("under", 5))},
        ("Soccer", "btts"): ("football:full:goals:btts:any", "yes", None),
        ("Soccer", "h1o05"): ("football:h1:goals:total:any", "over", "0.5"),
        **{(sport, x): ("basketball:full_incl_ot:points:result_2way:any", x, None) for sport in ("NBA", "NCAAB") for x in ("home", "away")}}


@pytest.mark.parametrize(("side", "outcome"), DOUBLE.items())
def test_double_chance_is_sent_and_checked_in_the_providers_words(desk, provider, side, outcome):  # noqa: F811
    key = "football:full:goals:double_chance:any"
    assert W.MARKETS[("Soccer", side)] == (key, outcome, None)
    for (home, away), result in (((1, 0), "1"), ((0, 0), "X"), ((0, 1), "2")):      # it wins with the results that its name holds
        assert goals._extra_hits(home, away)[side] == (result in outcome)
    row = _football(2, "Arsenal vs Everton", side=side)
    [line] = _check(desk, row).review.lines
    [sent] = provider.sent("/resolve")[0]["picks"]
    assert (sent["key"], sent["outcome"], "line" in sent, line.outcome) == (key, outcome, False, outcome)
    for other in {"12", "1X", "2X", "X2", "x2", "2x"} - {outcome}:                  # nothing else passes for it
        _plan(provider, lambda data, other=other: data["picks"][0]["outcome"].update(canonical=other))
        done = _check(desk, row)
        assert OTHER_MARKET in _refused(done)[row["key"]] and _facts(done) == f"outcome.canonical: {other} instead of {outcome}"
        provider.answers.clear()


# ---------------------------------------------------------------- a check is no booking, and nothing broken gets through
def test_a_search_that_finds_everything_still_needs_the_plan_and_the_owners_yes(desk, provider):  # noqa: F811
    _plan(provider, lambda data: data["picks"][0].update(bookable=False))
    assert set(_refused(_check(desk, *FOUR))) == {EPL["key"]}             # found, and yet not approved
    provider.answers.clear()
    review = _check(desk, *FOUR).review
    assert review and "/book" not in provider.paths() and desk.ledger.records() == []
    with pytest.raises(W.ConfirmationRequired):
        desk.generate(review, None, review.fingerprint)
    assert "/book" not in provider.paths()
    assert desk.generate(review, _yes(review), review.fingerprint).code == "TEST5" and provider.paths().count("/book") == 1


JUNK = (None, 0, 7, -1.5, True, False, "", "x", "exact", "resolved", "home", "2X", "Arsenal", "2030-01-05T20:00:00Z", [], {}, [1], {"a": 1},
        "<script>raw https://evil.example/", "é" * 300, 10 ** 30, NEVER[0])


def _spots(x) -> list:
    """Every place in an answer, as (the object or list, the name or number in it)."""
    inside = list(x.items()) if isinstance(x, dict) else list(enumerate(x)) if isinstance(x, list) else []
    return [(x, k) for k, _ in inside] + [spot for _, y in inside for spot in _spots(y)]


@pytest.mark.parametrize("seed", range(4))
def test_whatever_is_broken_nothing_wrong_passes_and_nothing_crashes(desk, provider, seed):  # noqa: F811
    """Answers with random damage: a value replaced, a field renamed or gone, lists mixed up. Either all picks pass, each with its own
    match, or the check says no. The seeds make every run the same."""
    chance = random.Random(seed)

    def damaged(answer, times):
        for _ in range(times):
            where, k = chance.choice(_spots(answer))
            how = chance.randrange(4)
            if how == 0:
                where[k] = chance.choice(JUNK)
            elif how == 1:
                (where.pop(k) if isinstance(where, dict) else where.reverse())
            elif how == 2 and isinstance(where, dict):
                where[f"{k}_new"] = where.pop(k)
            else:
                where[k] = copy.deepcopy(chance.choice(_spots(answer))[0])
        return Answer(200, answer)
    passed = refused = 0
    for _ in range(120):
        search, plan = chance.choice([(1, 0), (0, 1), (2, 0), (0, 2), (2, 2)])
        provider.answers = {"/events/search": lambda body, n=search: damaged(provider.search(body), n),
                            "/resolve": lambda body, n=plan: damaged(provider.resolve(body), n)}
        rows = chance.sample([*FOUR, NBA], chance.randint(1, 5))
        try:
            done = _check(desk, *rows)
        except C.ApiError as e:
            assert "No code was requested" in str(e)
            text, refused = f"{e} {e.next_step} {e.details.rows()}", refused + 1
        else:
            if done.review:
                passed += 1
                assert [x.leg.key for x in done.review.lines] == [r["key"] for r in rows]
                assert all((x.home, x.away) in x.leg.names and abs(x.kickoff - T) <= W.KICKOFF_TOLERANCE for x in done.review.lines)
                continue
            text, refused = f"{_refused(done)} {[p.facts for p in done.problems]} {done.details.rows()}", refused + 1
            assert {p.key for p in done.problems} <= {r["key"] for r in rows}
        assert not any(x in text for x in (KEY, "<", "://", "é" * 61))
    assert passed > 5 and refused > 40 and "/book" not in provider.paths()
