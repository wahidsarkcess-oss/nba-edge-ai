"""SportyBet Ghana beside 1xBet Ghana (nba_edge/booking/workflow.py, app_pages/booking_codes.py).

The provider lists it as ``sportybet_gh``, for search, resolve and book. Its documentation (read 2026-12-25) shows two differences: the
matches of SportyBet's list name their competition without its country ("Premier League"), and its list of competitions covers 7 days,
while the app's picks go up to a month ahead. Everything else is the same for both bookmakers, so the tests of the picks, the search, the
plan, the confirmation and the code run here once more with SportyBet Ghana (``TestEveryRule``).

Nobody has seen a real answer for SportyBet Ghana yet, nor whether its codes load in the Ghana app. The provider and GitHub are the
stand-ins of test_booking_codes: no test uses the network, a key or a credit.
"""

from __future__ import annotations

import copy
import itertools
from datetime import timedelta

import pandas as pd
import pytest
import requests

from nba_edge import sportybet_names as N
from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import matching as X
from nba_edge.booking import workflow as W
from tests import test_booking_codes as codes
from tests import test_booking_search_results as results
from tests.test_booking_browser import BOOKING, BUILDER, SLIPS, _app, _go
from tests.test_booking_codes import (BOOK, EPL, NBA, NOW, SPORTY, T, Answer, _pool, _yes, desk, new_desk, new_ledger,  # noqa: F401
                                      provider)
from tests.test_booking_long_lists import CARDIFF, THREE, Index, _others, _with
from tests.test_booking_matching import TEAMS
from tests.test_booking_page import EPL as SOON_EPL
from tests.test_booking_page import NBA as SOON_NBA
from tests.test_booking_page import PASSWORD, _button, _open, _started_anew, _text, _tick, fixtures  # noqa: F401
from tests.test_booking_search_results import CHELSEA, DOCUMENTED_PLAN, DOCUMENTED_SEARCH, FOUR, UNITED, _football, _refused

BOTH = [SPORTY, BOOK]
LATER = NOW + timedelta(minutes=30)
TOO_FAR = " The provider's list for SportyBet Ghana may reach only 7 days ahead, and this match is later. Check it again closer to the day."


def _check(desk, *rows, bookmaker=SPORTY) -> W.Preparation:  # noqa: F811 - the imported fixture's name
    return desk.prepare([r["key"] for r in rows], _pool(*rows), bookmaker)


def _review(desk, *rows, bookmaker=SPORTY) -> W.Review:  # noqa: F811
    done = _check(desk, *(rows or (EPL, NBA)), bookmaker=bookmaker)
    assert done.problems == () and done.review.bookmaker == bookmaker
    return done.review


def _asked(provider) -> list[str]:  # noqa: F811
    return [q["q"] for body in provider.sent("/events/search") for q in body["queries"]]


def _bookmakers(provider) -> set[str]:  # noqa: F811
    """The bookmakers that were named in any request."""
    return {body["bookmaker"] for _, path, body, _ in provider.calls if path in ("/events/search", "/resolve", "/book")}


# ---------------------------------------------------------------- the provider's documented answers, which are SportyBet's
def test_from_the_documented_answers_to_a_code(desk, provider):  # noqa: F811
    plan = {**copy.deepcopy(DOCUMENTED_PLAN), "bookmaker": {"key": SPORTY, "name": "SportyBet Ghana"}}
    provider.answers = {"/events/search": Answer(200, DOCUMENTED_SEARCH), "/resolve": Answer(200, plan),
                        "/book": lambda body: Answer(201, provider.book(body, code="7B9A2F", total_odds="1.90", picks=[{}]))}
    review = _review(desk, CHELSEA)
    [line] = review.lines
    assert (line.event_id, line.home, line.away, line.league, str(line.odds)) == (
        "sr:match:123", "Arsenal", "Chelsea", "Premier League", "1.90")
    assert "/book" not in provider.paths()                                # a check asks for no code
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.bookmaker, done.code, done.verified) == (L.CREATED, SPORTY, "7B9A2F", True)
    assert (done.credits, done.warnings) == (2, ())
    assert _bookmakers(provider) == {SPORTY} and provider.paths().count("/book") == 1
    [pick] = provider.sent("/resolve")[0]["picks"]
    assert pick == {"event_id": "sr:match:123", "home_team": "Arsenal", "away_team": "Chelsea", "league": "Premier League",
                    "kickoff": "2030-01-05T20:00:00Z", "key": "football:full:goals:total:any", "outcome": "over", "line": "2.5"}
    assert new_ledger().records() == [done]


def test_both_are_offered_and_no_other_one(desk, provider):  # noqa: F811
    assert W.BOOKMAKERS == {SPORTY: "SportyBet Ghana", BOOK: "1xBet Ghana"} and list(W.BOOKMAKERS) == BOTH      # the owner's own one first
    for other in ("sportybet", "sportybet_ke", "sporty", "onexbet", "SportyBet Ghana", "", None):
        with pytest.raises(C.ApiError, match="not offered"):
            _check(desk, EPL, bookmaker=other)
    assert provider.calls == []


@pytest.mark.parametrize("bookmaker", BOTH)
def test_every_request_names_the_chosen_bookmaker(desk, provider, bookmaker):  # noqa: F811
    review = _review(desk, bookmaker=bookmaker)
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.bookmaker, done.warnings) == (L.CREATED, bookmaker, ()) and _bookmakers(provider) == {bookmaker}


# ---------------------------------------------------------------- the names of the teams
@pytest.mark.parametrize(("bookmaker", "first", "second"), [
    (SPORTY, "Man Utd vs Liverpool", "Manchester United vs Liverpool"), (BOOK, "Manchester United vs Liverpool", "Man Utd vs Liverpool")])
def test_sportybet_is_asked_in_its_own_spelling_first(desk, provider, bookmaker, first, second):  # noqa: F811
    """The other one costs a lookup more, and only a match that was not found is asked for again. For 1xBet the order stays as it was."""
    def home() -> str:
        return next(x for x in _review(desk, *FOUR, bookmaker=bookmaker).lines if x.leg.key == UNITED["key"]).home
    normal = provider.search
    assert home() == first.split(" vs ")[0] and len(_asked(provider)) == 4 and first in _asked(provider)
    provider.calls.clear()
    provider.answers["/events/search"] = lambda body: Answer(200, {"results": [
        {**r, "events": [] if q["q"] == first else r["events"]} for q, r in zip(body["queries"], normal(body)["results"], strict=True)]})
    assert home() == second.split(" vs ")[0] and _asked(provider)[4:] == [second]


def test_a_long_list_is_read_to_its_end_before_the_other_spelling_is_tried(desk, provider):  # noqa: F811
    """A search for "Cardiff vs Millwall" can bring many matches here as well (test_booking_long_lists)."""
    names = ["Blackburn Rovers vs Birmingham City", "Cardiff vs Millwall", "Charlton Athletic vs Southampton"]
    index = Index(provider, 120, 75)
    assert [x.home for x in _review(desk, *THREE).lines] == ["Blackburn Rovers", "Cardiff", "Charlton Athletic"]
    assert index.asked == [(start, names) for start in (0, 50, 100)]                # each page once, always the same questions
    index = Index(provider)
    index.lists["Cardiff vs Millwall"] = _others(60)                                # it is not in the whole list
    assert [x.home for x in _review(desk, *THREE).lines] == ["Blackburn Rovers", "Cardiff City", "Charlton Athletic"]
    assert index.asked == [(0, names), (50, ["Cardiff vs Millwall"]), (0, ["Cardiff City vs Millwall"])]
    index = Index(provider)
    index.lists["Cardiff vs Millwall"] = _with(_others(200), (0, index.right({"q": "Cardiff vs Millwall"})))
    assert _refused(_check(desk, *THREE)) == {CARDIFF["key"]: W.TOO_MANY}           # 201 are too many: another one could come later


def test_either_spelling_in_an_answer_is_recognised(desk, provider):  # noqa: F811
    normal = provider.event
    for home in ("Man Utd", "Manchester United", "Manchester Utd", "Manchester United FC"):
        provider.event = lambda q, home=home, **k: normal(q, **{"home": home, **k})
        assert _review(desk, UNITED).lines[0].home == home
    for home in ("Man City", "Manchester City", "United", "Man Utd U21", "Man Utd (W)", "Man Utd SRL"):
        provider.event = lambda q, home=home, **k: normal(q, **{"home": home, **k})
        assert _refused(_check(desk, UNITED))


# ---------------------------------------------------------------- competitions without their country
BARE = {league: shown.partition(" - ")[2] or shown for league, shown in N.COMPETITIONS.items()}


def _league(provider, name) -> None:  # noqa: F811
    normal = type(provider).event
    provider.event = lambda q, **k: normal(provider, q, **{"league": name, **k})


def test_every_competition_of_the_app_passes_without_its_country(desk, provider):  # noqa: F811
    assert BARE["epl"] == BARE["ghana"] == "Premier League" and len(BARE) > 40
    for league, name in BARE.items():
        (home, *_), (away, *_) = (TEAMS.get(league) or [("Alpha Rovers",), ("Beta Town",)])[:2]
        _league(provider, name)
        [line] = _review(desk, _football(1, f"{home} vs {away}", league=league, competition=name)).lines
        assert line.league == name


@pytest.mark.parametrize("theirs", [
    "FA Cup", "EFL Cup", "Championship", "Club Friendly Games", "UEFA Champions League", "Serie A", "LaLiga", "Premiership",
    "Women's Super League", "U21 Premier League", "Premier League SRL", "Simulated Reality League", "Virtual Premier League"])
def test_another_competition_is_told_by_its_name_alone(desk, provider, theirs):  # noqa: F811
    """The same two teams at the same time, in something else."""
    _league(provider, theirs)
    assert _refused(_check(desk, EPL)) and "/resolve" not in provider.paths()


def test_the_other_league_of_the_same_name_has_no_two_teams_that_could_pass_for_ours():
    """Without the country, the Premier Leagues of England, Ghana and Russia have one name, and so have others. What is left then are the
    two teams: no such pair of leagues has two that could be taken for two of ours."""
    pairs = [(ours, theirs) for ours, theirs in itertools.permutations(BARE, 2) if not X.another_competition(ours, BARE[theirs])]
    assert len(pairs) > 30 and {("epl", "ghana"), ("brasileirao", "serie_a")} <= set(pairs)
    for ours, theirs in pairs:
        alike = {(a, b) for a in TEAMS.get(ours, ()) for b in TEAMS.get(theirs, ()) if any(X.same_team(a, name, ours) for name in b)}
        assert min(len({a for a, _ in alike}), len({b for _, b in alike})) < 2, (ours, theirs, alike)


def test_two_matches_that_could_both_be_ours_are_refused(desk, provider):  # noqa: F811
    """One in the Premier League of each of two countries: nothing in the list tells them apart."""
    provider.answers["/events/search"] = lambda body: Answer(200, {"results": [
        {"query": q["q"], "has_more": False,
         "events": [provider.event(q, event_id=f"sr:match:{n}", league="Premier League") for n in (51, 52)]} for q in body["queries"]]})
    assert "lists this match 2 times" in _refused(_check(desk, EPL))[EPL["key"]] and "/resolve" not in provider.paths()


# ---------------------------------------------------------------- matches that are further ahead than the list
@pytest.mark.parametrize(("ahead", "bookmaker", "told"), [
    (timedelta(days=7), SPORTY, False), (timedelta(days=7, minutes=1), SPORTY, True), (timedelta(days=30), SPORTY, True),
    (timedelta(hours=8), SPORTY, False), (timedelta(days=30), BOOK, False)])
def test_a_match_that_is_not_listed_yet_says_so(desk, provider, ahead, bookmaker, told):  # noqa: F811
    row, normal = {**EPL, "t": pd.Timestamp(NOW + ahead)}, provider.search
    provider.answers["/events/search"] = lambda body: Answer(200, {"results": [{**r, "events": []} for r in normal(body)["results"]]})
    assert _refused(_check(desk, row, bookmaker=bookmaker)) == {row["key"]: W.NO_MATCH + (TOO_FAR if told else "")}
    # other matches with similar names, or no result at all: the right one is not in the list either
    provider.answers["/events/search"] = lambda body: Answer(200, {"results": [
        {**r, "events": [{**r["events"][0], "away": "Chelsea", "confidence": "fuzzy"}]} for r in normal(body)["results"]]})
    assert _refused(_check(desk, row, bookmaker=bookmaker)) == {row["key"]: W.LOOSE + (TOO_FAR if told else "")}
    provider.answers["/events/search"] = lambda body: Answer(200, {"results": [
        r for r in normal(body)["results"] if "Arsenal" not in r["query"]]})
    assert _refused(_check(desk, row, UNITED, bookmaker=bookmaker)) == {row["key"]: W.NO_RESULT + (TOO_FAR if told else "")}


def test_a_match_that_is_listed_passes_however_far_ahead_it_is(desk, provider):  # noqa: F811
    row, normal = {**EPL, "t": T + pd.Timedelta(days=25)}, provider.event
    provider.event = lambda q, **k: normal(q, **{"kickoff": row["t"].isoformat(), **k})
    assert _review(desk, row).lines[0].kickoff == row["t"]
    provider.event = lambda q, **k: normal(q, **{"kickoff": (row["t"] + pd.Timedelta(hours=2)).isoformat(), **k})      # it is in the list
    assert "another time" in (said := _refused(_check(desk, row))[row["key"]]) and "7 days" not in said


# ---------------------------------------------------------------- one bookmaker is not the other
@pytest.mark.parametrize(("mine", "theirs"), [(SPORTY, BOOK), (SPORTY, "sportybet"), (SPORTY, None), (BOOK, SPORTY)])
def test_a_plan_for_another_bookmaker_is_refused(desk, provider, mine, theirs):  # noqa: F811
    review, normal = _review(desk, bookmaker=mine), provider.resolve
    provider.answers["/resolve"] = lambda body: Answer(200, {**normal(body), "bookmaker": {"key": theirs, "name": W.BOOKMAKERS[mine]}})
    with pytest.raises(C.ApiError, match=f"not for {W.BOOKMAKERS[mine]}. No code was requested."):
        _check(desk, EPL, NBA, bookmaker=mine)
    with pytest.raises(W.ReviewOutdated, match=f"not for {W.BOOKMAKERS[mine]}. No code was requested."):
        desk.generate(review, _yes(review), review.fingerprint)
    assert "/book" not in provider.paths() and new_ledger().records() == []


def test_a_code_for_another_bookmaker_comes_with_a_warning(desk, provider):  # noqa: F811
    review = _review(desk)
    provider.answers["/book"] = lambda body: Answer(201, provider.book({"bookmaker": BOOK}))
    done = desk.generate(review, _yes(review), review.fingerprint)
    assert (done.status, done.bookmaker, done.code, done.warnings) == (L.CREATED, SPORTY, "TEST5", (W.NOTES["bookmaker"],))


def test_the_confirmation_of_one_is_none_for_the_other(desk, provider):  # noqa: F811
    one, other = (_review(desk, bookmaker=x) for x in BOTH)
    assert one.fingerprint != other.fingerprint and one.id != other.id
    for review, yes, picks in ((one, _yes(other), one.fingerprint), (one, _yes(one), other.fingerprint),
                               (other, _yes(one), other.fingerprint)):
        with pytest.raises((W.ConfirmationRequired, W.ReviewOutdated)):
            desk.generate(review, yes, picks)
    assert "/book" not in provider.paths() and new_ledger().records() == []


@pytest.mark.parametrize(("first", "second"), [BOTH, BOTH[::-1]])
def test_a_block_and_a_code_are_for_one_bookmaker_only(desk, provider, first, second):  # noqa: F811
    lost_one, good_one = _review(desk, bookmaker=first), _review(desk, bookmaker=second)
    provider.answers["/book"] = requests.ReadTimeout("x")
    lost = desk.generate(lost_one, _yes(lost_one), lost_one.fingerprint)
    provider.answers.clear()
    done = desk.generate(good_one, _yes(good_one), good_one.fingerprint)          # the same picks at the other one are another booking
    assert (lost.status, lost.bookmaker, done.status, done.bookmaker) == (L.UNKNOWN, first, L.CREATED, second)
    assert lost.idempotency_key != done.idempotency_key and lost.attempt == done.attempt == 1
    again = new_desk()                                                            # also after a restart
    for bookmaker, refused in ((first, L.UnresolvedRequest), (second, L.AlreadyRequested)):
        review = _review(again, bookmaker=bookmaker)
        with pytest.raises(refused):
            again.generate(review, _yes(review, after_attempt=1), review.fingerprint)
    assert provider.paths().count("/book") == 2 and len(new_ledger().records()) == 2


@pytest.mark.parametrize(("mine", "theirs"), [BOTH, BOTH[::-1]])
def test_a_look_up_takes_no_entry_of_the_other_bookmaker(desk, provider, mine, theirs):  # noqa: F811
    review = _review(desk, bookmaker=mine)
    provider.answers["/book"] = requests.ReadTimeout("x")
    lost = desk.generate(review, _yes(review), review.fingerprint)
    entry = {"operation_id": "op_7", "action": "book", "status": "succeeded", "destination_code": "7B9A2F", "credits": 2,
             "created_at": (lost.at + timedelta(seconds=2)).isoformat()}
    d = new_desk(now=LATER)
    provider.answers["/operations"] = Answer(200, {"items": [{**entry, "target": {"key": theirs, "name": W.BOOKMAKERS[theirs]}}]})
    found, said = d.look_up(lost)
    assert found.status == L.UNKNOWN and said.details.note == f"target.key: {theirs} instead of {mine}"
    provider.answers["/operations"] = Answer(200, {"items": [{**entry, "target": {"key": mine, "name": W.BOOKMAKERS[mine]}}]})
    found, _ = d.look_up(lost)
    assert (found.status, found.code, found.bookmaker) == (L.CREATED, "7B9A2F", mine)


# ---------------------------------------------------------------- the page
def _where(at):
    return at.segmented_control(key="bc_bookmaker")


def _choose(at, bookmaker):
    _where(at).set_value(bookmaker).run()
    assert not at.exception and _where(at).value == bookmaker
    return at


UNSEEN = "nobody has confirmed here yet that its codes load in the Ghana app. Test the first code there before you rely on it."
SEEN = {key: f"A first {name} code made here loaded in the Ghana app on December {day}, 2026. Still compare every pick and price before "
             "you use one." for key, name, day in ((SPORTY, "SportyBet Ghana", 27), (BOOK, "1xBet Ghana", 26))}


def test_the_page_starts_with_sportybet_and_says_what_is_known(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch, bookmaker=None)
    assert _where(at).options == ["SportyBet Ghana", "1xBet Ghana"] and _where(at).value == SPORTY and fixtures.calls == []
    assert _where(at).proto.required                                              # a second tap on it does not leave the page without one
    assert SEEN[SPORTY] in (text := _text(at)) and SEEN[BOOK] not in text and UNSEEN not in text
    assert SEEN[BOOK] in (text := _text(_choose(at, BOOK))) and SEEN[SPORTY] not in text and UNSEEN not in text and fixtures.calls == []


def test_a_new_bookmaker_starts_with_the_word_that_nobody_has_tried_its_codes(monkeypatch, fixtures):  # noqa: F811
    monkeypatch.setitem(W.BOOKMAKERS, "another_gh", "Another Bookmaker")
    text = _text(_open(monkeypatch, bookmaker="another_gh"))
    assert f"The provider lists Another Bookmaker, but {UNSEEN}" in text and "loaded in the Ghana app" not in text


def test_the_owner_goes_from_picks_to_a_sportybet_code(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch, bookmaker=None)
    at.button(key="bc_check").click().run()
    text = _text(at)
    assert "3.61" in text and "2 credits on one SportyBet Ghana code" in text and "/book" not in fixtures.paths()
    assert _button(at, "bc_generate_").disabled                                   # not without the tick
    _tick(at, "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()
    assert not at.exception and [c.value for c in at.code] == ["TEST5"] and fixtures.paths().count("/book") == 1
    text = _text(at)
    assert "Load the code in your SportyBet Ghana app" in text and "not that it works in the SportyBet Ghana app" in text
    assert _bookmakers(fixtures) == {SPORTY} and [r.bookmaker for r in new_ledger().records()] == [SPORTY]


def test_a_check_is_good_for_one_bookmaker(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch, bookmaker=None)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    assert not _button(at, "bc_generate_").disabled
    asked = len(fixtures.calls)
    _choose(at, BOOK)                                                             # nothing of it is left, and nothing is asked for
    assert "Your last check was for SportyBet Ghana. Check the selections again for 1xBet Ghana." in _text(at)
    assert _button(at, "bc_generate_") is None and not [c for c in at.checkbox if c.key.startswith("bc_yes_")]
    assert "Your picks have changed since the last check" not in _text(at) and len(fixtures.calls) == asked
    at.button(key="bc_check").click().run()
    assert "2 credits on one 1xBet Ghana code" in _text(at) and _button(at, "bc_generate_").disabled                # a tick of its own
    assert {body["bookmaker"] for _, _, body, _ in fixtures.calls[asked:] if body} == {BOOK}
    at.button(key="bc_drop_nba:1:pick").click().run()
    assert "Your picks have changed since the last check" in _text(at) and "Your last check was for" not in _text(at)
    _choose(at, SPORTY)
    assert "Your last check was for 1xBet Ghana. Check the selections again for SportyBet Ghana." in _text(at)
    assert "/book" not in fixtures.paths()


@pytest.mark.parametrize("fails", ["a pick", "the check"])
def test_what_a_check_said_is_for_its_bookmaker_too(monkeypatch, fixtures, fails):  # noqa: F811
    normal = fixtures.search
    fixtures.answers["/events/search"] = codes._refusal(500, "internal_error") if fails == "the check" else lambda body: Answer(
        200, {"results": [{**r, "events": []} for r in normal(body)["results"]]})
    at = _open(monkeypatch, bookmaker=None)
    at.button(key="bc_check").click().run()
    said = "No code can be made yet" if fails == "a pick" else "had a problem of its own"
    assert said in _text(at)
    assert said not in _text(_choose(at, BOOK)) and "Your last check was for SportyBet Ghana." in _text(at)
    assert said in _text(_choose(at, SPORTY))


def test_a_block_at_one_bookmaker_leaves_the_other_open(monkeypatch, fixtures):  # noqa: F811
    at = _open(monkeypatch, bookmaker=BOOK)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    fixtures.answers["/book"] = requests.ReadTimeout("x")
    _button(at, "bc_generate_").click().run()
    fixtures.answers.clear()
    assert at.button(key="bc_check").disabled and "These picks are blocked" in _text(at)
    _choose(at, SPORTY)
    assert not at.button(key="bc_check").disabled and "These picks are blocked" not in _text(at) and "Outcome unknown" in _text(at)
    at.button(key="bc_check").click().run()
    _tick(at, "bc_yes_").check().run()
    _button(at, "bc_generate_").click().run()
    assert [c.value for c in at.code] == ["TEST5"] and not at.button(key="bc_check").disabled
    assert _choose(at, BOOK).button(key="bc_check").disabled                      # the block is still there


def test_the_choice_stays_while_another_page_is_open_and_goes_with_signing_out(monkeypatch, db_path, fixtures):  # noqa: F811
    at = _app(monkeypatch, [SOON_EPL["key"]], rows=[SOON_EPL, SOON_NBA])
    assert _where(at).value == SPORTY
    _choose(at, BOOK)
    for pages in ([BUILDER], [SLIPS, BUILDER], []):
        assert _where(_go(at, *pages, BOOKING)).value == BOOK and SEEN[BOOK] in _text(at)
    at.button(key="bc_logout").click().run()
    assert not at.segmented_control and "1xBet" not in _text(at)
    next(x for x in at.text_input if x.label == "Owner's password").set_value(PASSWORD)
    next(x for x in at.button if x.label == "Sign in").click().run()
    assert not at.exception and _where(at).value == SPORTY and fixtures.calls == []


def test_the_page_opens_with_what_a_visit_before_the_update_has_left(monkeypatch, fixtures):  # noqa: F811
    """Until December 2026 a check did not say for which bookmaker it was: there was only 1xBet Ghana."""
    at = _open(monkeypatch, bookmaker=BOOK)
    at.button(key="bc_check").click().run()
    del at.session_state["bc_prepared"]["bookmaker"]
    assert "2 credits on one 1xBet Ghana code" in _text(at.run()) and not at.exception
    assert _button(_choose(at, SPORTY), "bc_generate_") is None and "Your last check was for 1xBet Ghana." in _text(at)


# ---------------------------------------------------------------- every rule that is tested for 1xBet Ghana
# Two of them are about 1xBet's order of the two spellings: test_sportybet_is_asked_in_its_own_spelling_first has both orders.
SPELLING = {"test_the_second_spelling_is_tried_only_for_a_match_that_was_not_found",
            "test_only_the_missing_pick_is_asked_for_again_and_only_in_its_other_spelling"}


class TestEveryRule:
    """The tests of these two files once more, with SportyBet Ghana as the bookmaker."""

    @pytest.fixture(autouse=True)
    def _there(self, monkeypatch):
        for module in (codes, results):
            monkeypatch.setattr(module, "BOOK", SPORTY)
        monkeypatch.setitem(DOCUMENTED_PLAN["bookmaker"], "key", SPORTY)


for _name, _test in (*vars(codes).items(), *vars(results).items()):
    if _name.startswith("test_") and _name not in SPELLING:
        assert not hasattr(TestEveryRule, _name)
        setattr(TestEveryRule, _name, staticmethod(_test))
