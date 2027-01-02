"""AI System Operator: whole conversations about one list ("safer", "undo", a match that has started, long random talks). Made-up
games only, played through the functions of the page (see ``test_operator_changes``)."""

import ast
import json
import random
import re
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge.system_operator import changes as CH
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import parser as P
from tests.test_operator_changes import FIVE, LIST, SHORT, _read, _Talk, games  # noqa: F401 - the fixture
from tests.test_system_operator import NOW, ROOT, db  # noqa: F401 - the fixture

# ruff: noqa: F811

START = "Barcelona Madrid Brugge Inter Everton"


def _worth(t: _Talk) -> float:
    return float(A.worth(t.p.selected).prod())


# ---------------------------------------------------------------- safer, higher odds
def test_safer_picks_are_likelier_picks(games):
    t = _Talk(games, FIVE)
    lowest = t.p.selected["prob"].min()
    t.say("safer")
    assert t.list == "Chelsea Everton Brugge Inter Arsenal"
    assert t.c.min_prob == 0.80 and t.p.selected["prob"].min() >= 0.80 > lowest
    assert (t.c.min_odds, A.worth(t.p.selected).min() >= 1.10) == (1.10, True)                # as the same words ask for in a request
    assert "Likelier picks pay less: this list starts at odds of 1.10." in t.said
    assert "Every pick of this list is at least 85% likely" in t.say("safer").ask             # no step is left that is worth a slip
    assert t.list == "Chelsea Everton Brugge Inter Arsenal"


def test_higher_odds_are_worth_more_than_the_list_was(games):
    t = _Talk(games, FIVE).say("safer")
    for least, want in ((A.MIN_ODDS, "Barcelona Madrid Brugge Inter Leeds"), (1.40, START)):
        before = _worth(t)
        assert t.say("higher odds").list == want
        assert _worth(t) > before
        assert (t.c.min_odds, A.worth(t.p.selected).min() >= least) == (least, True)
    t.say("higher odds")                                        # one pick at 1.80 pays less than these five
    assert t.ask == ("Only 1 pick that fits is worth odds of 1.60 or more, about 1.80. This list is worth about 5.57, so it stays as it was. "
                     "More picks pay more too: say for example '2 more'.")
    assert t.list == START


def test_higher_odds_are_the_steps_of_the_builder():
    line = re.search(r"^ODDS = (\{.*\})", (ROOT / "app_pages/accumulator.py").read_text(encoding="utf-8"), re.MULTILINE)[1]
    builder = ast.literal_eval(line.replace("A.MIN_ODDS", str(A.MIN_ODDS)))                    # smallest odds: highest minimum chance
    assert [odds for odds, _most in CH.STEPS] == [odds for odds in builder if odds]
    assert all(most <= builder[odds] for odds, most in CH.STEPS)
    assert all(1 / odds + 0.20 > most for odds, most in CH.STEPS)                              # and there is something between the two


def test_ten_odds_as_a_list(games):
    """Its picks are as risky together whatever they are, so "safer" and "higher odds" ask for other odds."""
    t = _Talk(games, "10 odds")
    assert (len(t.p.selected), _worth(t) >= 10) == (7, True)
    assert "Lower odds are safer. Say for example '5 odds'." in t.say("safer").ask
    assert t.say("5").list == START
    assert "Which odds should it reach? Say for example '10 odds'." in t.say("higher odds").ask
    assert (len(t.say("yes").p.selected), t.c.reach_odds) == (7, 10)
    assert (len(t.say("2 more").p.selected), t.c.reach_odds, t.c.count) == (9, None, 9)        # a number of picks takes over


# ---------------------------------------------------------------- back, and back again
def test_changes_are_taken_back_one_by_one(games):
    t, seen = _Talk(games, FIVE), []
    for text in ("without Belgium", "2 more", "tomorrow", "make it 1"):
        seen.append(t.list)
        t.say(text)
    assert len({*seen, t.list}) == 5
    while seen:
        assert t.say("undo").list == seen.pop()
    assert t.said == "Back to the list before 'without Belgium'."
    assert t.say("undo").ask == "This is the list as you first asked for it, so there is nothing to take back."
    assert t.list == START


def test_a_change_is_remembered_in_the_users_own_words(games):
    """"Only 1 and 2 are open" is done as "keep number 1 and 2 and change the rest", but that is not what the user said."""
    for text in ("only 1 and 2 are open", "number 3 is locked", "2 more and no draws", "I don't want Madrid"):
        t = _Talk(games, FIVE).say(text)
        assert [x["text"] for x in t.kept["history"]] == [text]
        assert t.say("undo").said == f"Back to the list before '{text}'."
    t = _Talk(games, FIVE).say("2 are locked", "3 and 4")                       # the answer alone would say too little
    assert [x["text"] for x in t.kept["history"]] == ["without number 3 and 4"]
    long = "2 more, without Belgium and without Madrid, no draws and no double chance"
    kept = _Talk(games, FIVE).say(long).kept["history"][0]["text"]
    assert len(kept) <= 60 and kept.endswith("...") and long.startswith(kept[:-3])


def test_back_to_the_start(games):
    t = _Talk(games, FIVE).say("without Belgium", "2 more", "start again")
    assert (t.list, t.said, t.kept["history"]) == (START, "Back to the list as you first asked for it.", [])
    assert t.say("start again").ask == "This is the list as you first asked for it, so there is nothing to take back."
    assert t.say("2 more").list == START + " Anderlecht Arsenal"


def test_only_so_many_changes_are_kept(games, monkeypatch):
    monkeypatch.setattr(E, "TRAIL", 3)
    t = _Talk(games, FIVE).say("2 more", "1 fewer", "1 more", "1 fewer", "make it 3")
    assert [x["text"] for x in t.kept["history"]] == ["1 more", "1 fewer", "make it 3"]


# ---------------------------------------------------------------- when there is not enough
def test_no_pick_that_fits(games):
    t = _Talk(games, FIVE)
    assert t.say("at least 99%").ask == ("No pick qualifies then, so the list stays as it was. To widen it, say for example 'at least 60%'.")
    assert (t.list, t.kept["history"]) == (START, [])


def test_fewer_new_ones_than_asked_for(games):
    t = _Talk(games, "Give me 3 football legs and 1 NBA leg")
    assert t.list == "Barcelona Madrid Brugge Boston"
    t.say("2 more NBA")
    assert (t.list, t.said) == ("Barcelona Madrid Brugge Boston Miami",
                                "New: Los Angeles Lakers vs Miami Heat, Miami Heat to win. No other NBA pick qualifies.")
    assert t.say("another NBA pick").ask.startswith("No other NBA pick qualifies, so the list stays as it was.")
    assert t.list == "Barcelona Madrid Brugge Boston Miami"


def test_a_match_that_has_started_leaves_the_list(games):
    """On the next change, with the reason; the others stay."""
    t, later = _Talk(games, FIVE), datetime(2026, 12, 19, 18, tzinfo=UTC)
    pool = A.pool(30, now=later, db_path=games)
    t.where = {**t.where, "now": later, "pool_fn": lambda days: pool[pool["t"] <= later + timedelta(days=days)].reset_index(drop=True)}
    t.say("remove number 1")
    assert t.list == "Madrid Inter Napoli"                       # a place that the change did not empty is filled
    assert "Club Brugge vs Genk; Everton vs Burnley are out: They have started." in t.said
    assert "Number 1 is out: Barcelona vs Getafe." in t.said


def test_a_question_about_the_app_changes_nothing(games):
    t = _Talk(games, FIVE).say("how accurate are NBA picks?")
    assert t.ask == "That is a question about the app, not a change to this list. Please ask it in the box at the top."
    assert t.say("why number 3?").ask.startswith("That reads like a question, so nothing was changed.")
    assert (t.list, t.kept["history"]) == (START, [])


# ---------------------------------------------------------------- what the page keeps and offers
@pytest.mark.parametrize("text", ["without Belgium", "without Arsenal vs Fulham and Real Madrid", "2 more NBA", "add Arsenal", "make it 2 NBA and 3 football",
                                  "no draws", "only La Liga", "evening games", "10 odds", "safer", "keep 1 and 3 and change the rest", "any odds",
                                  "only over 1.5 goals or wins", "odds at most 1.45"])
def test_a_changed_list_can_be_kept_as_text(games, text):
    """The page keeps plain data: it comes back as the same filters, and with them as the same list."""
    t = _Talk(games, FIVE).say(text)
    kept = json.loads(json.dumps(t.c.to_dict()))
    assert C.from_dict(kept) == t.c
    again = E.again({**t.kept, "constraints": kept}, **t.where).proposal
    assert list(again.selected["key"]) == list(t.p.selected["key"])
    assert C.describe(t.c) and C.in_short(t.c)


@pytest.mark.parametrize(("request_", "offers"), [
    (FIVE, ["2 more", "1 fewer", "safer", "higher odds", "other picks"]),
    ("Give me 5 legs for today", ["2 more", "1 fewer", "safer", "higher odds", "other picks", "tomorrow"]),
    ("Give me 1 football leg", ["2 more", "safer", "higher odds", "other picks"]),
    ("10 odds", ["5 odds", "20 odds", "other picks"]),
    ("Show me NBA predictions", ["safer", "higher odds"]),
    ("Show me football predictions", ["make it 5", "safer", "higher odds"]),
    ("Show me predictions at least 97% tonight", ["any time", "the next 5 days", "at least 60%"]),             # nothing fits: wider
])
def test_what_is_offered_as_buttons(games, request_, offers):
    t = _Talk(games, request_)
    assert CH.suggestions(t.c, len(t.p.selected), None, t.kept["rows"]) == offers
    for text in offers:                                         # each of them is understood
        got = CH.read(text, t.c, t.kept["rows"])
        assert got.constraints is not None or got.pending, (text, got.ask)


@pytest.mark.parametrize("text", [
    "without Belgium", "2 more", "replace number 3", "another one", "1 fewer", "undo", "start again", "safer", "other picks", "higher odds", "no draws",
    "add Arsenal", "make it 3", "Arsenal instead of Real Madrid", "give me 2 more", "without Belgium and 2 more", "can you replace number 3?",
    "remove Madrid and give me one from Italy", "drop number 2 and take one from Spain",
    "please make it safer", "more NBA", "is there anything safer?",
])
def test_what_can_only_be_a_change(text):
    """Typed into the box for requests, it changes the list on the page."""
    assert CH.is_change(text)


@pytest.mark.parametrize("text", [
    FIVE, "5 NBA legs", "tomorrow", "over 1.5 goals", "10 odds", "", "show me my last slip", "remove my last slip", "remove NBA and give me 5 legs",
    "How accurate are NBA picks?", "give me 3 legs without Belgium", "x" * 201, "thanks", "Arsenal", "only NBA", "NBA", *P.EXAMPLES,
])
def test_what_is_a_request_of_its_own(text):
    assert not CH.is_change(text)


def test_questions_and_wishes_with_a_question_mark():
    for text in ("is Arsenal in it?", "why number 3?", "how accurate are NBA picks?", "do you think it wins?", "what is a draw", "should I bet on this?"):
        assert CH.is_question(text), text
    for text in ("how about Arsenal?", "can you replace number 3?", "is there anything safer?", "do you have higher odds?", "can I get 2 more",
                 "what about NBA?", "are there other picks?", "could you add Arsenal"):
        assert not CH.is_question(text), text


def test_a_question_about_a_part_is_one_about_the_whole_text():
    steps = CH.steps("safer and add NBA and 1 more")
    assert steps == ["safer", "add NBA", "1 more"]
    asked = _read("add NBA").pending
    assert CH.within(asked, steps, 1) == {"text": "safer and add NBA and 1 more", "kind": "number", "fill": "safer and add {} nba and 1 more"}
    assert CH.within(asked, ["add NBA"], 0) == asked
    assert CH.within(None, steps, 1) is None


# ---------------------------------------------------------------- long conversations
WISHES = ("without Belgium", "2 more", "1 fewer", "replace number 2", "remove number 1", "2 more NBA", "add Arsenal", "add Miami Heat", "add 1 college game", "safer",
          "higher odds", "tomorrow", "today", "the next 3 days", "any time", "evening games", "after 6pm", "before 8pm", "only NBA", "only football",
          "only La Liga", "no draws", "no NBA", "any odds", "odds of at least 1.4", "odds at most 1.45", "10 odds", "5 odds", "at least 60%",
          "at least 75%", "other picks", "undo", "undo", "start again", "keep 1 and 3", "keep 1 and 3 and change the rest", "make it 3", "make it 8",
          "make it 2 NBA and 2 football", "replace number 1 with an NBA pick", "without Arsenal and Everton", "football too", "only over/unders",
          "Arsenal instead of number 2", "1 fewer from Spain", "no double chance", "without Belgium and 2 more", "safer and 1 more", "bring Belgium back",
          "how about Napoli?", "add Arsenl", "yes", "2", "hello", "is it good?", "remove 2 NBA", "no Spain but 2 more", "only wins", "wins instead of overs")
REQUESTS = (FIVE, "Give me 4 legs", "10 odds", "Show me football predictions", "Give me 2 NBA legs and 3 football legs", "Give me 3 college over/under legs",
            "Give me 6 legs tomorrow", "Show me NBA predictions", "Give me 5 legs without Spain", "Give me 4 legs any odds")


@pytest.mark.parametrize("seed", range(16))
def test_a_long_conversation(games, seed):
    """Whatever is said in whatever order: no error, and always a list that keeps every rule of the operator."""
    rng, pool = random.Random(seed), A.pool(30, now=NOW, db_path=games)
    t = _Talk(games, REQUESTS[seed % len(REQUESTS)], pool=pool)
    for _ in range(14):
        text, before, filters, talk = rng.choice(WISHES), t.list, t.c, t.kept
        t.say(text)
        c, got = t.c, t.p.selected
        here = f"{text!r} after {[x['text'] for x in talk['history']]}"
        if t.ask:                                                # a question or a refusal: everything as it was
            assert (t.list, t.c, t.kept["history"]) == (before, filters, talk["history"]), here
        assert t.p.status in ("verified", "verified_with_disclosures", "empty"), here
        assert list(got["rank"]) == sorted(got["rank"]), here                                  # the system's own order
        assert len(got) <= (c.count or 10**6), here
        if c.intent == "proposal" or c.count:
            assert got["match_key"].is_unique and len(got) <= C.MAX_LEGS, here
        assert set(got["key"]) <= set(pool["key"]), here
        least = [C.COLLEGE_MIN_PROB if s == "NCAAB" and "min_prob" in c.defaults_used else c.min_prob for s in got["sport"]]
        assert (got["prob"] >= pd.Series(least, index=got.index, dtype=float) - 1e-9).all(), here
        assert c.min_odds is None or (A.worth(got) >= c.min_odds - 1e-9).all() or c.market_counts, here
        assert c.max_odds is None or (got["price"].dropna() <= c.max_odds + 1e-9).all(), here
        assert not {key for key, _name in c.not_matches} & set(got["match_key"]), here
        assert set(got["sport"]) <= set(C.ALL_SPORTS) and not any(c.leaves_out(s, x) for s, x in zip(got["sport"], got["side"], strict=True)), here
        assert C.from_dict(json.loads(json.dumps(c.to_dict()))) == c, here
        assert C.describe(c) and C.in_short(c), here
        assert list(E.again(t.kept, **t.where).proposal.selected["key"]) == list(got["key"]), here
