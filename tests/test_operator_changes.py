"""AI System Operator: changes to the list on the page ("without Belgium", "replace number 3", "2 more", "undo"). Made-up games
only; the page's own conversation is played through the same functions (``engine.talk_about``, ``change`` and ``drawn``)."""

import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge.system_operator import changes as CH
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import parser as P
from tests.test_college_over_under import _put
from tests.test_system_operator import NOW, ROOT, _seed_fixtures, db  # noqa: F401 - the fixture

# ruff: noqa: F811

FOOTBALL = [  # prediction_id, league, game_id, start, home, away, home chance, draw chance (home win stored at 1.40)
    (701, "laliga", "701", "2026-12-19T20:00:00Z", "Barcelona", "Getafe", 0.78, 0.14),
    (702, "laliga", "702", "2026-12-20T20:00:00Z", "Real Madrid", "Sevilla", 0.77, 0.15),
    (703, "laliga", "703", "2026-12-18T20:00:00Z", "Valencia", "Osasuna", 0.71, 0.17),
    (704, "belgium", "704", "2026-12-19T17:15:00Z", "Club Brugge", "Racing Genk", 0.76, 0.14),
    (705, "belgium", "705", "2026-12-18T19:45:00Z", "Anderlecht", "KAA Gent", 0.73, 0.16),
    (706, "serie_a", "706", "2026-12-19T19:45:00Z", "Internazionale", "Torino", 0.75, 0.15),
    (707, "serie_a", "707", "2026-12-20T17:00:00Z", "Napoli", "Lecce", 0.715, 0.17),
]


SHORT = {"501": "Arsenal", "502": "Leeds", "503": "Chelsea", "504": "Everton", "701": "Barcelona", "702": "Madrid", "703": "Valencia",
         "704": "Brugge", "705": "Anderlecht", "706": "Inter", "707": "Napoli", "0022600101": "Boston", "0022600102": "Miami",
         "0022600103": "Denver", "0022600104": "Milwaukee", "c1": "Auburn", "c2": "Duke", "c3": "Gonzaga"}
# strong favourites to win come first, by their chance, then the other picks by theirs
FIVE = "Give me 5 football legs"          # Barcelona Madrid Brugge Inter Everton, and next Anderlecht Arsenal Napoli Valencia Leeds
FOUR = "Give me 4 legs"                   # without strong favourites: Leeds Boston Barcelona Madrid, and next Brugge Miami Inter Everton


def _at(day, h, m=0):
    return datetime(2026, 12, day, h, m, tzinfo=UTC)


@pytest.fixture
def games(db):
    """Football in four leagues, NBA and college basketball on three days (invented)."""
    _seed_fixtures(db, FOOTBALL)
    for gid, home, away, t, pred, line in (("c1", "Auburn Tigers", "Lehigh Mountain Hawks", _at(19, 1, 30), (84., 70.), 148.5),
                                           ("c2", "Duke Blue Devils", "Army Black Knights", _at(18, 23), (72., 60.), 145.5),
                                           ("c3", "Gonzaga Bulldogs", "Baylor Bears", _at(19, 18), (80., 79.), 150.5)):
        _put(db, gid, home, away, made="2026-12-18T06:00:00Z", t=t, pred=pred, line=line)
    return db


@pytest.fixture
def even(games, monkeypatch):
    """The same games on a day without strong favourites: here every pick stands in the order of its chance."""
    monkeypatch.setattr(A, "STRONG", (99.0, 99.0))
    return games


class _Talk:
    """A conversation as the page has it: a request, then one change after the other."""

    def __init__(self, db, request, now=NOW, pool=None):
        pool = A.pool(30, now=now, db_path=db) if pool is None else pool                      # as on the page: read once, a shorter
        self.where = {"now": now, "db_path": db, "pool_fn":                                   # window is a part of it
                      lambda days: pool[pool["t"] <= now + timedelta(days=days)].reset_index(drop=True)}
        res = E.run(request, **self.where)
        self._keep(res, E.talk_about(request, res))

    def _keep(self, res, kept):
        self.res, self.p = res, res.proposal
        self.kept = {**kept, **E.drawn(res.proposal, C.MAX_LEGS)}

    def say(self, *texts):
        for text in texts:
            self._keep(*E.change(self.kept, text, **self.where))
        return self

    @property
    def c(self) -> C.Constraints:
        return self.p.constraints

    @property
    def list(self) -> str:
        """The picks in order, in one word each (``SHORT``)."""
        return " ".join(SHORT[key.split(":")[1]] for key in self.p.selected["key"])

    @property
    def said(self) -> str:
        return " ".join(self.kept["said"])

    @property
    def ask(self) -> str | None:
        return self.kept["ask"]


# ---------------------------------------------------------------- the picks of the list
def test_the_lists_that_the_tests_start_from(games):
    assert _Talk(games, FIVE).list == "Barcelona Madrid Brugge Inter Everton"
    assert _Talk(games, "Give me 10 football legs").list == \
        "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Valencia Leeds"


def test_the_lists_without_strong_favourites(even):
    assert _Talk(even, FIVE).list == "Leeds Barcelona Madrid Brugge Inter"
    assert _Talk(even, FOUR).list == "Leeds Boston Barcelona Madrid"


@pytest.mark.parametrize(("text", "want", "said"), [
    ("without Belgium", "Barcelona Madrid Inter Everton Arsenal", "Out: Club Brugge vs Genk."),
    ("without Real Madrid", "Barcelona Brugge Inter Everton Anderlecht", "Out: Real Madrid vs Sevilla."),
    ("without Barcelona and Belgium", "Madrid Inter Everton Arsenal Napoli", ""),
    ("replace number 3", "Barcelona Madrid Inter Everton Anderlecht", "Number 3 is out: Club Brugge vs Genk."),
    ("replace 2 and 4", "Barcelona Brugge Everton Anderlecht Arsenal", "Numbers 2 and 4 are out"),
    ("replace the last two", "Barcelona Madrid Brugge Anderlecht Arsenal", "Numbers 4 and 5 are out"),
    ("remove number 3", "Barcelona Madrid Inter Everton", "Say '1 more' to fill the place."),
    ("remove 2 to 4", "Barcelona Everton", "Numbers 2, 3 and 4 are out"),
    ("remove the last two", "Barcelona Madrid Brugge", "Say '2 more' to fill the places."),
    ("remove 2 picks", "Barcelona Madrid Brugge", ""),
    ("2 more", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal",
     "New: RSC Anderlecht vs KAA Gent, RSC Anderlecht to win; Arsenal vs Fulham, Arsenal to win."),
    ("another one", "Barcelona Madrid Brugge Inter Everton Anderlecht", "New: RSC Anderlecht vs KAA Gent, RSC Anderlecht to win."),
    ("1 fewer", "Barcelona Madrid Brugge Inter", "Out: Everton vs Burnley."),
    ("make it 3", "Barcelona Madrid Brugge", "Out: Inter vs Torino; Everton vs Burnley."),
    ("make it 7", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal", ""),
    ("keep 1 and 3", "Barcelona Brugge", "Kept: Barcelona vs Getafe; Club Brugge vs Genk."),
    ("keep 1 and 3 and change the rest", "Barcelona Brugge Anderlecht Arsenal Napoli", "Kept: "),
    ("add Arsenal", "Barcelona Madrid Brugge Inter Everton Arsenal", "New: Arsenal vs Fulham, Arsenal to win."),
    ("add Arsenal and Napoli", "Barcelona Madrid Brugge Inter Everton Arsenal Napoli", ""),
    ("replace number 3 with Arsenal", "Barcelona Madrid Inter Everton Arsenal", "Number 3 is out"),
    ("replace Real Madrid with an NBA pick", "Barcelona Brugge Inter Everton Boston", "Number 2 is out"),
    ("2 more NBA", "Barcelona Madrid Brugge Inter Everton Boston Miami", ""),
    ("add 1 NBA and 1 from Italy", "Barcelona Madrid Brugge Inter Everton Napoli Boston", ""),
    ("remove number 3 and add Arsenal", "Barcelona Madrid Inter Everton Arsenal", ""),
    ("other picks", "Anderlecht Arsenal Napoli Valencia Leeds", "All picks are new."),
])
def test_a_change_to_the_picks(games, text, want, said):
    """What the change does not mention stays, in its order; new picks are the next in the system's own order."""
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.ask) == (want, None)
    assert said in t.said


@pytest.mark.parametrize(("text", "want"), [
    ("tomorrow", "Barcelona Brugge Inter"), ("today", "Everton Anderlecht Arsenal Valencia Leeds"),
    ("after 6pm", "Barcelona Madrid Inter Everton Anderlecht"), ("only La Liga", "Barcelona Madrid Valencia"),
    ("only Spain and Belgium", "Barcelona Madrid Brugge Anderlecht Valencia"),
    ("at least 76%", "Chelsea Barcelona Madrid Brugge Everton"), ("any odds", "Chelsea Barcelona Madrid Brugge Inter"),
    ("10 odds", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal"), ("only match winners", "Barcelona Madrid Brugge Inter Everton"),
    ("only wins", "Barcelona Madrid Brugge Inter Everton"), ("odds of at least 1.42", "Everton"),
    ("only double chance", "Leeds"), ("no wins", "Leeds"),
])
def test_a_wish_for_the_whole_list(games, text, want):
    """Days, odds, chances, "only ...": the list is put together anew, by the same rules as a request."""
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.ask) == (want, None)


@pytest.mark.parametrize(("text", "want"), [
    ("no NBA", "Leeds Barcelona Madrid Brugge"), ("only NBA", "Boston Miami"), ("NBA only", "Boston Miami"),
    ("no football", "Boston Miami"), ("remove the NBA game", "Leeds Barcelona Madrid"), ("replace football with NBA", "Boston Miami"),
    ("NBA instead of football", "Boston Miami"), ("2 more NBA", "Leeds Boston Barcelona Madrid Miami"),
    ("1 more football", "Leeds Boston Barcelona Madrid Brugge"), ("make it 2 NBA and 1 football", "Leeds Boston Miami"),
])
def test_sports(even, text, want):
    t = _Talk(even, FOUR).say(text)
    assert (t.list, t.ask) == (want, None)


@pytest.mark.parametrize(("text", "want"), [
    ("without Belgium", "Leeds Barcelona Madrid Inter Everton"), ("replace number 3", "Leeds Barcelona Brugge Inter Everton"),
    ("2 more", "Leeds Barcelona Madrid Brugge Inter Everton Anderlecht"), ("2 more NBA", "Leeds Boston Barcelona Madrid Brugge Miami Inter"),
    ("no double chance", "Barcelona Madrid Brugge Inter Everton"), ("other picks", "Everton Anderlecht Arsenal Napoli Valencia"),
])
def test_the_same_changes_without_strong_favourites(even, text, want):
    t = _Talk(even, FIVE).say(text)
    assert (t.list, t.ask) == (want, None)


# ---------------------------------------------------------------- many ways to say it
def _rows(*picks) -> list[dict]:
    """A list as the page keeps it, without a database: (key, match, side, chance)."""
    return [{"key": key, "match_key": key.rsplit(":", 1)[0], "sport": "NBA" if key.startswith("nba") else "Soccer",
             "competition": {"epl": "England - Premier League", "laliga": "Spain - LaLiga", "belgium": "Belgium - Pro League",
                             "serie_a": "Italy - Serie A", "nba": "NBA"}[key.split(":")[0]],
             "match": match, "t": pd.Timestamp(_at(19, 15)), "market": side, "side": key.rsplit(":", 1)[1] if side != "NBA" else "pick",
             "prob": chance, "price": float("nan")} for key, match, side, chance in picks]


LIST = _rows(("epl:502:dc1x", "Leeds vs Wolves", "1X", 0.80), ("laliga:701:home", "Barcelona vs Getafe", "home", 0.78),
             ("laliga:702:home", "Real Madrid vs Sevilla", "home", 0.77), ("belgium:704:home", "Club Brugge vs Racing Genk", "home", 0.76),
             ("serie_a:706:home", "Internazionale vs Torino", "home", 0.75))
MIXED = [*LIST[:3], *_rows(("nba:1:pick", "New York Knicks @ Boston Celtics", "NBA", 0.74), ("nba:2:pick", "Miami Heat @ Chicago Bulls", "NBA", 0.72))]


def _read(text, asked=FIVE, rows=LIST, pending=None) -> CH.Change:
    c = P.parse(asked).constraints
    return CH.read(text, c, rows, pending=pending)


SAME = {
    "without Belgium": ("no Belgium", "not Belgium", "leave out Belgium", "skip Belgium", "exclude Belgium", "no Belgian games", "I don't want Belgium",
                        "without the Belgian league", "Without Belgium please", "ok, no Belgium", "no more Belgium", "instead of Belgium"),
    "replace number 3": ("swap number 3", "change number 3", "replace the third one", "replace 3", "switch no 3", "replace pick 3", "change #3",
                         "without number 3", "number 3 is postponed", "number 3 was cancelled", "replace Real Madrid", "swap out the Real Madrid game",
                         "can you replace number 3?", "Replace number 3 with another one", "replace no. 3 please", "give me another one for number 3",
                         "change the 3rd pick", "replace leg 3", "I don't like number 3", "something else for number 3", "a different pick for number 3",
                         "a new pick instead of number 3", "the Real Madrid game is off", "Real Madrid was called off", "instead of number 3",
                         "another one instead of Real Madrid", "replace number 3, the Real Madrid game", "replace 1 Real Madrid game"),
    "remove number 3": ("take number 3 out", "delete the third one", "number 3 out", "remove 3", "drop number 3", "take out leg 3", "remove match 3",
                        "remove Real Madrid vs Sevilla"),
    "remove Real Madrid": ("Real Madrid out", "take Real Madrid out", "Real Madrid off", "delete the Real Madrid game"),
    "remove Belgium": ("Belgium out", "take Belgium out", "Belgium off", "remove the Belgian games", "remove Belgium for good"),
    "replace number 3 with Arsenal": ("Arsenal instead of number 3", "Arsenal for number 3", "swap number 3 for Arsenal", "replace Real Madrid with Arsenal",
                                      "Arsenal instead of Real Madrid", "I want Arsenal instead of the third one", "add Arsenal instead of number 3",
                                      "instead of number 3 give me Arsenal",
                                      "instead of Real Madrid, Arsenal", "make number 3 Arsenal", "number 3 to Arsenal"),
    "replace number 3 with an NBA pick": ("make number 3 an NBA pick", "NBA instead of number 3", "an NBA game for number 3"),
    "replace number 1 with wins": ("replace 1X with a win", "wins instead of double chance", "make number 1 a win"),
    "remove number 3 and add Arsenal": ("number 3 out, Arsenal in", "Arsenal in, number 3 out", "remove 3, add Arsenal"),
    "remove Real Madrid and add Arsenal": ("Real Madrid out and Arsenal in", "Arsenal in and Real Madrid out", "Real Madrid out, Arsenal in please"),
    "1 fewer from Spain": ("remove one of the Spanish games", "1 less from Spain", "take out 1 Spanish game"),
    "2 more": ("two more", "add 2", "add 2 more", "another 2", "another two picks", "give me 2 more", "2 extra legs", "a couple more",
               "add two more picks please", "2 more legs", "I want 2 more", "2 additional picks", "put 2 more in"),
    "1 more": ("one more", "another one", "another", "add one", "add one more", "one more leg", "add another leg", "give me one more"),
    "1 fewer": ("one less", "1 less", "one fewer pick", "1 leg less"),
    "make it 3": ("only 3", "cut it down to 3", "keep the first 3", "top 3", "3 picks only", "reduce it to 3", "make it three", "just 3 picks",
                  "make it 3 legs", "only the first three", "change it to 3", "3 legs rather than 5", "3 instead of 5"),
    "make it 7": ("7 legs", "I want 7 legs", "increase it to 7", "make it 7 picks", "extend it to 7 legs", "I want 7", "give me 7 picks"),
    "add Arsenal": ("include Arsenal", "also Arsenal", "add the Arsenal game", "put Arsenal in", "Arsenal too", "add Arsenal please", "plus Arsenal",
                    "Arsenal in", "put Arsenal back in"),
    "2 more NBA": ("add 2 NBA", "two more NBA picks", "2 NBA more", "add 2 NBA games", "another 2 NBA picks", "2 more from the NBA"),
    "only NBA": ("NBA only", "just NBA", "only NBA picks", "NBA", "only basketball", "how about NBA?", "NBA instead of football"),
    "only La Liga": ("La Liga only", "just La Liga", "only La Liga games"),
    "tomorrow": ("only tomorrow", "make it tomorrow", "tomorrow's games", "change it to tomorrow", "for tomorrow", "tomorrow instead",
    "tomorrow instead of today", "same list but tomorrow"),
    "at least 80%": ("80% or more", "minimum 80%", "only 80% and above", "not below 80%", "at least 80% chance", "likelier than 80%", "safer than 80%",
                     "at least 80% instead of 70%"),
    "odds of at least 1.4": ("higher odds than 1.4", "odds higher than 1.4", "at least 1.4 odds instead of 1.25"),
    "any odds": ("whatever the odds", "no odds limit", "at any odds"),
    "higher odds": ("bigger odds", "riskier", "more odds", "increase the odds", "better odds", "a bit riskier", "make it riskier", "higher odds please",
                    "I want higher odds", "bigger prices"),
    "safer": ("make it safer", "less risky", "lower odds", "safer picks please", "a bit safer", "I want safer picks", "smaller odds", "can you make it safer?",
              "is there anything safer?", "any safer picks?", "something safer", "same but safer", "the same list, but safer"),
    "other picks": ("something else", "different picks", "change them all", "new ones", "another list", "shuffle", "refresh", "other matches",
                    "give me different ones", "completely different", "replace all of them", "some other games", "are there other picks?",
                    "do you have anything else?"),
    "10 odds": ("make it 10 odds", "I want 10 odds", "10 odds instead", "10 odds instead of 5"),
    "without number 2 and number 4": ("without 2 and 4", "replace 2 and 4", "replace numbers 2 and 4", "swap the 2nd and 4th", "change 2 & 4",
                                      "replace the second and the fourth"),
}


@pytest.mark.parametrize(("text", "same"), [(text, say) for text, ways in SAME.items() for say in ways])
def test_many_ways_to_say_it(text, same):
    want, got = _read(text), _read(same)
    assert want.constraints is not None, want.ask
    assert got.ask is None, got.ask
    assert (got.constraints, got.new, got.swap) == (want.constraints, want.new, want.swap)
    assert got.constraints.keep == want.constraints.keep


@pytest.mark.parametrize(("action", "texts"), [
    ("undo", ("undo", "Undo that", "go back", "take that back", "cancel that", "as before", "back", "the previous list", "undo please")),
    ("reset", ("start over", "reset", "start again", "back to the start", "the original list", "undo everything")),
])
def test_ways_to_take_a_change_back(action, texts):
    assert {t: _read(t).action for t in texts} == dict.fromkeys(texts, action)


# ---------------------------------------------------------------- questions, and short answers to them
def _same(got: CH.Change, want: CH.Change) -> bool:
    return want.constraints is not None and (got.constraints, got.new, got.swap) == (want.constraints, want.new, want.swap)


@pytest.mark.parametrize(("text", "ask", "answers"), [
    ("more", "How many more?", {"2": "2 more", "two please": "2 more", "a couple": "2 more", "just 3 more": "3 more"}),
    ("some more picks", "How many more?", {"2": "2 more"}),
    ("fewer", "How many picks should the list have?", {"3": "make it 3", "three": "make it 3"}),
    ("add NBA", "How many NBA picks do you want to add?", {"2": "add 2 NBA", "only 1": "add 1 NBA", "2 more": "add 2 NBA"}),
    ("more NBA", "How many NBA picks do you want to add?", {"2": "add 2 NBA"}), ("some more from Spain", "How many Spain picks", {"1": "1 more from Spain"}),
    ("fewer wins", "How many match winner picks should go?", {"2": "2 fewer wins"}), ("less football", "How many football picks", {"1": "1 fewer football"}),
    ("a longer list", "How many more?", {"2": "2 more"}), ("1", "Do you want 1 pick, or to change number 1?", {"make it 1": "make it 1"}),
    ("replace 2 picks", "Which ones?", {"2 and 4": "replace 2 and 4", "the last two": "replace the last two"}),
    ("add Miami", "'Miami' can mean Inter Miami CF (USA) or Miami Heat (NBA).", {"Miami Heat": "add Miami Heat", "add Miami Heat (NBA)": "add Miami Heat"}),
    ("add Arsenl", "Did you mean Arsenal (England)?", {"yes": "add Arsenal", "yes please": "add Arsenal", "ok": "add Arsenal"}),
    ("without Barcalona", "Did you mean Barcelona?", {"yes": "without Barcelona"}),
    ("without Real Madird", "Did you mean Real Madrid?", {"yes": "without Real Madrid"}),
    ("without Belgum", "Did you mean Belgium?", {"yes": "without Belgium"}),
    ("only Premier Legue", "Did you mean Premier League?", {"yes": "only Premier League"}),
    ("replace Barcalona with Napoli", "Did you mean Barcelona?", {"yes": "replace Barcelona with Napoli"}),
    ("Arsenal", "Do you want to add Arsenal to the list, or only Arsenal?", {"add Arsenal": "add Arsenal", "only Arsenal": "only Arsenal"}),
    ("how about Arsenal?", "Do you want to add Arsenal to the list, or only Arsenal?", {"add Arsenal": "add Arsenal"}),
    ("Barcelona", "Barcelona vs Getafe is number 2 of this list.", {"replace number 2": "replace number 2", "only Barcelona": "only Barcelona"}),
    ("2 from Spain", "Do you want to add 2 from Spain to the list", {"only 2 from Spain": "only 2 from Spain"}),
    ("3", "Do you want 3 picks, or to change number 3?", {"make it 3": "make it 3", "replace number 3": "replace number 3"}),
    ("keep 2", "Do you want 2 picks, or only number 2?", {"make it 2": "make it 2"}),
    ("3 instead of 4", "Do you want 3 picks, or another one for number 4?", {"make it 3": "make it 3", "replace number 4": "replace number 4"}),
    ("safer picks from Spain", "These are two changes. Which one first?", {"safer": "safer", "only from Spain": "only from Spain"}),
    ("safer but higher odds", "Likelier picks pay less, so the list can't be both.", {"safer": "safer", "higher odds": "higher odds"}),
    ("replace number 3 with a safer pick", "Safer is a wish for the whole list, not for one pick.", {"replace number 3": "replace number 3"}),
])
def test_a_question_and_its_answers(text, ask, answers):
    """Nothing changes until it is clear what is meant; the short answer completes the text it was asked about."""
    asked = _read(text)
    assert asked.constraints is None
    assert ask in asked.ask
    for answer, same in answers.items():
        assert _same(_read(answer, pending=asked.pending), _read(same)), answer
    for answer in CH.suggestions(P.parse(FIVE).constraints, 5, asked.pending, LIST):     # the buttons of the question
        got = _read(answer, pending=asked.pending)
        assert got.constraints is not None or got.same or (answer, got.action) == ("no", "keep"), answer
    for no in ("no", "never mind", "nope", "leave it"):
        assert _read(no, pending=asked.pending).action == "keep"


def test_which_odds_instead():
    """A list of "10 odds" is as risky with any picks that are worth 10 together: another target is offered."""
    for text, odds in (("safer", "5"), ("higher odds", "20")):
        asked = _read(text, "10 odds")
        assert asked.pending["choices"][0] == f"{odds} odds"
        assert _same(_read("yes", "10 odds", pending=asked.pending), _read(f"{odds} odds", "10 odds"))
        assert _same(_read("3", "10 odds", pending=asked.pending), _read("3 odds", "10 odds"))


@pytest.mark.parametrize("text", ["tomorrow", "without Belgium", "only La Liga", "undo", "10 odds", "2 from Spain"])
def test_something_else_than_an_answer_is_read_by_itself(text):
    pending = _read("add NBA").pending
    assert _read(text, pending=pending) == _read(text)


def test_an_answer_goes_into_any_text():
    """A text may have signs of its own, such as curly brackets."""
    asked = _read("add NBA {x} {}")
    got = _read("2", pending=asked.pending)
    assert (got.ask, got.constraints.including) == (None, (("NBA", 2),))


@pytest.mark.parametrize(("text", "says"), [
    ("", "Say what to change."), ("   ", "Say what to change."), ("hello", "I couldn't read 'hello' as a change to this list"),
    ("x" * 301, "That is too long for a change."), ("asdf qwer", "so nothing was changed"),
    ("make it 0", "That would leave no pick."), ("9 fewer", "That would leave no pick."), ("remove 1 to 5", "That would leave no pick."),
    ("remove all", "That would leave no pick."), ("clear the list", "That would leave no pick."), ("make it 25", "1 to 20 selections"),
    ("20 more", "1 to 20 selections"), ("replace number 9", "The list has 5 picks, so there is no number 9."),
    ("replace 2 and 9", "so there is no number 9"), ("replace number 0", "there is no number 0"),
    ("remove Napoli", "No pick of this list fits that, so nothing was changed."), ("remove NBA", "No pick of this list fits that"),
    ("remove 3 Spanish games", "The list has only 2 of those"), ("2 fewer from Italy", "The list has 1 Italy"),
    ("add Barcelona", "That is in the list already: number 2, Barcelona vs Getafe"), ("make it 5", "The list is like that already"),
    ("no college", "The list is like that already"), ("add corners", "Corners is not a market in the stored predictions"),
    ("only NBA totals", "NBA"), ("odds 2", "minimum or a maximum"), ("this weekend", "Please say today, tomorrow"),
    ("the next 9 days", "The window can be 1 to 5 days"), ("at most 60%", "A maximum probability is not supported"),
    ("at least 120%", "That does not fit the rest of this list"), ("without football", "That leaves no sport."),
    ("not tomorrow", "I can't leave out a day"), ("no evening games", "I can't leave out a day or a time of day"),
    ("without tonight", "I can't leave out a day"), ("2 more, tomorrow", "the same for the whole list"),
    ("replace number 3 with tomorrow", "the same for the whole list"), ("a game tomorrow instead of number 3", "the same for the whole list"),
    ("add NBA and football", "How many of each?"), ("2 more NBA and football", "one kind at a time"),
    ("no more than 2 NBA", "largest or smallest number of one kind"), ("at least 2 from Spain", "largest or smallest number of one kind"),
    ("max 2 NBA", "largest or smallest number of one kind"), ("more games tomorrow", "the same for the whole list"),
    ("a longer list for tomorrow", "the same for the whole list"), ("earlier games", "Please say the time"), ("something later", "Please say the time"),
    ("add Atlantis", "I don't know 'Atlantis' as a team, country or league, so nothing was changed."), ("only Xyzzytown", "I don't know 'Xyzzytown'"),
    ("replace number 2 with Xyzzytown", "I don't know 'Xyzzytown'"), ("more goals", "I couldn't read 'goals'"),
    ("no Arsenal vs Everton", "That match is not in this list"), ("replace number 2 Real Madrid", "Number 2 of the list is Barcelona vs Getafe"),
    ("replace number 3 and 3 from Spain", "Please say only the number, or only the name."), ("add Arsenal at any odds", "Please change one thing at a time."),
    ("Arsenal and no draws", "Please change one thing at a time"), ("replace number 2 with NBA and football", "one kind of pick"),
    ("save it", "it saves, books and sends nothing"), ("book it", "it saves, books and sends nothing"), ("bet on it", "it saves, books and sends nothing"),
    ("give me the code", "it saves, books and sends nothing"), ("booking code please", "it saves, books and sends nothing"),
    ("remove my last slip", "not a slip you saved"), ("replace the slip I saved", "not a slip you saved"),
])
def test_what_cannot_be_done_changes_nothing(text, says):
    """Said plainly, and never by another change that the text did not ask for."""
    got = _read(text)
    assert (got.constraints, got.action) == (None, None)
    assert says in got.ask


@pytest.mark.parametrize("text", ["ok", "ok thanks", "thank you so much", "perfect", "looks good", "I like it", "keep it", "keep them all", "no", "never mind",
                                  "that's it", "the same again", "leave it as it is", "well done"])
def test_polite_words_change_nothing(games, text):
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.said, t.ask) == ("Barcelona Madrid Brugge Inter Everton", "Nothing was changed.", None)


def test_every_hint_is_understood():
    """What a message tells the user to say can be said."""
    for text in (*CH.EXAMPLES, *CH.SAID):
        assert _read(text).ask is None, text
    asked = [_read(text).ask for text in ("remove Napoli", "no Arsenal vs Everton", "remove number 9", "hello", "remove all")]
    for text in {x for ask in asked for x in re.findall(r"(?<!\w)'([^']+)'(?!\w)", ask)} - {"hello", "without ..."}:
        assert _read(text).ask is None, text


# ---------------------------------------------------------------- several wishes in one text
@pytest.mark.parametrize(("text", "steps"), [
    ("safer and 2 more", ["safer", "2 more"]), ("please make it safer, and then give me 2 more", ["please make it safer", "give me 2 more"]),
    ("without Belgium and 2 more", ["without Belgium", "2 more"]), ("without Belgium and 2 more NBA", ["without Belgium", "2 more NBA"]),
    ("add Arsenal and 2 more NBA", ["add Arsenal", "2 more NBA"]), ("add 2 NBA and 1 more", ["add 2 NBA", "1 more"]),
    ("tomorrow but safer", ["tomorrow", "safer"]), ("higher odds, tomorrow", ["higher odds", "tomorrow"]),
    ("without Belgium, Italy and safer", ["without Belgium, Italy", "safer"]), ("make it 3, tomorrow", ["make it 3", "tomorrow"]),
    ("keep 1 and 3 and make it 3", ["keep 1 and 3", "make it 3"]), ("replace number 3 and only La Liga", ["replace number 3", "only La Liga"]),
    ("remove number 2 and no draws", ["remove number 2", "no draws"]), ("10 odds and add Arsenal", ["10 odds", "add Arsenal"]),
    ("no draws and 3 from Spain", ["no draws", "3 from Spain"]), ("tomorrow and 2 more", ["tomorrow", "2 more"]), ("undo and 2 more", ["undo", "2 more"]),
    ("add Arsenal and any odds", ["add Arsenal", "any odds"]), ("1 fewer and safer and no draws", ["1 fewer", "safer", "no draws"]),
])
def test_wishes_that_are_followed_in_turn(text, steps):
    assert CH.steps(text) == steps


@pytest.mark.parametrize("text", [
    "2 more, NBA", "NBA, 2 more", "2 more, from Spain", "2 more, tomorrow", "2 more NBA and 1 football", "add 2 NBA and 1 football",
    "only NBA and La Liga", "only NBA and only La Liga", "no Spain, no Italy", "without Arsenal and Everton", "replace 2 and 3", "without 1, 2 and 3",
    "remove 2 and add 3", "keep 1 and 3 and change the rest", "without Real Madrid and add Arsenal", "tomorrow, without Belgium",
    "Belgium and Italy out", "Real Madrid out and Arsenal in", "at least 80% and odds of at least 1,5", "ok, and now safer", "safer and", "", "and",
    "remove my slip and 2 more", "football only, no draws",
])
def test_one_wish_stays_whole(text):
    assert CH.steps(text) == [text]


@pytest.mark.parametrize(("text", "want"), [
    ("without Belgium and 2 more", "Barcelona Madrid Inter Everton Arsenal Napoli Valencia"),
    ("without Belgium and 2 more NBA", "Barcelona Madrid Inter Everton Arsenal Boston Miami"),
    ("add Arsenal and 2 more NBA", "Barcelona Madrid Brugge Inter Everton Arsenal Boston Miami"),
    ("2 more NBA and add Arsenal", "Barcelona Madrid Brugge Inter Everton Arsenal Boston Miami"),
    ("add Arsenal add 2 NBA", "Barcelona Madrid Brugge Inter Everton Arsenal Boston Miami"),
    ("replace number 3 and only La Liga", "Barcelona Madrid Valencia"), ("only La Liga and remove number 2", "Barcelona Valencia"),
    ("remove number 2 and no Italy", "Barcelona Brugge Everton Anderlecht"), ("keep 1 and 3 and make it 3", "Barcelona Brugge Anderlecht"),
    ("remove number 2 and make it 7", "Barcelona Brugge Inter Everton Anderlecht Arsenal Napoli"),
    ("make it 2, tomorrow and at least 76%", "Barcelona Brugge"), ("no draws and 1 fewer", "Barcelona Madrid Brugge Inter"),
    # what is added fills a place that the same text empties
    ("without Real Madrid and add Arsenal", "Barcelona Brugge Inter Everton Arsenal"),
    ("replace 2 and 3 and add Arsenal", "Barcelona Inter Everton Anderlecht Arsenal"),
    ("add Arsenal and remove number 2", "Barcelona Brugge Inter Everton Arsenal"),
    ("without Belgium and remove number 2", "Barcelona Inter Everton Arsenal"),
    # one that the list fulfils already is no reason to refuse the other
    ("no NBA and 1 more", "Barcelona Madrid Brugge Inter Everton Anderlecht"), ("2 more and add Arsenal",
    "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal"),
    ("1 more and no NBA", "Barcelona Madrid Brugge Inter Everton Anderlecht"),
])
def test_two_wishes_at_once(games, text, want):
    """None of them is left out, and the numbers are those of the list that the user sees."""
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.ask) == (want, None)
    assert t.say("undo").list == "Barcelona Madrid Brugge Inter Everton"                  # one change, whatever it was made of
    assert t.kept["history"] == []


@pytest.mark.parametrize(("text", "ask"), [
    ("2 more and make it 25", "1 to 20 selections"), ("safer and corners", "Corners is not a market"), ("2 more, 3 more and add Xyzzytown",
    "I don't know 'Xyzzytown' as a team, country or league, so nothing was changed."),
    ("without Belgium and replace number 3", "Number 3 is out already after the first part of that."),
    ("only La Liga and 4 more", "No other pick qualifies"), ("undo and 2 more", "nothing to take back"),
    ("make it 3 and the next 9 days", "The window can be 1 to 5 days"), ("2 more and how accurate are NBA picks?", "a question about the app"),
])
def test_all_of_the_wishes_or_none(games, text, ask):
    t = _Talk(games, FIVE).say(text)
    assert ask in t.ask
    assert (t.list, t.kept["history"], t.said) == ("Barcelona Madrid Brugge Inter Everton", [], "")


def test_a_question_about_one_of_two_wishes(games):
    """Its answer completes the whole text, by typing and by the buttons."""
    t = _Talk(games, FIVE).say("add NBA and 1 more")
    assert (t.ask, t.list) == ("How many NBA picks do you want to add?", "Barcelona Madrid Brugge Inter Everton")
    assert t.say("2").list == "Barcelona Madrid Brugge Inter Everton Anderlecht Boston Miami"
    t = _Talk(games, FIVE).say("remove number 2 and Arsenal and 1 more")
    t = _Talk(games, FIVE).say("no draws and 1 from Spain")
    assert t.kept["pending"]["choices"] == ["no draws and add 1 from Spain", "no draws and only 1 from Spain"]
    assert t.say(t.kept["pending"]["choices"][0]).list == "Barcelona Madrid Brugge Inter Everton Valencia"
    assert t.c.not_markets == ("draw",)


READ_THEM = """
import pandas as pd
from nba_edge.system_operator import changes as CH, parser as P
c = P.parse("Give me 2 legs today").constraints
rows = [{"key": f"epl:{i}:home", "match_key": f"epl:{i}", "sport": "Soccer", "competition": "England - Premier League", "match": m,
         "t": pd.Timestamp("2026-12-19T20:00Z"), "market": "Home win", "side": "home", "prob": .8, "price": 1.3}
        for i, m in enumerate(("Arsenal vs Leeds", "Everton vs Fulham"), 1)]
for words in ("and", "please and", "i want to", "one second", "one the last", "ones and", "list and", "the", "a", "no", "without", "more", "to",
              "3 to 5", "instead of", "over", "1.5", "add", "2 more", "no draws and", "not the", "from 6 to 9pm", "arsenal, leeds", "locked arsenal,",
              "arsenal and leeds", "3, 4", "is locked", "they are all", "so"):
    for end in ("", "xyzzy", "are locked"):
        text = (words + " ") * (CH.LONGEST // (len(words) + 1) - 3) + end
        P.parse(text), CH.is_change(text)
        for step in CH.steps(text):
            CH.is_question(step), CH.read(step, c, rows)
print("read")
"""


def test_no_text_keeps_the_app_busy():
    """Sixty times "and" once took for ever, and the app would have stood still for everyone. It is read in a process of its own, so that
    such a text cannot hold up the tests."""
    got = subprocess.run([sys.executable, "-c", READ_THEM], cwd=ROOT, capture_output=True, text=True, timeout=90, check=False)
    assert got.stdout.strip() == "read", got.stderr[-800:]


def test_a_very_long_text_is_refused_at_once(games):
    t = _Talk(games, FIVE).say("add Arsenal and " * 500)
    assert t.ask.startswith("That is too long for a change.") and t.list == "Barcelona Madrid Brugge Inter Everton"
    t = _Talk(games, FIVE).say("more")
    assert "How many more?" in t.ask
    assert CH._answered("2 and " * 500, t.kept["pending"]) is None
    assert t.say("2 and " * 500).ask.startswith("That is too long for a change.")
    long = "add Arsenal and 2 more, " * 13                                                # 312 letters: it is not even taken apart
    assert CH.steps(long) == [long.strip()] and len(CH.steps(long[:290])) > 1


def test_a_very_long_request_is_refused_at_once(games, monkeypatch):
    """One request of 20,000 letters took nine seconds to read, and the app answers everyone in turn."""
    monkeypatch.setattr(E.K, "answer", lambda *_a, **_kw: pytest.fail("it was read"))
    monkeypatch.setattr(E.P, "parse", lambda *_a, **_kw: pytest.fail("it was read"))
    res = E.run("no belgium or " * 1500, now=NOW, db_path=games)
    assert (res.kind, res.proposal) == ("clarification", None) and res.clarification.startswith("That is too long for a request.")
    monkeypatch.undo()
    assert E.run("Give me 5 football legs" + " " * 5000, now=NOW, db_path=games).kind == "proposal"                # spaces don't count


@pytest.mark.parametrize(("text", "want"), [
    ("i want to replace the second one", "Barcelona Brugge Inter Everton Anderlecht"), ("i want you to remove the second one", "Barcelona Brugge Inter Everton"),
    ("remove the first one and the last one", "Madrid Brugge Inter"), ("remove the first one and two", "Brugge Inter Everton"),
    ("please and now also add Arsenal", "Barcelona Madrid Brugge Inter Everton Arsenal"), ("the second one is postponed",
    "Barcelona Brugge Inter Everton Anderlecht"),
    ("i'd like 2 more", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal"), ("i would like you to add Arsenal",
    "Barcelona Madrid Brugge Inter Everton Arsenal")])
def test_polite_words_and_ordinal_numbers(games, text, want):
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.ask) == (want, None)


@pytest.mark.parametrize(("text", "want"), [
    ("Belgium instead of Spain", "Brugge Inter Everton Anderlecht"),                      # a third one from Belgium does not qualify
    ("La Liga instead of Belgium", "Barcelona Madrid Inter Everton Valencia"), ("evening games instead of afternoon", "Barcelona Madrid Inter Everton Anderlecht"),
    ("i want two more", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal"), ("i want to add one from Spain",
    "Barcelona Madrid Brugge Inter Everton Valencia")])
def test_one_thing_for_another(games, text, want):
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.ask) == (want, None)


def test_one_thing_for_another_that_changes_nothing(games):
    t = _Talk(games, FIVE).say("5 legs instead of 7")
    assert t.ask == "The list is like that already, so nothing was changed." and t.kept["history"] == []
    assert _Talk(games, FIVE).say("1.4 odds instead of 1.25").ask == "Should odds of 1.4 be a minimum or a maximum, and per selection or combined?"
    assert _Talk(games, FIVE).say("over 1.5 instead of wins").list == "Barcelona Madrid Brugge Inter Everton"                       # none is stored


def test_what_was_left_out_can_be_asked_for_again(games):
    t = _Talk(games, FIVE).say("without Belgium", "add Belgium")
    assert (t.list, t.c.not_leagues) == ("Barcelona Madrid Brugge Inter Everton", ())
    t = _Talk(games, FIVE).say("without Belgium", "2 more from Belgium")
    assert (t.list, t.c.not_leagues) == ("Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal", ())


@pytest.mark.parametrize(("text", "want"), [
    ("without NBA and add Arsenal", "Leeds Barcelona Madrid Brugge Arsenal"), ("no double chance and add Arsenal", "Boston Barcelona Madrid Brugge Arsenal")])
def test_a_new_pick_takes_the_place_of_what_is_left_out(even, text, want):
    """Also in a list with numbers of its own for some markets: five picks stay five."""
    t = _Talk(even, "Give me 5 legs: 4 wins and 1 double chance")
    assert t.list == "Leeds Boston Barcelona Madrid Brugge"
    assert t.say(text).list == want


def test_another_sport_does_not_take_the_old_names_along(games):
    t = _Talk(games, "Give me 3 La Liga legs").say("only NBA")
    assert (t.list, t.ask) == ("Boston Miami", None)
    assert t.say("only football").list == "Barcelona Madrid Brugge"                                     # all of football again
    assert _Talk(games, "Give me 2 Barcelona legs").say("only NBA").list == "Boston Miami"


def test_the_picks_keep_their_places_when_a_better_one_comes_in(games):
    """The app's picks are renewed several times a day. A change alters only what it names."""
    pool = A.pool(30, now=NOW, db_path=games)
    for text, want in (("at least 72%", "Madrid Brugge Inter Everton Anderlecht"), ("odds of at least 1.30", "Madrid Brugge Inter Everton Anderlecht"),
                       ("make it 4", "Madrid Brugge Inter Everton"), ("remove the last one", "Madrid Brugge Inter Everton"),
                       ("1 more", "Barcelona Madrid Brugge Inter Everton Anderlecht")):
        t = _Talk(games, FIVE, pool=pool[~pool["match"].str.contains("Barcelona")].reset_index(drop=True))
        assert t.list == "Madrid Brugge Inter Everton Anderlecht"
        t.where = _Talk(games, FIVE, pool=pool).where
        assert t.say(text).list == want, text


def test_a_pick_that_had_to_go_is_named_with_the_reason(games):
    pool = A.pool(30, now=NOW, db_path=games)
    t = _Talk(games, FIVE, pool=pool)
    worse = pool.copy()
    worse.loc[worse["match_key"] == "laliga:702", "prob"] = 0.52                                          # a new prediction since
    t.where = _Talk(games, FIVE, pool=worse).where
    t.say("1 more")
    assert t.list == "Barcelona Brugge Inter Everton Anderlecht Arsenal"                                  # five picks and one more
    assert "Real Madrid vs Sevilla is out: System probability 52.0% is below the 70% minimum." in t.said
    t = _Talk(games, FIVE, pool=pool)
    t.where = _Talk(games, FIVE, pool=pool[pool["match_key"] != "laliga:702"].reset_index(drop=True)).where
    assert "Real Madrid vs Sevilla is out: The app has no pick for it any more." in t.say("1 more").said


def test_the_hours_count_for_another_day_too(games):
    t = _Talk(games, "Give me 2 football legs this evening")
    assert t.list == "Everton Anderlecht"
    t.say("tomorrow")
    assert (t.list, t.c.clock) == ("Barcelona Inter", (18 * 60, 24 * 60))
    assert "Still only matches that start at 18:00 to 23:59. Say 'any time' for the whole day." in t.said
    assert (t.say("any time").list, t.c.clock) == ("Barcelona Brugge", None)


def test_a_limit_takes_the_place_of_one_it_does_not_go_with(games):
    t = _Talk(games, "Give me 5 football legs, odds of at least 1.35").say("odds of at most 1.30")
    assert (t.list, t.c.min_odds, t.c.max_odds) == ("Chelsea Arsenal", None, 1.30)
    t = _Talk(games, "Give me 5 football legs, odds at most 1.30").say("odds of at least 1.35")
    assert (t.list, t.c.min_odds, t.c.max_odds) == ("Barcelona Madrid Brugge Inter Everton", 1.35, None)


@pytest.mark.parametrize("text", ["safer but higher odds", "higher odds and safer", "higher odds, safer"])
def test_safer_picks_and_higher_odds_do_not_go_together(games, text):
    t = _Talk(games, FIVE).say(text)
    assert t.ask == "Likelier picks pay less, so the list can't be both. Say 'safer' or 'higher odds'."
    assert (t.kept["pending"]["choices"], t.kept["history"]) == (["safer", "higher odds"], [])


def test_higher_odds_are_higher_than_what_the_picks_are_worth(games):
    """Every pick of this list is worth 1.40 and more already, so that step would change nothing."""
    assert "Only 1 pick that fits is worth odds of 1.60 or more" in _Talk(games, FIVE).say("higher odds").ask


def test_a_word_that_fits_two_picks_is_asked_about(games):
    _seed_fixtures(games, [(711, "laliga", "711", "2026-12-20T18:00:00Z", "Real Betis", "Levante", 0.76, 0.14)])
    for text in ("remove Real", "replace the Real game"):
        t = _Talk(games, "Give me 6 football legs")
        before = list(t.p.selected["match"])
        t.say(text)
        assert t.ask == "That fits numbers 2 and 4. Which one do you mean? Say its number, for example 'replace number 2'."
        assert list(t.p.selected["match"]) == before


def test_a_search_that_shows_every_pick_has_no_more(games):
    t = _Talk(games, "Show me football predictions").say("2 more")
    assert t.ask.startswith("The list already has every pick that fits. Say 'make it 5' for the first five.") and t.kept["history"] == []


def test_the_numbers_are_those_of_the_picks_on_the_page(games):
    """A long search shows its first picks only, and "number 5" is none of three."""
    t = _Talk(games, "Show me football predictions")
    t.kept = {**t.kept, **E.drawn(t.p, 3)}
    assert t.say("remove number 5").ask == "The list has 3 picks, so there is no number 5."


@pytest.mark.parametrize(("request_", "text", "want", "markets"), [
    ("Give me 3 college legs", "only overs", "Auburn Gonzaga", ("points_over",)), ("Give me 3 college legs", "only unders", "Duke", ("points_under",)),
    ("Give me 2 college and 2 football legs", "only overs", "Auburn Gonzaga", ("overs", "points_over"))])
def test_overs_of_a_college_list_are_points(games, request_, text, want, markets):
    t = _Talk(games, request_).say(text)
    assert (t.list, t.c.markets) == (want, markets)


def test_no_button_for_more_than_an_accumulator_can_have(games):
    t = _Talk(games, FIVE)
    assert [n for n in (1, 5, 18, 19, 20) if "2 more" in CH.suggestions(t.c, n, None, t.kept["rows"])] == [1, 5, 18]


def test_a_league_that_was_removed_does_not_come_back(games):
    t = _Talk(games, FIVE).say("remove the Belgian games")
    assert (t.list, t.c.not_leagues) == ("Barcelona Madrid Inter Everton", ("belgium",))
    assert t.say("1 more").list == "Barcelona Madrid Inter Everton Arsenal"                               # Anderlecht is the likelier one


def test_a_pick_by_name_is_of_the_lists_own_markets(games):
    """Arsenal to win stands first in the app's own order, but this is a list of double chances."""
    t = _Talk(games, "Give me 3 double chance legs, any odds").say("add Arsenal")
    assert [k for k in t.p.selected["key"] if ":501:" in k] == ["epl:501:dc1x"]


def test_a_team_to_win_is_not_the_other_teams_win(games):
    t = _Talk(games, "Give me 2 legs from England")
    before = t.list
    t.say("add Getafe to win")
    assert (t.list, t.kept["history"]) == (before, [])
    assert "No other Getafe (Spain), match winner pick qualifies" in t.ask and "Getafe to win, at 8%" in t.ask


@pytest.mark.parametrize("text", [
    "remove NBA and give me 5 legs", "no draws, give me 4 legs", "without Belgium show me 5 football legs", "no NBA 5 legs", "without draws 5 legs",
    "no NBA, 5 legs today",
    "without draws build a 5 leg acca", "take 5 football legs", "i'll take 5 legs", "5 legs, don't include Belgium", "the best 5 picks", "3 legs"])
def test_a_whole_request_is_no_change(text):
    """In the box at the top: it starts a new list."""
    assert CH.is_change(text) is False


@pytest.mark.parametrize("text", [
    "remove 2 legs", "remove the last 2 picks", "delete 1 pick", "take out 2 legs", "take 2 legs off", "add 2 legs", "add 2 legs from Spain",
    "add 2 legs from Spain and 1 from Italy",
    "include 2 NBA legs", "plus 2 legs", "put 2 more legs", "replace the first 2 legs", "swap 2 legs", "keep 3 legs", "keep only the first 2 legs",
    "keep the best 3 picks",
    "make it 5 legs", "make it 3 picks", "change it to 3 legs", "reduce to 4 legs", "cut it down to 4 picks", "extend it to 7 legs", "reduce it to 3",
    "drop it to 3 legs",
    "2 legs more", "3 legs less", "two picks fewer", "one leg less", "only 3 legs", "just 3 picks", "remove the riskiest", "replace the weakest pick",
    "don't show me Belgium",
    "i don't want number 3", "i don't like the last one", "don't remove number 3", "remove Belgium and show me Spain", "no football, show me NBA picks",
    "i don't like these picks"])
def test_numbers_of_legs_that_belong_to_a_change(text):
    """In the box at the top too: the list stays, and no new one is made of "2 legs"."""
    assert CH.is_change(text)


def test_no_other_pick_is_said_only_when_one_is_missing(games):
    """A pick that is asked for by name and takes an emptied place is all that was wanted."""
    for text in ("replace 2 and 3 and add Arsenal", "number 3 is too risky, give me Arsenal", "without Real Madrid and add Arsenal"):
        t = _Talk(games, FIVE).say(text)
        assert "Arsenal" in t.list and "New: " in t.said and "No other" not in t.said, (text, t.said)
    t = _Talk(games, FIVE).say("without number 2 and add 2 from Italy")                     # only Napoli is left of Italy
    assert t.list == "Barcelona Brugge Inter Everton Napoli" and "No other pick qualifies." in t.said, t.said


@pytest.mark.parametrize(("text", "want"), [
    ("take the first 3", "Barcelona Madrid Brugge"), ("take 3 legs", "Barcelona Madrid Brugge"), ("i'll take the first 3", "Barcelona Madrid Brugge"),
    ("pick the first 3", "Barcelona Madrid Brugge"),
    ("take 2 more", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal"), ("take Arsenal for number 2", "Barcelona Brugge Inter Everton Arsenal"),
    ("take Arsenal instead of Madrid", "Barcelona Brugge Inter Everton Arsenal"), ("take tomorrow", "Barcelona Brugge Inter"),
    ("take Madrid out", "Barcelona Brugge Inter Everton"), ("take out Madrid", "Barcelona Brugge Inter Everton"), ("take number 3 off",
    "Barcelona Madrid Inter Everton"),
    ("take Madrid and Brugge out", "Barcelona Inter Everton"), ("take 2 legs off", "Barcelona Madrid Brugge"), ("can you take 2 out",
    "Barcelona Brugge Inter Everton")])
def test_take_something_and_take_something_out(games, text, want):
    """"Take the first 3" keeps them: only "take ... out" removes something."""
    assert _Talk(games, FIVE).say(text).list == want


@pytest.mark.parametrize(("text", "choices"), [
    ("take Madrid", ["replace number 2", "remove number 2", "only Real Madrid"]), ("take Arsenal", ["add Arsenal", "only Arsenal"]), ("take 3",
    ["make it 3", "replace number 3"])])
def test_take_is_asked_about_when_it_is_not_clear(games, text, choices):
    t = _Talk(games, FIVE).say(text)
    assert (t.kept["pending"]["choices"], t.kept["history"]) == (choices, [])


@pytest.mark.parametrize(("text", "want"), [
    ("remove Madrid and give me Arsenal", "Barcelona Brugge Inter Everton Arsenal"), ("remove Madrid, i want Arsenal", "Barcelona Brugge Inter Everton Arsenal"),
    ("remove number 3 and give me Arsenal", "Barcelona Madrid Inter Everton Arsenal"), ("remove Madrid and take Arsenal", "Barcelona Brugge Inter Everton Arsenal"),
    ("remove Madrid and give me one from Italy", "Barcelona Brugge Inter Everton Napoli"), ("remove number 3 and give me an NBA pick",
    "Barcelona Madrid Inter Everton Boston"),
    ("replace Madrid, i want Arsenal", "Barcelona Brugge Inter Everton Arsenal"), ("change number 3, give me Arsenal", "Barcelona Madrid Inter Everton Arsenal"),
    ("swap number 2 and give me an NBA pick", "Barcelona Brugge Inter Everton Boston"), ("replace Belgium and give me NBA", "Barcelona Madrid Inter Everton Boston"),
    ("replace Belgium, give me Spain", "Barcelona Madrid Inter Everton Valencia"), ("remove Belgium, give me Spain", "Barcelona Madrid Valencia"),
    ("remove Belgium and show me Spain", "Barcelona Madrid Valencia"), ("no Belgium, show me Spain", "Barcelona Madrid Valencia"),
    ("remove Madrid and show me tomorrow", "Barcelona Brugge Inter"),
    ("remove football and show me NBA", "Boston Miami"), ("remove football and add NBA", "Boston Miami"), ("no football, show me NBA picks", "Boston Miami"),
    ("no football but NBA", "Boston Miami"), ("no football only NBA", "Boston Miami"), ("without football, i want NBA", "Boston Miami"),
    ("football out, NBA in", "Boston Miami"),
    ("keep number 1 and 2 and give me new ones", "Barcelona Madrid Anderlecht Arsenal Napoli"), ("keep 1 and 2, i want other picks",
    "Barcelona Madrid Anderlecht Arsenal Napoli"),
    ("drop it to 3 legs", "Barcelona Madrid Brugge"), ("drop to 3", "Barcelona Madrid Brugge")])
def test_one_thing_out_and_another_one_asked_for(games, text, want):
    """What is asked for after "remove ..." is never taken out with it, and never forgotten."""
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.ask) == (want, None)


@pytest.mark.parametrize("words", ["don't show me {}", "don't give me {}", "don't include {}", "don't add {}", "i don't like {}", "i don\u2019t want {}",
    "do not pick {}", "i hate {}",
                                   "nothing from {}", "i don't want to see {}", "stay away from {}", "never pick {}"])
def test_what_is_not_wanted_goes(games, words):
    """Never the other way round, a list of only those."""
    assert _Talk(games, FIVE).say(words.format("Belgium")).list == "Barcelona Madrid Inter Everton Arsenal"
    assert _Talk(games, FIVE).say(words.format("Madrid")).list == "Barcelona Brugge Inter Everton Anderlecht"


@pytest.mark.parametrize("text", ["don't remove Madrid", "don't replace number 3", "don't take Madrid out", "do not change anything", "don't change it",
    "please don\u2019t remove the last one", "never drop Madrid"])
def test_a_change_that_is_not_wanted_changes_nothing(games, text):
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.kept["history"], t.ask) == ("Barcelona Madrid Brugge Inter Everton", [], None) and "Nothing was changed" in t.said


def test_picks_that_are_not_liked_are_changed(games):
    other = _Talk(games, FIVE).say("other picks").list
    for text in ("i don't like them", "i don't like these picks", "i don't want these", "i don't like the list"):
        assert _Talk(games, FIVE).say(text).list == other, text
    assert _Talk(games, FIVE).say("i don't like the last one").list == "Barcelona Madrid Brugge Inter Anderlecht"


TEN = "Give me 10 legs"                      # Leeds (80%) is number 10, Valencia (71%) is number 9


@pytest.mark.parametrize(("text", "want"), [
    ("remove the weakest", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Leeds"),
    ("remove the riskiest pick", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Leeds"),
    ("drop the least likely one", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Leeds"),
    ("take out the worst pick of the list", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Leeds"),
    ("remove the pick with the lowest chance", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Leeds"),
    ("i want the weakest out", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Leeds"),
    ("remove the weakest football pick", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Leeds"),
    ("remove the 2 weakest", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Leeds"),
    ("remove the riskiest two", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Leeds"),
    ("replace the weakest", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Leeds Boston"),
    ("without the weakest", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Leeds Boston"),
    ("replace the weakest with an NBA pick", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Leeds Boston"),
    ("remove the safest", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Napoli Valencia"),
    ("keep the safest 3", "Barcelona Madrid Leeds"), ("keep the 3 best picks", "Barcelona Madrid Leeds"), ("the best 3", "Barcelona Madrid Leeds"),
    ("only the strongest 3", "Barcelona Madrid Leeds"), ("give me the likeliest 3", "Barcelona Madrid Leeds"), ("keep the best", "Leeds"), ("top 3",
    "Barcelona Madrid Brugge")])
def test_the_weakest_and_the_safest_picks(games, text, want):
    """By the system's own chance, and not by their place in the list."""
    assert _Talk(games, TEN).say(text).list == want


def test_of_two_that_are_as_likely(games):
    """The later one is the weaker one."""
    t = _Talk(games, FIVE)
    for r in t.kept["rows"]:
        r["prob"] = 0.75
    assert t.say("remove the weakest").list == "Barcelona Madrid Brugge Inter"
    for r in t.kept["rows"]:
        r["prob"] = 0.75
    assert t.say("keep the best").list == "Barcelona"


def test_a_new_pick_that_is_less_likely_is_said(games):
    """The list had the likelier ones already: "replace the weakest" can make it weaker, and the page says so."""
    assert "The new pick is less likely than the one it replaces: 73% instead of 74%." in _Talk(games, FIVE).say("replace the weakest").said
    assert "The new picks are less likely than those they replace: from 72% instead of 74%." in _Talk(games, FIVE).say("replace the 2 weakest").said
    for first, text in ((TEN, "replace the weakest"), (FIVE, "replace number 5"), (FIVE, "remove the weakest"), (FIVE, "remove the weakest and add Arsenal")):
        assert "less likely" not in _Talk(games, first).say(text).said, text


def test_the_weakest_is_asked_about_or_refused(games):
    t = _Talk(games, TEN).say("remove the risky ones")
    assert (t.ask, t.kept["pending"]["fill"]) == ("How many of them?", "remove the {} weakest picks")
    assert t.say("2").list == "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal Leeds"
    t = _Talk(games, TEN).say("the weakest")
    assert t.ask.startswith("It is number 9, at 71%: Valencia vs Osasuna.") and t.kept["pending"]["choices"] == ["replace number 9", "remove number 9"]
    assert "The list has 10 picks" in _Talk(games, TEN).say("remove the 20 weakest").ask
    assert "The list has no NBA picks" in _Talk(games, FIVE).say("remove the weakest NBA pick").ask
    assert "make it 5" in _Talk(games, "show me predictions between 1.10 and 1.45").say("remove the weakest").ask
    for text in ("remove the lowest odds", "the best odds"):                                # of the prices, and not of the chances
        t = _Talk(games, FIVE).say(text)
        assert t.list == "Barcelona Madrid Brugge Inter Everton" and t.kept["history"] == [], text


@pytest.mark.parametrize(("text", "want"), [
    ("keep Spain", "Barcelona Madrid"), ("keep Madrid", "Madrid"), ("keep Madrid and Brugge", "Madrid Brugge"), ("keep only the Spanish games", "Barcelona Madrid"),
    ("keep 3 legs", "Barcelona Madrid Brugge"), ("keep Madrid and change the rest", "Madrid Anderlecht Arsenal Napoli Valencia"),
    ("keep Spain and replace the others", "Barcelona Madrid Anderlecht Arsenal Napoli"), ("keep number 1 and give me 4 others",
    "Barcelona Anderlecht Arsenal Napoli Valencia"),
    ("keep number 1 and give me 2 others", "Barcelona Anderlecht Arsenal"), ("keep number 1, other picks", "Barcelona Anderlecht Arsenal Napoli Valencia")])
def test_what_is_kept_by_name(games, text, want):
    t = _Talk(games, FIVE).say(text)
    assert t.list == want and "qualifies" not in t.said


def test_what_cannot_be_kept(games):
    for text, ask in (("keep Arsenal", "No pick of this list fits that"), ("keep the draws", "No pick of this list fits that"), ("keep asdf", "couldn't read 'keep asdf'")):
        t = _Talk(games, FIVE).say(text)
        assert ask in t.ask and t.kept["history"] == [], text
    for text in ("keep it", "keep everything", "keep the list"):
        t = _Talk(games, FIVE).say(text)
        assert (t.said, t.ask, t.kept["history"]) == ("Nothing was changed.", None, []), text


@pytest.mark.parametrize("text", ["give me one from Italy", "one from Italy", "take one from Italy", "i want a pick from Italy", "something from Italy",
    "an Italian pick", "i'd like an Italy pick"])
def test_one_of_a_kind_is_one_more(games, text):
    """And not a list of only those. "2 from Italy" is asked about: it can be both."""
    assert _Talk(games, FIVE).say(text).list == "Barcelona Madrid Brugge Inter Everton Napoli"
    assert _Talk(games, FIVE).say("2 from Italy").kept["pending"]["choices"] == ["add 2 from Italy", "only 2 from Italy"]


@pytest.mark.parametrize(("text", "want"), [
    ("change number 2 and 3, show me others", "Barcelona Inter Everton Anderlecht Arsenal"), ("replace number 3, show me another one",
    "Barcelona Madrid Inter Everton Anderlecht"),
    ("replace number 3 and give me another", "Barcelona Madrid Inter Everton Anderlecht"), ("remove number 3 and give me another one",
    "Barcelona Madrid Inter Everton Anderlecht"),
    ("no football, give me 1 NBA pick", "Boston"), ("great, now without Belgium", "Barcelona Madrid Inter Everton Arsenal"),
    ("don't remove Madrid, remove Barcelona", "Madrid Brugge Inter Everton"), ("don't change number 3, change number 4",
    "Barcelona Madrid Brugge Everton Anderlecht")])
def test_every_part_of_a_text_counts(games, text, want):
    assert _Talk(games, FIVE).say(text).list == want


def test_which_one_is_asked(games):
    for text, fill, answer, want in (("i don't like this one", "without number {}", "3", "Barcelona Madrid Inter Everton Anderlecht"),
                                     ("remove that pick", "remove number {}", "number 2", "Barcelona Brugge Inter Everton"),
                                     ("i don't want 2 legs from Spain", "without number {}", "2", "Barcelona Brugge Inter Everton Anderlecht")):
        t = _Talk(games, FIVE).say(text)
        assert t.ask.startswith("Which one") and t.kept["pending"]["fill"] == fill and t.kept["history"] == [], text
        assert t.say(answer).list == want, text
    for text, place in (("number 3", "3"), ("take number 3", "3"), ("the last one", "5"), ("the second one", "2")):
        t = _Talk(games, FIVE).say(text)
        assert t.kept["pending"]["choices"] == [f"replace number {place}", f"remove number {place}", f"keep number {place}"], text
    assert _Talk(games, FIVE).say("the last 2").kept["pending"]["choices"][1] == "remove numbers 4 and 5"


def test_no_more_picks_are_wanted(games):
    for text in ("don't add 2 more", "i don't want more", "don't add anything else", "no, i don't need any more picks"):
        t = _Talk(games, FIVE).say(text)
        assert (t.said, t.ask, t.kept["history"]) == ("Nothing was changed.", None, []), text


def test_a_refusal_has_the_users_own_words(games):
    """And not the ones that the app made of them ("without the Atlantis team")."""
    assert "I couldn't read 'i don't like the Atlantis team' as a change" in _Talk(games, FIVE).say("i don't like the Atlantis team").ask


@pytest.mark.parametrize(("text", "want"), [
    ("remove everything except Madrid", "Madrid"), ("remove all but number 3", "Brugge"), ("drop all but the first 2", "Barcelona Madrid"),
    ("delete all but Madrid and Brugge", "Madrid Brugge"),
    ("remove everything but Spain", "Barcelona Madrid"), ("remove all except 1 and 2", "Barcelona Madrid"), ("get rid of all the picks except the last one",
    "Everton"), ("remove every game but Madrid", "Madrid"),
    ("remove everything, keep Madrid", "Madrid"), ("remove everything but keep number 1", "Barcelona"), ("remove the rest, keep Madrid", "Madrid"),
    ("keep Madrid, remove the rest", "Madrid"),
    ("keep Madrid and drop the others", "Madrid"), ("keep number 1 and 2, drop the rest", "Barcelona Madrid"), ("only number 1 and 2, drop the rest",
    "Barcelona Madrid"), ("Madrid is good, remove the others", "Madrid"),
    ("i only want number 1 and 2", "Barcelona Madrid"), ("i only like number 1", "Barcelona"), ("only number 3", "Brugge"), ("only the last one", "Everton"),
    ("just number 1 and 4", "Barcelona Inter"),
    ("change all but number 3", "Brugge Anderlecht Arsenal Napoli Valencia"), ("replace everything except Madrid",
    "Madrid Anderlecht Arsenal Napoli Valencia"), ("change everything but Spain", "Barcelona Madrid Anderlecht Arsenal Napoli"),
    ("replace all except number 1 and 2", "Barcelona Madrid Anderlecht Arsenal Napoli"), ("change all the picks except number 1",
    "Barcelona Anderlecht Arsenal Napoli Valencia"),
    ("number 3 is fine, change the others", "Brugge Anderlecht Arsenal Napoli Valencia"), ("number 1 and 2 are good, replace the rest",
    "Barcelona Madrid Anderlecht Arsenal Napoli"),
    ("i like Madrid, change the others", "Madrid Anderlecht Arsenal Napoli Valencia"), ("i like number 1 and 2 but change the rest",
    "Barcelona Madrid Anderlecht Arsenal Napoli"),
    ("change the others but keep number 1", "Barcelona Anderlecht Arsenal Napoli Valencia"), ("change the rest, not Madrid",
    "Madrid Anderlecht Arsenal Napoli Valencia"),
    ("keep all but Madrid", "Barcelona Brugge Inter Everton"), ("keep everything except number 3", "Barcelona Madrid Inter Everton"),
    ("keep all except the last one", "Barcelona Madrid Brugge Inter"),
    ("keep the others, remove Madrid", "Barcelona Brugge Inter Everton"), ("remove Madrid, keep the rest", "Barcelona Brugge Inter Everton"),
    ("replace number 3 and keep the others", "Barcelona Madrid Inter Everton Anderlecht"),
    ("replace number 3, the rest is fine", "Barcelona Madrid Inter Everton Anderlecht"), ("the others are good, replace number 3",
    "Barcelona Madrid Inter Everton Anderlecht"),
    ("everything except Belgium", "Barcelona Madrid Inter Everton Arsenal"), ("any but Madrid", "Barcelona Brugge Inter Everton Anderlecht"),
    ("no team but Madrid", "Madrid"),
    ("remove everything except Madrid and add Arsenal", "Madrid Arsenal"), ("minus Madrid", "Barcelona Brugge Inter Everton Anderlecht"), ("minus number 3",
    "Barcelona Madrid Inter Everton Anderlecht"),
    ("no number 2", "Barcelona Brugge Inter Everton Anderlecht"), ("enough of Spain", "Brugge Inter Everton Anderlecht Arsenal")])
def test_what_stays_is_named(games, text, want):
    """"Remove everything except Madrid" keeps Madrid. Before, Madrid was the one pick that it took out."""
    t = _Talk(games, FIVE).say(text)
    assert (t.ask, t.list) == (None, want)


def test_the_rest_alone_is_asked_about(games):
    for text, fill, want in (("remove the rest", "keep number {}", "Barcelona Brugge"), ("drop the others", "keep number {}", "Barcelona Brugge"),
                             ("change the rest", "keep number {} and change the rest", "Barcelona Brugge Anderlecht Arsenal Napoli")):
        t = _Talk(games, FIVE).say(text)
        assert (t.ask, t.kept["pending"]["fill"], t.kept["history"]) == ("Which ones should stay? Say their numbers, for example '1 and 2'.", fill, []), text
        assert t.say("1 and 3").list == want, text


@pytest.mark.parametrize("text", [
    "number 3 is locked", "number 3 is not on SportyBet", "number 3 isn't on sportybet", "i can't find number 3 on SportyBet", "can't find number 3",
    "SportyBet doesn't have number 3", "sporty bet does not have number 3", "number 3 is not available",
    "number 3 has started", "number 3 already started", "the third one is suspended", "number 3 can't be found", "Brugge is locked",
    "SportyBet doesn't have the Brugge game", "Brugge is not on sportybet", "the Brugge match has already started",
    "number 3 is too risky", "number 3 looks risky", "number 3 is not safe", "number 3 is bad", "number 3 isn't good", "Brugge is too risky",
    "the Brugge game looks dangerous", "if number 3 is locked replace it",
    "number 3 is locked, replace it", "number 3 is too risky, give me another one", "Brugge is too risky, give me another",
    "number 3 is locked, give me a different one", "replace number 3, it is locked", "replace number 3, it's too risky",
    "replace number 3 because it is locked", "change number 3, it's not on sportybet", "number 3, change it", "swap number 3 since it has started",
    "i don't like number 3, change it", "i don't like Brugge, replace it",
    "i don't like number 3, give me another one", "Brugge is postponed, give me another one", "all good but number 3", "all fine but change number 3",
    "everything is good except Brugge"])
def test_a_pick_that_is_no_good_is_replaced(games, text):
    """Locked at the bookmaker, started already, or too risky in the user's eyes: another one takes its place."""
    t = _Talk(games, FIVE).say(text)
    assert (t.ask, t.list) == (None, "Barcelona Madrid Inter Everton Anderlecht")
    assert "%" not in t.said                                          # the rest of the list stays as it is: no "safer"


@pytest.mark.parametrize("text", [
    "number 3, 4 and 5 are locked", "3, 4 and 5 are locked", "3, 4, 5 locked", "number 3, number 4 and number 5 are not on sportybet",
    "SportyBet doesn't have number 3, 4 and 5", "i can't find 3, 4 and 5", "sportybet locked 3, 4 and 5",
    "3 and 4 and 5 are closed", "Brugge, Inter and Everton are locked", "the Brugge, Inter and Everton games are locked",
    "SportyBet has locked Brugge, Inter and Everton", "the last 3 are locked", "3 to 5 are locked", "remove 3, 4 and 5, they are locked and give me 3 more",
    "3, 4 and 5 are locked, replace them", "no. 3, 4 and 5 are locked"])
def test_several_picks_that_are_locked(games, text):
    """Each of them is replaced, not only those after the comma."""
    t = _Talk(games, FIVE).say(text)
    assert (t.ask, t.list) == (None, "Barcelona Madrid Anderlecht Arsenal Napoli")


@pytest.mark.parametrize("text", [
    "3 is locked", "3 locked", "#3 is locked", "no. 3 is locked", "no 3 is locked", "match 3 is closed", "the 3rd is locked", "number 3 is closed",
    "number 3 is closed on sporty", "sporty locked number 3", "sportybet lock number 3", "sportybet has locked Brugge",
    "sportybet locked the Brugge game", "number 3 is not showing", "number 3 is not showing on sportybet", "can't book number 3", "i can't bet on number 3",
    "i cannot play number 3", "i can't add number 3", "number 3 can't be added", "number 3 is greyed out",
    "number 3 has no odds", "no odds for number 3", "there are no odds for number 3", "number 3 is live already", "number 3 is playing now",
    "number 3 is over", "number 3 has been removed", "number 3 is blocked", "Brugge vs Genk is locked", "sporty has no odds for Brugge",
    "3 is locked too", "3 is locked as well", "also 3 is locked", "and 3 is locked", "3 is locked for now", "number 3 is locked at the moment",
    "only 3 is locked", "only number 3 is locked", "just number 3 is locked", "only Brugge is locked", "sportybet says 3 is locked",
    "it says number 3 is suspended", "i think 3 is locked", "locked: 3", "number 3 dey locked",
    "number 3 Brugge is locked", "number 3 (Brugge) is locked", "number 3 - Brugge is locked", "3. Brugge is locked", "3.Brugge is locked",
    "3) Brugge is locked", "3. Club Brugge to win is locked", "number 3 market is locked", "Brugge to win is locked"])
def test_other_words_for_a_locked_pick(games, text):
    t = _Talk(games, FIVE).say(text)
    assert (t.ask, t.list) == (None, "Barcelona Madrid Inter Everton Anderlecht")


@pytest.mark.parametrize("text", ["2 are locked", "two are locked", "2 legs are locked", "some are locked", "some of them are locked",
    "most of them are locked", "a few are locked", "remove the locked ones", "without the locked games", "replace the closed matches",
                                  "two of them are not on SportyBet", "SportyBet doesn't have some of them", "i can't find 2 of them"])
def test_which_ones_are_locked_is_asked(games, text):
    """The app can't see what SportyBet has closed. "2 are locked" is not number 2."""
    t = _Talk(games, FIVE).say(text)
    assert (t.ask, t.kept["history"]) == ("Which ones? Say their numbers, for example '2 and 4'.", []), t.ask
    t.say("3 and 4")
    assert (t.ask, len(t.list.split())) == (None, 3 if text.startswith("remove") else 5) and "Brugge" not in t.list and "Inter" not in t.list


@pytest.mark.parametrize("text", ["everything is locked except number 1 and 2", "all are locked but Barcelona and Madrid",
    "they are all locked except the first 2", "only 1 and 2 are open", "only number 1 and 2 are not locked", "only Barcelona and Madrid are on sportybet",
                                  "all of them are too risky except 1 and 2", "everything but number 1 and 2 is locked", "all except 1 and 2 are locked",
                                  "all but Barcelona and Madrid are locked",
                                  "everything except the first 2 is not on sportybet", "all of them but number 1 and 2 are too risky"])
def test_when_all_but_some_are_locked_those_stay(games, text):
    t = _Talk(games, FIVE).say(text)
    assert (t.ask, t.list) == (None, "Barcelona Madrid Anderlecht Arsenal Napoli")


@pytest.mark.parametrize(("text", "stays"), [("only 1 is open", "Barcelona"), ("only number 1 is open", "Barcelona"), ("all but 1 is locked", "Barcelona"),
    ("everything except 2 is locked", "Madrid")])
def test_when_all_but_one_are_locked_that_one_stays(games, text, stays):
    """One number with "is" is that pick. "All but 2 are locked" says how many, as the next test has it."""
    t = _Talk(games, FIVE).say(text)
    assert t.ask is None and stays in t.list and len(set(t.list.split()) & set("Barcelona Madrid Brugge Inter Everton".split())) == 1, (t.list, t.ask)
    assert len(t.list.split()) == 5


@pytest.mark.parametrize("text", ["only 2 are open", "only two of them are open", "all but 2 are locked", "all but two are locked",
    "only two are on sportybet", "sportybet has only 2 of them", "all except two picks are locked"])
def test_how_many_are_open_does_not_say_which(games, text):
    t = _Talk(games, FIVE).say(text)
    assert (t.ask, t.kept["history"]) == ("Which ones should stay? Say their numbers, for example '1 and 2'.", []), (t.ask, t.list)
    assert t.say("1 and 2").list == "Barcelona Madrid Anderlecht Arsenal Napoli"


@pytest.mark.parametrize("text", ["number 3 Madrid is locked", "3. Madrid is locked", "NBA is locked except Boston", "La Liga is too risky except Madrid",
    "all the Spanish games are locked except Madrid"])
def test_what_does_not_fit_together_is_asked_about(games, text):
    t = _Talk(games, FIVE).say(text)
    assert t.ask and (t.list, t.kept["history"]) == ("Barcelona Madrid Brugge Inter Everton", []), (t.list, t.said)


@pytest.mark.parametrize("text", ["they are all locked", "all are locked", "all of them are locked", "everything is locked",
    "these are all locked on SportyBet", "SportyBet doesn't have any of them", "nothing is open", "nothing is on sportybet", "none of them is open",
    "no game is open", "none of them is good", "none of them is on SportyBet"])
def test_when_all_are_locked_others_come(games, text):
    a, b = _Talk(games, FIVE).say(text), _Talk(games, FIVE).say("other picks")
    assert (a.ask, a.list, a.said) == (None, b.list, "All picks are new.")
    assert not {*a.list.split()} & {*"Barcelona Madrid Brugge Inter Everton".split()}


@pytest.mark.parametrize("text", ["can't see the list", "i can't find the list", "i can't find a booking code", "SportyBet doesn't have a code",
    "i can't book it", "they don't have money", "number 3 is over 2.5", "i can't play football", "no odds"])
def test_what_is_not_about_a_pick_replaces_nothing(games, text):
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.kept["history"]) == ("Barcelona Madrid Brugge Inter Everton", []) and t.ask, t.said


def test_a_match_that_is_played_later_is_not_over(games):
    """"Start over" is not a pick called "start" that is over, and a match that is played tonight is not one that runs already."""
    for text in ("Madrid is playing tonight", "Madrid playing tomorrow", "Madrid is live today", "Madrid live", "number 3 over", "Madrid is on today",
                 "Madrid is playing", "number 2 is playing", "picks with no odds", "Madrid with no odds"):
        t = _Talk(games, FIVE).say(text)
        assert "Madrid" in t.list and "Brugge" in t.list, (text, t.list, t.said)


@pytest.mark.parametrize(("text", "same"), [
    ("NBA is too risky", "without NBA"), ("football is too risky", "without football"), ("draws are too risky", "without draws"), ("double chance is bad",
    "without double chance"), ("Spain is too risky", "without Spain"),
    ("Spanish games are too risky", "without Spain"), ("La Liga is bad", "without La Liga"), ("SportyBet doesn't have La Liga", "without La Liga"),
    ("NBA is locked on SportyBet", "without NBA"), ("wins are not safe", "without wins"),
    ("number 3 and 4 are locked", "without number 3 and 4"), ("Madrid and Brugge are too risky", "without Madrid and Brugge"),
    ("number 3 is locked and number 4 too", "without number 3 and 4"), ("number 3 is locked, number 4 is locked", "without number 3 and 4"),
    ("number 3 is too risky, give me Arsenal", "replace number 3 with Arsenal"), ("number 3 is too risky, replace it with Arsenal",
    "replace number 3 with Arsenal"), ("number 3 is locked, remove it", "remove number 3"),
    ("number 3 is locked, take it out", "remove number 3"), ("remove number 3, it is locked", "remove number 3"), ("2 more and number 3 is locked",
    "2 more and without number 3"), ("number 1 is good but number 3 is too risky", "without number 3"),
    ("2 more, it's too short", "2 more"), ("odds under 1.35 are too low", "odds at least 1.35"), ("odds over 1.40 are too high", "odds at most 1.40"),
    ("3 legs is enough", "make it 3"), ("3 is enough", "make it 3"), ("tomorrow is good", "tomorrow"),
    ("tomorrow is fine", "tomorrow"), ("Spain is good but Italy is too risky", "without Italy"), ("Spain is good, Belgium is not", "without Belgium"),
    ("Madrid is cancelled, remove it", "remove Madrid"), ("too many, make it 3", "make it 3"),
    ("too many, 3 is enough", "make it 3"), ("too few, 2 more", "2 more"), ("not enough, 2 more", "2 more"), ("too risky, give me safer ones", "safer"),
    ("nice but too risky", "safer"), ("good but the odds are too low", "higher odds"),
    ("i prefer Arsenal to Madrid", "replace Madrid with Arsenal"), ("Arsenal is better than Madrid", "replace Madrid with Arsenal"),
    ("i'd rather have Arsenal than Madrid", "replace Madrid with Arsenal"), ("these are all bad", "other picks"),
    ("they are bad", "other picks"), ("looks good, 2 more", "2 more"), ("looks good but no Belgium", "without Belgium")])
def test_what_is_said_about_a_kind_or_a_pick(games, text, same):
    """"NBA is too risky" leaves the NBA out. Before, it asked for nothing else."""
    first = "Give me 4 legs: 2 NBA and 2 football" if "NBA" in text or "football" in text else FIVE
    a, b = _Talk(games, first).say(text), _Talk(games, first).say(same)
    assert (a.list, a.ask) == (b.list, b.ask)
    assert a.ask or a.c.to_dict() == b.c.to_dict()


@pytest.mark.parametrize("text", ["number 3 is good", "number 3 is safe", "Madrid is safe", "number 3 is not bad", "number 3 is not too risky",
    "football is good", "Spain is fine", "the others are fine", "keep the rest", "Madrid looks great",
                                  "number 1 and 2 are good", "number 3 is a good one", "all of them are good", "number 1 is open", "number 1 is not locked",
                                  "Madrid is on sportybet",
                                  "nothing is locked", "none of them is locked", "number 1 is still available"])
def test_what_is_good_stays(games, text):
    t = _Talk(games, FIVE).say(text)
    assert (t.said, t.ask, t.list, t.kept["history"]) == ("Nothing was changed.", None, "Barcelona Madrid Brugge Inter Everton", [])


@pytest.mark.parametrize("text", ["i'm not sure about {}", "i am not so sure about {}", "i have doubts about {}", "i'm worried about {}",
    "the odds of {} are too low", "{} pays too little", "{} has very low odds"])
def test_a_doubt_is_asked_about(games, text):
    t = _Talk(games, FIVE).say(text.format("number 3"))
    assert t.ask.startswith("Number 3 is Club Brugge vs Genk. What do you want to do with it?") and t.kept["history"] == []
    assert t.kept["pending"]["choices"] == ["replace number 3", "remove number 3", "keep number 3"]
    for x in ("Madrid", "Spain", "draws", "La Liga"):
        t = _Talk(games, FIVE).say(text.format(x))
        assert (t.list, t.kept["history"], [c.lower() for c in t.kept["pending"]["choices"]]) == ("Barcelona Madrid Brugge Inter Everton", [], [f"without {x.lower()}"]), x
    assert _Talk(games, FIVE).say("what about number 3?").kept["pending"]["choices"][0] == "replace number 3"


@pytest.mark.parametrize("text", ["is number 3 locked?", "is Madrid too risky?", "is number 3 good?", "is number 3 on SportyBet?", "are the odds too low?",
    "why is number 3 locked?", "what if number 3 is locked?"])
def test_a_question_about_a_pick_changes_nothing(games, text):
    t = _Talk(games, FIVE).say(text)
    assert t.ask.startswith("That reads like a question, so nothing was changed.") and t.kept["history"] == []


def test_what_is_too_much_or_not_enough(games):
    for text, same in (("too risky", "safer"), ("it's too risky", "safer"), ("this is too dangerous", "safer"), ("the odds are too high", "lower odds"), ("not safe enough", "safer"), ("too safe", "higher odds"),
                       ("the odds are too low", "higher odds"), ("odds too small", "higher odds"), ("too many legs", "fewer"), ("there are too many picks",
                       "fewer"), ("too long", "fewer"), ("it's too long", "fewer"),
                       ("shorten it", "fewer"), ("not enough legs", "more"), ("too short", "more"), ("the list is too short", "more"), ("extend it", "more"),
                       ("too many Spanish games", "fewer Spanish games"), ("there are too many Spanish games", "fewer Spanish games"), ("too much Spain",
                       "fewer Spain"), ("not enough NBA", "more NBA"), ("too few NBA picks", "more NBA picks")):
        a, b = _Talk(games, FIVE).say(text), _Talk(games, FIVE).say(same)
        assert (a.list, a.ask, a.said) == (b.list, b.ask, b.said), text
        assert b.ask or b.list != "Barcelona Madrid Brugge Inter Everton", same                 # it does something

