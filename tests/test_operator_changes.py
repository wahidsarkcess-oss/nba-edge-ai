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
                                      "Arsenal instead of Real Madrid", "I want Arsenal instead of the third one", "add Arsenal instead of number 3", "instead of number 3 give me Arsenal",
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
    "tomorrow": ("only tomorrow", "make it tomorrow", "tomorrow's games", "change it to tomorrow", "for tomorrow", "tomorrow instead", "tomorrow instead of today", "same list but tomorrow"),
    "at least 80%": ("80% or more", "minimum 80%", "only 80% and above", "not below 80%", "at least 80% chance", "likelier than 80%", "safer than 80%",
                     "at least 80% instead of 70%"),
    "odds of at least 1.4": ("higher odds than 1.4", "odds higher than 1.4", "at least 1.4 odds instead of 1.25"),
    "any odds": ("whatever the odds", "no odds limit", "at any odds"),
    "higher odds": ("bigger odds", "riskier", "more odds", "increase the odds", "better odds", "a bit riskier", "make it riskier", "higher odds please",
                    "I want higher odds", "bigger prices"),
    "safer": ("make it safer", "less risky", "lower odds", "safer picks please", "a bit safer", "I want safer picks", "smaller odds", "can you make it safer?",
              "is there anything safer?", "any safer picks?", "something safer", "same but safer", "the same list, but safer"),
    "other picks": ("something else", "different picks", "change them all", "new ones", "another list", "shuffle", "refresh", "other matches",
                    "give me different ones", "completely different", "replace all of them", "some other games", "are there other picks?", "do you have anything else?"),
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
    for text in CH.EXAMPLES:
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
    ("no NBA and 1 more", "Barcelona Madrid Brugge Inter Everton Anderlecht"), ("2 more and add Arsenal", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal"),
    ("1 more and no NBA", "Barcelona Madrid Brugge Inter Everton Anderlecht"),
])
def test_two_wishes_at_once(games, text, want):
    """None of them is left out, and the numbers are those of the list that the user sees."""
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.ask) == (want, None)
    assert t.say("undo").list == "Barcelona Madrid Brugge Inter Everton"                  # one change, whatever it was made of
    assert t.kept["history"] == []


@pytest.mark.parametrize(("text", "ask"), [
    ("2 more and make it 25", "1 to 20 selections"), ("safer and corners", "Corners is not a market"), ("2 more, 3 more and add Xyzzytown", "I don't know 'Xyzzytown' as a team, country or league, so nothing was changed."),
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
              "3 to 5", "instead of", "over", "1.5", "add", "2 more", "no draws and", "not the", "from 6 to 9pm"):
    for end in ("", "xyzzy"):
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
    assert t.say("2 and " * 500).ask.startswith("That is too long for a change.")


@pytest.mark.parametrize(("text", "want"), [
    ("i want to replace the second one", "Barcelona Brugge Inter Everton Anderlecht"), ("i want you to remove the second one", "Barcelona Brugge Inter Everton"),
    ("remove the first one and the last one", "Madrid Brugge Inter"), ("remove the first one and two", "Brugge Inter Everton"),
    ("please and now also add Arsenal", "Barcelona Madrid Brugge Inter Everton Arsenal"), ("the second one is postponed", "Barcelona Brugge Inter Everton Anderlecht")])
def test_polite_words_and_ordinal_numbers(games, text, want):
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.ask) == (want, None)


@pytest.mark.parametrize(("text", "want"), [
    ("Belgium instead of Spain", "Brugge Inter Everton Anderlecht"),                      # a third one from Belgium does not qualify
    ("La Liga instead of Belgium", "Barcelona Madrid Inter Everton Valencia"), ("evening games instead of afternoon", "Barcelona Madrid Inter Everton Anderlecht"),
    ("i want two more", "Barcelona Madrid Brugge Inter Everton Anderlecht Arsenal"), ("i want to add one from Spain", "Barcelona Madrid Brugge Inter Everton Valencia")])
def test_one_thing_for_another(games, text, want):
    t = _Talk(games, FIVE).say(text)
    assert (t.list, t.ask) == (want, None)


def test_one_thing_for_another_that_changes_nothing(games):
    t = _Talk(games, FIVE).say("5 legs instead of 7")
    assert t.ask == "The list is like that already, so nothing was changed." and t.kept["history"] == []
    assert _Talk(games, FIVE).say("1.4 odds instead of 1.25").ask == "Should odds of 1.4 be a minimum or a maximum, and per selection or combined?"
    assert _Talk(games, FIVE).say("over 1.5 instead of wins").list == "Barcelona Madrid Brugge Inter Everton"                       # none is stored
