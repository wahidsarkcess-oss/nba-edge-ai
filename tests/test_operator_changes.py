"""AI System Operator: changes to the list on the page ("without Belgium", "replace number 3", "2 more", "undo"). Made-up games
only; the page's own conversation is played through the same functions (``engine.talk_about``, ``change`` and ``drawn``)."""

import json
import re
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge.system_operator import changes as CH
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import names as NM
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
                        "without the Belgian league", "Without Belgium please", "ok, no Belgium", "no more Belgium"),
    "replace number 3": ("swap number 3", "change number 3", "replace the third one", "replace 3", "switch no 3", "replace pick 3", "change #3",
                         "without number 3", "number 3 is postponed", "number 3 was cancelled", "replace Real Madrid", "swap out the Real Madrid game",
                         "can you replace number 3?", "Replace number 3 with another one", "replace no. 3 please", "give me another one for number 3",
                         "change the 3rd pick", "replace leg 3", "I don't like number 3", "something else for number 3", "a different pick for number 3",
                         "a new pick instead of number 3", "the Real Madrid game is off", "Real Madrid was called off"),
    "remove number 3": ("take number 3 out", "delete the third one", "number 3 out", "remove 3", "drop number 3", "take out leg 3", "remove match 3",
                        "remove Real Madrid vs Sevilla"),
    "remove Real Madrid": ("Real Madrid out", "take Real Madrid out", "Real Madrid off", "delete the Real Madrid game"),
    "remove Belgium": ("Belgium out", "take Belgium out", "Belgium off", "remove the Belgian games", "remove Belgium for good"),
    "replace number 3 with Arsenal": ("Arsenal instead of number 3", "Arsenal for number 3", "swap number 3 for Arsenal", "replace Real Madrid with Arsenal",
                                      "Arsenal instead of Real Madrid", "I want Arsenal instead of the third one", "add Arsenal instead of number 3"),
    "2 more": ("two more", "add 2", "add 2 more", "another 2", "another two picks", "give me 2 more", "2 extra legs", "a couple more",
               "add two more picks please", "2 more legs", "I want 2 more", "2 additional picks", "put 2 more in"),
    "1 more": ("one more", "another one", "another", "add one", "add one more", "one more leg", "add another leg", "give me one more"),
    "1 fewer": ("one less", "1 less", "one fewer pick", "1 leg less"),
    "make it 3": ("only 3", "cut it down to 3", "keep the first 3", "top 3", "3 picks only", "reduce it to 3", "make it three", "just 3 picks",
                  "make it 3 legs", "only the first three", "change it to 3"),
    "make it 7": ("7 legs", "I want 7 legs", "increase it to 7", "make it 7 picks", "extend it to 7 legs", "I want 7", "give me 7 picks"),
    "add Arsenal": ("include Arsenal", "also Arsenal", "add the Arsenal game", "put Arsenal in", "Arsenal too", "add Arsenal please", "plus Arsenal"),
    "2 more NBA": ("add 2 NBA", "two more NBA picks", "2 NBA more", "add 2 NBA games", "another 2 NBA picks", "2 more from the NBA"),
    "only NBA": ("NBA only", "just NBA", "only NBA picks", "NBA", "only basketball"),
    "only La Liga": ("La Liga only", "just La Liga", "only La Liga games"),
    "tomorrow": ("only tomorrow", "make it tomorrow", "tomorrow's games", "change it to tomorrow", "for tomorrow", "tomorrow instead"),
    "at least 80%": ("80% or more", "minimum 80%", "only 80% and above", "not below 80%", "at least 80% chance"),
    "any odds": ("whatever the odds", "no odds limit", "at any odds"),
    "higher odds": ("bigger odds", "riskier", "more odds", "increase the odds", "better odds", "a bit riskier", "make it riskier", "higher odds please",
                    "I want higher odds", "bigger prices"),
    "safer": ("make it safer", "less risky", "lower odds", "safer picks please", "a bit safer", "I want safer picks", "smaller odds"),
    "other picks": ("something else", "different picks", "change them all", "new ones", "another list", "shuffle", "refresh", "other matches",
                    "give me different ones", "completely different", "replace all of them", "some other games"),
    "10 odds": ("make it 10 odds", "I want 10 odds", "10 odds instead"),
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
