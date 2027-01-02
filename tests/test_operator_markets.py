"""AI System Operator: markets that the app does not have are refused by name, never filled with other picks, and markets can be left
out of a request ("no double chance"). The reading of texts only; nothing here needs a database."""

import pytest

from nba_edge.system_operator import parser as P


@pytest.mark.parametrize(("name", "texts"), [
    ("Handicap", ("Give me 5 football handicap legs", "Give me 5 NBA handicap picks", "Give me 5 NBA spreads", "Give me 5 Asian handicap legs",
                  "Give me 5 picks against the spread", "Give me 5 college point spreads")),
    ("Correct score", ("Give me 5 football correct score legs", "Give me 5 exact score picks")),
    ("Odd or even", ("Give me 5 odd/even picks", "Give me 5 football legs odd or even")),
    ("Win either half", ("Give me 5 football legs win either half",)),
    ("Second half", ("Give me 5 football second half picks", "Give me 5 football legs highest scoring half")),
    ("Clean sheet", ("Give me 5 football clean sheet picks", "Give me 5 football legs win to nil")),
    ("Goalscorer", ("Give me 5 football goalscorer picks", "Give me 5 anytime scorer legs", "Give me 5 first goal scorer picks")),
    ("Multigoal", ("Give me 5 football multigoals", "Give me 5 multi-goal legs")),
    ("1UP or 2UP", ("Give me 5 football legs 2up", "Give me 5 1UP legs")),
    ("Shots on target", ("Give me 5 football shots on target legs",)),
    ("Offside", ("Give me 5 football offsides",)), ("Penalty", ("Give me 5 football penalty legs",)),
    ("Player prop", ("Give me 5 NBA player props", "Give me 5 player points picks", "Give me 5 NBA double double legs")),
    ("Quarter", ("Give me 5 NBA quarter winners", "Give me 5 NBA first quarter picks")),
    ("Both Teams To Score: No", ("Give me 5 NG legs",)), ("Corners", ("Give me 5 legs corners",)),
])
def test_a_market_the_app_does_not_have_is_refused_by_name(name, texts):
    """Until now most of these gave the ordinary picks, without a word that the market was not understood."""
    for text in texts:
        r = P.parse(text)
        assert not r.ok, text
        assert r.clarification.startswith(f"{name} is not a market in the stored predictions, so no selections can be given for it and no "
                                          "other market was used instead."), (text, r.clarification)
        assert "refers to" not in r.clarification, text                                      # the number beside it is understood


@pytest.mark.parametrize("text", ["Give me 4 legs where the favourite cleared the spread", "Give me 5 picks from the quarter finals",
                                  "Give me 5 football legs under 5.5 goals", "Give me 5 legs with the best odds"])
def test_words_that_only_look_like_such_a_market(text):
    assert "is not a market" not in (P.parse(text).clarification or "")


def test_totals_are_another_word_for_over_under():
    def markets(text):
        r = P.parse(text)
        assert r.ok, r.clarification
        return r.constraints.markets
    assert markets("Give me 5 football totals") == markets("Give me 5 football total goals picks") == ("over_under",)
    assert markets("Give me 5 college totals") == markets("Give me 5 college total points picks") == ("points",)
    for text in ("Give me 5 legs over 2.5 total goals", "Give me 5 picks with total goals over 2.5"):       # only the line that is named
        assert markets(text) == ("goals_o25",)
    for text in ("Give me 5 NBA totals", "Give me 5 NBA total points picks", "Show me NBA points totals"):
        assert P.parse(text).clarification.startswith(P.NBA_TOTALS), text


def test_the_first_half_has_one_line():
    for text in ("Give me 5 football first half picks", "Give me 5 NBA first half winners", "Show me first half picks"):
        assert P.parse(text).clarification.startswith("First-half picks are only over 0.5 goals."), text
    for text in ("Give me 4 first half over 0.5 goals legs", "Give me 4 first half over under picks"):
        assert P.parse(text).constraints.markets == ("goals_h1o05",), text


@pytest.mark.parametrize(("text", "market"), [
    ("Give me 5 GG legs", "btts"), ("Give me 5 legs GG", "btts"), ("Give me 5 legs wins", "win"), ("Give me 5 legs only wins", "win"),
    ("Give me 5 match winners", "win"), ("Give me 5 over 1.5 legs", "goals_o15"),
])
def test_markets_by_their_usual_names(text, market):
    c = P.parse(text).constraints
    assert (c.markets, c.count) == ((market,), 5)


@pytest.mark.parametrize(("text", "out"), [
    ("Give me 5 legs no double chance", ("double_chance",)), ("Give me 5 legs without draws", ("draw",)), ("Give me 5 legs no overs", ("overs",)),
    ("Give me 5 legs without over 1.5", ("goals_o15",)), ("Give me 5 legs no under 5.5 goals", ("goals_u55",)), ("Give me 5 legs without wins", ("win",)),
    ("Give me 5 college legs no overs", ("points_over",)), ("Give me 5 legs excluding GG", ("btts",)),
])
def test_markets_to_leave_out(text, out):
    r = P.parse(text)
    assert r.ok, r.clarification
    assert (r.constraints.not_markets, r.constraints.count) == (out, 5)


@pytest.mark.parametrize(("text", "out", "only"), [
    ("Give me 5 football legs without draws and Arsenal", ("epl:Arsenal",), ()), ("Give me 5 football legs without Arsenal and draws", ("epl:Arsenal",), ()),
    ("Give me 5 football legs no draws and no Arsenal", ("epl:Arsenal",), ()), ("Give me 5 football legs no draws and Arsenal only", (), ("epl:Arsenal",)),
    ("Give me 5 football legs without draws and only Arsenal", (), ("epl:Arsenal",)), ("Give me 5 football legs no draws, Arsenal", (), ("epl:Arsenal",)),
])
def test_what_follows_a_left_out_market(text, out, only):
    """"And Arsenal" is left out too, "and only Arsenal" is asked for."""
    c = P.parse(text).constraints
    assert (c.not_markets, c.not_teams, c.teams) == (("draw",), out, only)


@pytest.mark.parametrize("words", [
    "without {}", "no {}", "don't show me {}", "don't give me {}", "don't include {}", "don't add any {}", "don't put {}", "don't pick {}", "don't use {}", "dont give me {}",
    "don't play {}", "do not include {}", "i don't want {}", "i don't like {}", "i don't need {}", "i don't trust {}", "i do not want {}", "i really don't want any {}",
    "i don't want to see {}", "please don't include any {}", "don\u2019t include {}", "i don\u2019t want {}", "never pick {}", "i hate {}", "nothing from {}", "none from {}",
    "i don't want anything from {}", "i don't bet on {}", "i'm not interested in {}", "stay away from {}", "leave {} out", "leave out {}", "keep {} out", "take {} out",
])
def test_what_is_not_wanted_is_left_out(words):
    """Never the other way round. An iPhone types a curved apostrophe."""
    def read(what):
        r = P.parse(f"Give me 5 legs, {words.format(what)}")
        assert r.ok and r.constraints.count == 5, r.clarification
        return r.constraints
    c = read("Belgium")
    assert (c.not_leagues, c.leagues, c.sports) == (("belgium",), (), ("NBA", "Soccer"))
    c = read("Arsenal")
    assert (c.not_teams, c.teams) == (("epl:Arsenal",), ())
    c = read("draws")
    assert (c.not_markets, c.markets) == (("draw",), ())
    assert read("NBA").sports == ("Soccer",)


@pytest.mark.parametrize("words", ["no {}, {} or {}", "without {}, {} or {}", "don't give me {}, {} or {}", "i hate {}, {} or {}", "no {}, no {} and no {}", "no {} or {} or {}",
                                   "without {}, {} and {}", "don't show me {}, {} and {}", "neither {} nor {} nor {}"])
def test_every_one_of_a_list_is_left_out(words):
    """"No draws, overs or NBA" are three things, and not draws alone."""
    for things in (("draws", "Belgium", "NBA"), ("NBA", "Belgium", "draws"), ("Belgium", "draws", "college or NBA"), ("Belgium", "NBA", "draws")):
        c = P.parse(f"Give me 5 legs, {words.format(*things)}").constraints
        assert (c.sports, c.leagues, c.markets, c.not_leagues, c.not_markets) == (("Soccer",), (), (), ("belgium",), ("draw",)), things


@pytest.mark.parametrize("noun", ["games from the {}", "picks from {}", "any matches in {}", "{} games", "anything from {}", "one from {}", "teams that are in {}"])
def test_what_is_not_wanted_has_a_noun_before_it(noun):
    for no in ("no", "without", "not", "i don't want", "i never bet on", "don't give me"):
        if (no, noun) == ("without", "one from {}"):
            continue                                                 # which one? Nobody says that
        text = f"Give me 5 legs, {no} {noun.format('Belgium')}"
        c = P.parse(text).constraints
        assert (c.not_leagues, c.leagues, c.sports) == (("belgium",), (), ("NBA", "Soccer")), text


def test_limits_with_no_are_the_right_way_round():
    def read(text):
        r = P.parse(f"Give me 5 legs, {text}")
        assert r.ok, r.clarification
        return r.constraints
    for no in ("nothing", "i don't want anything", "don't give me anything", "no picks", "none", "never", "not", "i don't want games",
               "anything but", "everything except", "all but"):
        assert (read(f"{no} under 1.3 odds").min_odds, read(f"{no} under 1.3 odds").max_odds) == (1.3, None), no
        assert read(f"{no} over 1.5 odds").max_odds == 1.5, no
        assert read(f"{no} below 75%").min_prob == 0.75, no


@pytest.mark.parametrize("no", ["don't give me", "don\u2019t show me", "i don't want", "never give me", "don't pick", "i wouldn't take"])
def test_a_limit_with_dont(no):
    """"Don't give me more than 1.5 odds" is the largest odds, not the smallest."""
    def read(text):
        r = P.parse(f"Give me 5 legs, {no} {text}")
        assert r.ok, r.clarification
        return r.constraints.min_odds, r.constraints.max_odds, r.constraints.min_prob
    assert read("more than 1.5 odds")[1] == 1.5
    assert read("less than 1.3 odds")[:2] == (1.3, None)
    assert read("less than 75%")[2] == 0.75


def test_other_words_with_dont():
    def read(text):
        r = P.parse(text)
        assert r.ok, r.clarification
        return r.constraints
    c = read("Give me 5 safe legs, i don't want to lose")
    assert (c.sports, c.markets, c.not_markets) == (("NBA", "Soccer"), (), ())
    assert read("Give me 5 legs, don't give me odds below 1.3").min_odds == 1.3
    assert read("Give me 5 legs, don't show me picks under 75%").min_prob == 0.75
    assert read("Give me 5 legs, don't give me more than 2 per market").max_per_market == 2
    assert read("Give me 5 legs, i don't want any before 6pm").clock == read("Give me 5 legs after 6pm").clock == (18 * 60, 6 * 60)
    assert read("Give me 5 legs, nothing after 9pm").clock == read("Give me 5 legs before 9pm").clock == (0, 21 * 60)
    assert read("Give me 5 legs and don't forget Arsenal").teams == ("epl:Arsenal",)
    for text in ("Give me 5 legs, don't include tomorrow", "Give me 5 legs, don't give me evening games"):
        assert P.parse(text).clarification.startswith("I can't leave out a day or a time of day."), text
    for text in ("Give me 5 legs, don't exclude Belgium", "Give me 5 legs, don't leave out Arsenal", "Give me 5 legs, don't skip draws"):
        assert "Please say only what you want, or what to leave out" in P.parse(text).clarification, text


def test_what_cannot_be_left_out_is_said():
    for text, says in (("Give me 5 over 1.5 legs without over 1.5", "both asked for and left out"),
                       ("Give me 5 legs no college winners", "Winners can only be left out all together."),
                       ("Give me 5 legs not tomorrow", "I can't leave out a day or a time of day."),          # not read as "tomorrow"
                       ("Give me 5 legs no evening games", "I can't leave out a day or a time of day.")):
        assert says in P.parse(text).clarification, text
    assert P.parse("Give me 5 legs no odds below 1.3").constraints.min_odds == 1.3
    assert P.parse("Give me 5 legs not before 6pm").constraints.clock[0] == 18 * 60


def test_numbers_for_each_country():
    c = P.parse("Give me 2 from Italy and 2 from Spain").constraints
    assert (c.count, c.name_counts) == (4, (("league:serie_a+serie_b", 2), ("league:laliga+laliga2", 2)))
    assert P.parse("Give me 5 legs without Arsenal vs Everton").constraints.not_teams == ("epl:Arsenal", "epl:Everton")


def _asks(text):
    """What a request asks for, without what only says which of it are the defaults."""
    r = P.parse(text)
    return r.clarification or {k: v for k, v in r.constraints.to_dict().items() if k != "defaults_used"}


THINGS = (("NBA", "sport"), ("La Liga", "league"), ("Arsenal", "team"), ("Spain", "country"), ("draws", "market"))


@pytest.mark.parametrize("said", ["any {noun} but {x}", "every {noun} but {x}", "all {noun}s but {x}", "any {noun} except {x}", "all {noun}s except {x}", "every {noun} apart from {x}", "all {noun}s other than {x}",
                                  "everything but {x}", "everything except {x}", "anything except for {x}", "all but {x}", "all games but {x}", "any pick except {x}", "enough of {x}", "i had enough of {x}"])
def test_everything_but(said):
    """"Any league but La Liga" leaves La Liga out. Before, it was the only league of the list."""
    for x, noun in THINGS:
        text = said.format(x=x, noun=noun).replace("countrys", "countries")
        assert _asks(f"5 legs, {text}") == _asks(f"5 legs without {x}"), text


@pytest.mark.parametrize("no", ["never", "none", "nothing", "no any", "nothing more from", "never any"])
def test_short_words_for_no(no):
    """"5 legs, never Arsenal" and "5 legs, nothing NBA" gave a list of only those before."""
    for x, _noun in THINGS:
        assert _asks(f"5 legs, {no} {x}") == _asks(f"5 legs without {x}"), (no, x)


@pytest.mark.parametrize("said", ["nothing but {x}", "nothing except {x}", "no {noun} but {x}", "no {noun} except {x}", "no {noun}s other than {x}", "no other {noun} than {x}", "without any {noun} but {x}", "none but {x}",
                                  "remove everything except {x}", "remove all but {x}", "drop everything but {x}", "get rid of all {noun}s except {x}", "without anything but {x}", "ignore everything but {x}", "skip all {noun}s except {x}",
                                  "leave out everything except {x}", "exclude everything apart from {x}", "i don't want anything but {x}", "don't show me anything except {x}", "don't give me any {noun} other than {x}"])
def test_nothing_but(said):
    """And the other way round: these ask for that alone."""
    for x, noun in THINGS:
        text = said.format(x=x, noun=noun).replace("countrys", "countries")
        assert _asks(f"5 legs, {text}") == _asks(f"5 legs, only {x}"), text


def test_but_starts_something_else_too():
    assert _asks("5 legs, all games but only NBA") == _asks("5 legs, only NBA")
    assert _asks("5 NBA legs but no more than 1.5 odds each") == _asks("5 NBA legs, no more than 1.5 odds each")
    assert _asks("5 legs, no draws but at least 75%") == _asks("5 legs without draws, at least 75%")
    assert _asks("5 legs, no more than 2 days") == _asks("5 legs, max 2 days")
    assert _asks("5 legs from any league but at night") == _asks("5 legs at night")
    assert _asks("5 legs, all but at least 1.4 odds") == _asks("5 legs, at least 1.4 odds")


@pytest.mark.parametrize("text", ["5 legs, not too many draws", "5 legs without too much NBA", "5 legs, last time there were too many draws", "5 football legs, not so many draws"])
def test_too_many_of_something_is_asked_about(text):
    """The list can't go by "not too many", and before, these gave a list of nothing else."""
    assert "how many you want of each" in _asks(text)


@pytest.mark.parametrize("text", [
    "5 legs but NBA is locked", "5 legs, draws are locked", "4 legs, all from Spain are locked", "5 NBA legs, football is locked",
    "give me 5 legs, SportyBet doesn't have La Liga", "5 legs, wins are too risky", "NBA is too risky, give me 5 football legs",
    "football is closed on sporty, 5 legs", "5 legs, NBA is not on sportybet", "sportybet has locked college, give me 5 legs", "5 legs, they locked Arsenal",
    "5 legs, no odds for draws", "give me 5 legs, i can't find La Liga on sportybet", "5 legs, Arsenal has started", "5 legs, draws are bad",
    "5 legs, overs aren't safe", "5 legs, Spain isn\u2019t available"])
def test_what_is_said_to_be_closed_or_bad_is_asked_about(text):
    """Before, "5 legs but NBA is locked" gave five NBA picks."""
    assert "as 'without ...'" in _asks(text)


@pytest.mark.parametrize("text", [
    "give me 5 legs that are not locked on sportybet", "give me 5 legs SportyBet has not locked", "5 legs that SportyBet hasn\u2019t closed yet",
    "5 legs not too risky", "show me 5 picks that are risky", "5 legs that are locked", "5 legs, overs are good", "5 safe legs, nothing too risky",
    "5 legs that have not started", "5 legs that are available on SportyBet", "5 legs where the total is over 2.5", "5 legs, NBA is good",
    "5 legs without NBA", "5 legs from Spain"])
def test_what_is_said_of_the_whole_list_is_not(text):
    assert P.parse(text).clarification is None
