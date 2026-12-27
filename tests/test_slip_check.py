"""A pasted slip beside the app's matches (nba_edge/slip_check.py): which match each pick is, and which number belongs to it.

Invented matches of well-known teams, with the names that the free score feed has for them. No test uses the network."""

from __future__ import annotations

import ast
import dataclasses
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from nba_edge import share
from nba_edge import slip_check as K
from nba_edge import slip_text as T
from nba_edge.db import get_connection

NOW = datetime(2026, 12, 27, 10, tzinfo=UTC)                  # a Sunday, 10:00 in Ghana


def _game(key: str, home: str, away: str, hours: float = 30, **more) -> K.Game:
    league, gid = key.split(":")
    return K.Game(league, gid, home, away, pd.Timestamp(NOW) + pd.Timedelta(hours=hours), **more)


GAMES = [
    _game("epl:1", "Arsenal", "Everton"), _game("epl:2", "Manchester City", "Tottenham Hotspur", 28),
    _game("epl:3", "Nottingham Forest", "Manchester United", 52), _game("epl:4", "Wolverhampton Wanderers", "Brighton & Hove Albion", 54),
    _game("laliga:1", "Real Madrid", "Real Sociedad"), _game("laliga:2", "Atlético Madrid", "Barcelona", 50),
    _game("laliga:3", "Real Betis", "Athletic Club", 51), _game("ligue1:1", "Paris Saint-Germain", "Lyon"),
    _game("ligue1:2", "Paris FC", "Nice", 31), _game("bundesliga:1", "FC Cologne", "Bayern Munich"),
    _game("bundesliga:2", "Borussia Mönchengladbach", "Borussia Dortmund", 33), _game("scot_prem:1", "Dundee", "Celtic"),
    _game("scot_prem:2", "Dundee United", "Rangers", 29), _game("serie_a:1", "Internazionale", "AC Milan"),
    _game("saudi:1", "Al Nassr", "Al Hilal"), _game("nations:1", "South Korea", "Ghana"), _game("nba:1", "BOS", "LAL", 14),
    _game("nba:2", "LAC", "NYK", 17), _game("nba:3", "BKN", "DEN", 15), _game("nba:4", "GSW", "PHI", 16),
    _game("ncaab:1", "Duke Blue Devils", "North Carolina Tar Heels", 12, total_line=152.5),
    _game("ncaab:2", "UConn Huskies", "NC State Wolfpack", 13), _game("atp:1", "Carlos Alcaraz", "Jannik Sinner", 20),
    _game("atp:2", "Francisco Cerundolo", "Juan Manuel Cerundolo", 21), _game("nfl:1", "New York Giants", "Dallas Cowboys", 10),
    _game("nhl:1", "New York Rangers", "Boston Bruins", 13)]
KNOWN = [("epl", "Chelsea"), ("laliga", "Levante"), ("nba", "DET")]           # teams with no match in these weeks


def _fixtures(*more: K.Game, games=GAMES) -> K.Fixtures:
    return K.Fixtures([*games, *more], KNOWN)


FIX = _fixtures()


def _row(key: str, prob: float, side: str = "", price: float | None = None, market: str = "") -> dict:
    """A row of the app's pool, as ``accumulator.pool`` has it."""
    match, _, code = key.rpartition(":")
    g = next(g for g in GAMES if g.key == match)
    football = g.sport == "Soccer"
    names = f"{g.home} vs {g.away}" if football or g.sport == "Tennis" else f"{g.away} @ {g.home}"
    return {"key": key, "match_key": match, "sport": g.sport, "competition": g.competition, "t": g.t, "prob": prob, "match": names,
            "market": market or side or code, "side": side or code, "price": float("nan") if price is None else price, "source": "model",
            "value": float("nan"), "beats_market": None, "neutral": 0}


ARSENAL = {"home": .62, "dc1x": .84, "dc12": .77, "o05": .93, "o15": .80, "o25": .58, "u35": .74, "u45": .88, "u55": .95, "btts": .55,
           "h1o05": .73}
POOL = [*(_row(f"epl:1:{side}", p) for side, p in ARSENAL.items()), _row("epl:2:o15", .81), _row("epl:2:o25", .61),
        _row("nba:1:pick", .64, "home", 1.55), _row("nba:3:pick", .71, "away", 1.40), _row("ncaab:1:points", .72, "over145.5"),
        _row("atp:1:pick", .55, "away", 1.90), _row("nhl:1:pick", .58, "home", 1.70), _row("laliga:1:o15", .78)]
RESULTS = {"p_home": .60, "p_draw": .25, "p_away": .15}
ODDS = pd.DataFrame([{"league": "epl", "game_id": "1", **RESULTS, "goals": 2.7}, {"league": "epl", "game_id": "2", **RESULTS, "goals": 3.4},
                     {"league": "serie_a", "game_id": "1", **RESULTS, "goals": None}])
NBA_ODDS = pd.DataFrame([{"game_id": "1", "p_home": .66, "total_mu": 224.5, "spread_mu": 4.0},
                         {"game_id": "2", "p_home": .45, "total_mu": None, "spread_mu": None}])
NUMBERS = K.Numbers.of(pd.DataFrame(POOL), ODDS, NBA_ODDS)


def _check(text: str, fixtures: K.Fixtures = FIX, numbers: K.Numbers = NUMBERS, now: datetime = NOW, **kw) -> K.Report:
    return K.check(text, fixtures, numbers, now, **kw)


def _one(text: str, *args, **kw) -> K.Checked:
    leg, = _check(text, *args, **kw).legs
    return leg


# ---------------------------------------------------------------- whose match it is
SAME = {
    "epl:1": ["Arsenal|Everton", "ARSENAL FC|everton fc", "Arsenal (ENG)|Everton"],
    "epl:2": ["Man City|Spurs", "Manchester City FC|Tottenham", "Man. City|Tottenham Hotspur FC"],
    "epl:3": ["Nottm Forest|Man United", "Forest|Man Utd", "Nottingham Forest|Manchester United"],
    "epl:4": ["Wolves|Brighton", "Wolverhampton|Brighton and Hove Albion"],
    "laliga:1": ["Real Madrid CF|Sociedad", "R. Madrid|R. Sociedad", "Real Madrid|Real Sociedad San Sebastian"],
    "laliga:2": ["Atletico|Barca", "Atl. Madrid|FC Barcelona", "Atlético de Madrid|Barcelona"],
    "laliga:3": ["Betis|Athletic Bilbao", "Real Betis Balompie|Ath Bilbao"],
    "ligue1:1": ["PSG|Olympique Lyonnais", "Paris SG|Lyon", "Paris St-Germain|Olympique Lyon"],
    "ligue1:2": ["Paris FC|OGC Nice"],
    "bundesliga:1": ["1. FC Köln|FC Bayern München", "Koln|Bayern", "FC Koln|Bayern Munich"],
    "bundesliga:2": ["M'gladbach|Dortmund", "Gladbach|BVB", "Borussia Monchengladbach|B. Dortmund"],
    "scot_prem:1": ["Dundee FC|Celtic FC", "Dundee|Celtic Glasgow"],
    "scot_prem:2": ["Dundee Utd|Glasgow Rangers", "Dundee United|Rangers FC"],
    "serie_a:1": ["Inter|Milan", "Inter Milan|AC Milan"],
    "saudi:1": ["Al-Nassr|Al-Hilal", "Al Nassr FC|Al Hilal SFC", "Al-Nassr Riyadh|Al-Hilal Riyadh"],
    "nations:1": ["Korea Republic|Ghana", "South Korea|Ghana"],
    "nba:1": ["Celtics|Lakers", "Boston Celtics|LA Lakers", "BOS|LAL", "Boston|Los Angeles Lakers"],
    "nba:2": ["Clippers|Knicks", "LA Clippers|New York Knicks", "LAC|NYK"],
    "nba:3": ["Nets|Nuggets", "Brooklyn|Denver", "BKN|DEN"],
    "nba:4": ["Warriors|76ers", "Golden State|Philadelphia", "GSW|Sixers"],
    "ncaab:1": ["Duke|North Carolina", "Duke Blue Devils|North Carolina Tar Heels"],
    "ncaab:2": ["UConn|NC State", "Connecticut|N.C. State", "Connecticut Huskies|North Carolina State"],
    "atp:1": ["Alcaraz|Sinner", "C. Alcaraz|J. Sinner", "Alcaraz C.|Sinner J.", "Carlos Alcaraz|Jannik Sinner"],
    "atp:2": ["F. Cerundolo|J. Cerundolo"],
    "nfl:1": ["NY Giants|Dallas", "Giants|Cowboys"],
    "nhl:1": ["NY Rangers|Bruins", "New York Rangers|Boston"]}


@pytest.mark.parametrize(("key", "said"), [(key, x) for key, said in SAME.items() for x in said])
def test_the_match_is_found_by_its_two_names(key, said):
    home, away = said.split("|")
    assert [(g.key, turned) for g, turned in FIX.between(home, away)] == [(key, False)]
    assert [(g.key, turned) for g, turned in FIX.between(away, home)] == [(key, True)] and FIX.match(home, away)


@pytest.mark.parametrize("said", [
    "Arsenal|Chelsea", "Arsenal|Tottenham", "Bayern|Dortmund", "Paris FC|Lyon", "PSG|Nice", "Dundee United|Celtic", "Dundee FC|Rangers",
    "Man|Spurs", "United|City", "Real|Real", "Madrid|Levante", "FC|FC", "Arsenal|", "Arsenal|Arsenal", "Carlos|Jannik", "Zamalek|Al Ahly",
    "Manchester United|Tottenham", "Manchester City|Nottingham Forest", "Racing|Everton", "Celtics|Clippers", "Alcaraz|Zverev", "1|2",
    "Borussia|Borussia", "Atletico Mineiro|Barcelona", "Newcastle|Everton", "Sporting|Lyon", "New York|Boston Celtics"])
def test_two_names_that_are_no_match_of_the_app_find_none(said):
    home, away = said.split("|")
    assert FIX.between(home, away) == FIX.between(away, home) == [] and not FIX.match(home, away)


@pytest.mark.parametrize(("name", "keys"), [
    ("Arsenal", ["epl:1"]), ("Spurs", ["epl:2"]), ("Man Utd", ["epl:3"]), ("Bayern", ["bundesliga:1"]), ("Lakers", ["nba:1"]),
    ("Alcaraz", ["atp:1"]), ("Paris FC", ["ligue1:2"]), ("Paris Saint Germain", ["ligue1:1"]), ("Dundee United", ["scot_prem:2"]),
    ("Real Madrid", ["laliga:1"]), ("Cerundolo", ["atp:2", "atp:2"]), ("Celtics", ["nba:1"]), ("Celtic", ["scot_prem:1"]),
    ("Wolves", ["epl:4"]), ("Bruins", ["nhl:1"]), ("Cowboys", ["nfl:1"]), ("Rangers", ["nhl:1", "scot_prem:2"]),
    ("Manchester", []), ("Real", []), ("United", []), ("City", []), ("Den", []), ("Bos", []), ("Carlos", []), ("Arsenal Tackles", []),
    ("Everton Women", []), ("Barcelona B", []), ("Real Madrid Castilla", []), ("Chelsea", []), ("Zamalek", [])])
def test_one_team_alone_is_found_only_by_a_name_that_says_enough(name, keys):
    assert sorted(g.key for g, _ in FIX.of(name)) == keys


def test_a_team_without_a_match_is_still_known():
    assert FIX.known("Chelsea") and FIX.known("Pistons") and FIX.team("Arsenal")
    assert not FIX.known("Zamalek") and not FIX.known("Chelsea Women") and not FIX.team("Zamalek")
    assert _one("Chelsea vs Arsenal over 1.5").why == "The app has no match of Chelsea and Arsenal in the coming month."
    x = _one("Al Ahly vs Zamalek 1X")
    assert x.state == K.UNKNOWN and x.prob is None and "\"Al Ahly\" and \"Zamalek\"" in x.why and "may not cover" in x.why


@pytest.mark.parametrize("team", [
    "Arsenal Women", "Arsenal W", "Arsenal (W)", "Arsenal Ladies", "Arsenal U21", "Arsenal U-19", "Arsenal II", "Arsenal B",
    "Arsenal Reserves", "Arsenal Youth", "Arsenal (SRL)", "Arsenal Esports", "Arsenal (Cyber)", "Arsenal de Sarandi", "Arsenal Tula",
    "Arsenal corners"])
def test_another_team_of_the_club_gets_no_number(team):
    """Women's, youth, second and computer teams, clubs of the same name, and a bet that hides beside the name."""
    both = f"{team} vs {team.replace('Arsenal', 'Everton')} over 2.5"
    for text in (f"{team} vs Everton - Over 2.5", f"Everton vs {team}\nOver 2.5", both):
        for x in _check(text).legs:
            assert x.prob is None and x.row is None and x.state in (K.UNREAD, K.UNKNOWN), (text, x)


def test_a_word_beside_the_team_is_named():
    x = _one("Arsenal Women vs Everton Women over 2.5")
    assert (x.state, x.prob, x.better) == (K.UNREAD, None, None) and "what \"women\" beside the team means" in x.why
    x = _one("Inter Miami vs AC Milan over 1.5")
    assert (x.state, x.prob) == (K.UNREAD, None) and "\"miami\"" in x.why and not FIX.match("Inter Miami", "AC Milan")
    x = _one("Arsenal vs Everton Tackles over 3.5")
    assert (x.state, x.prob, x.why) == (K.UNREAD, None, "The app has no number for \"Tackles over 3.5\".") and x.better["side"] == "o15"
    assert _one("Arsenal vs Everton - over 3.5").prob == pytest.approx(1 - .74)


@pytest.mark.parametrize(("text", "word"), [
    ("Arsenal vs Everton women over 2.5", "women"), ("Virtual football\nArsenal vs Everton 1", "Virtual"),
    ("U21\nArsenal vs Everton 1", "U21"),
    ("Arsenal vs Everton (SRL)", "SRL"), ("Arsenal vs Everton\nUnder 2.5", ""), ("Arsenal vs Everton under 19.5 corners", "")])
def test_a_word_for_other_teams_anywhere_in_the_text_is_reported(text, word):
    assert _check(text).other_side == word


# ---------------------------------------------------------------- which day
def _day(days: int) -> str:
    return f"{NOW + timedelta(days=days):%d/%m}"


def test_the_day_of_the_slip_decides():
    twice = _fixtures(_game("epl:9", "Arsenal", "Everton", 24 * 12), _game("epl:8", "Everton", "Arsenal", -40, status="final", home_score=1,
                                                                              away_score=0))
    first = _one("Arsenal vs Everton over 1.5", twice)
    assert first.game.key == "epl:1" and first.prob == .80 and first.notes == (
        "These teams meet again on Fri Jan 8. If your slip means that match, write its day.",)
    for text in (f"{_day(1)} Arsenal vs Everton over 1.5", f"{_day(2)} Arsenal vs Everton over 1.5"):
        assert _one(text, twice).game.key == "epl:1"
    later = _one(f"{_day(12)} 10:00\nArsenal vs Everton over 1.5", twice)
    assert (later.game.key, later.prob, later.notes) == ("epl:9", None, ())
    over = _one(f"{_day(-2)}\nArsenal vs Everton over 1.5", twice)
    assert (over.game.key, over.state) == ("epl:8", K.LOST) and over.prob is None
    other = _one(f"{_day(6)}\nArsenal vs Everton over 1.5", twice)
    assert (other.state, other.prob) == (K.DAY, None) and "Your slip says Sat Jan 2, but the app has Arsenal vs Everton on" in other.why


def test_a_day_or_a_time_that_is_not_quite_right_is_a_note():
    assert _one(f"{_day(1)} 16:00\nArsenal vs Everton over 1.5").notes == ()                      # 16:00 in Ghana, as in the app
    assert _one(f"{_day(1)} 17:00\nArsenal vs Everton over 1.5").notes == ()
    x = _one(f"{_day(1)} 20:00\nArsenal vs Everton over 1.5")
    assert x.prob == .80 and x.notes == ("Your slip says 20:00, the app has 16:00. Check that it is the same match.",)
    x = _one(f"{_day(2)}\nArsenal vs Everton over 1.5")
    assert x.prob == .80 and x.notes == ("Your slip says Tue Dec 29, the app has Mon Dec 28. Check that it is the same match.",)
    late = _fixtures(_game("epl:7", "Chelsea", "Fulham", 24 * 9))
    assert _one("Chelsea vs Fulham over 1.5", late).notes == ("Your slip has no day. This is the next match of these teams in the app.",)


def test_two_different_matches_that_fit_give_no_number():
    rangers = _fixtures(_game("scot_champ:1", "Rangers", "Celtic", 40), games=[_game("nhl:1", "Rangers", "Celtic", 40)])
    x = _one("Rangers vs Celtic 1", rangers)
    assert (x.state, x.prob, x.game) == (K.WHICH, None, None) and "More than one match fits" in x.why and "NHL" in x.why


# ---------------------------------------------------------------- the number of a pick
@pytest.mark.parametrize(("pick", "prob", "source", "row"), [
    ("Over 1.5", .80, K.APP, "epl:1:o15"), ("Under 1.5", .20, K.APP, None), ("Over 0.5", .93, K.APP, "epl:1:o05"),
    ("Over 2.5", .58, K.APP, "epl:1:o25"), ("Under 2.5", .42, K.APP, None), ("Under 3.5", .74, K.APP, "epl:1:u35"),
    ("Over 3.5", .26, K.APP, None), ("Under 4.5", .88, K.APP, "epl:1:u45"), ("Over 4.5", .12, K.APP, None),
    ("Under 5.5", .95, K.APP, "epl:1:u55"), ("Over 5.5", .05, K.APP, None), ("GG", .55, K.APP, "epl:1:btts"), ("NG", .45, K.APP, None),
    ("1X", .84, K.APP, "epl:1:dc1x"), ("12", .77, K.APP, "epl:1:dc12"), ("Arsenal win", .62, K.APP, "epl:1:home"),
    ("1st half over 0.5", .73, K.APP, "epl:1:h1o05"), ("1st half under 0.5", .27, K.APP, None),
    ("X", .25, K.ODDS, None), ("2", .15, K.ODDS, None), ("X2", .40, K.ODDS, None)])         # the app has no pick of its own for these
def test_the_number_of_a_football_pick(pick, prob, source, row):
    x = _one(f"Arsenal vs Everton - {pick}")
    assert x.state == K.OPEN and x.prob == pytest.approx(prob) and x.source == source and x.why == ""
    assert (x.row or {}).get("key") == row


@pytest.mark.parametrize(("pick", "prob"), [("1", .60), ("X", .25), ("2", .15), ("1X", .85), ("12", .75), ("X2", .40)])
def test_the_bookmakers_number_of_a_result(pick, prob):
    x = _one(f"Man City vs Spurs - {pick}")                                                   # 60, 25 and 15 percent without their margin
    assert x.prob == pytest.approx(prob) and (x.source, x.row, x.market) == (K.ODDS, None, None)


@pytest.mark.parametrize(("text", "prob", "source"), [
    ("Celtics vs Lakers - Celtics to win", .64, K.APP), ("Lakers vs Celtics - Lakers win", .36, K.APP), ("Nuggets to win", .71, K.APP),
    ("Nets to win", .29, K.APP), ("Celtics vs Lakers over 224.5", .50, K.ODDS), ("Knicks to win", .55, K.ODDS),
    ("Duke vs North Carolina over 145.5", .72, K.APP), ("Duke vs North Carolina under 145.5", .28, K.APP),
    ("Duke vs North Carolina over 152.5", .50, K.ODDS), ("Sinner to win", .55, K.APP), ("Alcaraz vs Sinner - Alcaraz", .45, K.APP),
    ("NY Rangers vs Bruins - Bruins win", .42, K.APP)])
def test_the_number_of_a_pick_of_other_sports(text, prob, source):
    x = _one(text)
    assert x.state == K.OPEN and x.prob == pytest.approx(prob) and x.source == source


def test_a_college_total_between_two_lines_comes_from_the_bookmakers_line():
    high, low = _one("Duke vs North Carolina over 140.5"), _one("Duke vs North Carolina over 160.5")
    assert high.source == low.source == K.ODDS and high.prob > .75 and low.prob < .33
    assert high.prob + _one("Duke vs North Carolina under 140.5").prob == pytest.approx(1)


@pytest.mark.parametrize(("text", "why"), [
    ("UConn vs NC State over 140.5", "The app has no bookmaker's line for this game."),
    ("UConn to win", "The app has no number for this match."),
    ("Clippers vs Knicks over 220.5", "The app has no bookmaker's line for this game."),
    ("Man City vs Spurs 1st half over 0.5", "The app has no number for this match."),
    ("Wolves vs Brighton - Wolves", "Not yet: the app works out who wins about a day and a half before kick-off."),
    ("Wolves vs Brighton - over 1.5", "The app has no number for this match."),
    ("Alcaraz vs Sinner X", "The app has no number for this kind of pick."), ("Celtics vs Lakers X", "The app has no number for this kind"),
    ("NY Rangers vs Bruins over 5.5", "The app has no number for this kind of pick.")])
def test_a_pick_without_a_number_says_why(text, why):
    x = _one(text)
    assert (x.state, x.prob, x.source, x.row, x.level) == (K.OPEN, None, "", None, "") and x.why.startswith(why)


def test_bookmakers_who_see_it_very_differently_are_mentioned():
    assert _one("Arsenal vs Everton - Arsenal win").market is None                            # 62 and 60 percent
    x = _one("Man City vs Spurs - over 2.5")                                                  # 61 percent; the odds stand for 3.4 goals
    assert (x.prob, x.market) == (.61, None)                                                  # those are 66 percent, which is near enough
    low = K.Numbers.of(pd.DataFrame([_row("epl:2:o25", .45)]), ODDS)
    x = _one("Man City vs Spurs - over 2.5", numbers=low)
    assert (x.prob, x.source) == (.45, K.APP) and x.market > .60


def test_teams_the_other_way_round_keep_the_pick_with_its_team():
    x = _one("Everton vs Arsenal - Arsenal to win")
    assert (x.side, x.prob, x.notes) == ("home", .62, ()) and K.words(x.side, x.game) == "Arsenal to win"
    x = _one("Everton vs Arsenal - Everton or draw")
    assert (x.side, x.prob, x.notes) == ("dcx2", pytest.approx(.40), ())
    x = _one("Everton vs Arsenal - 1")                                                        # the first team of the slip, which plays away
    assert (x.side, x.prob) == ("away", pytest.approx(.15)) and x.notes == (
        "The app has Arsenal at home. The pick was read for Everton, the first team on your slip.",)
    assert _one("Everton vs Arsenal - over 1.5").prob == .80 and _one("Everton vs Arsenal - X").side == "draw"


def test_a_pick_can_name_a_team_differently_than_its_match():
    assert _one("Man City vs Tottenham\nPick: Spurs or draw").side == "dcx2"
    assert _one("Manchester City v Spurs - Tottenham to win").side == "away"
    x = _one("Man City vs Tottenham\nPick: Chelsea to win")
    assert (x.state, x.prob) == (K.UNREAD, None) and "Chelsea to win\"" in x.why


def test_a_name_that_can_be_two_clubs_says_which_one_was_taken():
    x = _one("Madrid vs Sociedad over 1.5")
    assert x.game.key == "laliga:1" and x.prob == .78 and x.notes[0] == "\"Madrid\" can also be Atletico Madrid. The app took Real Madrid."
    assert _one("Real Madrid vs Sociedad over 1.5").notes == ()


@pytest.mark.parametrize(("side", "words"), [
    ("home", "Arsenal to win"), ("away", "Everton to win"), ("draw", "Draw"), ("dc1x", "Arsenal or draw (1X)"),
    ("dcx2", "Everton or draw (X2)"), ("dc12", "No draw (12)"), ("over2.5", "Over 2.5 goals"), ("btts", "Both teams to score"),
    ("nobtts", "Both teams to score: No"), ("h1over0.5", "Over 0.5 goals in the first half"), ("", "")])
def test_the_pick_in_words(side, words):
    assert K.words(side, GAMES[0]) == words
    assert K.words("under220.5", FIX.between("Celtics", "Lakers")[0][0]) == "Under 220.5 points"
    assert K.words("away", None, T.Leg("Arsenal", "")) == "the other team to win"


# ---------------------------------------------------------------- matches that have begun or are over
def _over(home: int | None, away: int | None, status: str = "final", key: str = "epl:1", hours: float = -5) -> K.Fixtures:
    g = next(g for g in GAMES if g.key == key)
    return K.Fixtures([dataclasses.replace(g, t=pd.Timestamp(NOW) + pd.Timedelta(hours=hours), status=status, home_score=home,
                                           away_score=away)])


@pytest.mark.parametrize(("pick", "score", "state"), [
    ("Over 1.5", (1, 1), K.WON), ("Over 1.5", (1, 0), K.LOST), ("Under 2.5", (1, 1), K.WON), ("Under 2.5", (2, 1), K.LOST),
    ("Under 3.5", (2, 1), K.WON), ("Over 3.5", (2, 1), K.LOST), ("GG", (2, 1), K.WON), ("NG", (2, 1), K.LOST), ("NG", (2, 0), K.WON),
    ("1", (2, 1), K.WON), ("1", (1, 1), K.LOST), ("X", (1, 1), K.WON), ("2", (0, 1), K.WON), ("1X", (0, 1), K.LOST), ("12", (0, 0), K.LOST),
    ("X2", (0, 0), K.WON), ("Over 6.5", (5, 3), K.ENDED), ("1st half over 0.5", (2, 0), K.ENDED)])
def test_a_match_that_is_over_shows_the_result_of_the_pick(pick, score, state):
    x = _one(f"Arsenal vs Everton - {pick}", _over(*score))
    assert (x.state, x.prob, x.row, x.level) == (state, None, None, "")


def test_the_first_half_needs_its_own_score():
    for first, pick, state in ((1, "over", K.WON), (0, "over", K.LOST), (0, "under", K.WON), (2, "under", K.LOST), (None, "over", K.ENDED)):
        assert _one(f"Arsenal vs Everton - 1st half {pick} 0.5", _over(2, 0), halftime=lambda g, first=first: first).state == state


@pytest.mark.parametrize(("text", "score", "key", "state"), [
    ("Celtics vs Lakers - Celtics", (110, 101), "nba:1", K.WON), ("Lakers win", (110, 101), "nba:1", K.LOST),
    ("Celtics vs Lakers over 224.5", (110, 101), "nba:1", K.LOST), ("Celtics vs Lakers under 224.5", (110, 101), "nba:1", K.WON),
    ("Celtics vs Lakers over 210.5", (110, 101), "nba:1", K.WON), ("Celtics vs Lakers under 210.5", (110, 101), "nba:1", K.LOST),
    ("Duke vs North Carolina over 145.5", (80, 70), "ncaab:1", K.WON), ("Alcaraz vs Sinner - Sinner", (1, 2), "atp:1", K.WON),
    ("NY Rangers vs Bruins under 5.5", (3, 2), "nhl:1", K.WON), ("Giants vs Cowboys over 44.5", (24, 17), "nfl:1", K.LOST),
    ("Alcaraz vs Sinner over 22.5", (2, 1), "atp:1", K.ENDED)])                               # the app has the sets, not the games
def test_results_of_other_sports(text, score, key, state):
    assert _one(text, _over(*score, key=key)).state == state


@pytest.mark.parametrize(("status", "state", "why"), [
    ("live", K.STARTED, "This match has started."), ("postponed", K.VOID, "This match was moved."), ("cancelled", K.VOID, "This match was"),
    ("walkover", K.VOID, "This match has no result."), ("scheduled", K.STARTED, "This match has started.")])
def test_a_match_that_has_begun_or_is_off_has_no_chance(status, state, why):
    x = _one("Arsenal vs Everton over 1.5", _over(None, None, status, hours=-1))
    assert (x.state, x.prob, x.row, x.better) == (state, None, None, None) and x.why.startswith(why)


def test_a_day_without_a_time_does_not_count_as_started():
    g = _game("atp:1", "Carlos Alcaraz", "Jannik Sinner", -2, timed=False)
    assert _one("Sinner to win", K.Fixtures([g])).state == K.OPEN


# ---------------------------------------------------------------- how good it is, and what is stronger
@pytest.mark.parametrize(("prob", "level"), [(.499, "weak"), (.50, "doubtful"), (.699, "doubtful"), (.70, "good"), (None, "")])
def test_the_levels(prob, level):
    assert K.Checked(T.Leg("A", "B"), K.OPEN, prob=prob).level == level


def test_a_stronger_pick_of_the_same_match():
    """The likeliest one that pays at least 1.25 (fair odds where no price is known), so not 1X, Under 4.5 and Over 0.5 here. Never beside a
    pick of 70 percent or more."""
    assert _one("Arsenal vs Everton over 2.5").better["key"] == "epl:1:o15"
    assert _one("Arsenal vs Everton over 1.5").better is None and _one("Arsenal vs Everton under 3.5").better is None
    assert _one("Nets to win").better["key"] == "nba:3:pick"
    alone = K.Numbers.of(pd.DataFrame([_row("epl:1:o25", .58)]))
    assert _one("Arsenal vs Everton over 2.5", numbers=alone).better is None
    assert _one("Arsenal vs Everton under 2.5", numbers=alone).better["key"] == "epl:1:o25"


# ---------------------------------------------------------------- the whole slip
SLIP = "Arsenal vs Everton - Over 1.5 @1.25\nMan City vs Spurs - Over 2.5 @1.60\nCeltics vs Lakers - Celtics @1.55"


def test_the_whole_slip_is_the_product_of_its_matches():
    t = K.total(_check(SLIP))
    assert t.prob == pytest.approx(.80 * .61 * .64) and t.at_most == t.prob and t.why == "" and t.odds == pytest.approx(1.25 * 1.6 * 1.55)
    assert t.fair == pytest.approx(1 / t.prob) and t.weakest == 1 and t.without == pytest.approx(.80 * .64)
    assert K.total(_check(SLIP + "\nTotal odds: 3.30")).odds == 3.30                          # what the slip itself says goes first
    assert K.total(_check(SLIP.replace(" @1.60", ""))).odds is None                           # one pick without odds: the total isn't known


def test_a_pick_without_a_number_makes_it_at_most():
    t = K.total(_check(SLIP + "\nAl Ahly vs Zamalek - 1X @1.40"))
    assert t.prob is None and t.fair is None and t.without is None and t.at_most == pytest.approx(.80 * .61 * .64) and t.weakest == 1
    assert t.why == "1 of the 4 picks has no number, so the chance of the whole slip can't be told."
    t = K.total(_check("Al Ahly vs Zamalek - 1X\nZamalek vs Esperance - 1"))
    assert (t.prob, t.at_most, t.odds, t.weakest) == (None, None, None, None) and t.why == "None of the picks has a number."


def test_picks_of_one_match_are_not_multiplied():
    two = _check("Arsenal vs Everton - Over 1.5\nArsenal vs Everton - Arsenal win\nMan City vs Spurs over 1.5")
    t = K.total(two, lambda key: None)                                                         # no score model for this match
    assert t.prob is None and t.at_most == pytest.approx(.62 * .81) and "two picks are of one match" in t.why.lower()
    same = K.total(_check("Arsenal vs Everton - Over 1.5\nArsenal vs Everton - Over 1.5"))
    assert same.prob == .80


def test_picks_of_one_match_go_through_the_score_model(monkeypatch):
    seen = {}

    def combine(rows, grid_fn):
        seen.update(sides=list(rows["side"]), grid=grid_fn)
        return {"prob": .55}
    monkeypatch.setattr(K.A, "combine", combine)
    t = K.total(_check("Arsenal vs Everton - Over 1.5\nArsenal vs Everton - Arsenal win\nMan City vs Spurs over 1.5"), max)
    assert t.prob == pytest.approx(.55 * .81) and seen == {"sides": ["o15", "home"], "grid": max}


def test_finished_and_void_picks_in_the_whole():
    g = [dataclasses.replace(GAMES[0], status="final", t=pd.Timestamp(NOW), home_score=2, away_score=1),
         dataclasses.replace(GAMES[1], status="postponed"), GAMES[2], *GAMES[16:]]
    fix = K.Fixtures(g, KNOWN)
    t = K.total(_check("Arsenal vs Everton over 1.5\nMan City vs Spurs over 1.5\nCeltics win", fix))
    assert t.prob == .64                                                                       # one is won, one is off, one is left
    t = K.total(_check("Arsenal vs Everton under 1.5\nCeltics win", fix))
    assert (t.prob, t.at_most, t.fair, t.without) == (0, 0, None, None)
    assert K.total(_check("Arsenal vs Everton over 1.5", fix)).prob == 1
    assert K.total(K.Report(T.Slip(), ())).prob is None


def test_what_can_go_into_the_builder():
    text = ("Arsenal vs Everton - Over 2.5\nMan City vs Spurs - Over 1.5\nNets to win\nCeltics win\nDuke vs North Carolina under 145.5\n"
            "Real Madrid vs Sociedad\nWolves vs Brighton over 1.5\nAl Ahly vs Zamalek 1X")
    r = _check(text)
    assert list(K.picks(r)["key"]) == ["epl:1:o25", "epl:2:o15", "nba:1:pick"]                 # only what the app has itself
    assert list(K.safer(r)["key"]) == ["epl:1:o15", "epl:2:o15", "nba:3:pick", "nba:1:pick", "ncaab:1:points", "laliga:1:o15"]
    twice = _check("Arsenal vs Everton - Over 2.5\nArsenal vs Everton - 1X\nArsenal vs Everton - GG")
    assert list(K.safer(twice)["key"]) == ["epl:1:dc1x"] and list(K.picks(twice)["key"]) == ["epl:1:o25", "epl:1:dc1x", "epl:1:btts"]
    assert K.picks(_check("Al Ahly vs Zamalek 1X")).empty and K.safer(_check("Al Ahly vs Zamalek 1X")).empty


def test_a_weak_pick_is_never_in_the_safer_version():
    weak = K.Numbers.of(pd.DataFrame([_row("epl:1:o25", .45), _row("epl:2:o25", .50)]))       # and the app has nothing stronger
    r = _check("Arsenal vs Everton - Over 2.5\nMan City vs Spurs - Over 2.5", numbers=weak)
    assert list(K.picks(r)["key"]) == ["epl:1:o25", "epl:2:o25"] and list(K.safer(r)["key"]) == ["epl:2:o25"]


def test_a_message_of_the_app_itself_is_read_back():
    rows = [(key, f"{market} · {match}", start) for key, market, match, start in (
        ("epl:1:o15", "Over 1.5 goals", "Arsenal vs Everton", "Mon Dec 28 16:00"),
        ("epl:2:o25", "Over 2.5 goals", "Man City vs Tottenham", "Mon Dec 28 14:00"),
        ("nba:1:pick", "Boston Celtics to win", "Boston Celtics vs Los Angeles Lakers", "Mon Dec 28 0:00"),
        ("epl:1:dc1x", "Arsenal or draw (1X)", "Arsenal vs Everton", "Mon Dec 28 16:00"))]
    r = _check(share.picks([x[1:] for x in rows], .3))
    assert [(x.state, x.row["key"], x.notes) for x in r.legs] == [(K.OPEN, key, ()) for key, *_ in rows]
    assert [x.partition(" ")[0] for x in r.slip.rest] == ["My", "Kick-offs"]                   # the first and the last line of the message


def test_a_slip_of_sixty_picks_is_quick_and_the_limit_is_kept():
    r = _check("\n".join(["Arsenal vs Everton - Over 1.5", "Man City vs Spurs - Over 2.5", "Al Ahly vs Zamalek - 1X"] * 40))
    assert len(r) == T.MOST and {x.state for x in r.legs} == {K.OPEN, K.UNKNOWN}


# ---------------------------------------------------------------- the stored matches
def _insert(db, league, gid, home, away, t, status="scheduled", score=(None, None), line=None) -> None:
    with get_connection(db) as c:
        c.execute("INSERT INTO league_games(league, game_id, season, game_date, tipoff_utc, home_id, home_name, away_id, away_name, "
                  "status, home_score, away_score, total_line, updated_at) "
                  "VALUES (?, ?, '2026', '2026-12-28', ?, 1, ?, 2, ?, ?, ?, ?, ?, 'x')",
                  (league, gid, t, home, away, status, *score, line))


def test_the_matches_come_from_the_apps_tables(db_path):
    soon, seconds = f"{NOW + timedelta(hours=5):%Y-%m-%dT%H:%MZ}", f"{NOW + timedelta(hours=6):%Y-%m-%dT%H:%M:%SZ}"
    _insert(db_path, "epl", "1", "Arsenal", "Everton", soon)
    _insert(db_path, "ncaab", "2", "Duke Blue Devils", "UConn Huskies", seconds, line=148.5)
    _insert(db_path, "epl", "3", "Arsenal", "Chelsea", f"{NOW - timedelta(days=2):%Y-%m-%dT%H:%MZ}", "final", (2, 1))
    _insert(db_path, "epl", "4", "Arsenal", "Fulham", f"{NOW - timedelta(days=9):%Y-%m-%dT%H:%MZ}", "final", (2, 1))          # too old
    _insert(db_path, "epl", "5", "Arsenal", "Leeds United", f"{NOW + timedelta(days=40):%Y-%m-%dT%H:%MZ}")
    _insert(db_path, "gone", "6", "Arsenal", "Burnley", soon)
    _insert(db_path, "atp", "7", "Carlos Alcaraz", "Jannik Sinner", soon)
    with get_connection(db_path) as c:
        c.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, home_team, away_team, status, "
                  "source, updated_at) VALUES ('0022600500', '2026-27', '2026-12-27', ?, 1, 2, 'BOS', 'NYK', 'scheduled', 't', 't')",
                  (seconds,))
    found = {g.key: g for g in K.games(NOW, db_path)}
    assert set(found) == {"epl:1", "ncaab:2", "epl:3", "atp:7", "nba:0022600500"}
    assert found["epl:1"].t == pd.Timestamp(soon) and found["ncaab:2"].t == pd.Timestamp(seconds)
    assert (found["ncaab:2"].total_line, found["epl:1"].total_line) == (148.5, None)
    assert (found["epl:3"].home_score, found["epl:3"].status, found["epl:1"].home_score) == (2, "final", None)
    assert [found[k].sport for k in ("epl:1", "ncaab:2", "atp:7", "nba:0022600500")] == ["Soccer", "NCAAB", "Tennis", "NBA"]
    assert found["nba:0022600500"].match == "Boston Celtics vs New York Knicks" and all(g.timed for g in found.values())
    teams = K.names(db_path)
    assert ("epl", "Arsenal") in teams and ("nba", "BOS") in teams and len([t for t in teams if t[0] == "nba"]) == 30


def test_the_half_time_score_comes_from_the_apps_table(db_path):
    with get_connection(db_path) as c:
        c.execute("INSERT INTO league_halftime(league, game_id, home_ht, away_ht, fetched_at) VALUES ('epl', '1', 1, 1, 'x')")
    assert K.halftimes(db_path)(GAMES[0]) == 2 and K.halftimes(db_path)(GAMES[1]) is None


def test_only_reading():
    """Nothing here writes, sends or asks: no network module, no storage, and no word for writing in its queries."""
    source = Path(K.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    used = {x.name.partition(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for x in n.names}
    used |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not {x for x in used if any(w in x for w in ("requests", "httpx", "urllib", "socket", "http", "storage", "provider", "ledger"))}
    assert not re.search(r"INSERT|UPDATE \w+ SET|DELETE FROM|REPLACE INTO|DROP TABLE|get_connection|init_db", source)
