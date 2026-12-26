"""Whether a team or competition of the bookmaker is ours (nba_edge/booking/matching.py). A wrong yes could book another match, so
every pair of teams that the app knows is tried here. A wrong no only refuses a pick, and the page says what the bookmaker calls it."""

from __future__ import annotations

import itertools

import pytest

from nba_edge import sportybet_names as N
from nba_edge.booking import matching as X
from nba_edge.leagues import LEAGUES

TEAMS = {league: sorted(set(N._teams(league).values())) for league in N._TEAMS}


# ---------------------------------------------------------------- teams
def test_every_team_the_app_knows_is_recognised_by_each_of_its_two_names():
    assert sum(map(len, TEAMS.values())) > 700
    unknown = [(league, names, theirs) for league, teams in TEAMS.items() for names in teams for theirs in names
               if not X.same_team(names, theirs, league)]
    assert unknown == []


def test_no_team_is_taken_for_another_one_of_its_competition_or_country():
    wrong = [(league, ours, theirs) for league, teams in TEAMS.items() for there in {league, *X._leagues_there(league)}
             for ours, others in itertools.product(teams, TEAMS.get(there, ())) if not set(ours) & set(others)
             for theirs in set(others) if X.same_team(ours, theirs, league)]
    assert wrong == []


@pytest.mark.parametrize(("league", "ours", "theirs"), [
    ("epl", "Manchester United", "Man Utd"), ("epl", "Brighton & Hove Albion", "Brighton"),
    ("epl", "Newcastle United", "Newcastle Utd"), ("championship", "Queens Park Rangers", "QPR"),
    ("championship", "Wolverhampton Wanderers", "Wolves"), ("laliga", "Celta Vigo", "Celta"), ("serie_a", "Juventus", "Juve"),
    ("laliga", "Atletico Madrid", "Atl. Madrid"), ("laliga", "Atletico Madrid", "Club Atlético de Madrid"),
    ("serie_a", "Internazionale", "Inter"), ("serie_a", "Internazionale", "FC Internazionale Milano"), ("serie_a", "AS Roma", "Roma"),
    ("bundesliga", "FC Cologne", "1. FC Köln"), ("bundesliga", "Bayern Munich", "FC Bayern München"),
    ("bundesliga", "Mainz", "1. FSV Mainz 05"), ("ligue1", "Paris Saint-Germain", "PSG"), ("ligue1", "Lyon", "Olympique Lyonnais"),
    ("norway", "Bodo/Glimt", "FK Bodø/Glimt"), ("denmark", "F.C. København", "FC Copenhagen"),
    ("nba", "LA Clippers", "Los Angeles Clippers"), ("nba", "Portland Trail Blazers", "Portland Trailblazers"),
    ("ncaab", "Duke Blue Devils", "Duke"), ("ncaab", "NC State Wolfpack", "North Carolina State Wolfpack"),
    ("ncaab", "Ohio State Buckeyes", "Ohio St. Buckeyes"), ("ncaab", "Southern Jaguars", "Southern"),
    ("serie_a", "Internazionale", "Inter Milan")])
def test_the_ways_bookmakers_write_a_team(league, ours, theirs):
    known = next((names for names in TEAMS.get(league, []) if ours in names), (ours,))
    assert X.same_team(known, theirs, league) and X.same_team(known, theirs.upper(), league)


@pytest.mark.parametrize(("league", "ours", "theirs"), [
    ("epl", "Manchester United", "Manchester City"), ("epl", "Manchester United", "Newcastle United"),
    ("epl", "Manchester United", "United"), ("epl", "Manchester United", "Manchester"), ("epl", "Manchester City", "Manchester"),
    ("laliga", "Real Madrid", "Real"), ("championship", "Sheffield United", "Sheffield Wednesday"),
    ("scot_prem", "Dundee", "Dundee United"), ("laliga", "Real Madrid", "Atletico Madrid"), ("laliga", "Real Madrid", "Real Betis"),
    ("laliga", "Real Madrid", "Real Madrid B"), ("laliga", "Real Betis", "RB Leipzig"), ("serie_a", "Internazionale", "AC Milan"),
    ("serie_a", "AC Milan", "Inter Milan"), ("bundesliga", "Borussia Dortmund", "Borussia Monchengladbach"),
    ("bundesliga", "Bayern Munich", "Bayern Munich II"), ("nba", "Los Angeles Lakers", "Los Angeles Clippers"),
    ("nba", "New York Knicks", "Brooklyn Nets"), ("nba", "Los Angeles Lakers", "Los Angeles"),
    ("ncaab", "Kansas Jayhawks", "Kansas State Wildcats"), ("ncaab", "Kansas Jayhawks", "Kansas State"),
    ("ncaab", "Kansas Jayhawks", "Arkansas Razorbacks"), ("ncaab", "Southern Jaguars", "Southern Utah"),
    ("ncaab", "Texas Longhorns", "Texas Tech"), ("ncaab", "Miami Hurricanes", "Miami (OH) RedHawks"), ("nations", "Iceland", "Ireland"),
    ("nations", "Ireland", "Northern Ireland"), ("championship", "Burnley", "Barnsley"), ("laliga", "Celta Vigo", "Ceuta"),
    ("ncaab", "Kansas State Wildcats", "Kansas"), ("ncaab", "North Carolina Central Eagles", "North Carolina"),
    ("ncaab", "Southern Miss Golden Eagles", "Southern")])
def test_another_team_is_not_ours(league, ours, theirs):
    known = next((names for names in TEAMS.get(league, []) if ours in names), (ours,))
    assert not X.same_team(known, theirs, league)


@pytest.mark.parametrize("theirs", [None, "", " ", 5, True, 1.5, [], ["Arsenal"], {}, {"name": "Arsenal"}, "?", "FC", "The"])
def test_what_is_no_name_is_no_team(theirs):
    assert not X.same_team(["Arsenal"], theirs, "epl") and not X.same_team([theirs], "Arsenal", "epl")
    assert not X.same_team([], "Arsenal", "epl") and not X.another_competition("epl", theirs)


def test_a_competition_without_a_list_of_teams_still_compares_names():
    assert X.same_team(["Alpha Rovers"], "Alpha Rovers FC", "other") and not X.same_team(["Alpha Rovers"], "Beta Rovers", "other")
    assert X.same_team(["Home 1"], "Home 1", "epl") and not X.same_team(["Home 1"], "Home 11", "epl")


# ---------------------------------------------------------------- competitions
def test_no_competition_of_the_app_is_called_another_one_by_its_own_names():
    for league, shown in N.COMPETITIONS.items():
        for name in (shown, shown.replace(" - ", ". "), LEAGUES.get(league, {}).get("label", shown)):
            assert not X.another_competition(league, name), (league, name)
    for league in ("nba", "ncaab"):
        assert not X.another_competition(league, league.upper()) and not X.another_competition(league, f"USA. {league.upper()}")


def test_every_other_competition_of_the_app_is_called_another_one():
    """By country and name together, which is how the bookmaker's list has them."""
    missed = [(ours, theirs) for ours, theirs in itertools.permutations(N.COMPETITIONS, 2)
              if not X.another_competition(ours, N.COMPETITIONS[theirs].replace(" - ", ". "))]
    assert missed == []


@pytest.mark.parametrize(("league", "theirs"), [
    ("epl", "England. Premier League"), ("epl", "English Premier League"), ("epl", "EPL"), ("epl", "England. Premier League. Round 20"),
    ("laliga", "Spain. Primera Division"), ("bundesliga2", "Germany. 2nd Bundesliga"), ("scot_prem", "Scotland. Premier League"),
    ("brasileirao", "Brazil. Campeonato Brasileiro Serie A"), ("ucl", "Champions League"), ("nba", "NBA"),
    ("ncaab", "USA. NCAA. Division I"), ("epl", "The League"), ("epl", "Football"), ("other", "England. FA Cup"),
    ("", "Spain. LaLiga")])
def test_another_name_or_an_unknown_one_is_no_contradiction(league, theirs):
    assert not X.another_competition(league, theirs)


@pytest.mark.parametrize(("league", "theirs"), [
    ("epl", "England. FA Cup"), ("epl", "England. EFL Cup"), ("epl", "Friendlies"), ("epl", "Club Friendlies"),
    ("epl", "England. Championship"), ("epl", "Wales. Premier League"), ("epl", "Egypt. Premier League"),
    ("epl", "Ghana. Premier League"), ("epl", "Champions League"), ("laliga", "Spain. Copa del Rey"),
    ("laliga", "Spain. Segunda Division"), ("serie_a", "Italy. Coppa Italia"), ("serie_a", "Brazil. Serie A"),
    ("bundesliga", "Austria. Bundesliga"), ("bundesliga", "Germany. 2. Bundesliga"), ("bundesliga", "Germany. DFB-Pokal"),
    ("ucl", "CAF Champions League"), ("ucl", "Europa League"), ("ncaab", "NBA"), ("nba", "USA. NCAA"), ("nba", "Australia. NBL")])
def test_a_cup_another_country_or_another_known_competition_is_another_one(league, theirs):
    assert X.another_competition(league, theirs)
