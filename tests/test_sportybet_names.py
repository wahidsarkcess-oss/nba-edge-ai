"""Football names as SportyBet writes them: only for showing. Records, saved slips and saved checks keep ESPN's."""

import re

import pandas as pd
import pytest

from nba_edge import sportybet_names as N
from nba_edge.leagues import LEAGUES

FOOTBALL = [k for k, v in LEAGUES.items() if v.get("three_way")]
LISTED = sorted({(lg, *pair) for lg in N._TEAMS for pair in N._teams(lg).values()})     # (list, ESPN's, SportyBet's)


# ---------------------------------------------------------------- the lists themselves
def test_every_football_competition_has_a_country_and_league_heading():
    assert sorted(N.COMPETITIONS) == sorted(FOOTBALL)
    assert all(re.fullmatch(r"[^-]+ - \S.*", x) for x in N.COMPETITIONS.values())
    assert len(set(N.COMPETITIONS.values())) == len(N.COMPETITIONS)                     # no two under one heading
    assert set(N._TEAMS) - {"cups"} <= set(FOOTBALL)


def test_the_lists_hold_no_doubtful_entry():
    for lg, entries in N._TEAMS.items():
        pairs = [[x.strip() for x in e.split("=")] for e in entries.split(";") if e.strip()]
        assert all(len(p) in (1, 2) and all(p) for p in pairs), lg
        for names in ([N._key(p[0]) for p in pairs], [N._key(p[-1]) for p in pairs]):
            assert len(set(names)) == len(names), lg                                    # one team, one name
        shown = {N._key(p[-1]): N._key(p[0]) for p in pairs}
        for p in pairs:                       # SportyBet's name for one team is never ESPN's name for another
            assert shown.get(N._key(p[0]), N._key(p[0])) == N._key(p[0]), (lg, p)
    assert all(n == N.plain(n) for _, _, n in LISTED)                                   # shown without accents


# ---------------------------------------------------------------- one name
@pytest.mark.parametrize(("league", "espn", "sporty"), [
    ("epl", "Manchester City", "Man City"), ("epl", "Arsenal", "Arsenal"), ("serie_a", "Internazionale", "Inter"),
    ("laliga", "Athletic Club", "Athletic Bilbao"), ("primeira", "Académico de Viseu", "Academico de Viseu FC"),
    ("scot_prem", "Dundee", "Dundee FC"), ("scot_prem", "Dundee United", "Dundee United")])
def test_a_team_is_found_under_either_name(league, espn, sporty):
    assert N.team(league, espn) == sporty and N.team(league, sporty) == sporty
    assert N.team(league, f"  {espn.upper()} ") == sporty and N.seen(league, espn) and N.seen(league, sporty)


def test_a_team_that_was_not_seen_keeps_espns_name_without_accents_and_gets_a_note():
    assert N.team("chile", "Unión La Calera") == "Union La Calera" and not N.seen("chile", "Unión La Calera")
    assert N.note("chile", "Unión La Calera vs Colo Colo") == "SportyBet may write Union La Calera differently."
    assert N.note("epl", "Nobody FC vs Noone Town") == "SportyBet may write Nobody FC and Noone Town differently."
    assert N.note("epl", "Arsenal vs Everton") == ""


def test_the_same_word_means_another_club_in_another_competition():
    assert N.team("epl", "Internazionale") == "Internazionale"                          # not a Premier League club
    assert N.team("ucl", "Internazionale") == "Inter" and N.team("ucl", "Manchester City") == "Man City"
    assert N.team("europa", "Slavia Prague") == "Slavia Prague" and N.seen("europa", "Slavia Prague")


@pytest.mark.parametrize("value", [None, float("nan"), 7])
def test_a_missing_name_stays_missing(value):
    assert N.team("epl", value) is value and N.text("epl", value, value) is value
    assert N.text("epl", None, "Arsenal") == "Arsenal" and N.text("epl", "Arsenal vs Everton", value) is value


# ---------------------------------------------------------------- texts, rows and tables
def test_both_teams_are_replaced_as_whole_names_in_one_pass():
    assert N.text("scot_prem", "Dundee vs Dundee United", "Dundee United to win") == "Dundee United to win"
    assert N.text("scot_prem", "Dundee vs Dundee United", "Dundee vs Dundee United") == "Dundee FC vs Dundee United"
    assert N.text("scot_prem", "Dundee United v Dundee", "Dundee or draw") == "Dundee FC or draw"
    m = "Manchester City vs Manchester United"
    assert N.text("epl", m, m) == "Man City vs Man Utd"
    assert N.text("scot_prem", "Dundee vs Celtic", "Dundees, Dundee, ADundee") == "Dundees, Dundee FC, ADundee"
    assert N.text("serie_a", "Roma vs Internazionale", "Internazionale -1.5 (x)") == "Inter -1.5 (x)"
    assert N.text("epl", "no such label", "Manchester City") == "Manchester City"       # not a match: left alone


def test_a_row_comes_back_as_a_copy_and_other_sports_unchanged():
    leg = {"key": "serie_a:9:home", "match_key": "serie_a:9", "match": "Internazionale vs Roma", "prob": .6,
           "market": "Internazionale to win", "competition": "Italian Serie A", "t": "2026-12-19T12:00:00Z"}
    before = dict(leg)
    out = N.row(leg)
    assert out == {**leg, "match": "Inter vs Roma", "market": "Inter to win", "competition": "Italy - Serie A"}
    assert leg == before and "league" not in out                                        # the saved leg is untouched
    nba = {"key": "nba:1:home", "match_key": "nba:1", "match": "LAL @ BOS", "market": "BOS to win",
           "competition": "NBA", "home": "BOS"}
    assert N.row(nba) == nba
    assert N.row({"league": "nhl", "home_name": "Montréal Canadiens"})["home_name"] == "Montréal Canadiens"
    assert N.row({"league": "ligue1", "home_name": "Stade Rennais", "away": "Paris Saint-Germain"}) == {
        "league": "ligue1", "home_name": "Rennes", "away": "PSG"}


def test_a_table_comes_back_as_a_new_table_with_the_same_rows():
    df = pd.DataFrame({"key": ["epl:1:o15", "nba:2:home", "epl:3:x"],
                       "match": ["Manchester City vs Arsenal", "LAL @ BOS", None],
                       "market": ["Over 1.5 goals", "BOS to win", "Draw"], "prob": [.8, .6, .3]}, index=[7, 3, 9])
    before = df.copy(deep=True)
    out = N.rows(df)
    pd.testing.assert_frame_equal(df, before)
    assert list(out.index) == [7, 3, 9] and list(out.columns) == list(df.columns)
    assert list(out["match"][:2]) == ["Man City vs Arsenal", "LAL @ BOS"] and pd.isna(out["match"][9])
    pd.testing.assert_series_equal(out["prob"], df["prob"])
    pd.testing.assert_frame_equal(N.rows(df.iloc[:0]), df.iloc[:0], check_dtype=False)
    assert N.rows(pd.DataFrame()).empty


# ---------------------------------------------------------------- finding a match there
def test_the_search_word_is_a_telling_word_of_sportybets_name():
    teams = [f" {re.sub(r'[^a-z0-9]+', ' ', f'{espn} {sporty}'.lower())} " for _, espn, sporty in LISTED]
    for lg, espn, sporty in LISTED:
        if lg != "cups":
            word = N.search(lg, f"{espn} vs {espn}")
            few = sum(f" {word.lower()} " in t for t in teams) <= 3                     # not "United" or "City"
            assert word == sporty or (word in sporty and few), (lg, espn, word)
    assert N.search("primeira", "Académico de Viseu vs Benfica") == "Academico"         # typed without the accent
    assert N.search("epl", "Leeds United vs Nobody") == "Leeds" == N.search("epl", "Nobody vs Leeds United")
    assert N.search("epl", "New Utd vs Old Utd") == "New Utd"                           # nothing telling: whole name


def test_how_to_find_a_pick_names_every_step():
    assert N.find("epl", "Arsenal vs Everton", "1X2", "Draw") == (
        f'On SportyBet: search "{N.search("epl", "Arsenal vs Everton")}", then 1X2, then Draw.')
    assert N.find("epl", "Arsenal vs Nobody", "GG/NG", "Yes") == (
        'On SportyBet: search "Arsenal", then GG/NG, then Yes. SportyBet may write Nobody differently.')
