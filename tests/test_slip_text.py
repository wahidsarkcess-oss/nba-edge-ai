"""The reader of pasted slips (nba_edge/slip_text.py): many ways to write a slip, and what must never be read as another bet.

The matches are well-known names in invented slips. No test uses the network."""

from __future__ import annotations

import ast
import random
import re
from datetime import date
from pathlib import Path

import pytest

from nba_edge import slip_text as T

TODAY = date(2026, 12, 27)
GAMES = [("Arsenal", "Everton"), ("Chelsea", "Spurs"), ("Man City", "Burnley"), ("Al-Nassr", "Al-Hilal"), ("Lakers", "Celtics"),
         ("Leeds", "Fulham"),
         ("Real Madrid", "Barcelona"), ("Belgrano (Córdoba)", "Talleres (Córdoba)"), ("Sheffield Wednesday", "2 de Mayo"),
         ("Paris", "Racing Paris")]
KNOWN = {frozenset(frozenset(T._name(t)) for t in x) for x in GAMES}
TEAMS = {frozenset(T._name(t)) for x in GAMES for t in x}


def _match(home: str, away: str) -> bool:
    return frozenset((frozenset(T._name(home)), frozenset(T._name(away)))) in KNOWN


def _team(name: str) -> bool:
    return frozenset(T._name(name)) in TEAMS


def _read(text: str) -> T.Slip:
    return T.read(text, _match, _team, TODAY)


def _short(slip: T.Slip) -> str:
    """"A: over2.5; Leeds v Fulham: ?words": A, C and M are the first three matches of GAMES."""
    letters = {f"{h} v {a}": h[0] for h, a in GAMES[:3]}
    names = (f"{x.home} v {x.away}" if x.away else x.home for x in slip.legs)
    return "; ".join(f"{letters.get(name, name)}: {x.pick or f'?{x.problem}'}" for name, x in zip(names, slip.legs, strict=True))


# ---------------------------------------------------------------- the words of one pick, for Arsenal vs Everton
PICKS = {
    "home": [
        "To win: Arsenal", "Home win (1)", "HW", "Arsenal 1", "Winner: Arsenal", "arsenal arsenal", "Home", "1", "Home win", "home to win",
        "1X2 - Home", "Match result: Arsenal", "Arsenal to win", "Arsenal win", "Arsenal straight win", "Arsenal ML", "Arsenal",
        "Winner (incl. overtime): Home (Arsenal)", "Home: Arsenal", "1x2 1", "FT 1"],
    "draw": ["Draw (X)", "X", "Draw", "1X2 Draw"],
    "away": ["Away", "2", "Away win", "1X2: Away", "Everton wins", "Match Winner - Everton"],
    "dc1x": [
        "Double Chance: Home or Draw", "Double chance 1X", "1X", "Arsenal or draw", "Arsenal or draw (1X)", "Arsenal win or draw", "DC 1X",
        "Double chance: Home/Draw", "DC Arsenal/Draw", "1X: Arsenal or draw"],
    "dcx2": ["Double Chance - Draw or Away", "x2", "Everton or draw (X2)", "Draw or Everton"],
    "dc12": [
        "Double Chance - Home or Away", "12", "Arsenal or Everton", "No draw (12)", "no draw", "any team to win", "either team to win",
        "Either team to win", "12: Arsenal or Everton"],
    "btts": ["GG", "GG/NG - Yes", "BTTS", "BTTS Yes", "Both teams to score", "Both Teams To Score: Yes", "goal goal", "yes gg", "g/g"],
    "nobtts": ["NG", "GG/NG: No", "BTTS - No", "both teams to score - no", "GG: No"],
    "h1over0.5": [
        "1st Half - Over/Under Over 0.5", "First half over 0.5", "over 0.5 1st half", "over 0.5 HT", "ht over 0.5 goals", "fhg over 0.5",
        "Over 0.5 in the first half"],
    "h1over1.5": ["1H over 1.5"],
    "over1.5": [
        "Over 1.5", "over 1.5 goals", "Over/Under (total=1.5) - Over 1.5", "2+ goals", "at least 2 goals", "2 goals or more",
        "sure banker over 1.5"],
    "over2.5": [
        "O/U: Over 2.5", "ov 2.5", "o2.5", "Over 2.50", "3 or more goals", "Total goals over 2.5", "Goals Over/Under: Over 2.5",
        "2.5 over", "Over/Under 2.5: Over", "Total 2.5: Over"],
    "under2.5": ["O/U 2.5 Under"],
    "under3.5": ["Under 3.5", "Under 3.5 goals FT", "u3.5"],
}
# what the app has no number for, and what is not clear
NO_PICK = [
    "over 2,5", "Over 2", "over 2.25", "+2.5", "Yes", "No", "1st Half - GG/NG - No", "1st half draw", "1st half 1X", "home/draw", "1/X",
    "HT/FT: Arsenal", "Win draw", "Arsenal 1X", "Everton or draw (1X)", "Over 2.5 & Saka to score", "Arsenal first to score", "Arsenal 2",
    "BTTS & over 2.5", "over 1.5 (1X2)", "Arsenal/Draw", "Handicap (0:1): Home", "Asian over 2.5", "Over 3.5 bookings", "1/1", "2-1",
    "over 1,5", "Home O/U Over 1.5", "Draw no bet: Home", "Home (Everton)", "win", "Corners over 8.5", "Arsenal over 1.5",
    "Arsenal total goals over 1.5", "Home over 0.5", "Arsenal -1", "Handicap Arsenal -1", "Arsenal +1.5", "DNB Arsenal", "Arsenal DNB",
    "draw no bet arsenal", "Arsenal win & over 1.5", "1 & over 1.5", "1X and under 3.5", "Arsenal to win either half",
    "Arsenal clean sheet", "Arsenal win to nil", "correct score 2-1", "HT/FT 1/1", "2nd half over 1.5", "Over 3.5 cards",
    "Haaland to score", "Arsenal to score", "over 1.5 GG", "gg over 2.5", "GG & over 2.5", "double chance over 1.5", "Multi goals 2-4",
    "2-4 goals", "Odd", "win draw", "Chelsea win", "", "Arsenal Women"]


@pytest.mark.parametrize("pick", PICKS)
def test_words_of_a_pick(pick):
    assert {x: T.read_pick(x, "Arsenal", "Everton") for x in PICKS[pick]} == dict.fromkeys(PICKS[pick], pick)


def test_words_that_are_no_pick_or_not_clear():
    assert {x: T.read_pick(x, "Arsenal", "Everton") for x in NO_PICK} == dict.fromkeys(NO_PICK, "")


@pytest.mark.parametrize(("said", "home", "away", "pick"), [
    ("Man Utd or draw", "Man City", "Manchester United", "dcx2"), ("Manchester City", "Man City", "Man Utd", "home"),
    ("Man", "Man City", "Man Utd", ""),
    ("Celtics", "Boston Celtics", "New York Knicks", "home"), ("Real win", "Real Madrid", "Real Sociedad", ""),
    ("Madrid win", "Real Madrid", "Real Sociedad", "home"),
    ("Schalke 04", "Schalke 04", "Hannover 96", "home"), ("2 de Mayo 2+ goals", "Libertad", "2 de Mayo", ""),
    ("2 de Mayo or draw", "Libertad", "2 de Mayo", "dcx2"),
    ("F.C. København to win", "AGF", "F.C. København", "away"),
    ("Total points over/under 141.5, including overtime Over 141.5", "Duke", "UNC", "over141.5")])
def test_teams_in_a_pick(said, home, away, pick):
    assert T.read_pick(said, home, away) == pick


# ---------------------------------------------------------------- whole slips
SLIPS = {
    "pick in brackets after": (
        "Arsenal vs Everton (Over 2.5)\nChelsea vs Spurs (GG)\nMan City vs Burnley (1)",
        "A: over2.5; C: btts; M: home"),
    "arrows": ("Arsenal vs Everton ➡️ Over 2.5\nChelsea vs Spurs 👉 GG ✅\nMan City vs Burnley => Home win", "A: over2.5; C: btts; M: home"),
    "equal sign": ("Arsenal vs Everton = Over 2.5\nChelsea vs Spurs = GG", "A: over2.5; C: btts"),
    "colon": ("Arsenal vs Everton: Over 2.5\nChelsea vs Spurs: Both teams to score", "A: over2.5; C: btts"),
    "pick first": ("Over 2.5: Arsenal vs Everton\nGG: Chelsea vs Spurs", "A: over2.5; C: btts"),
    "time first": ("15:00 Arsenal vs Everton Over 2.5\n17:30 Chelsea vs Spurs GG", "A: over2.5; C: btts"),
    "score after": ("Arsenal vs Everton 2-1\nChelsea vs Spurs GG", "A: ?words; C: btts"),
    "asterisks": ("*Arsenal vs Everton*\n_Over 2.5_\n*Chelsea vs Spurs*\n_GG_", "A: over2.5; C: btts"),
    "league line between": (
        "England - Premier League\nArsenal vs Everton\nOver 2.5\nSpain - La Liga\nReal Madrid vs Barcelona\nGG",
        "A: over2.5; Real Madrid v Barcelona: btts"),
    "league line caps": (
        "ENGLAND: PREMIER LEAGUE\nArsenal vs Everton\nOver 2.5\nSPAIN: LA LIGA\nReal Madrid vs Barcelona\nGG",
        "A: over2.5; Real Madrid v Barcelona: btts"),
    "title over": (
        "TODAY'S OVER 2.5 TIPS\nArsenal vs Everton\nChelsea vs Spurs\nMan City vs Burnley",
        "A: over2.5; C: over2.5; M: over2.5"),
    "title over + own": ("OVER 2.5 TIPS\nArsenal vs Everton - Over 1.5\nChelsea vs Spurs - GG", "A: over1.5; C: btts"),
    "plain title": ("Over 1.5 goals\nArsenal vs Everton\nChelsea vs Spurs\nMan City vs Burnley", "A: over1.5; C: over1.5; M: over1.5"),
    "two titles": (
        "GG\nArsenal vs Everton\nChelsea vs Spurs\n\nOver 2.5\nMan City vs Burnley\nLeeds vs Fulham",
        "A: btts; C: btts; M: over2.5; Leeds v Fulham: over2.5"),
    "sporty betslip": (
        "Over 2.5\nOver/Under\nArsenal vs Everton\n1.80\n\nHome\n1X2\nChelsea vs Spurs\n1.50\n\nTotal Odds 2.70\nStake 10.00\n"
        "Potential Win 27.00",
        "A: over2.5; C: home"),
    "sporty betslip no blanks": (
        "Over 2.5\nOver/Under\nArsenal vs Everton\n1.80\nHome\n1X2\nChelsea vs Spurs\n1.50\nTotal Odds 2.70",
        "A: over2.5; C: home"),
    "sporty history": (
        "Arsenal v Everton\nPick: Over 2.5 @1.80\nMarket: Over/Under\nOutcome: Over 2.5\n\nChelsea v Spurs\nPick: Home @1.50\n"
        "Market: 1X2",
        "A: over2.5; C: home"),
    "sporty history short": (
        "Arsenal v Everton\nPick: Over 2.5 @1.80\nMarket: Over/Under\n\nChelsea v Spurs\nPick: Home @1.50\nMarket: 1X2",
        "A: over2.5; C: home"),
    "half first": ("Arsenal vs Everton\n1st Half\nOver 0.5\n\nChelsea vs Spurs\n2nd Half\nOver 0.5", "A: h1over0.5; C: ?words"),
    "half first no blanks": ("Arsenal vs Everton\n1st Half\nOver 0.5\nChelsea vs Spurs\n2nd Half\nOver 0.5", "A: h1over0.5; C: ?words"),
    "both halves": ("Arsenal vs Everton Over 0.5 in both halves\nChelsea vs Spurs win either half", "A: ?words; C: ?words"),
    "corner line": ("Arsenal vs Everton\nCorners\nOver 8.5\n\nChelsea vs Spurs\nGG", "A: ?words; C: btts"),
    "corner line no blanks": ("Arsenal vs Everton\nCorners\nOver 8.5\nChelsea vs Spurs\nGG", "A: ?words; C: btts"),
    "cards on two lines": ("Arsenal vs Everton\nTotal Cards\nOver 4.5\nChelsea vs Spurs\nTotal Corners\nOver 9.5", "A: ?words; C: ?words"),
    "player": ("Arsenal vs Everton\nSaka to score\nChelsea vs Spurs\nGG", "A: ?words; C: btts"),
    "player odds": ("Arsenal vs Everton - Saka anytime scorer @2.5", "A: ?words"),
    "combi": ("Arsenal vs Everton - Arsenal win & over 1.5\nChelsea vs Spurs - 1X & under 4.5", "A: ?words; C: ?words"),
    "team total": ("Arsenal vs Everton - Arsenal over 1.5\nChelsea vs Spurs - Home over 0.5", "A: ?words; C: ?words"),
    "team to score": ("Arsenal vs Everton - Arsenal to score\nChelsea vs Spurs - both teams to score", "A: ?words; C: btts"),
    "dnb": ("Arsenal vs Everton - Arsenal DNB\nChelsea vs Spurs - Chelsea draw no bet", "A: ?words; C: ?words"),
    "handicap bracket": ("Arsenal vs Everton - Arsenal (-1)\nChelsea vs Spurs - Handicap 0:1 Home", "A: ?words; C: ?words"),
    "whole line": (
        "Arsenal vs Everton over 2\nChelsea vs Spurs over 2.25\nMan City vs Burnley over 2.0",
        "A: ?words; C: ?words; M: ?words"),
    "u21": (
        "Arsenal U21 vs Everton U21 over 2.5\nChelsea Under 21 vs Spurs Under 21 GG",
        "Arsenal U21 v Everton U21: over2.5; Chelsea Under 21 v Spurs Under 21: btts"),
    "women": (
        "Arsenal (W) vs Everton (W) over 2.5\nChelsea Women vs Spurs Women GG",
        "Arsenal W v Everton W: over2.5; Chelsea Women v Spurs Women: btts"),
    "numbers": ("1 Arsenal vs Everton 1\n2 Chelsea vs Spurs X\n3 Man City vs Burnley 2", "A: home; C: draw; M: away"),
    "numbers dots": ("1. Arsenal vs Everton\nOver 2.5\n2. Chelsea vs Spurs\nGG", "A: over2.5; C: btts"),
    "numbers alone": ("1\nArsenal vs Everton\nOver 2.5\n2\nChelsea vs Spurs\nGG", "A: over2.5; C: btts"),
    "numbers alone + before": ("1\nOver 2.5\nArsenal vs Everton\n2\nGG\nChelsea vs Spurs", "A: over2.5; C: btts"),
    "us order": ("Lakers @ Celtics\nCeltics to win\nOver 220.5", "Celtics v Lakers: home; Celtics v Lakers: over220.5"),
    "us order moneyline": ("Lakers @ Celtics - Celtics ML", "Celtics v Lakers: home"),
    "us order total": ("Lakers @ Celtics Over 220.5", "Celtics v Lakers: over220.5"),
    "spread": ("Lakers @ Celtics - Celtics -5.5", "Celtics v Lakers: ?words"),
    "odds at": ("Arsenal vs Everton Over 2.5 @ 1.80\nChelsea vs Spurs GG @1.65", "A: over2.5; C: btts"),
    "teams stacked": ("Arsenal\nEverton\nOver 2.5\n1.80\nChelsea\nSpurs\nGG\n1.65", "A: over2.5; C: btts"),
    "vs stacked": ("Arsenal\nvs\nEverton\nOver 2.5\nChelsea\nvs\nSpurs\nGG", "A: over2.5; C: btts"),
    "one line sentence": ("I like Arsenal vs Everton over 2.5 today", "I like Arsenal v Everton: over2.5"),
    "talk between": (
        "Arsenal vs Everton\nBoth sides have scored in 5 of 6\nPick: GG\n\nChelsea vs Spurs\nSpurs lost their last 3 away games\n"
        "Pick: Chelsea win",
        "A: btts; C: home"),
    "reason": (
        "Arsenal vs Everton\nArsenal won 5 of the last 6 meetings.\nTip: Home win\n\nChelsea vs Spurs\nTip: Over 2.5",
        "A: home; C: over2.5"),
    "unknown both": ("Foo Town vs Bar City\nOver 2.5", "Foo Town v Bar City: over2.5"),
    "known dash": ("Arsenal - Everton over 2.5\nChelsea - Spurs GG", "A: over2.5; C: btts"),
    "no space": ("Arsenal-Everton over 2.5\nChelsea-Spurs GG", "A: over2.5; C: btts"),
    "slash": ("Arsenal/Everton over 2.5\nChelsea/Spurs GG", "A: over2.5; C: btts"),
    "x": ("Arsenal x Everton over 2.5\nChelsea x Spurs GG", "A: over2.5; C: btts"),
    "hash": ("#Arsenal vs #Everton over 2.5", "A: over2.5"),
    "stars lead": ("⚽ Arsenal vs Everton\n🎯 Over 2.5\n⚽ Chelsea vs Spurs\n🎯 GG", "A: over2.5; C: btts"),
    "prices table": ("Arsenal vs Everton | 1X2 | Home | 1.80\nChelsea vs Spurs | Over/Under | Over 2.5 | 1.90", "A: home; C: over2.5"),
    "tabs": ("Arsenal vs Everton\tOver 2.5\t1.80\nChelsea vs Spurs\tGG\t1.65", "A: over2.5; C: btts"),
    "ml words": ("Arsenal vs Everton - Straight win Arsenal\nChelsea vs Spurs - Chelsea straight win", "A: home; C: home"),
    "home win words": ("Arsenal vs Everton (Home Win)\nChelsea vs Spurs (Away Win)", "A: home; C: away"),
    "dc words": (
        "Arsenal vs Everton - Arsenal win or draw\nChelsea vs Spurs - Double chance 1X\nMan City vs Burnley - DC: X2",
        "A: dc1x; C: dc1x; M: dcx2"),
    "no pick": ("Arsenal vs Everton\nChelsea vs Spurs", "A: ?none; C: ?none"),
    "same pick twice": ("Arsenal vs Everton over 2.5\nArsenal vs Everton over 2.5", "A: over2.5; A: over2.5"),
    "percent": ("Arsenal vs Everton Over 1.5 (85%)\nChelsea vs Spurs GG 70% sure", "A: over1.5; C: btts"),
    "stake lines": ("Arsenal vs Everton Over 1.5\nStake: GHS 20\nReturn GHS 54.20\nTo win 54.20", "A: over1.5"),
    "nigerian": ("Arsenal vs Everton ov 2.5\nChelsea vs Spurs hw\nMan City vs Burnley dnb", "A: over2.5; C: home; M: ?words"),
    "plus": ("Arsenal vs Everton 2+ goals\nChelsea vs Spurs 3 or more goals", "A: over1.5; C: over2.5"),
    "plus goals": ("Arsenal vs Everton +2.5 goals\nChelsea vs Spurs -3.5 goals", "A: ?words; C: ?words"),
    "o/u joined": ("Arsenal vs Everton o2.5\nChelsea vs Spurs u3.5", "A: over2.5; C: under3.5"),
    "goals suffix": ("Arsenal vs Everton Over 2.5 Goals (FT)\nChelsea vs Spurs Over 0.5 FH", "A: over2.5; C: h1over0.5"),
    "ht": ("Arsenal vs Everton HT Over 0.5\nChelsea vs Spurs Over 0.5 HT", "A: h1over0.5; C: h1over0.5"),
    "ht win": ("Arsenal vs Everton HT Home\nChelsea vs Spurs HT/FT 1/1", "A: ?words; C: ?words"),
    "title half": ("1ST HALF TIPS\nArsenal vs Everton Over 0.5\nChelsea vs Spurs Over 0.5", "A: h1over0.5; C: h1over0.5"),
    "title half below": ("FIRST HALF TIPS\nArsenal vs Everton\nOver 0.5\nChelsea vs Spurs\nOver 1.5", "A: h1over0.5; C: h1over1.5"),
    "line half": ("1ST HALF GOALS\nArsenal vs Everton Over 0.5\nChelsea vs Spurs Over 0.5", "A: h1over0.5; C: ?order"),
    "title corners": ("CORNERS TIPS\nArsenal vs Everton Over 8.5\nChelsea vs Spurs Over 9.5", "A: ?words; C: ?words"),
    "title cards": ("TODAY'S CARDS TIPS\nArsenal vs Everton Over 3.5\nChelsea vs Spurs Over 4.5", "A: ?words; C: ?words"),
    "title booking code": ("BOOKING CODES TIPS\nArsenal vs Everton Over 3.5\nChelsea vs Spurs GG", "A: over3.5; C: btts"),
    "title gg/ng": ("GG/NG TIPS\nArsenal vs Everton GG\nChelsea vs Spurs NG", "A: btts; C: nobtts"),
    "title gg and over": ("GG & OVER 2.5 TIPS\nArsenal vs Everton GG\nChelsea vs Spurs over 2.5", "A: btts; C: over2.5"),
    "title 1x2": ("TODAY 1X2 TIPS\nArsenal vs Everton 1\nChelsea vs Spurs X", "A: home; C: draw"),
    "title dc": ("DOUBLE CHANCE TIPS\nArsenal vs Everton 1X\nChelsea vs Spurs 12", "A: dc1x; C: dc12"),
    "titles for lists": (
        "OVER 2.5 TIPS\nArsenal vs Everton\nChelsea vs Spurs\nGG TIPS\nMan City vs Burnley\nLeeds vs Fulham",
        "A: over2.5; C: over2.5; M: btts; Leeds v Fulham: btts"),
    "title in the middle": (
        "Arsenal vs Everton\nGG\nOVER 2.5 TIPS\nChelsea vs Spurs\nMan City vs Burnley",
        "A: btts; C: over2.5; M: over2.5"),
    "title, strange own": ("OVER 2.5 TIPS\nArsenal vs Everton\nSaka brace\nChelsea vs Spurs", "A: ?none; C: over2.5"),
    "labels plural": ("Arsenal vs Everton\nPredictions: Over 2.5\nChelsea vs Spurs\nPredictions: GG", "A: over2.5; C: btts"),
    "outcome lost": (
        "Arsenal v Everton\nPick: Home @1.80\nMarket: 1X2\nOutcome: Away\n\nChelsea v Spurs\nPick: Over 2.5 @1.50\nMarket: Over/Under\n"
        "Outcome: Under 2.5",
        "A: home; C: over2.5"),
    "minus one line": ("Arsenal vs Everton\n-1\nChelsea vs Spurs\n1", "A: ?words; C: home"),
    "en dash one": ("Arsenal vs Everton –1\nChelsea vs Spurs – 1", "A: ?words; C: home"),
    "score 1:1": ("Arsenal vs Everton 1:1\nChelsea vs Spurs (1:1)\nMan City vs Burnley 2:0", "A: ?words; C: ?words; M: ?words"),
    "handicap 0:1": ("Arsenal vs Everton (0:1) 1\nChelsea vs Spurs 1 (0:1)", "A: ?words; C: ?words"),
    "1 X 2 below": ("Arsenal vs Everton\n1\nChelsea vs Spurs\n2\nMan City vs Burnley\nX", "A: home; C: away; M: draw"),
    "1 X 2 above": ("1\nArsenal vs Everton\nX\nChelsea vs Spurs\n2\nMan City vs Burnley", "A: ?order; C: ?order; M: ?none"),
    "1 2 above": ("1\nArsenal vs Everton\n2\nChelsea vs Spurs", "A: ?none; C: ?none"),
    "cells": ("15:00 | Arsenal | Everton | 1X | 1.25\n17:30 | Chelsea | Spurs | GG | 1.65", "A: dc1x; C: btts"),
    "cells vs": ("15:00 | Arsenal vs Everton | 1X | 1.25\n17:30 | Chelsea vs Spurs | GG | 1.65", "A: dc1x; C: btts"),
    "daily 2 odds": (
        "*DAILY 2 ODDS* \n⚽Arsenal vs Everton\n✅Over 1.5\n⚽Chelsea vs Spurs\n✅1X\n\nBooking code: BC7A9K2",
        "A: over1.5; C: dc1x"),
    "won marks": ("Arsenal vs Everton Over 1.5 ✅\nChelsea vs Spurs GG ❌", "A: over1.5; C: btts"),
    "competition behind": (
        "Arsenal vs Everton (England Premier League) - Over 1.5\nReal Madrid vs Barcelona, La Liga, GG",
        "A: over1.5; Real Madrid v Barcelona: btts"),
    "competition in front": ("England Premier League: Arsenal vs Everton - Over 1.5\nEPL - Chelsea vs Spurs - GG", "A: over1.5; C: btts"),
    "country in front": (
        "England | Arsenal vs Everton | Over 1.5\nSpain - Real Madrid vs Barcelona - GG",
        "A: over1.5; Real Madrid v Barcelona: btts"),
    "alt picks": ("Arsenal vs Everton: 1X or Over 1.5", "A: ?words"),
    "either pick": ("Arsenal vs Everton: GG or Over 2.5", "A: ?words"),
    "two picks slash": ("Arsenal vs Everton: GG/Over 2.5", "A: ?words"),
    "match 1": ("Match 1: Arsenal vs Everton\nOver 2.5\nMatch 2: Chelsea vs Spurs\nGG", "A: over2.5; C: btts"),
    "game 1 dash": ("Game 1 - Arsenal vs Everton - Over 2.5\nGame 2 - Chelsea vs Spurs - GG", "A: over2.5; C: btts"),
    "tip number above": ("Tip 1\nArsenal vs Everton\nOver 2.5\n\nTip 2\nChelsea vs Spurs\nGG", "A: over2.5; C: btts"),
    "tip colon sign": (
        "Arsenal vs Everton\nTip: 1\nChelsea vs Spurs\nPrediction: X\nMan City vs Burnley\nPick - 2",
        "A: home; C: draw; M: away"),
    "match no": ("Match No. 3: Arsenal vs Everton over 1.5", "A: over1.5"),
    "no in front": ("Both teams to score: No | Arsenal vs Everton\nGG - No - Chelsea vs Spurs", "A: nobtts; C: nobtts"),
    "unknown in front": ("Saka: Arsenal vs Everton over 1.5", "A: ?words"),
    "team in front": ("Arsenal: Arsenal vs Everton\nBurnley - Man City vs Burnley", "A: home; M: away"),
    "corners block above": ("Corners\n\nArsenal vs Everton\nOver 8.5\n\nChelsea vs Spurs\nOver 9.5", "A: ?order; C: ?order"),
    "half block above": ("1st Half\n\nArsenal vs Everton\nOver 0.5\n\nChelsea vs Spurs\nOver 1.5", "A: ?order; C: ?order"),
    "closing words": (
        "Arsenal vs Everton\nOver 2.5\n\nChelsea vs Spurs\nGG\n\nGood luck!! Bet responsibly\nPlease don't bet more than you can lose\n"
        "Corners in this league are always high so be careful",
        "A: over2.5; C: btts"),
    "pick -1": ("Arsenal vs Everton\nPick -1\nChelsea vs Spurs\nPick: -1", "A: ?words; C: ?words"),
    "city city": (
        "Manchester City vs Arsenal City over 1.5\nLeicester City vs Stoke City Leicester City or draw",
        "Manchester City v Arsenal City: over1.5; Leicester City v Stoke City: dc1x"),
    "unknown heading": ("Arsenal vs Everton\nTackles\nOver 3.5\nChelsea vs Spurs\nWonder strikes\nOver 2.5", "A: ?words; C: ?words"),
    "unknown heading, pick above": ("Over 3.5\nWonder strikes\nArsenal vs Everton\nGG\nBoth score\nChelsea vs Spurs", "A: ?words; C: btts"),
    "stadium": ("Arsenal vs Everton\nEmirates Stadium\nOver 2.5", "A: ?words"),
    "competition between": (
        "Arsenal vs Everton\nPremier League\nOver 2.5\nChelsea vs Spurs\nEngland. Premier League\nGG",
        "A: over2.5; C: btts"),
    "booking title": ("TODAY'S BOOKING\nArsenal vs Everton over 2.5\nSPORTYBET BOOKING CODE\n7B9A2F", "A: over2.5"),
    "code in the pick line": ("Arsenal vs Everton over 2.5 code\n7B9A2F\nOver 1.5 code: 7B9A2F", "A: over2.5"),
    "betslip pick, match, market": (
        "Over 0.5\nArsenal v Everton\n1st Half - Over/Under\n1.35\nHome\nChelsea v Spurs\n1X2\n1.50",
        "A: h1over0.5; C: home"),
    "numbers in brackets": ("Arsenal vs Everton\n(1)\nChelsea vs Spurs\n(X)", "A: home; C: draw"),
    "numbers with dots": ("1.\nArsenal vs Everton\nOver 2.5\n2.\nChelsea vs Spurs\nGG", "A: over2.5; C: btts"),
    "three prices": ("Arsenal vs Everton 1.50 4.20 6.50\nChelsea vs Spurs 1 1.80", "A: ?none; C: home"),
    "ht/ft signs": ("Arsenal vs Everton 1/1\nChelsea vs Spurs - 1/2\nMan City vs Burnley HT/FT 2/1", "A: ?words; C: ?words; M: ?words"),
    "glued vs.": ("Arsenal vs.Everton over 2.5", "A: over2.5"),
    "tennis games": ("Sinner vs Alcaraz\nTotal games over 22.5\nChelsea vs Spurs\nGG", "Sinner v Alcaraz: ?words; C: btts"),
    "solo home": ("Arsenal home win\nChelsea 1X\nLeeds to win", "Arsenal: ?words; Chelsea: ?words; Leeds: home"),
    "next day": ("Tomorrow\nArsenal vs Everton over 2.5\nChelsea vs Spurs GG", "A: over2.5; C: btts"),
}


@pytest.mark.parametrize("name", SLIPS)
def test_slips(name):
    text, wanted = SLIPS[name]
    assert _short(_read(text)) == wanted
    assert _short(_read(text.replace("\n", "\r\n"))) == wanted


SPORTGPT = """SPORTYBET BOOKING CODE
7B9A2F
Analyzed 40 football fixtures \u00b7 31 matched your criteria \u00b7 Combined odds 6.2.
3 PICKS

Arsenal vs Everton
Over/Under (total=1.5) \u2014 Over 1.5
Wed 30/12 15:30 WAT
1.18
79% implied

Chelsea FC vs Tottenham Hotspur FC
1st Half - GG/NG \u2014 No
Wed 30/12 00:15 WAT
1.25
75% implied

Leeds vs Fulham
Double Chance \u2014 Home or Away
Thu 31/12 17:00 WAT
1.33
70% implied

Combined Odds 6.20"""


def test_everything_a_slip_says():
    slip = _read(SPORTGPT)
    assert (slip.code, slip.odds) == ("7B9A2F", 6.2)
    assert slip.rest == ("Analyzed 40 football fixtures \u00b7 31 matched your criteria \u00b7 Combined odds 6.2.", "3 PICKS")
    first, second, third = slip.legs
    assert (first.home, first.away, first.pick, first.odds) == ("Arsenal", "Everton", "over1.5", 1.18)
    assert (first.day, first.minute) == (date(2026, 12, 30), 870)
    assert (second.pick, second.problem, second.said, second.odds) == ("", T.WORDS, "1st Half - GG/NG - No", 1.25)
    assert (second.day, second.minute) == (date(2026, 12, 30), -45)          # a quarter past midnight in Nigeria: the evening before
    assert (third.pick, third.odds, third.day, third.minute) == ("dc12", 1.33, date(2026, 12, 31), 960)


@pytest.mark.parametrize(("line", "day", "minute"), [
    ("Sat 27/12 15:00", (2026, 12, 27), 900), ("27.12.2026 15:00", (2026, 12, 27), 900), ("2026-12-28 3pm", (2026, 12, 28), 900),
    ("28 Dec, 5:30 pm", (2026, 12, 28), 1050),
    ("December 28th 17:30 GMT", (2026, 12, 28), 1050), ("tomorrow 20:00 CAT", (2026, 12, 28), 1080), ("Tonight 8pm", (2026, 12, 27), 1200),
    ("02/01 12am", (2027, 1, 2), 0),
    ("1/1 15:00", (2027, 1, 1), 900), ("31/31 25:00", None, None), ("30/06", None, None)])
def test_day_and_time(line, day, minute):
    """In Ghana time. A date without a year is the nearest one, and only if a slip of these days can mean it."""
    for text in (f"Arsenal vs Everton\nOver 2.5\n{line}", f"{line}\nArsenal vs Everton over 2.5",
                 f"{line} | Arsenal vs Everton | over 2.5"):
        leg, = _read(text).legs
        assert (leg.day, leg.minute) == (day and date(*day), minute), text


@pytest.mark.parametrize(("said", "day"), [
    ("01/01", (2027, 1, 1)), ("02/01", (2027, 1, 2)), ("02.01.2027", (2027, 1, 2)), ("28/12", (2026, 12, 28)), ("1/1/2027", (2027, 1, 1)),
    ("1/1", None), ("2/1", None), ("1/2", None),                                # without a 0 that is half-time/full-time
    ("28.12", None)])                                                           # with a dot and no year it can be odds
def test_the_days_of_the_new_year(said, day):
    """The first days of January look like the half-time/full-time results 1/1 and 2/1."""
    for text in (f"{said} Arsenal vs Everton over 2.5", f"Arsenal vs Everton over 2.5 {said}", f"{said}\nArsenal vs Everton over 2.5"):
        legs = _read(text).legs
        if day:
            assert [(x.home, x.away, x.pick, x.day) for x in legs] == [("Arsenal", "Everton", "over2.5", date(*day))], text
        else:
            assert all(x.day is None for x in legs), text


def test_days_above_and_below_the_matches():
    above = _read("Saturday 26/12\nArsenal vs Everton 15:00 over 2.5\nChelsea vs Spurs GG\nSunday 27/12\nLeeds vs Fulham 1X")
    assert [(x.day.day, x.minute) for x in above.legs] == [(26, 900), (26, None), (27, None)]
    below = _read("Arsenal vs Everton over 2.5\n26/12 15:00\nChelsea vs Spurs GG\nLeeds vs Fulham 1X\n27/12 17:00")
    assert [(x.day and x.day.day, x.minute) for x in below.legs] == [(26, 900), (None, None), (27, 1020)]


@pytest.mark.parametrize(("text", "days"), [
    ("A 1\n\nB 1\n\nC 1", [None, None, None]),
    ("A 1\n26/12\n\nB 1\n\nC 1", [26, None, None]),                              # below the first match, in its block: nobody else's
    ("26/12\nA 1\n\nB 1\n\n27/12\nC 1", [26, 26, 27]),                        # on top of a block: until the next one
    ("Saturday 26/12\n\nA 1\n\nB 1\n\nSunday 27/12\n\nC 1", [26, 26, 27]),
    ("A 1\n\nB 1\n27/12\n\nC 1\n28/12", [None, 27, 28]),
    ("26/12\nA 1\n27/12\nB 1\n28/12\nC 1", [26, 27, 28]),
    ("A 1\n26/12\nB 1\n27/12\nC 1\n28/12", [26, 27, 28]),
    ("A 1\n26/12\nB 1\n27/12\nC 1", [None, None, None]),                         # cut off at the start or at the end? Nobody can tell
    ("25/12\nA 1\n26/12\nB 1\nC 1\n28/12", [26, 25, 28])])
def test_a_day_goes_to_its_own_match(text, days):
    for short, match in (("A", "Arsenal vs Everton"), ("B", "Chelsea vs Spurs"), ("C", "Leeds vs Fulham")):
        text = re.sub(rf"\b{short} 1\b", f"{match} over 2.5", text)
    assert [x.day and x.day.day for x in _read(text).legs] == days


@pytest.mark.parametrize(("text", "odds", "total"), [
    ("Arsenal vs Everton over 2.5 @1.80\nChelsea vs Spurs GG 1.65\nTotal odds: 2.97", [1.8, 1.65], 2.97),
    ("Arsenal vs Everton over 2.5 (1.80)\nChelsea vs Spurs GG odds 1.65", [1.8, 1.65], None),
    ("Arsenal vs Everton\nOver 2.5\n1.80\nChelsea vs Spurs\nGG\n1.65", [1.8, 1.65], None),
    ("1.80\nArsenal vs Everton\nOver 2.5\n1.65\nChelsea vs Spurs\nGG", [1.8, 1.65], None),
    ("Arsenal vs Everton over 2.5\nChelsea vs Spurs GG\n2.97", [None, None], 2.97),
    ("Arsenal vs Everton over 2,5 @1,80\nChelsea vs Spurs GG", [1.8, None], None),
    ("Arsenal vs Everton over 2.5\nChelsea vs Spurs under 3.5 goals", [None, None], None),
    ("Arsenal vs Everton over 2.5\nChelsea vs Spurs GG\nStake GHS 20.50\nTo win: 60.10", [None, None], None),
    ("Arsenal vs Everton over 2.5 1.80 2.05 2.10\nChelsea vs Spurs GG", [None, None], None)])
def test_odds(text, odds, total):
    slip = _read(text)
    assert ([x.odds for x in slip.legs], slip.odds) == (odds, total)
    assert [x.pick for x in slip.legs][0].endswith("over2.5")


@pytest.mark.parametrize("text", [
    "7B9A2F", "Booking code: 7B9A2F", "My SportyBet code is 7B9A2F", "SPORTYBET BOOKING CODE\n7B9A2F",
    "https://www.sportybet.com/gh/?shareCode=7B9A2F",
    "Load this code\n7B9A2F\nhttps://www.sportybet.com/gh/?shareCode=7B9A2F"])
def test_a_booking_code_alone(text):
    assert _read(text) == T.Slip(code="7B9A2F")


def test_nothing_is_lost_in_silence():
    slip = _read("Kwame says hello\nArsenal vs Everton over 2.5\nSee you at the bar\nReal Madrid Booking code: 7B9A2F")
    assert (slip.code, _short(slip)) == ("7B9A2F", "A: over2.5")
    assert slip.rest == ("Kwame says hello", "See you at the bar", "Real Madrid Booking code: 7B9A2F")
    assert _read("Corners over 8.5\nLovely day").rest == ("Corners over 8.5", "Lovely day")
    assert _read("England Premier League - Arsenal vs Everton - GG").rest == ()
    assert _read("Ama likes this league - Arsenal vs Everton - GG").rest == ("Ama likes this league",)
    assert _read("") == _read(" \n\u200b\n") == T.Slip()


def test_one_team_only():
    slip = _read("Arsenal win @1.50\nBarcelona or draw\nGG Chelsea\nReal Madrid over 1.5\nLeeds home win\nZamalek win")
    assert [(x.home, x.away, x.pick or x.problem, x.odds) for x in slip.legs] == [
        ("Arsenal", "", "home", 1.5), ("Barcelona", "", "dc1x", None), ("Chelsea", "", "btts", None), ("Real Madrid", "", T.WORDS, None),
        ("Leeds", "", T.WORDS, None)]
    assert slip.rest == ("Zamalek win",)
    assert _short(_read("Arsenal win, Chelsea win and Leeds or draw")) == "Arsenal: home; Chelsea: home; Leeds: dc1x"
    for goals in ("over 0.5", "over 1.5", "over 2.5", "under 3.5 goals", "1st half over 0.5"):      # those of the team, or of both?
        assert _short(_read(f"Arsenal {goals}")) == "Arsenal: ?words", goals


def test_a_name_and_a_pick_side_by_side_are_marked():
    """In "Everton Tackles over 3.5" nobody can say whose the word "Tackles" is: who looks for the match has to know."""
    for text in ("Arsenal vs Everton Tackles over 3.5", "Over 3.5 Tackles Arsenal vs Everton"):
        assert _read(text).legs[0].tight
    for text in ("Arsenal vs Everton - over 3.5", "Arsenal vs Everton\nOver 3.5"):
        assert not _read(text).legs[0].tight


# ---------------------------------------------------------------- what must never happen
OTHER_BETS = [
    "{h} over 1.5", "{a} over 1.5", "{h} under 2.5", "{a} -1", "{h} +1.5", "{h} (-1)", "{a} to score", "{h} DNB", "{a} draw no bet",
    "{h} win & over 1.5", "{h} win and GG",
    "corners over 8.5", "over 8.5 corners", "over 4.5 cards", "2nd half over 0.5", "{h} win to nil", "{a} clean sheet", "over 2",
    "over 2.25", "HT/FT 1/1", "{h}/{a}", "2-1",
    "1:1", "{h} first half", "HT draw", "{h} to win 1st half", "GG first half", "1X & under 4.5", "home over 0.5", "{h} total over 1.5",
    "{a} team goals over 0.5",
    "{h} or over 2.5", "either half {h}", "Handicap 0:1 {h}", "Asian handicap {a} +0.5", "exact goals 2", "multigoal 1-3", "odd",
    "GG or over 2.5", "Haaland to score",
    "{a} 2+ goals", "over 25.5 throw-ins", "tackles over 3.5", "1st quarter over 55.5", "over 1.5 bookings"]
FORMS = ["{h} vs {a} {p}", "{h} vs {a} - {p}", "{h} vs {a}: {p}", "{h} vs {a} ({p})", "{h} vs {a}\n{p}", "{p}\n{h} vs {a}",
         "{h} vs {a} | {p} | 1.85", "1. {p} \u00b7 {h} vs {a}",
         "{h} - {a} {p}", "{h} - {a} - {p}", "{p}: {h} vs {a}", "{h}\n{a}\n{p}\n1.85", "\u26bd *{h}* \U0001f19a *{a}*\n\u2705 _{p}_"]


@pytest.mark.parametrize("bet", OTHER_BETS)
def test_a_bet_without_a_number_is_never_read_as_another_one(bet):
    texts = [form.format(h=h, a=a, p=bet.format(h=h, a=a)) for form in FORMS for h, a in GAMES]
    assert {x: [leg.pick for leg in _read(x).legs if leg.pick] for x in texts} == {x: [] for x in texts}


@pytest.mark.parametrize(("said", "pick"), [
    ("Over 2.5", "over2.5"), ("GG", "btts"), ("Both teams to score: No", "nobtts"), ("1X", "dc1x"), ("Home win", "home"),
    ("{a} to win", "away"), ("{h} or draw", "dc1x"),
    ("Over 0.5 first half", "h1over0.5"), ("X", "draw"), ("under 3.5 goals", "under3.5")])
def test_names_stay_whole_and_the_pick_is_the_same_in_every_form(said, pick):
    for h, a in GAMES[:9]:
        for form in FORMS:
            leg, = _read(form.format(h=h, a=a, p=said.format(h=h, a=a))).legs
            assert _match(leg.home, leg.away) and leg.pick == pick, (form, h, a, leg)


def test_random_texts():
    """No crash, a pick or a reason but never both, no unknown pick, and every strange word is shown somewhere."""
    rnd = random.Random(20261227)
    names = [t for x in GAMES for t in x]
    bits = [x for form in FORMS for x in re.split(r"\{.\}", form) if x.strip()]
    bits += [x.replace("{h}", "Arsenal").replace("{a}", "Leeds") for x in OTHER_BETS]
    bits += [*NO_PICK, *(x for said in PICKS.values() for x in said), "vs", "v", "-", "\u2013", "(", ")", "[", "+", "&", ",", "1.80"]
    bits += ["@1.85", "Total odds 12.5", "GHS 20", "85%", "15:00 WAT", "31/31", "Sat 27/12", "tomorrow", "TIPS", "VIP", "Pick:", "England",
             "La Liga", "[27/12/2026, 09:01] Kofi:", "code", "1.", "(3)"]
    good = re.compile(r"home|draw|away|dc1x|dc12|dcx2|(?:h1)?(?:over|under)\d+\.5|btts|nobtts")
    for _ in range(1500):
        lines, strange = [], []
        for _ in range(rnd.randint(1, 10)):
            line = [rnd.choice(names if rnd.random() < .35 else bits) for _ in range(rnd.randint(0, 7))]
            if rnd.random() < .15:
                strange.append(f"zq{len(strange)}kw")
                line.insert(rnd.randint(0, len(line)), strange[-1])
            lines.append(" ".join(line))
        text = "\n".join(lines)
        slip = _read(text)
        for x in slip.legs:
            assert x.home and bool(x.pick) != bool(x.problem) and (x.odds is None or x.odds > 1), text
            assert not x.pick or good.fullmatch(x.pick), text
        shown = " ".join([*slip.rest, *(f"{x.home} {x.away} {x.said}" for x in slip.legs)])
        assert all(x in shown for x in strange), text


@pytest.mark.parametrize("bit", ["or ", "1", "1.", "-a", "a-", "vs ", "(", "Arsenal vs Everton\n", "Over 2.5 GG\n", "a b\n", "1:1 ", "x / ",
                                 "\u20e3", "9" * 50 + " "])
def test_long_texts_are_cut(bit):
    slip = _read(bit * 30_000)
    assert len(slip.legs) <= T.MOST and len(slip.rest) <= T.LINES and slip.cut


@pytest.mark.parametrize(("before", "read"), [
    (" " * (T.LONGEST - 30) + "\n", True), (" " * T.LONGEST + "\n", False), ("so\n" * (T.LINES - 1), True), ("so\n" * T.LINES, False)])
def test_what_is_not_read_is_reported(before, read):
    slip = _read(before + "Arsenal vs Everton GG")
    assert (len(slip.legs) == 1) is read and slip.cut is not read


def test_the_picks_after_the_last_one_are_reported():
    pick = "Arsenal vs Everton GG\n"
    full, more = _read(pick * T.MOST), _read(pick * (T.MOST + 1))
    assert len(full.legs) == len(more.legs) == T.MOST and not full.cut and more.cut
    assert not _read(pick + "\n" * 1000).cut and not _read(pick + " " * 30_000).cut                # nothing but air was left out


def test_only_rules():
    """No AI, no network, no storage and no page: the module needs nothing but Python and the app's own comparison of names."""
    tree = ast.parse(Path(T.__file__).read_text(encoding="utf-8"))
    used = {x.name for n in ast.walk(tree) if isinstance(n, ast.Import) for x in n.names}
    used |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used <= {"__future__", "re", "unicodedata", "collections.abc", "dataclasses", "datetime", "itertools", "nba_edge",
                    "nba_edge.booking", "nba_edge.booking.matching"}
