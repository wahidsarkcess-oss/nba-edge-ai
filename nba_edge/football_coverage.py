"""SportyBet's football markets as the user listed them on December 29 2026, and what the app has of each. Text only.

``HAD``: on the list of picks before. ``NEW``: in ``football_markets`` or ``stats_markets``. ``SAME``: another name for a market that is there. ``NOT``: left
out, with the reason. The names are the user's own list; nobody has compared them with SportyBet's pages.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
HAD, NEW, SAME, NOT = "had", "new", "same", "not"
ICON = {HAD: "✅", NEW: "✅", SAME: "✅", NOT: "✖️"}

_LINES = "Several lines, over and under."
_START = "For regular starters. It is void if the player doesn't start."
_PLAYS = "For regular starters. It is void only if the player never comes on."
_CARDS = "A yellow card is 1 and a red card 2."
_NO_DATA = "Left out. The free match data has no {} per player, so the app could neither judge nor grade it."
_BEYOND = "Left out. It counts extra time, penalties and the first leg, and the app only knows 90 minutes."


@dataclass(frozen=True)
class Row:
    name: str
    state: str
    note: str


def _all(note: str, *names: str, state: str = NEW) -> list[Row]:
    return [Row(x, state, note) for x in names]


_TABLE: dict[str, list[Row]] = {
    "Match result": [
        Row("1X2 (Home / Draw / Away)", HAD, "On the list of picks."),
        Row("Double Chance (1X, X2, 12)", HAD, "On the list of picks."),
        Row("Draw No Bet", NEW, "Both teams. The stake comes back on a draw."),
        Row("1X2 – Never Down", NEW, "Both teams. They must win and never be behind. The draw is the same as in 1X2."),
        Row("Winning Margin", NEW, "By 1, 2, or 3 and more, for both teams."),
        Row("Match Winner", SAME, "The same as 1X2."),
        Row("To Qualify", NOT, _BEYOND),
        Row("Half Time Result", SAME, "The same as 1st Half 1X2."),
        Row("Full Time Result", SAME, "The same as 1X2."),
        Row("Half Time / Full Time", NEW, "All nine."),
        Row("1st Half 1X2", NEW, "Home, draw and away."),
        Row("2nd Half 1X2", NEW, "Home, draw and away."),
    ],
    "Goals": [
        Row("Over/Under Goals", NEW, "Over 0.5 to 2.5 and Under 3.5 to 5.5 were on the list of picks. The other side of each line is new."),
        Row("Home Team Over/Under Goals", NEW, "Over 0.5, 1.5 and 2.5, Under 1.5 and 2.5. Under 0.5 is the other team's clean sheet."),
        Row("Away Team Over/Under Goals", NEW, "Over 0.5 and 2.5, Under 2.5. The 1.5 line failed the test on past matches."),
        Row("Both Teams to Score (GG/NG)", NEW, "GG was on the list of picks. NG is new."),
        Row("Both Teams to Score 2+", NEW, "Yes and no."),
        Row("1st Half Over/Under Goals", NEW, "Over 0.5 was on the list of picks. New: Under 0.5, and the 2.5 line. The 1.5 line failed the test on past matches."),
        Row("2nd Half Over/Under Goals", NEW, "0.5, 1.5 and 2.5."),
        Row("1st Half GG/NG", NEW, "Yes and no."),
        Row("2nd Half GG/NG", NEW, "Yes and no."),
        Row("Exact Total Goals", NEW, "0 to 5, and 6 or more."),
        Row("Correct Score", NEW, "Up to 4-4, without 2-2 and 3-1, which failed the test on past matches."),
        Row("Half Time Correct Score", NEW, "Up to 2-2."),
        Row("Winning Team and Over/Under", NEW, "1.5, 2.5 and 3.5 goals. A draw with Over 2.5 or 3.5 failed the test on past matches."),
        Row("Double Chance and Over/Under", NEW, "1.5, 2.5 and 3.5 goals."),
        Row("Double Chance and GG/NG", NEW, "All six."),
        Row("Next Goal", SAME, "Before the match it is the same as First Goal."),
        Row("Last Goal", NEW, "Both teams."),
        Row("First Goal", NEW, "Both teams."),
        Row("No Goal", NEW, "It is Under 0.5."),
        *_all("Each team, and either of them.", "2+ Goals Streak", "3+ Goals Streak"),
    ],
    "Corners": _all(_LINES, "Total Match Corners Over/Under", "Home Team Corners Over/Under", "Away Team Corners Over/Under",
                    "1st Half Total Corners Over/Under", "2nd Half Total Corners Over/Under", "1st Half Home Team Corners Over/Under",
                    "1st Half Away Team Corners Over/Under", "2nd Half Home Team Corners Over/Under", "2nd Half Away Team Corners Over/Under")
    + _all("Both teams.", "First Corner", "Last Corner")
    + _all("Both teams. It loses if neither gets there.", "Race to 3 Corners", "Race to 5 Corners")
    + [Row("Race to 7 Corners", NEW, "Only the away team. The home team did not pass the test on past matches. It loses if neither gets there."),
       Row("Race to 9 Corners", NEW, "Both teams. It loses if neither gets there.")]
    + [Row("Corner Handicap", NEW, "From -3.5 to +3.5, for both teams."), Row("Exact Corner Count", NEW, "4 to 15 corners.")],
    "Cards": [
        Row("Total Yellow Cards Over/Under", NEW, _LINES),
        Row("Total Red Cards Over/Under", NEW, _LINES),
        *_all(f"{_LINES} {_CARDS}", "Home Team Cards", "Away Team Cards"),
        *_all("Both teams.", "First Card", "Last Card"),
        Row("Player to Receive a Card", SAME, "The same as Player to Be Carded."),
        Row("Red Card in Match", NEW, "Yes and no."),
        *_all(f"{_LINES} {_CARDS}", "1st Half Cards", "2nd Half Cards"),
        Row("Card Handicap", NEW, f"From -2.5 to +2.5, for both teams. {_CARDS}"),
    ],
    "Shots": _all(_LINES, "Total Shots Over/Under", "Home Team Shots", "Away Team Shots", "Total Shots on Target", "Home Team Shots on Target",
                  "Away Team Shots on Target")
    + [Row("Player Shots", NEW, f"1 to 4 or more. {_START}"), Row("Player Shots on Target", NEW, f"1 to 3 or more. {_START}")]
    + _all(f"1 or more. {_START}", "Player Shots on Target in 1st Half", "Player Shots on Target in 2nd Half", "Player Shots on Target Each Half"),
    "Players": _all(_PLAYS, "Anytime Goalscorer", "First Goalscorer", "Last Goalscorer", "Player to Score in 1st Half", "Player to Score in 2nd Half",
                    "Player to Score in Both Halves", "Player to Score or Assist", "Player to Score and Assist")
    + [Row("Player Assists", NEW, _START)]
    + _all(_NO_DATA.format("passes"), "Player Passes", "Player Total Attempted Passes", state=NOT)
    + _all(_NO_DATA.format("tackles"), "Player Tackles", state=NOT)
    + [Row("Player Fouls", NEW, f"1 to 3 or more. {_PLAYS}"), Row("Player Offsides", NEW, f"1 or 2 or more. {_PLAYS}"),
       Row("Player Saves", NEW, f"1 to 6 or more, for goalkeepers. {_PLAYS}"),
       Row("Player to Be Carded", NEW, _START)]
    + _all(_NO_DATA.format("steals"), "Player Steals", state=NOT)
    + _all(_PLAYS, "First Player Booked", "Player to Score a Header", "Player to Score with Right Foot", "Player to Score with Left Foot",
           "Player to Score in First 10 Minutes")
    + [Row("Player to Score a Free Kick", NOT, "Left out. The chance is under 2% for every player, so the app could not test it.")],
    "Time": [
        *_all("Yes and no.", "Goal in First 10 Minutes", "Goal in First 15 Minutes", "Goal in First 30 Minutes"),
        Row("Goal in Last 15 Minutes", NEW, "Yes and no. From the 76th minute, with stoppage time."),
        Row("Goal in Both Halves", NEW, "Yes and no."),
        Row("Goal in Each Half", SAME, "The same as Goal in Both Halves."),
        Row("When Will the First Goal Be Scored?", NEW, "In which quarter of an hour, or no goal."),
        Row("When Will the Nth Goal Be Scored?", NEW, "The second and the third goal, by quarter of an hour, or no second goal."),
        Row("Over/Under Goals in Specific Time Intervals", NEW, "0.5 and 1.5 goals in each quarter of an hour, but no 0.5 from minute 61 to 75."),
        Row("Team to Score in Specific Time Intervals", NEW, "Both teams, in each quarter of an hour."),
    ],
    "Handicap": [
        Row("Asian Handicap", NEW, "1, 1.5, 2 and 2.5, for both teams. Quarter lines like -0.75 are left out: they can win half, which the app can't grade."),
        Row("European Handicap", NEW, "0:1, 0:2, 1:0 and 2:0."),
        Row("Home Team Handicap", SAME, "The home side of the Asian and European Handicap."),
        Row("Away Team Handicap", SAME, "The away side of the Asian and European Handicap."),
        Row("1st Half Handicap", NEW, "0, +0.5, 1 and 1.5."),
        Row("2nd Half Handicap", NEW, "0, +0.5, 1 and 1.5."),
        Row("Goals Handicap", SAME, "The same as Asian Handicap."),
        Row("Corner Handicap", NEW, "From -3.5 to +3.5, for both teams."),
        Row("Card Handicap", NEW, f"From -2.5 to +2.5, for both teams. {_CARDS}"),
    ],
    "Special": [
        *_all("Yes and no.", "Own Goal", "Penalty Awarded", "Penalty Scored", "Both Teams to Receive Cards"),
        Row("Team to Keep a Clean Sheet", NEW, "Both teams."),
        Row("Team to Score First", SAME, "The same as First Goal."),
        Row("Team to Score Last", SAME, "The same as Last Goal."),
        Row("Team to Win Either Half", NEW, "Both teams."),
        Row("Team to Win Both Halves", NEW, "Both teams."),
        Row("Winning Method", NOT, _BEYOND),
    ],
}


def by_group() -> dict[str, list[Row]]:
    return {k: list(v) for k, v in _TABLE.items()}
