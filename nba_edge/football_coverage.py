"""SportyBet's football markets as the user listed them on December 29 2026, and what the app has of each. Text only.

``HAD``: on the list of picks before. ``NEW``: in ``football_markets``. ``SAME``: another name for a market that is there. ``NOT``: left
out, with the reason. The names are the user's own list; nobody has compared them with SportyBet's pages.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
HAD, NEW, SAME, NOT = "had", "new", "same", "not"
ICON = {HAD: "✅", NEW: "✅", SAME: "✅", NOT: "✖️"}

_ORDER = "Left out. It needs the minute of every goal, which the app does not store."
_CORNERS = "Left out. The app stores no corners, so it can neither judge nor grade it."
_CARDS = "Left out. The app stores no cards, so it can neither judge nor grade it."
_SHOTS = "Left out. The app stores no shots, so it can neither judge nor grade it."
_PLAYERS = "Left out. The app has no football player data, so it can neither judge nor grade it."


@dataclass(frozen=True)
class Row:
    name: str
    state: str
    note: str


def _all(note: str, *names: str) -> list[Row]:
    return [Row(x, NOT, note) for x in names]


_TABLE: dict[str, list[Row]] = {
    "Match result": [
        Row("1X2 (Home / Draw / Away)", HAD, "On the list of picks."),
        Row("Double Chance (1X, X2, 12)", HAD, "On the list of picks."),
        Row("Draw No Bet", NEW, "Both teams. The stake comes back on a draw."),
        *_all("Left out. It needs to know whether the team was ever behind, so the minute of every goal.", "1X2 – Never Down"),
        Row("Winning Margin", NEW, "By 1, 2, or 3 and more, for both teams."),
        Row("Match Winner", SAME, "The same as 1X2."),
        *_all("Left out. It counts extra time, penalties and the first leg, and the app only knows 90 minutes.", "To Qualify"),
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
        *_all(_ORDER, "Next Goal", "Last Goal", "First Goal"),
        Row("No Goal", NEW, "It is Under 0.5."),
        *_all(_ORDER, "2+ Goals Streak", "3+ Goals Streak"),
    ],
    "Corners": _all(_CORNERS, "Total Match Corners Over/Under", "Home Team Corners Over/Under", "Away Team Corners Over/Under",
                    "1st Half Total Corners Over/Under", "2nd Half Total Corners Over/Under", "1st Half Home Team Corners Over/Under",
                    "1st Half Away Team Corners Over/Under", "2nd Half Home Team Corners Over/Under", "2nd Half Away Team Corners Over/Under",
                    "First Corner", "Last Corner", "Race to 3 Corners", "Race to 5 Corners", "Race to 7 Corners", "Race to 9 Corners",
                    "Corner Handicap", "Exact Corner Count"),
    "Cards": _all(_CARDS, "Total Yellow Cards Over/Under", "Total Red Cards Over/Under", "Home Team Cards", "Away Team Cards", "First Card",
                  "Last Card", "Player to Receive a Card", "Red Card in Match", "1st Half Cards", "2nd Half Cards", "Card Handicap"),
    "Shots": _all(_SHOTS, "Total Shots Over/Under", "Home Team Shots", "Away Team Shots", "Total Shots on Target", "Home Team Shots on Target",
                  "Away Team Shots on Target")
    + _all(_PLAYERS, "Player Shots", "Player Shots on Target", "Player Shots on Target in 1st Half", "Player Shots on Target in 2nd Half",
           "Player Shots on Target Each Half"),
    "Players": _all(_PLAYERS, "Anytime Goalscorer", "First Goalscorer", "Last Goalscorer", "Player to Score in 1st Half",
                    "Player to Score in 2nd Half", "Player to Score in Both Halves", "Player to Score or Assist", "Player to Score and Assist",
                    "Player Assists", "Player Passes", "Player Total Attempted Passes", "Player Tackles", "Player Fouls", "Player Offsides",
                    "Player Saves", "Player Steals", "Player to Be Carded", "First Player Booked", "Player to Score a Header",
                    "Player to Score with Right Foot", "Player to Score with Left Foot", "Player to Score a Free Kick",
                    "Player to Score in First 10 Minutes"),
    "Time": [
        *_all(_ORDER, "Goal in First 10 Minutes", "Goal in First 15 Minutes", "Goal in First 30 Minutes", "Goal in Last 15 Minutes"),
        Row("Goal in Both Halves", NEW, "Yes and no."),
        Row("Goal in Each Half", SAME, "The same as Goal in Both Halves."),
        *_all(_ORDER, "When Will the First Goal Be Scored?", "When Will the Nth Goal Be Scored?", "Over/Under Goals in Specific Time Intervals",
              "Team to Score in Specific Time Intervals"),
    ],
    "Handicap": [
        Row("Asian Handicap", NEW, "1, 1.5, 2 and 2.5, for both teams. Quarter lines like -0.75 are left out: they can win half, which the app can't grade."),
        Row("European Handicap", NEW, "0:1, 0:2, 1:0 and 2:0."),
        Row("Home Team Handicap", SAME, "The home side of the Asian and European Handicap."),
        Row("Away Team Handicap", SAME, "The away side of the Asian and European Handicap."),
        Row("1st Half Handicap", NEW, "0, +0.5, 1 and 1.5."),
        Row("2nd Half Handicap", NEW, "0, +0.5, 1 and 1.5."),
        Row("Goals Handicap", SAME, "The same as Asian Handicap."),
        Row("Corner Handicap", NOT, _CORNERS),
        Row("Card Handicap", NOT, _CARDS),
    ],
    "Special": [
        *_all("Left out. The app does not store who scored a goal or how.", "Own Goal"),
        *_all("Left out. The app does not store penalties.", "Penalty Awarded", "Penalty Scored"),
        Row("Both Teams to Receive Cards", NOT, _CARDS),
        Row("Team to Keep a Clean Sheet", NEW, "Both teams."),
        *_all(_ORDER, "Team to Score First", "Team to Score Last"),
        Row("Team to Win Either Half", NEW, "Both teams."),
        Row("Team to Win Both Halves", NEW, "Both teams."),
        *_all("Left out. It counts extra time and penalties, and the app only knows 90 minutes.", "Winning Method"),
    ],
}


def by_group() -> dict[str, list[Row]]:
    return {k: list(v) for k, v in _TABLE.items()}
