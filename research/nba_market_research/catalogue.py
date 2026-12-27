"""Every basketball market seen for SportyBet, what the app does with it today and what history exists for it.

``listed``    where the market was seen: "code" = an outside programmer's MIT code that says it was checked on live NBA events in Dec 2026,
              "feed" = SportyBet prices in the app's own database, "help" = the basketball help page of football.com/gh, SportyBet's sister site.
              sportybet.com itself was not opened: the app's notes say that its terms forbid robots.
``class_``    1 currently supported (the app can put it in a SportyBet code), 2 historically available (real bookmaker lines or prices exist),
              3 not supported, 4 insufficient historical data. A market can be 3 and 2, or 3 and 4.
"""
from __future__ import annotations

import pandas as pd

OT, RT = "overtime counts", "regular time only"
# (group, market, SportyBet number, listed, settlement, what settles it, app predicts, app books, history of prices, class, rule prefixes)
_ROWS = [
    ("A match result", "Winner (incl. overtime)", "219", "code, feed", OT, "Winner after overtime. Void if the game ends level with no overtime.", "yes", "yes", "prices 2013-14 to Jan 2026 (Sportsbook Review), Nov 2026 on (app)", "1, 2", "winner_favourite winner_underdog winner_home winner_away"),
    ("A match result", "1X2", "not seen", "help", RT, "Home, draw or away after 48 minutes.", "no", "no", "none", "3, 4", "1x2_"),
    ("A match result", "Draw no bet", "not seen", "help", RT, "Winner after 48 minutes, stake back on a draw.", "no", "no", "none", "3, 4", "dnb_"),
    ("B handicap", "Handicap (incl. overtime)", "223", "code, feed", OT, "Winner after the handicap, overtime included.", "yes", "no", "lines 2013-14 on, prices only from Nov 2026", "3, 2", "handicap_favourite handicap_underdog handicap_home handicap_away"),
    ("B handicap", "Alternative handicap (incl. overtime)", "223", "feed", OT, "As above, at another line of the same list.", "chance only", "no", "SportyBet prices for 28 games, else none", "3, 4", "handicap_favourite_plus handicap_underdog_plus"),
    ("B handicap", "Handicap (regular time)", "not seen", "help", RT, "Winner after the handicap after 48 minutes.", "no", "no", "none", "3, 4", "handicap_rt_"),
    ("C game total", "Over/Under (incl. overtime)", "225", "code, feed", OT, "All points, overtime included.", "yes", "no", "lines 2013-14 on, prices only from Nov 2026", "3, 2", "total_over total_under"),
    ("C game total", "Alternative totals (incl. overtime)", "225", "feed", OT, "As above, at another line of the same list.", "chance only", "no", "SportyBet prices for 28 games, else none", "3, 4", "total_over_minus total_under_plus"),
    ("C game total", "Over/Under (regular time)", "not seen", "help", RT, "Points of 48 minutes.", "no", "no", "none", "3, 4", "total_rt_"),
    ("C game total", "Total (over-exact-under)", "not seen", "help", RT, "Over, under or exactly the line.", "no", "no", "none", "3, 4", ""),
    ("D team totals", "Home Over/Under (incl. overtime)", "227", "code, feed", OT, "Points of the home team, overtime included.", "chance only", "no", "SportyBet prices for 28 games, else none", "3, 4", "team_total_home_"),
    ("D team totals", "Away Over/Under (incl. overtime)", "228", "code, feed", OT, "Points of the away team, overtime included.", "chance only", "no", "SportyBet prices for 28 games, else none", "3, 4", "team_total_away_"),
    ("D team totals", "Home / Away Over/Under (regular time)", "not seen", "help", RT, "Points of the team in 48 minutes.", "no", "no", "none", "3, 4", ""),
    ("E quarters", "1st quarter: 1X2", "235", "code, help", RT, "Winner of the quarter, or a draw.", "no", "no", "none", "3, 4", "q1_1x2_"),
    ("E quarters", "1st quarter: Over/Under", "236", "code, help", RT, "Points of the quarter.", "no", "no", "none", "3, 4", "q1_total_"),
    ("E quarters", "2nd, 3rd and 4th quarter: 1X2", "not seen", "help", RT, "Winner of the quarter, or a draw. Overtime is no part of the 4th.", "no", "no", "none", "3, 4", "q2_1x2_ q3_1x2_ q4_1x2_"),
    ("E quarters", "2nd, 3rd and 4th quarter: Over/Under", "not seen", "help", RT, "Points of the quarter.", "no", "no", "none", "3, 4", "q2_total_ q3_total_ q4_total_"),
    ("E quarters", "Quarter handicap", "not seen", "help", RT, "Winner of the quarter after the handicap.", "no", "no", "none", "3, 4", "q1_handicap_ q2_handicap_ q3_handicap_ q4_handicap_"),
    ("E quarters", "Quarter draw no bet", "not seen", "help", RT, "Winner of the quarter, stake back on a draw.", "no", "no", "none", "3, 4", "q1_dnb_ q2_dnb_ q3_dnb_ q4_dnb_"),
    ("E quarters", "Quarter odd/even", "not seen", "help", RT, "Points of the quarter odd or even.", "no", "no", "none", "3, 4", "q1_odd q1_even q2_odd q2_even q3_odd q3_even q4_odd q4_even"),
    ("E quarters", "Quarter winning margin and race to points", "not seen", "help", RT, "Within the quarter.", "no", "no", "none", "3, 4", ""),
    ("F halves", "1st half: winner / 1X2", "60", "code, help", RT, "Leader at half-time, or a draw.", "no", "no", "none", "3, 4", "h1_1x2_"),
    ("F halves", "1st half: Over/Under", "68", "code, help", RT, "Points of the first half.", "no", "no", "none", "3, 4", "h1_total_"),
    ("F halves", "1st half: handicap, draw no bet, odd/even", "not seen", "help", RT, "As for the game, on the first half.", "no", "no", "none", "3, 4", "h1_handicap_ h1_dnb_ h1_odd h1_even"),
    ("F halves", "2nd half (incl. overtime): handicap, Over/Under", "not seen", "help", OT, "Second half and overtime.", "no", "no", "half-time lines 2013-14 to 2021-22, no prices", "3, 2", "h2live_"),
    ("F halves", "2nd half (regular time): 1X2, draw no bet, handicap, Over/Under, odd/even", "not seen", "help", RT, "Second half without overtime.", "no", "no", "none", "3, 4", "h2_"),
    ("G specials", "Winning margin", "290", "code, help", "not certain", "Points by which the winner wins. The help page lists it with and without overtime.", "no", "no", "none", "3, 4", "margin_"),
    ("G specials", "Point range", "not seen", "help", RT, "Range of all points in 48 minutes.", "no", "no", "none", "3, 4", ""),
    ("G specials", "Odd/Even (incl. overtime)", "not seen", "help", OT, "All points odd or even.", "no", "no", "none", "3, 4", "odd_ot even_ot"),
    ("G specials", "Odd/Even (regular time)", "not seen", "help", RT, "Points of 48 minutes odd or even.", "no", "no", "none", "3, 4", "odd_rt even_rt"),
    ("G specials", "Race to X points (incl. overtime)", "not seen", "help", OT, "First team to X points. Void if nobody gets there.", "no", "no", "none", "3, 4", "race"),
    ("G specials", "Will there be overtime", "not seen", "help", RT, "Yes if 48 minutes end level.", "no", "no", "none", "3, 4", "overtime_"),
    ("G specials", "Half-time/full-time", "not seen", "help", RT, "Leader at half-time and after 48 minutes.", "no", "no", "none", "3, 4", "htft_"),
    ("G specials", "Highest scoring quarter", "not seen", "help", RT, "The quarter with the most points.", "no", "no", "none", "3, 4", "highest_quarter_"),
    ("G specials", "Winner & total (incl. overtime)", "not seen", "help", OT, "Both must be right.", "no", "no", "none", "3, 4", "winner_total_"),
    ("G specials", "Xth point, jump ball", "not seen", "help", OT, "Team that scores the Xth point; team that wins the tip.", "no", "no", "none", "3, 4", ""),
    ("H players", "Player points", "768", "code, help", "not stated", "Points of the player. Void if the player does not take part.", "estimate only", "no", "none", "3, 4", "player:Player points"),
    ("H players", "Player assists", "770", "code, help", "not stated", "Assists. Void if the player does not take part.", "no", "no", "none", "3, 4", "player:Player assists"),
    ("H players", "Player rebounds", "772", "code, help", "not stated", "Rebounds. Void if the player does not take part.", "no", "no", "none", "3, 4", "player:Player rebounds"),
    ("H players", "Player steals, blocks, 3-point and field goals", "not seen", "help", "not stated", "As above.", "no", "no", "none", "3, 4", "player:Player steals|player:Player blocks|player:Player 3-point field goals"),
    ("H players", "Player combinations (points + rebounds + assists)", "not seen", "not seen for SportyBet", "not stated", "Sum of the three.", "no", "no", "none", "3, 4", "player:Player points + rebounds + assists"),
]
PROVIDER_KEY = {"Winner (incl. overtime)": "basketball:full_incl_ot:points:result_2way:any", "Over/Under (incl. overtime)": "basketball:full_incl_ot:points:total:any (used for college basketball only)"}
COLUMNS = ["group", "market", "sportybet_number", "seen_in", "settlement", "settled_by", "app_predicts", "app_books", "price_history", "class", "rules"]


def table() -> pd.DataFrame:
    d = pd.DataFrame(_ROWS, columns=COLUMNS)
    d.insert(3, "provider_key_in_the_app", d.market.map(PROVIDER_KEY).fillna(""))
    return d


def rules_of(row, keys) -> list[str]:
    """The tested rules that belong to a market: whole names, or prefixes that end with _ (plus and minus lines have their own rows)."""
    out = []
    for p in row["rules"].split():
        out += [k for k in keys if (k == p or (p[-1] in "_" and k.startswith(p)) or (p in ("race",) and k.startswith("race"))
                                    or (p.endswith(("_plus", "_minus")) and k.startswith(p) and k[len(p):].isdigit()))]
    return list(dict.fromkeys(k for k in out if not (row["market"] == "Winner (incl. overtime)" and k.startswith("winner_total"))))
