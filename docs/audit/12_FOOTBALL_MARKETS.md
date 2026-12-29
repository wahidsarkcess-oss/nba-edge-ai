# 12 - More football markets: which ones can be stated honestly?

Data: the app's own database of December 29 2026. 23,694 finished matches of 44 competitions, November 2 2024 to December 28 2026, and the
half-time scores of 5,883 of them, nearly all from the last months. Past results don't guarantee future ones.

## Question

The user sent a list of SportyBet's football markets and asked for the ones the app does not have. A market belongs in the app only if its
chance is right on past matches and its result can be read from stored scores.

## Method

* Every week was predicted from the results before that week, by the app's own match model and goals screener.
* The chances of all final scores are scaled until they give exactly the chances the app shows for the match: home, draw and away, over and
  under 0.5 to 5.5 goals, and both teams to score. Four ways to get from goals to scores were compared on these same matches. This one
  stated the chances best.
* For the halves, every goal falls in the first half with one share, chosen so that the app's own chance of a first-half goal comes out. In
  the stored scores 43.1% of the goals fell there.
* `scripts/football_markets_backtest.py` repeats the whole test in about half a minute.

## The marks

Set before the full test, but after a first look at about 80 of the markets on the same matches, so they are no blind test.

1. The stated chance and the share that won are at most 3 points apart.
2. So they are on average in 10 groups of equally many matches, from the least to the most likely (5 groups for the halves).
3. The chances are at most 0.5% worse than always stating the market's own average (Brier score).

## Result

191 of 199 picks passed. The 8 others are not in the app: the away team's 1.5 goals line (over and under), the first half's 1.5 goals line
(over and under), a draw with over 2.5 or over 3.5 goals, and the scores 2-2 and 3-1.

Some markets are hardly better than their own average, such as exact goals and correct scores. Their chances are right, but they say
little about one match in particular. No price is known for any of them, so nobody has checked whether a bet on them pays.

## What is missing

* Corners, cards and shots: the app stores none, and this test could not load any.
* Everything that needs the minute of a goal, and all player markets.
* "To Qualify" and "Winning Method" count extra time and penalties. The app knows only 90 minutes.
* Quarter handicaps such as -0.75 can win half. The app grades a pick as won, lost or void.

## Every pick

"Apart in groups" is mark 2 in points, and "Better than the average" is mark 3. Where the stake can come back, only matches where it did not
are counted.

| Market | Pick | Matches | Stated | Won | Apart in groups | Better than the average | |
|---|---|---|---|---|---|---|---|
| Draw No Bet | Home | 17,702 | 59.5% | 59.8% | 2.1 | 12.7% |  |
| Draw No Bet | Away | 17,702 | 40.5% | 40.2% | 2.1 | 12.7% |  |
| Winning Margin | Home team by 1 | 23,694 | 21.9% | 22.6% | 1.9 | 0.9% |  |
| Winning Margin | Home team by 2 | 23,694 | 12.3% | 12.4% | 2.2 | 0.4% |  |
| Winning Margin | Home team by 3 or more | 23,694 | 9.7% | 9.7% | 0.7 | 3.7% |  |
| Winning Margin | Away team by 1 | 23,694 | 16.8% | 17.2% | 0.9 | 1.6% |  |
| Winning Margin | Away team by 2 | 23,694 | 7.8% | 7.8% | 1.1 | 1.6% |  |
| Winning Margin | Away team by 3 or more | 23,694 | 5.4% | 5.0% | 0.9 | 3.4% |  |
| Over/Under | Over 3.5 | 23,694 | 29.2% | 29.7% | 2.1 | 2.1% |  |
| Over/Under | Over 4.5 | 23,694 | 14.1% | 14.9% | 0.9 | 1.6% |  |
| Over/Under | Over 5.5 | 23,694 | 5.9% | 6.4% | 0.5 | 1.3% |  |
| Over/Under | Under 0.5 (No Goal) | 23,694 | 7.3% | 7.0% | 0.9 | 0.4% |  |
| Over/Under | Under 1.5 | 23,694 | 25.0% | 24.6% | 1.4 | 1.4% |  |
| Over/Under | Under 2.5 | 23,694 | 48.1% | 47.8% | 1.9 | 1.9% |  |
| GG/NG | No | 23,694 | 46.1% | 46.0% | 1.9 | 0.8% |  |
| Both Teams to Score 2+ | Yes | 23,694 | 14.1% | 14.9% | 2.2 | 0.2% |  |
| Both Teams to Score 2+ | No | 23,694 | 85.9% | 85.1% | 2.2 | 0.2% |  |
| Exact Total Goals | 0 | 23,694 | 7.3% | 7.0% | 0.9 | 0.4% |  |
| Exact Total Goals | 1 | 23,694 | 17.6% | 17.6% | 1.4 | 0.5% |  |
| Exact Total Goals | 2 | 23,694 | 23.1% | 23.2% | 1.7 | -0.1% |  |
| Exact Total Goals | 3 | 23,694 | 22.7% | 22.5% | 2.0 | -0.3% |  |
| Exact Total Goals | 4 | 23,694 | 15.1% | 14.8% | 2.7 | -0.5% |  |
| Exact Total Goals | 5 | 23,694 | 8.2% | 8.6% | 1.1 | 0.1% |  |
| Exact Total Goals | 6+ | 23,694 | 5.9% | 6.4% | 0.5 | 1.3% |  |
| Home Team Over/Under | Over 0.5 | 23,694 | 77.0% | 77.8% | 1.4 | 3.7% |  |
| Home Team Over/Under | Over 1.5 | 23,694 | 43.8% | 44.7% | 1.8 | 5.7% |  |
| Home Team Over/Under | Over 2.5 | 23,694 | 19.8% | 20.2% | 0.9 | 5.2% |  |
| Home Team Over/Under | Under 1.5 | 23,694 | 56.2% | 55.3% | 1.8 | 5.7% |  |
| Home Team Over/Under | Under 2.5 | 23,694 | 80.2% | 79.8% | 1.0 | 5.2% |  |
| Away Team Over/Under | Over 0.5 | 23,694 | 69.6% | 69.2% | 1.2 | 3.4% |  |
| Away Team Over/Under | Over 1.5 | 23,694 | 33.3% | 33.9% | 3.2 | 4.7% | left out |
| Away Team Over/Under | Over 2.5 | 23,694 | 13.0% | 12.9% | 1.6 | 4.4% |  |
| Away Team Over/Under | Under 1.5 | 23,694 | 66.7% | 66.1% | 3.2 | 4.7% | left out |
| Away Team Over/Under | Under 2.5 | 23,694 | 87.0% | 87.1% | 1.6 | 4.4% |  |
| Team to Keep a Clean Sheet | Home team: Yes | 23,694 | 30.4% | 30.8% | 1.2 | 3.4% |  |
| Team to Keep a Clean Sheet | Away team: Yes | 23,694 | 23.0% | 22.2% | 1.4 | 3.7% |  |
| 1st Half - 1X2 | Home | 5,883 | 32.9% | 33.1% | 1.6 | 4.1% |  |
| 1st Half - 1X2 | Draw | 5,883 | 42.2% | 41.4% | 1.4 | 1.8% |  |
| 1st Half - 1X2 | Away | 5,883 | 24.9% | 25.6% | 0.9 | 4.1% |  |
| 1st Half - Over/Under | Over 1.5 | 5,883 | 33.2% | 36.3% | 3.0 | 1.2% | left out |
| 1st Half - Over/Under | Over 2.5 | 5,883 | 11.8% | 13.3% | 1.5 | 0.6% |  |
| 1st Half - Over/Under | Under 0.5 | 5,883 | 31.1% | 29.4% | 2.5 | 3.1% |  |
| 1st Half - Over/Under | Under 1.5 | 5,883 | 66.8% | 63.7% | 3.0 | 1.2% | left out |
| 1st Half - Over/Under | Under 2.5 | 5,883 | 88.2% | 86.7% | 1.5 | 0.6% |  |
| 1st Half - GG/NG | Yes | 5,883 | 19.0% | 20.4% | 1.8 | 0.8% |  |
| 1st Half - GG/NG | No | 5,883 | 81.0% | 79.6% | 1.7 | 0.8% |  |
| 2nd Half - 1X2 | Home | 5,883 | 37.6% | 38.6% | 1.1 | 5.6% |  |
| 2nd Half - 1X2 | Draw | 5,883 | 34.9% | 32.8% | 2.4 | 0.0% |  |
| 2nd Half - 1X2 | Away | 5,883 | 27.6% | 28.5% | 1.3 | 5.1% |  |
| 2nd Half - Over/Under | Over 0.5 | 5,883 | 79.7% | 81.4% | 2.1 | 0.1% |  |
| 2nd Half - Over/Under | Over 1.5 | 5,883 | 48.4% | 48.8% | 2.1 | 1.2% |  |
| 2nd Half - Over/Under | Over 2.5 | 5,883 | 22.4% | 22.7% | 1.3 | 0.9% |  |
| 2nd Half - Over/Under | Under 0.5 | 5,883 | 20.3% | 18.6% | 2.1 | 0.1% |  |
| 2nd Half - Over/Under | Under 1.5 | 5,883 | 51.6% | 51.2% | 2.1 | 1.2% |  |
| 2nd Half - Over/Under | Under 2.5 | 5,883 | 77.6% | 77.3% | 1.3 | 0.9% |  |
| 2nd Half - GG/NG | Yes | 5,883 | 29.5% | 28.6% | 2.1 | 0.2% |  |
| 2nd Half - GG/NG | No | 5,883 | 70.5% | 71.4% | 2.1 | 0.2% |  |
| Half Time/Full Time | Home team / Home team | 5,883 | 26.0% | 25.6% | 1.3 | 5.6% |  |
| Half Time/Full Time | Home team / Draw | 5,883 | 5.0% | 5.1% | 1.1 | -0.2% |  |
| Half Time/Full Time | Home team / Away team | 5,883 | 1.9% | 2.3% | 0.5 | 0.1% |  |
| Half Time/Full Time | Draw / Home team | 5,883 | 15.6% | 16.2% | 0.7 | 2.3% |  |
| Half Time/Full Time | Draw / Draw | 5,883 | 15.6% | 14.3% | 1.3 | 0.7% |  |
| Half Time/Full Time | Draw / Away team | 5,883 | 11.1% | 10.8% | 0.4 | 2.0% |  |
| Half Time/Full Time | Away team / Home team | 5,883 | 2.6% | 2.8% | 0.2 | 0.4% |  |
| Half Time/Full Time | Away team / Draw | 5,883 | 5.0% | 5.2% | 0.5 | 0.1% |  |
| Half Time/Full Time | Away team / Away team | 5,883 | 17.2% | 17.6% | 1.0 | 5.8% |  |
| Goal in Both Halves | Yes | 5,883 | 55.6% | 58.1% | 2.5 | 2.5% |  |
| Goal in Both Halves | No | 5,883 | 44.4% | 41.9% | 2.5 | 2.5% |  |
| Team to Win Either Half | Home team | 5,883 | 57.5% | 58.7% | 1.2 | 7.3% |  |
| Team to Win Either Half | Away team | 5,883 | 44.7% | 45.7% | 1.4 | 7.3% |  |
| Team to Win Both Halves | Home team | 5,883 | 13.0% | 13.0% | 1.0 | 4.7% |  |
| Team to Win Both Halves | Away team | 5,883 | 7.7% | 8.4% | 0.8 | 4.0% |  |
| Asian Handicap | Home (-2.5) | 23,694 | 9.7% | 9.7% | 0.7 | 3.7% |  |
| Asian Handicap | Home (-2) | 20,759 | 11.2% | 11.1% | 0.8 | 5.9% |  |
| Asian Handicap | Home (-1.5) | 23,694 | 22.0% | 22.1% | 1.1 | 6.6% |  |
| Asian Handicap | Home (-1) | 18,337 | 28.4% | 28.5% | 1.2 | 11.3% |  |
| Asian Handicap | Home (+1) | 19,610 | 84.0% | 84.6% | 1.8 | 8.9% |  |
| Asian Handicap | Home (+1.5) | 23,694 | 86.8% | 87.2% | 1.5 | 5.6% |  |
| Asian Handicap | Home (+2) | 21,858 | 94.1% | 94.5% | 1.0 | 4.5% |  |
| Asian Handicap | Home (+2.5) | 23,694 | 94.6% | 95.0% | 0.9 | 3.4% |  |
| Asian Handicap | Away (-2.5) | 23,694 | 5.4% | 5.0% | 0.9 | 3.4% |  |
| Asian Handicap | Away (-2) | 21,858 | 5.9% | 5.5% | 1.0 | 4.5% |  |
| Asian Handicap | Away (-1.5) | 23,694 | 13.2% | 12.8% | 1.5 | 5.6% |  |
| Asian Handicap | Away (-1) | 19,610 | 16.0% | 15.4% | 1.8 | 8.9% |  |
| Asian Handicap | Away (+1) | 18,337 | 71.6% | 71.5% | 1.2 | 11.3% |  |
| Asian Handicap | Away (+1.5) | 23,694 | 78.0% | 77.9% | 1.1 | 6.6% |  |
| Asian Handicap | Away (+2) | 20,759 | 88.8% | 88.9% | 0.8 | 5.9% |  |
| Asian Handicap | Away (+2.5) | 23,694 | 90.3% | 90.3% | 0.7 | 3.7% |  |
| European Handicap | Handicap 0:2, Home team | 23,694 | 9.7% | 9.7% | 0.7 | 3.7% |  |
| European Handicap | Handicap 0:2, Draw | 23,694 | 12.3% | 12.4% | 2.2 | 0.4% |  |
| European Handicap | Handicap 0:2, Away team | 23,694 | 78.0% | 77.9% | 1.1 | 6.6% |  |
| European Handicap | Handicap 0:1, Home team | 23,694 | 22.0% | 22.1% | 1.1 | 6.6% |  |
| European Handicap | Handicap 0:1, Draw | 23,694 | 21.9% | 22.6% | 1.9 | 0.9% |  |
| European Handicap | Handicap 0:1, Away team | 23,694 | 56.1% | 55.3% | 1.4 | 8.5% |  |
| European Handicap | Handicap 1:0, Home team | 23,694 | 70.0% | 70.0% | 1.8 | 7.8% |  |
| European Handicap | Handicap 1:0, Draw | 23,694 | 16.8% | 17.2% | 0.9 | 1.6% |  |
| European Handicap | Handicap 1:0, Away team | 23,694 | 13.2% | 12.8% | 1.5 | 5.6% |  |
| European Handicap | Handicap 2:0, Home team | 23,694 | 86.8% | 87.2% | 1.5 | 5.6% |  |
| European Handicap | Handicap 2:0, Draw | 23,694 | 7.8% | 7.8% | 1.1 | 1.6% |  |
| European Handicap | Handicap 2:0, Away team | 23,694 | 5.4% | 5.0% | 0.9 | 3.4% |  |
| 1st Half - Handicap | Home (-1.5) | 5,883 | 9.6% | 10.7% | 1.2 | 2.5% |  |
| 1st Half - Handicap | Home (-1) | 4,570 | 12.5% | 13.8% | 1.3 | 4.5% |  |
| 1st Half - Handicap | Home (0) | 3,448 | 57.0% | 56.4% | 1.8 | 8.1% |  |
| 1st Half - Handicap | Home (+0.5) | 5,883 | 75.1% | 74.5% | 0.9 | 4.1% |  |
| 1st Half - Handicap | Home (+1) | 4,783 | 92.4% | 91.6% | 1.0 | 4.0% |  |
| 1st Half - Handicap | Home (+1.5) | 5,883 | 93.8% | 93.2% | 0.7 | 2.5% |  |
| 1st Half - Handicap | Away (-1.5) | 5,883 | 6.2% | 6.9% | 0.7 | 2.5% |  |
| 1st Half - Handicap | Away (-1) | 4,783 | 7.6% | 8.4% | 1.0 | 4.0% |  |
| 1st Half - Handicap | Away (0) | 3,448 | 43.0% | 43.6% | 1.8 | 8.1% |  |
| 1st Half - Handicap | Away (+0.5) | 5,883 | 67.1% | 66.9% | 1.7 | 4.1% |  |
| 1st Half - Handicap | Away (+1) | 4,570 | 87.5% | 86.2% | 1.3 | 4.5% |  |
| 1st Half - Handicap | Away (+1.5) | 5,883 | 90.4% | 89.3% | 1.2 | 2.5% |  |
| 2nd Half - Handicap | Home (-1.5) | 5,883 | 13.9% | 14.5% | 1.0 | 4.0% |  |
| 2nd Half - Handicap | Home (-1) | 4,464 | 18.3% | 19.1% | 0.8 | 7.0% |  |
| 2nd Half - Handicap | Home (0) | 3,951 | 57.9% | 57.5% | 1.3 | 10.1% |  |
| 2nd Half - Handicap | Home (+0.5) | 5,883 | 72.4% | 71.5% | 1.3 | 5.1% |  |
| 2nd Half - Handicap | Home (+1) | 4,783 | 89.1% | 87.9% | 1.4 | 6.2% |  |
| 2nd Half - Handicap | Home (+1.5) | 5,883 | 91.2% | 90.2% | 1.3 | 4.0% |  |
| 2nd Half - Handicap | Away (-1.5) | 5,883 | 8.8% | 9.8% | 1.3 | 4.0% |  |
| 2nd Half - Handicap | Away (-1) | 4,783 | 10.9% | 12.1% | 1.4 | 6.2% |  |
| 2nd Half - Handicap | Away (0) | 3,951 | 42.1% | 42.5% | 1.4 | 10.1% |  |
| 2nd Half - Handicap | Away (+0.5) | 5,883 | 62.4% | 61.4% | 1.1 | 5.6% |  |
| 2nd Half - Handicap | Away (+1) | 4,464 | 81.7% | 80.9% | 0.9 | 7.0% |  |
| 2nd Half - Handicap | Away (+1.5) | 5,883 | 86.1% | 85.5% | 1.0 | 4.0% |  |
| 1X2 & Over/Under | Home team & Over 1.5 | 23,694 | 33.8% | 34.5% | 1.0 | 7.6% |  |
| 1X2 & Over/Under | Home team & Over 2.5 | 23,694 | 27.1% | 27.5% | 1.2 | 6.1% |  |
| 1X2 & Over/Under | Home team & Over 3.5 | 23,694 | 13.9% | 14.4% | 0.7 | 4.9% |  |
| 1X2 & Over/Under | Home team & Under 1.5 | 23,694 | 10.0% | 10.2% | 1.1 | 0.6% |  |
| 1X2 & Over/Under | Home team & Under 2.5 | 23,694 | 16.7% | 17.2% | 1.7 | 1.2% |  |
| 1X2 & Over/Under | Home team & Under 3.5 | 23,694 | 30.0% | 30.3% | 1.9 | 2.9% |  |
| 1X2 & Over/Under | Draw & Over 1.5 | 23,694 | 18.8% | 18.3% | 2.5 | -0.4% |  |
| 1X2 & Over/Under | Draw & Over 2.5 | 23,694 | 6.7% | 6.6% | 1.8 | -0.6% | left out |
| 1X2 & Over/Under | Draw & Over 3.5 | 23,694 | 6.7% | 6.6% | 1.8 | -0.6% | left out |
| 1X2 & Over/Under | Draw & Under 2.5 | 23,694 | 19.4% | 18.7% | 1.0 | 0.9% |  |
| 1X2 & Over/Under | Draw & Under 3.5 | 23,694 | 19.4% | 18.7% | 1.0 | 0.9% |  |
| 1X2 & Over/Under | Away team & Over 1.5 | 23,694 | 22.4% | 22.6% | 1.6 | 6.8% |  |
| 1X2 & Over/Under | Away team & Over 2.5 | 23,694 | 18.1% | 18.2% | 1.4 | 5.2% |  |
| 1X2 & Over/Under | Away team & Over 3.5 | 23,694 | 8.6% | 8.7% | 1.1 | 4.0% |  |
| 1X2 & Over/Under | Away team & Under 1.5 | 23,694 | 7.6% | 7.4% | 0.8 | 0.7% |  |
| 1X2 & Over/Under | Away team & Under 2.5 | 23,694 | 12.0% | 11.8% | 1.0 | 1.9% |  |
| 1X2 & Over/Under | Away team & Under 3.5 | 23,694 | 21.4% | 21.3% | 1.3 | 3.7% |  |
| Double Chance & Over/Under | 1X & Over 1.5 | 23,694 | 52.7% | 52.9% | 1.2 | 5.4% |  |
| Double Chance & Over/Under | 1X & Over 2.5 | 23,694 | 33.9% | 34.0% | 1.6 | 5.0% |  |
| Double Chance & Over/Under | 1X & Over 3.5 | 23,694 | 20.6% | 20.9% | 1.1 | 3.3% |  |
| Double Chance & Over/Under | 1X & Under 1.5 | 23,694 | 17.3% | 17.1% | 1.4 | 1.1% |  |
| Double Chance & Over/Under | 1X & Under 2.5 | 23,694 | 36.1% | 35.9% | 2.5 | 1.6% |  |
| Double Chance & Over/Under | 1X & Under 3.5 | 23,694 | 49.4% | 49.0% | 2.8 | 2.8% |  |
| Double Chance & Over/Under | 12 & Over 1.5 | 23,694 | 56.2% | 57.1% | 1.8 | 1.5% |  |
| Double Chance & Over/Under | 12 & Over 2.5 | 23,694 | 45.2% | 45.7% | 1.2 | 1.8% |  |
| Double Chance & Over/Under | 12 & Over 3.5 | 23,694 | 22.5% | 23.2% | 1.8 | 2.3% |  |
| Double Chance & Over/Under | 12 & Under 1.5 | 23,694 | 17.6% | 17.6% | 1.4 | 0.5% |  |
| Double Chance & Over/Under | 12 & Under 2.5 | 23,694 | 28.7% | 29.0% | 2.2 | 0.2% |  |
| Double Chance & Over/Under | 12 & Under 3.5 | 23,694 | 51.4% | 51.6% | 2.1 | 0.2% |  |
| Double Chance & Over/Under | X2 & Over 1.5 | 23,694 | 41.2% | 40.9% | 1.8 | 5.9% |  |
| Double Chance & Over/Under | X2 & Over 2.5 | 23,694 | 24.8% | 24.7% | 2.4 | 4.7% |  |
| Double Chance & Over/Under | X2 & Over 3.5 | 23,694 | 15.3% | 15.3% | 1.8 | 2.9% |  |
| Double Chance & Over/Under | X2 & Under 1.5 | 23,694 | 14.9% | 14.4% | 0.9 | 1.4% |  |
| Double Chance & Over/Under | X2 & Under 2.5 | 23,694 | 31.4% | 30.6% | 1.2 | 2.7% |  |
| Double Chance & Over/Under | X2 & Under 3.5 | 23,694 | 40.8% | 40.0% | 1.2 | 4.4% |  |
| Double Chance & GG/NG | 1X & Yes | 23,694 | 39.6% | 39.2% | 2.1 | 1.2% |  |
| Double Chance & GG/NG | 1X & No | 23,694 | 30.4% | 30.8% | 1.2 | 3.4% |  |
| Double Chance & GG/NG | 12 & Yes | 23,694 | 35.0% | 35.6% | 2.8 | 0.4% |  |
| Double Chance & GG/NG | 12 & No | 23,694 | 38.8% | 39.1% | 1.9 | 0.1% |  |
| Double Chance & GG/NG | X2 & Yes | 23,694 | 33.1% | 33.1% | 1.2 | 2.3% |  |
| Double Chance & GG/NG | X2 & No | 23,694 | 23.0% | 22.2% | 1.4 | 3.7% |  |
| Correct Score | 0:0 | 23,694 | 7.3% | 7.0% | 0.9 | 0.4% |  |
| Correct Score | 0:1 | 23,694 | 7.6% | 7.4% | 0.8 | 0.7% |  |
| Correct Score | 0:2 | 23,694 | 4.3% | 4.4% | 0.7 | 1.0% |  |
| Correct Score | 0:3 | 23,694 | 2.6% | 2.2% | 0.6 | 0.3% |  |
| Correct Score | 0:4 | 23,694 | 0.8% | 0.8% | 0.2 | 0.7% |  |
| Correct Score | 1:0 | 23,694 | 10.0% | 10.2% | 1.1 | 0.6% |  |
| Correct Score | 1:1 | 23,694 | 12.1% | 11.8% | 1.3 | -0.1% |  |
| Correct Score | 1:2 | 23,694 | 6.9% | 7.2% | 1.0 | 0.3% |  |
| Correct Score | 1:3 | 23,694 | 2.8% | 2.6% | 0.8 | 0.1% |  |
| Correct Score | 1:4 | 23,694 | 1.0% | 0.9% | 0.2 | 0.4% |  |
| Correct Score | 2:0 | 23,694 | 6.7% | 7.0% | 1.3 | 0.3% |  |
| Correct Score | 2:1 | 23,694 | 9.1% | 9.2% | 1.4 | -0.1% |  |
| Correct Score | 2:2 | 23,694 | 5.4% | 5.2% | 1.4 | -0.5% | left out |
| Correct Score | 2:3 | 23,694 | 1.9% | 2.2% | 0.3 | 0.2% |  |
| Correct Score | 2:4 | 23,694 | 0.6% | 0.6% | 0.1 | 0.3% |  |
| Correct Score | 3:0 | 23,694 | 4.2% | 3.9% | 0.9 | -0.2% |  |
| Correct Score | 3:1 | 23,694 | 4.6% | 4.3% | 1.6 | -0.9% | left out |
| Correct Score | 3:2 | 23,694 | 2.4% | 2.8% | 0.6 | -0.1% |  |
| Correct Score | 3:3 | 23,694 | 1.2% | 1.1% | 0.5 | -0.5% |  |
| Correct Score | 3:4 | 23,694 | 0.3% | 0.4% | 0.1 | 0.2% |  |
| Correct Score | 4:0 | 23,694 | 1.5% | 1.7% | 0.3 | 0.7% |  |
| Correct Score | 4:1 | 23,694 | 1.9% | 1.7% | 0.3 | 0.5% |  |
| Correct Score | 4:2 | 23,694 | 0.9% | 0.9% | 0.1 | 0.1% |  |
| Correct Score | 4:3 | 23,694 | 0.3% | 0.4% | 0.1 | -0.0% |  |
| Correct Score | 4:4 | 23,694 | 0.1% | 0.2% | 0.1 | -0.0% |  |
| Half Time Correct Score | 0:0 | 5,883 | 31.1% | 29.4% | 2.5 | 3.1% |  |
| Half Time Correct Score | 0:1 | 5,883 | 15.9% | 15.8% | 0.8 | 0.9% |  |
| Half Time Correct Score | 0:2 | 5,883 | 4.5% | 4.8% | 0.5 | 1.2% |  |
| Half Time Correct Score | 1:0 | 5,883 | 19.8% | 18.6% | 1.5 | 0.7% |  |
| Half Time Correct Score | 1:1 | 5,883 | 10.3% | 11.0% | 0.9 | 0.3% |  |
| Half Time Correct Score | 1:2 | 5,883 | 2.6% | 2.7% | 0.3 | 0.4% |  |
| Half Time Correct Score | 2:0 | 5,883 | 6.7% | 7.2% | 0.8 | 1.1% |  |
| Half Time Correct Score | 2:1 | 5,883 | 3.4% | 3.5% | 0.6 | 0.4% |  |
| Half Time Correct Score | 2:2 | 5,883 | 0.8% | 1.1% | 0.4 | -0.2% |  |
