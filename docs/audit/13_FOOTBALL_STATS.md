# 13 - Corners, cards, shots, goal times and players: which markets can be stated honestly?

Data: ESPN's free match summaries of 34,724 finished matches of 44 competitions since July 2024, loaded on December 29 2026 for this test, and
the app's own scores. Past results don't guarantee future ones.

## Question

84 markets on the user's list were left out before, because the app stored no corners, cards, shots, goal minutes or player numbers. ESPN's
match summary, which the app already asks for after every match, has them for most competitions. Are they good enough?

## Method

* Every week was worked out from the matches before that week, with the app's own code.
* **Teams:** each team is rated for corners, cards and shots as it is for goals, together with the goals expected from both.
* **Goal times:** the chance of every final score, and how the goals of past matches were spread over the minutes.
* **Players:** only regular starters. Their own numbers are pulled towards those of their position and moved by the goals expected from both
  teams. The stated chance is for a match that the player starts.
* **Recent changes:** see below.
* `scripts/football_stats_backtest.py` repeats the whole test.

## The marks

The same as for the goal markets, set before the first run.

1. The stated chance and the share that won are at most 3 points apart.
2. So they are on average in 10 groups of equally many matches, from the least to the most likely (5 below 6,000).
3. The chances are at most 0.5% worse than always stating the market's own average (Brier score).
4. The pick was shown for at least 500 matches or players. Only chances from 2% to 98% are shown.

## Two looks at the matches since July 2026

All weights were chosen on matches before July 2026. The matches since then were kept apart.

* **First look:** 372 of 504 kinds of picks passed.
* **Why the others failed:** the matches themselves had changed. From June 2026 on they had 27 to 28 shots instead of 25, more saves, more goals and
  fewer cards, in nearly all competitions. ESPN's team numbers also missed most penalties, and half of the competitions had no offsides before.
* **What was changed:** every expected number is now multiplied with how the last 90 days compare with the year before. Penalties are read from
  the match events, and offsides count only where they were recorded. The 90 days and the other new values were not tuned on the matches that were
  kept apart. They were checked on matches from November 2025 to May 2026, where 475 of 504 passed.
* **Second look:** 488 of 504 passed. The table shows this one.

**1X2 - Never Down** was added after that, when SportyBet's rules page had been read. Nothing was fitted for it. Both of its picks passed on these
matches in their only run, so 490 of 506 passed in all.

The reason for the change was found in the matches that were kept apart. So the second look is no blind test any more, and it may flatter the
result a little.

## Result

490 of 506 kinds of picks are in the app: 454 of a match and 36 of a player. 16 failed and are left out. Two more were never likely enough to be
tested, a third goal in the first 15 minutes and a player's goal from a free kick, and are left out too.

Of the 84 markets, 77 are in the app now. These 7 are not:

* **Player Passes, Player Total Attempted Passes, Player Tackles, Player Steals:** the free data has none of them per player.
* **Player to Score a Free Kick:** under 2% for every player, so it could not be tested.
* **To Qualify, Winning Method:** they count extra time, penalties and the first leg. The app knows only 90 minutes.

## What to know

* Many goal time, first half and card markets are hardly better than their own average. Their chances are right, but they say little about one
  match in particular. No price is known for any of them, so nobody has checked whether a bet on them pays.
* The app counts a yellow card as 1 and a red card as 2, leaves out a second yellow card, and leaves out coaches. SportyBet Ghana's rules say
  the same (How to play, Football; read December 30 2026).
* By the same rules a player's shots, assists and card are void if the player doesn't start. Every other player pick still counts if the
  player comes on later. The stated chance is for a match that the player starts, so it is too high for one who only comes on.
* SportyBet settles shots with Opta's numbers where it has them.
* ESPN's corners, cards and shots can differ a little from the numbers that SportyBet settles with.
* The app starts with no such numbers. Each football update adds those of new matches and of up to 40 earlier ones per competition. A
  competition gets these markets once enough of its matches are in, and only the kinds that its last matches had complete.

## Every pick

"Apart in groups" is mark 2 in points, and "Better than the average" is mark 3. Where the stake can come back, only matches where it did not
are counted. For players, "Matches" counts each player's starts.

### Goal times

| Market | Pick | Matches | Stated | Won | Apart in groups | Better than the average | |
|---|---|---|---|---|---|---|---|
| First Goal | Home team | 6,780 | 51.9% | 52.0% | 1.2 | 4.25% |  |
| First Goal | Away team | 6,780 | 42.1% | 41.9% | 1.3 | 4.12% |  |
| Last Goal | Home team | 6,780 | 51.9% | 51.5% | 1.4 | 3.91% |  |
| Last Goal | Away team | 6,780 | 42.1% | 42.4% | 1.9 | 3.56% |  |
| 1X2 - Never Down | Home team | 6,775 | 37.0% | 36.5% | 1.5 | 6.20% |  |
| 1X2 - Never Down | Away team | 6,743 | 25.4% | 25.4% | 1.6 | 6.60% |  |
| 2+ Goals Streak | Home team | 6,776 | 38.5% | 37.6% | 2.1 | 6.25% |  |
| 2+ Goals Streak | Away team | 6,758 | 28.0% | 28.1% | 2.8 | 5.05% |  |
| 2+ Goals Streak | Yes | 6,780 | 59.4% | 58.5% | 2.0 | 1.53% |  |
| 2+ Goals Streak | No | 6,780 | 40.6% | 41.5% | 2.0 | 1.53% |  |
| 3+ Goals Streak | Home team | 6,635 | 15.2% | 14.2% | 1.4 | 4.58% |  |
| 3+ Goals Streak | Away team | 6,009 | 10.2% | 10.3% | 1.3 | 4.43% |  |
| 3+ Goals Streak | Yes | 6,780 | 23.8% | 23.0% | 1.7 | 1.68% |  |
| 3+ Goals Streak | No | 6,780 | 76.2% | 77.0% | 1.7 | 1.68% |  |
| Goal in First 10 Minutes | Yes | 6,780 | 21.6% | 21.7% | 1.4 | 0.27% |  |
| Goal in First 10 Minutes | No | 6,780 | 78.4% | 78.3% | 1.4 | 0.27% |  |
| Goal in First 15 Minutes | Yes | 6,780 | 31.6% | 31.4% | 2.0 | 0.28% |  |
| Goal in First 15 Minutes | No | 6,780 | 68.4% | 68.6% | 2.0 | 0.28% |  |
| Goal in First 30 Minutes | Yes | 6,780 | 54.9% | 54.5% | 1.5 | 0.46% |  |
| Goal in First 30 Minutes | No | 6,780 | 45.1% | 45.5% | 1.5 | 0.46% |  |
| Goal in Last 15 Minutes | Yes | 6,780 | 48.5% | 50.6% | 2.3 | 0.26% |  |
| Goal in Last 15 Minutes | No | 6,780 | 51.5% | 49.4% | 2.3 | 0.26% |  |
| When Will the First Goal Be Scored? | Minute 1-15 | 6,780 | 31.6% | 31.4% | 2.0 | 0.28% |  |
| When Will the First Goal Be Scored? | Minute 16-30 | 6,780 | 23.3% | 23.1% | 1.2 | 0.03% |  |
| When Will the First Goal Be Scored? | Minute 31-45 | 6,780 | 18.7% | 17.2% | 1.6 | -0.14% |  |
| When Will the First Goal Be Scored? | Minute 46-60 | 6,780 | 9.6% | 10.0% | 0.9 | -0.05% |  |
| When Will the First Goal Be Scored? | Minute 61-75 | 6,780 | 5.7% | 6.5% | 0.9 | 0.11% |  |
| When Will the First Goal Be Scored? | Minute 76-90 | 6,780 | 4.9% | 5.7% | 1.1 | -0.25% |  |
| When Will the First Goal Be Scored? | No goal | 6,780 | 6.1% | 6.1% | 1.2 | -0.14% |  |
| When Will the Nth Goal Be Scored? (second goal) | Minute 1-15 | 6,780 | 5.7% | 4.9% | 0.9 | 0.16% |  |
| When Will the Nth Goal Be Scored? (second goal) | Minute 16-30 | 6,780 | 13.5% | 13.5% | 1.8 | -0.14% |  |
| When Will the Nth Goal Be Scored? (second goal) | Minute 31-45 | 6,780 | 19.8% | 18.1% | 1.8 | 0.01% |  |
| When Will the Nth Goal Be Scored? (second goal) | Minute 46-60 | 6,780 | 15.3% | 15.8% | 1.3 | -0.03% |  |
| When Will the Nth Goal Be Scored? (second goal) | Minute 61-75 | 6,780 | 11.9% | 12.5% | 1.3 | -0.11% |  |
| When Will the Nth Goal Be Scored? (second goal) | Minute 76-90 | 6,780 | 12.7% | 12.9% | 1.3 | -0.13% |  |
| When Will the Nth Goal Be Scored? (second goal) | No second goal | 6,780 | 21.1% | 22.3% | 2.5 | 0.56% |  |
| When Will the Nth Goal Be Scored? (third goal) | Minute 16-30 | 6,575 | 4.1% | 3.5% | 0.8 | -0.31% |  |
| When Will the Nth Goal Be Scored? (third goal) | Minute 31-45 | 6,780 | 10.6% | 9.6% | 1.6 | 0.18% |  |
| When Will the Nth Goal Be Scored? (third goal) | Minute 46-60 | 6,780 | 12.1% | 12.7% | 1.6 | 0.10% |  |
| When Will the Nth Goal Be Scored? (third goal) | Minute 61-75 | 6,780 | 12.3% | 12.3% | 1.1 | 0.08% |  |
| When Will the Nth Goal Be Scored? (third goal) | Minute 76-90 | 6,780 | 17.2% | 16.8% | 1.4 | -0.09% |  |
| When Will the Nth Goal Be Scored? (third goal) | No third goal | 6,780 | 43.0% | 44.9% | 3.0 | 1.52% | left out |
| Over/Under Goals in Specific Time Intervals | 1-15: Over 0.5 | 6,780 | 31.6% | 31.4% | 2.0 | 0.28% |  |
| Over/Under Goals in Specific Time Intervals | 1-15: Under 0.5 | 6,780 | 68.4% | 68.6% | 2.0 | 0.28% |  |
| Over/Under Goals in Specific Time Intervals | 1-15: Over 1.5 | 6,780 | 5.7% | 4.9% | 0.9 | 0.16% |  |
| Over/Under Goals in Specific Time Intervals | 1-15: Under 1.5 | 6,780 | 94.3% | 95.1% | 0.9 | 0.16% |  |
| Team to Score in Specific Time Intervals | 1-15: Home team | 6,780 | 18.9% | 18.8% | 1.1 | 0.92% |  |
| Team to Score in Specific Time Intervals | 1-15: Away team | 6,780 | 15.6% | 14.9% | 1.0 | 0.90% |  |
| Over/Under Goals in Specific Time Intervals | 16-30: Over 0.5 | 6,780 | 34.2% | 34.4% | 1.8 | 0.04% |  |
| Over/Under Goals in Specific Time Intervals | 16-30: Under 0.5 | 6,780 | 65.8% | 65.6% | 1.8 | 0.04% |  |
| Over/Under Goals in Specific Time Intervals | 16-30: Over 1.5 | 6,780 | 6.7% | 5.6% | 1.3 | -0.28% |  |
| Over/Under Goals in Specific Time Intervals | 16-30: Under 1.5 | 6,780 | 93.3% | 94.4% | 1.3 | -0.28% |  |
| Team to Score in Specific Time Intervals | 16-30: Home team | 6,780 | 20.6% | 20.4% | 1.8 | 0.32% |  |
| Team to Score in Specific Time Intervals | 16-30: Away team | 6,780 | 17.1% | 16.9% | 0.9 | 1.18% |  |
| Over/Under Goals in Specific Time Intervals | 31-45: Over 0.5 | 6,780 | 41.9% | 39.3% | 2.9 | 0.00% |  |
| Over/Under Goals in Specific Time Intervals | 31-45: Under 0.5 | 6,780 | 58.1% | 60.7% | 2.9 | 0.00% |  |
| Over/Under Goals in Specific Time Intervals | 31-45: Over 1.5 | 6,780 | 10.4% | 8.5% | 1.9 | -0.23% |  |
| Over/Under Goals in Specific Time Intervals | 31-45: Under 1.5 | 6,780 | 89.6% | 91.5% | 1.9 | -0.23% |  |
| Team to Score in Specific Time Intervals | 31-45: Home team | 6,780 | 25.8% | 23.5% | 2.5 | 0.77% |  |
| Team to Score in Specific Time Intervals | 31-45: Away team | 6,780 | 21.5% | 20.1% | 1.5 | 1.32% |  |
| Over/Under Goals in Specific Time Intervals | 46-60: Over 0.5 | 6,780 | 37.3% | 38.6% | 1.3 | 0.44% |  |
| Over/Under Goals in Specific Time Intervals | 46-60: Under 0.5 | 6,780 | 62.7% | 61.4% | 1.3 | 0.44% |  |
| Over/Under Goals in Specific Time Intervals | 46-60: Over 1.5 | 6,780 | 8.1% | 8.3% | 0.9 | 0.12% |  |
| Over/Under Goals in Specific Time Intervals | 46-60: Under 1.5 | 6,780 | 91.9% | 91.7% | 0.9 | 0.12% |  |
| Team to Score in Specific Time Intervals | 46-60: Home team | 6,780 | 22.6% | 23.3% | 1.1 | 1.60% |  |
| Team to Score in Specific Time Intervals | 46-60: Away team | 6,780 | 18.8% | 19.2% | 1.7 | 0.99% |  |
| Over/Under Goals in Specific Time Intervals | 61-75: Over 0.5 | 6,780 | 36.0% | 39.1% | 3.2 | -0.19% | left out |
| Over/Under Goals in Specific Time Intervals | 61-75: Under 0.5 | 6,780 | 64.0% | 60.9% | 3.2 | -0.19% | left out |
| Over/Under Goals in Specific Time Intervals | 61-75: Over 1.5 | 6,780 | 7.5% | 7.2% | 0.5 | 0.26% |  |
| Over/Under Goals in Specific Time Intervals | 61-75: Under 1.5 | 6,780 | 92.5% | 92.8% | 0.5 | 0.26% |  |
| Team to Score in Specific Time Intervals | 61-75: Home team | 6,780 | 21.8% | 22.5% | 1.2 | 1.30% |  |
| Team to Score in Specific Time Intervals | 61-75: Away team | 6,780 | 18.1% | 19.9% | 1.9 | 0.99% |  |
| Over/Under Goals in Specific Time Intervals | 76-90: Over 0.5 | 6,780 | 48.5% | 50.6% | 2.3 | 0.26% |  |
| Over/Under Goals in Specific Time Intervals | 76-90: Under 0.5 | 6,780 | 51.5% | 49.4% | 2.3 | 0.26% |  |
| Over/Under Goals in Specific Time Intervals | 76-90: Over 1.5 | 6,780 | 14.5% | 14.0% | 1.1 | 0.71% |  |
| Over/Under Goals in Specific Time Intervals | 76-90: Under 1.5 | 6,780 | 85.5% | 86.0% | 1.1 | 0.71% |  |
| Team to Score in Specific Time Intervals | 76-90: Home team | 6,780 | 30.5% | 31.0% | 1.2 | 2.36% |  |
| Team to Score in Specific Time Intervals | 76-90: Away team | 6,780 | 25.6% | 26.6% | 1.4 | 1.28% |  |

### Corners

| Market | Pick | Matches | Stated | Won | Apart in groups | Better than the average | |
|---|---|---|---|---|---|---|---|
| Total Match Corners Over/Under | Over 6.5 | 5,365 | 83.4% | 84.5% | 1.0 | 1.18% |  |
| Total Match Corners Over/Under | Under 6.5 | 5,365 | 16.6% | 15.5% | 1.0 | 1.18% |  |
| Total Match Corners Over/Under | Over 7.5 | 5,365 | 73.9% | 75.5% | 1.5 | 1.47% |  |
| Total Match Corners Over/Under | Under 7.5 | 5,365 | 26.1% | 24.5% | 1.5 | 1.47% |  |
| Total Match Corners Over/Under | Over 8.5 | 5,365 | 62.8% | 64.3% | 1.5 | 1.65% |  |
| Total Match Corners Over/Under | Under 8.5 | 5,365 | 37.2% | 35.7% | 1.5 | 1.65% |  |
| Total Match Corners Over/Under | Over 9.5 | 5,365 | 51.0% | 52.2% | 1.2 | 1.80% |  |
| Total Match Corners Over/Under | Under 9.5 | 5,365 | 49.0% | 47.8% | 1.2 | 1.80% |  |
| Total Match Corners Over/Under | Over 10.5 | 5,365 | 39.6% | 41.8% | 2.1 | 1.81% |  |
| Total Match Corners Over/Under | Under 10.5 | 5,365 | 60.4% | 58.2% | 2.1 | 1.81% |  |
| Total Match Corners Over/Under | Over 11.5 | 5,365 | 29.4% | 31.4% | 2.0 | 1.88% |  |
| Total Match Corners Over/Under | Under 11.5 | 5,365 | 70.6% | 68.6% | 2.0 | 1.88% |  |
| Total Match Corners Over/Under | Over 12.5 | 5,365 | 20.9% | 22.3% | 1.6 | 1.98% |  |
| Total Match Corners Over/Under | Under 12.5 | 5,365 | 79.1% | 77.7% | 1.6 | 1.98% |  |
| Total Match Corners Over/Under | Over 13.5 | 5,365 | 14.2% | 16.0% | 1.8 | 1.71% |  |
| Total Match Corners Over/Under | Under 13.5 | 5,365 | 85.8% | 84.0% | 1.8 | 1.71% |  |
| Home Team Corners Over/Under | Over 2.5 | 5,363 | 84.8% | 84.9% | 0.5 | 4.15% |  |
| Home Team Corners Over/Under | Under 2.5 | 5,363 | 15.2% | 15.1% | 0.5 | 4.15% |  |
| Home Team Corners Over/Under | Over 3.5 | 5,365 | 72.5% | 72.3% | 0.9 | 5.21% |  |
| Home Team Corners Over/Under | Under 3.5 | 5,365 | 27.5% | 27.7% | 0.9 | 5.21% |  |
| Home Team Corners Over/Under | Over 4.5 | 5,365 | 58.4% | 58.6% | 0.8 | 5.50% |  |
| Home Team Corners Over/Under | Under 4.5 | 5,365 | 41.6% | 41.4% | 0.8 | 5.50% |  |
| Home Team Corners Over/Under | Over 5.5 | 5,365 | 44.4% | 44.6% | 1.4 | 6.58% |  |
| Home Team Corners Over/Under | Under 5.5 | 5,365 | 55.6% | 55.4% | 1.4 | 6.58% |  |
| Home Team Corners Over/Under | Over 6.5 | 5,365 | 31.9% | 32.6% | 2.1 | 6.50% |  |
| Home Team Corners Over/Under | Under 6.5 | 5,365 | 68.1% | 67.4% | 2.1 | 6.50% |  |
| Home Team Corners Over/Under | Over 7.5 | 5,365 | 21.8% | 22.9% | 1.5 | 5.72% |  |
| Home Team Corners Over/Under | Under 7.5 | 5,365 | 78.2% | 77.1% | 1.5 | 5.72% |  |
| Home Team Corners Over/Under | Over 8.5 | 5,359 | 14.2% | 15.7% | 1.6 | 4.96% |  |
| Home Team Corners Over/Under | Under 8.5 | 5,359 | 85.8% | 84.3% | 1.6 | 4.96% |  |
| Away Team Corners Over/Under | Over 2.5 | 5,365 | 74.4% | 76.3% | 1.9 | 3.68% |  |
| Away Team Corners Over/Under | Under 2.5 | 5,365 | 25.6% | 23.7% | 1.9 | 3.68% |  |
| Away Team Corners Over/Under | Over 3.5 | 5,365 | 58.9% | 59.7% | 0.9 | 5.51% |  |
| Away Team Corners Over/Under | Under 3.5 | 5,365 | 41.1% | 40.3% | 0.9 | 5.51% |  |
| Away Team Corners Over/Under | Over 4.5 | 5,365 | 43.6% | 44.2% | 0.8 | 5.67% |  |
| Away Team Corners Over/Under | Under 4.5 | 5,365 | 56.4% | 55.8% | 0.8 | 5.67% |  |
| Away Team Corners Over/Under | Over 5.5 | 5,365 | 30.4% | 30.4% | 1.2 | 6.19% |  |
| Away Team Corners Over/Under | Under 5.5 | 5,365 | 69.6% | 69.6% | 1.2 | 6.19% |  |
| Away Team Corners Over/Under | Over 6.5 | 5,363 | 20.1% | 20.0% | 1.3 | 5.39% |  |
| Away Team Corners Over/Under | Under 6.5 | 5,363 | 79.9% | 80.0% | 1.4 | 5.39% |  |
| Away Team Corners Over/Under | Over 7.5 | 5,347 | 12.7% | 12.2% | 1.0 | 4.88% |  |
| Away Team Corners Over/Under | Under 7.5 | 5,347 | 87.3% | 87.8% | 1.0 | 4.88% |  |
| Away Team Corners Over/Under | Over 8.5 | 5,193 | 7.8% | 7.8% | 1.1 | 4.27% |  |
| Away Team Corners Over/Under | Under 8.5 | 5,193 | 92.2% | 92.2% | 1.1 | 4.27% |  |
| 1st Half Total Corners Over/Under | Over 2.5 | 2,384 | 82.0% | 82.7% | 2.0 | -0.10% |  |
| 1st Half Total Corners Over/Under | Under 2.5 | 2,384 | 18.0% | 17.3% | 2.0 | -0.10% |  |
| 1st Half Total Corners Over/Under | Over 3.5 | 2,384 | 66.2% | 66.7% | 2.1 | 0.23% |  |
| 1st Half Total Corners Over/Under | Under 3.5 | 2,384 | 33.8% | 33.3% | 2.0 | 0.23% |  |
| 1st Half Total Corners Over/Under | Over 4.5 | 2,384 | 48.9% | 48.6% | 1.1 | 0.72% |  |
| 1st Half Total Corners Over/Under | Under 4.5 | 2,384 | 51.1% | 51.4% | 1.2 | 0.72% |  |
| 1st Half Total Corners Over/Under | Over 5.5 | 2,384 | 33.2% | 33.0% | 1.4 | 1.25% |  |
| 1st Half Total Corners Over/Under | Under 5.5 | 2,384 | 66.8% | 67.0% | 1.4 | 1.25% |  |
| 1st Half Total Corners Over/Under | Over 6.5 | 2,384 | 20.7% | 20.8% | 1.4 | 0.95% |  |
| 1st Half Total Corners Over/Under | Under 6.5 | 2,384 | 79.3% | 79.2% | 1.4 | 0.95% |  |
| 1st Half Total Corners Over/Under | Over 7.5 | 2,384 | 12.0% | 12.5% | 1.3 | 1.07% |  |
| 1st Half Total Corners Over/Under | Under 7.5 | 2,384 | 88.0% | 87.5% | 1.4 | 1.07% |  |
| 1st Half Home Team Corners Over/Under | Over 0.5 | 2,384 | 89.4% | 90.1% | 0.8 | 1.81% |  |
| 1st Half Home Team Corners Over/Under | Under 0.5 | 2,384 | 10.6% | 9.9% | 0.8 | 1.81% |  |
| 1st Half Home Team Corners Over/Under | Over 1.5 | 2,384 | 68.7% | 68.2% | 1.2 | 3.39% |  |
| 1st Half Home Team Corners Over/Under | Under 1.5 | 2,384 | 31.3% | 31.8% | 1.2 | 3.39% |  |
| 1st Half Home Team Corners Over/Under | Over 2.5 | 2,384 | 45.9% | 45.8% | 3.6 | 5.14% | left out |
| 1st Half Home Team Corners Over/Under | Under 2.5 | 2,384 | 54.1% | 54.2% | 3.6 | 5.14% | left out |
| 1st Half Home Team Corners Over/Under | Over 3.5 | 2,384 | 27.2% | 28.7% | 2.7 | 4.61% |  |
| 1st Half Home Team Corners Over/Under | Under 3.5 | 2,384 | 72.8% | 71.3% | 2.8 | 4.61% |  |
| 1st Half Home Team Corners Over/Under | Over 4.5 | 2,384 | 14.6% | 16.1% | 2.2 | 3.92% |  |
| 1st Half Home Team Corners Over/Under | Under 4.5 | 2,384 | 85.4% | 83.9% | 2.3 | 3.92% |  |
| 1st Half Away Team Corners Over/Under | Over 0.5 | 2,384 | 83.4% | 83.1% | 2.2 | 2.28% |  |
| 1st Half Away Team Corners Over/Under | Under 0.5 | 2,384 | 16.6% | 16.9% | 2.2 | 2.28% |  |
| 1st Half Away Team Corners Over/Under | Over 1.5 | 2,384 | 57.7% | 55.8% | 3.2 | 2.52% | left out |
| 1st Half Away Team Corners Over/Under | Under 1.5 | 2,384 | 42.3% | 44.2% | 3.3 | 2.52% | left out |
| 1st Half Away Team Corners Over/Under | Over 2.5 | 2,384 | 34.4% | 33.4% | 1.2 | 3.68% |  |
| 1st Half Away Team Corners Over/Under | Under 2.5 | 2,384 | 65.6% | 66.6% | 1.3 | 3.68% |  |
| 1st Half Away Team Corners Over/Under | Over 3.5 | 2,384 | 18.2% | 17.3% | 2.5 | 4.17% |  |
| 1st Half Away Team Corners Over/Under | Under 3.5 | 2,384 | 81.8% | 82.7% | 2.5 | 4.17% |  |
| 1st Half Away Team Corners Over/Under | Over 4.5 | 2,375 | 8.8% | 8.2% | 1.4 | 3.04% |  |
| 1st Half Away Team Corners Over/Under | Under 4.5 | 2,375 | 91.2% | 91.8% | 1.4 | 3.04% |  |
| 2nd Half Total Corners Over/Under | Over 2.5 | 2,384 | 86.8% | 89.1% | 2.3 | -0.27% |  |
| 2nd Half Total Corners Over/Under | Under 2.5 | 2,384 | 13.2% | 10.9% | 2.3 | -0.27% |  |
| 2nd Half Total Corners Over/Under | Over 3.5 | 2,384 | 73.5% | 76.2% | 2.7 | 0.18% |  |
| 2nd Half Total Corners Over/Under | Under 3.5 | 2,384 | 26.5% | 23.8% | 2.7 | 0.18% |  |
| 2nd Half Total Corners Over/Under | Over 4.5 | 2,384 | 57.4% | 59.8% | 2.4 | 0.50% |  |
| 2nd Half Total Corners Over/Under | Under 4.5 | 2,384 | 42.6% | 40.2% | 2.4 | 0.50% |  |
| 2nd Half Total Corners Over/Under | Over 5.5 | 2,384 | 41.4% | 45.0% | 3.7 | 0.21% | left out |
| 2nd Half Total Corners Over/Under | Under 5.5 | 2,384 | 58.6% | 55.0% | 3.7 | 0.21% | left out |
| 2nd Half Total Corners Over/Under | Over 6.5 | 2,384 | 27.6% | 31.7% | 4.1 | -0.47% | left out |
| 2nd Half Total Corners Over/Under | Under 6.5 | 2,384 | 72.4% | 68.3% | 4.1 | -0.47% | left out |
| 2nd Half Total Corners Over/Under | Over 7.5 | 2,384 | 17.1% | 19.8% | 2.7 | -0.03% |  |
| 2nd Half Total Corners Over/Under | Under 7.5 | 2,384 | 82.9% | 80.2% | 2.7 | -0.03% |  |
| 2nd Half Home Team Corners Over/Under | Over 0.5 | 2,383 | 91.5% | 91.0% | 0.6 | 1.09% |  |
| 2nd Half Home Team Corners Over/Under | Under 0.5 | 2,383 | 8.5% | 9.0% | 0.6 | 1.09% |  |
| 2nd Half Home Team Corners Over/Under | Over 1.5 | 2,384 | 73.5% | 73.3% | 2.0 | 1.47% |  |
| 2nd Half Home Team Corners Over/Under | Under 1.5 | 2,384 | 26.5% | 26.7% | 2.0 | 1.47% |  |
| 2nd Half Home Team Corners Over/Under | Over 2.5 | 2,384 | 51.9% | 52.0% | 1.5 | 2.85% |  |
| 2nd Half Home Team Corners Over/Under | Under 2.5 | 2,384 | 48.1% | 48.0% | 1.6 | 2.85% |  |
| 2nd Half Home Team Corners Over/Under | Over 3.5 | 2,384 | 32.8% | 35.1% | 2.5 | 1.91% |  |
| 2nd Half Home Team Corners Over/Under | Under 3.5 | 2,384 | 67.2% | 64.9% | 2.4 | 1.91% |  |
| 2nd Half Home Team Corners Over/Under | Over 4.5 | 2,384 | 18.8% | 23.0% | 4.2 | 0.86% | left out |
| 2nd Half Home Team Corners Over/Under | Under 4.5 | 2,384 | 81.2% | 77.0% | 4.2 | 0.86% | left out |
| 2nd Half Away Team Corners Over/Under | Over 0.5 | 2,384 | 86.0% | 85.9% | 1.1 | 2.07% |  |
| 2nd Half Away Team Corners Over/Under | Under 0.5 | 2,384 | 14.0% | 14.1% | 1.1 | 2.07% |  |
| 2nd Half Away Team Corners Over/Under | Over 1.5 | 2,384 | 62.7% | 63.3% | 0.9 | 2.50% |  |
| 2nd Half Away Team Corners Over/Under | Under 1.5 | 2,384 | 37.3% | 36.7% | 1.0 | 2.50% |  |
| 2nd Half Away Team Corners Over/Under | Over 2.5 | 2,384 | 39.7% | 40.4% | 2.2 | 1.73% |  |
| 2nd Half Away Team Corners Over/Under | Under 2.5 | 2,384 | 60.3% | 59.6% | 2.2 | 1.73% |  |
| 2nd Half Away Team Corners Over/Under | Over 3.5 | 2,384 | 22.4% | 23.1% | 1.2 | 2.05% |  |
| 2nd Half Away Team Corners Over/Under | Under 3.5 | 2,384 | 77.6% | 76.9% | 1.3 | 2.05% |  |
| 2nd Half Away Team Corners Over/Under | Over 4.5 | 2,384 | 11.5% | 12.7% | 1.2 | 1.55% |  |
| 2nd Half Away Team Corners Over/Under | Under 4.5 | 2,384 | 88.5% | 87.3% | 1.2 | 1.55% |  |
| First Corner | Home team | 2,384 | 55.3% | 56.6% | 1.5 | 2.49% |  |
| First Corner | Away team | 2,384 | 44.7% | 43.4% | 1.5 | 2.49% |  |
| Last Corner | Home team | 2,384 | 55.3% | 54.9% | 1.3 | 1.10% |  |
| Last Corner | Away team | 2,384 | 44.7% | 45.1% | 1.2 | 1.10% |  |
| Race to 3 Corners | Home team | 2,384 | 57.2% | 58.0% | 2.3 | 7.16% |  |
| Race to 3 Corners | Away team | 2,386 | 40.6% | 40.0% | 2.4 | 6.94% |  |
| Race to 5 Corners | Home team | 2,385 | 48.9% | 50.0% | 1.4 | 7.43% |  |
| Race to 5 Corners | Away team | 2,386 | 31.9% | 31.1% | 2.1 | 7.42% |  |
| Race to 7 Corners | Home team | 2,385 | 30.6% | 33.0% | 3.1 | 6.60% | left out |
| Race to 7 Corners | Away team | 2,386 | 17.9% | 17.1% | 1.5 | 5.54% |  |
| Race to 9 Corners | Home team | 2,380 | 14.4% | 16.5% | 2.1 | 4.51% |  |
| Race to 9 Corners | Away team | 2,293 | 7.6% | 7.8% | 1.2 | 3.52% |  |
| Corner Handicap | Home (-3.5): Home team | 5,365 | 27.7% | 27.3% | 0.6 | 7.37% |  |
| Corner Handicap | Home (-2.5): Home team | 5,365 | 36.1% | 35.4% | 0.8 | 7.76% |  |
| Corner Handicap | Home (-1.5): Home team | 5,365 | 45.3% | 45.1% | 1.0 | 8.29% |  |
| Corner Handicap | Home (-0.5): Home team | 5,365 | 54.7% | 54.8% | 1.6 | 8.50% |  |
| Corner Handicap | Home (+0.5): Home team | 5,365 | 63.8% | 64.0% | 1.3 | 8.04% |  |
| Corner Handicap | Home (+1.5): Home team | 5,365 | 72.2% | 72.1% | 1.0 | 7.57% |  |
| Corner Handicap | Home (+2.5): Home team | 5,360 | 79.5% | 79.4% | 1.1 | 7.33% |  |
| Corner Handicap | Home (+3.5): Home team | 5,334 | 85.3% | 85.5% | 1.0 | 6.62% |  |
| Corner Handicap | Away (-3.5): Away team | 5,334 | 14.7% | 14.5% | 1.1 | 6.62% |  |
| Corner Handicap | Away (-2.5): Away team | 5,360 | 20.5% | 20.6% | 1.1 | 7.33% |  |
| Corner Handicap | Away (-1.5): Away team | 5,365 | 27.8% | 27.9% | 1.0 | 7.57% |  |
| Corner Handicap | Away (-0.5): Away team | 5,365 | 36.2% | 36.0% | 1.3 | 8.04% |  |
| Corner Handicap | Away (+0.5): Away team | 5,365 | 45.3% | 45.2% | 1.6 | 8.50% |  |
| Corner Handicap | Away (+1.5): Away team | 5,365 | 54.7% | 54.9% | 1.0 | 8.29% |  |
| Corner Handicap | Away (+2.5): Away team | 5,365 | 63.9% | 64.6% | 0.8 | 7.76% |  |
| Corner Handicap | Away (+3.5): Away team | 5,365 | 72.3% | 72.7% | 0.6 | 7.37% |  |
| Exact Corner Count | 4 | 4,370 | 2.9% | 2.7% | 0.3 | 0.23% |  |
| Exact Corner Count | 5 | 5,357 | 4.8% | 4.2% | 0.7 | 0.12% |  |
| Exact Corner Count | 6 | 5,365 | 7.2% | 6.9% | 0.4 | 0.43% |  |
| Exact Corner Count | 7 | 5,365 | 9.5% | 9.0% | 0.7 | 0.23% |  |
| Exact Corner Count | 8 | 5,365 | 11.1% | 11.2% | 0.6 | 0.07% |  |
| Exact Corner Count | 9 | 5,365 | 11.8% | 12.0% | 0.5 | 0.03% |  |
| Exact Corner Count | 10 | 5,365 | 11.4% | 10.5% | 0.9 | -0.09% |  |
| Exact Corner Count | 11 | 5,365 | 10.2% | 10.4% | 0.6 | 0.04% |  |
| Exact Corner Count | 12 | 5,365 | 8.5% | 9.1% | 0.9 | 0.00% |  |
| Exact Corner Count | 13 | 5,365 | 6.7% | 6.3% | 0.6 | 0.11% |  |
| Exact Corner Count | 14 | 5,364 | 4.9% | 5.9% | 1.2 | -0.04% |  |
| Exact Corner Count | 15 | 5,169 | 3.5% | 3.8% | 0.5 | 0.37% |  |

### Cards

| Market | Pick | Matches | Stated | Won | Apart in groups | Better than the average | |
|---|---|---|---|---|---|---|---|
| Total Yellow Cards Over/Under | Over 1.5 | 5,636 | 88.3% | 89.0% | 1.3 | 2.03% |  |
| Total Yellow Cards Over/Under | Under 1.5 | 5,636 | 11.7% | 11.0% | 1.3 | 2.03% |  |
| Total Yellow Cards Over/Under | Over 2.5 | 5,637 | 72.2% | 73.5% | 1.4 | 4.38% |  |
| Total Yellow Cards Over/Under | Under 2.5 | 5,637 | 27.8% | 26.5% | 1.4 | 4.38% |  |
| Total Yellow Cards Over/Under | Over 3.5 | 5,637 | 52.5% | 55.0% | 2.5 | 5.20% |  |
| Total Yellow Cards Over/Under | Under 3.5 | 5,637 | 47.5% | 45.0% | 2.5 | 5.20% |  |
| Total Yellow Cards Over/Under | Over 4.5 | 5,637 | 34.0% | 36.3% | 2.3 | 5.09% |  |
| Total Yellow Cards Over/Under | Under 4.5 | 5,637 | 66.0% | 63.7% | 2.3 | 5.09% |  |
| Total Yellow Cards Over/Under | Over 5.5 | 5,618 | 19.8% | 21.2% | 1.4 | 3.99% |  |
| Total Yellow Cards Over/Under | Under 5.5 | 5,618 | 80.2% | 78.8% | 1.4 | 3.99% |  |
| Total Yellow Cards Over/Under | Over 6.5 | 5,437 | 10.7% | 11.6% | 0.9 | 3.12% |  |
| Total Yellow Cards Over/Under | Under 6.5 | 5,437 | 89.3% | 88.4% | 0.9 | 3.12% |  |
| Total Yellow Cards Over/Under | Over 7.5 | 4,624 | 5.8% | 5.8% | 0.7 | 0.56% |  |
| Total Yellow Cards Over/Under | Under 7.5 | 4,624 | 94.2% | 94.2% | 0.7 | 0.56% |  |
| Total Red Cards Over/Under | Over 0.5 | 5,637 | 18.1% | 19.0% | 1.0 | 2.90% |  |
| Total Red Cards Over/Under | Under 0.5 | 5,637 | 81.9% | 81.0% | 1.0 | 2.90% |  |
| Total Red Cards Over/Under | Over 1.5 | 2,624 | 4.0% | 3.4% | 0.6 | 0.89% |  |
| Total Red Cards Over/Under | Under 1.5 | 2,624 | 96.0% | 96.6% | 0.6 | 0.89% |  |
| Red Card in Match | Yes | 5,637 | 18.1% | 19.0% | 1.0 | 2.90% |  |
| Red Card in Match | No | 5,637 | 81.9% | 81.0% | 1.0 | 2.90% |  |
| Home Team Cards | Over 0.5 | 5,637 | 86.3% | 86.5% | 0.5 | 2.79% |  |
| Home Team Cards | Under 0.5 | 5,637 | 13.7% | 13.5% | 0.5 | 2.79% |  |
| Home Team Cards | Over 1.5 | 5,637 | 58.2% | 59.8% | 1.8 | 4.23% |  |
| Home Team Cards | Under 1.5 | 5,637 | 41.8% | 40.2% | 1.8 | 4.23% |  |
| Home Team Cards | Over 2.5 | 5,637 | 31.6% | 33.0% | 1.8 | 4.15% |  |
| Home Team Cards | Under 2.5 | 5,637 | 68.4% | 67.0% | 1.8 | 4.15% |  |
| Home Team Cards | Over 3.5 | 5,588 | 14.5% | 16.1% | 1.8 | 3.53% |  |
| Home Team Cards | Under 3.5 | 5,588 | 85.5% | 83.9% | 1.7 | 3.53% |  |
| Home Team Cards | Over 4.5 | 4,889 | 6.4% | 7.2% | 1.0 | 2.04% |  |
| Home Team Cards | Under 4.5 | 4,889 | 93.6% | 92.8% | 1.0 | 2.04% |  |
| Home Team Cards | Over 5.5 | 2,039 | 3.9% | 5.1% | 1.2 | 0.65% |  |
| Home Team Cards | Under 5.5 | 2,039 | 96.1% | 94.9% | 1.2 | 0.65% |  |
| Away Team Cards | Over 0.5 | 5,635 | 89.4% | 89.8% | 1.1 | 2.70% |  |
| Away Team Cards | Under 0.5 | 5,635 | 10.6% | 10.2% | 1.1 | 2.70% |  |
| Away Team Cards | Over 1.5 | 5,637 | 64.8% | 67.3% | 2.5 | 4.56% |  |
| Away Team Cards | Under 1.5 | 5,637 | 35.2% | 32.7% | 2.5 | 4.56% |  |
| Away Team Cards | Over 2.5 | 5,637 | 38.4% | 40.9% | 2.5 | 4.60% |  |
| Away Team Cards | Under 2.5 | 5,637 | 61.6% | 59.1% | 2.5 | 4.60% |  |
| Away Team Cards | Over 3.5 | 5,626 | 19.3% | 19.8% | 1.3 | 3.77% |  |
| Away Team Cards | Under 3.5 | 5,626 | 80.7% | 80.2% | 1.3 | 3.77% |  |
| Away Team Cards | Over 4.5 | 5,382 | 8.8% | 8.2% | 0.6 | 1.90% |  |
| Away Team Cards | Under 4.5 | 5,382 | 91.2% | 91.8% | 0.5 | 1.90% |  |
| Away Team Cards | Over 5.5 | 3,575 | 4.5% | 3.8% | 0.7 | 0.15% |  |
| Away Team Cards | Under 5.5 | 3,575 | 95.5% | 96.2% | 0.7 | 0.15% |  |
| 1st Half Cards | Over 0.5 | 5,637 | 72.9% | 74.3% | 1.5 | 1.59% |  |
| 1st Half Cards | Under 0.5 | 5,637 | 27.1% | 25.7% | 1.5 | 1.59% |  |
| 1st Half Cards | Over 1.5 | 5,637 | 40.5% | 43.4% | 2.9 | 2.79% |  |
| 1st Half Cards | Under 1.5 | 5,637 | 59.5% | 56.6% | 2.9 | 2.79% |  |
| 1st Half Cards | Over 2.5 | 5,637 | 18.5% | 20.2% | 1.9 | 2.45% |  |
| 1st Half Cards | Under 2.5 | 5,637 | 81.5% | 79.8% | 1.8 | 2.45% |  |
| 1st Half Cards | Over 3.5 | 5,510 | 7.5% | 7.7% | 0.4 | 1.67% |  |
| 1st Half Cards | Under 3.5 | 5,510 | 92.5% | 92.3% | 0.4 | 1.67% |  |
| 1st Half Cards | Over 4.5 | 3,326 | 3.6% | 3.7% | 0.6 | 0.71% |  |
| 1st Half Cards | Under 4.5 | 3,326 | 96.4% | 96.3% | 0.6 | 0.71% |  |
| 1st Half Cards | Over 5.5 | 402 | 2.6% | 3.7% | 1.7 | -0.42% | left out |
| 1st Half Cards | Under 5.5 | 402 | 97.4% | 96.3% | 1.7 | -0.42% | left out |
| 2nd Half Cards | Over 0.5 | 5,628 | 92.1% | 91.9% | 1.2 | 0.67% |  |
| 2nd Half Cards | Under 0.5 | 5,628 | 7.9% | 8.1% | 1.2 | 0.67% |  |
| 2nd Half Cards | Over 1.5 | 5,637 | 73.8% | 74.3% | 2.3 | 2.29% |  |
| 2nd Half Cards | Under 1.5 | 5,637 | 26.2% | 25.7% | 2.2 | 2.29% |  |
| 2nd Half Cards | Over 2.5 | 5,637 | 51.3% | 52.3% | 1.7 | 3.65% |  |
| 2nd Half Cards | Under 2.5 | 5,637 | 48.7% | 47.7% | 1.7 | 3.65% |  |
| 2nd Half Cards | Over 3.5 | 5,637 | 31.4% | 32.1% | 1.1 | 3.66% |  |
| 2nd Half Cards | Under 3.5 | 5,637 | 68.6% | 67.9% | 1.2 | 3.66% |  |
| 2nd Half Cards | Over 4.5 | 5,627 | 17.3% | 17.7% | 0.8 | 3.74% |  |
| 2nd Half Cards | Under 4.5 | 5,627 | 82.7% | 82.3% | 0.7 | 3.74% |  |
| 2nd Half Cards | Over 5.5 | 5,410 | 9.0% | 9.8% | 0.8 | 2.71% |  |
| 2nd Half Cards | Under 5.5 | 5,410 | 91.0% | 90.2% | 0.8 | 2.71% |  |
| First Card | Home team | 5,637 | 45.7% | 44.1% | 2.9 | 1.47% |  |
| First Card | Away team | 5,637 | 52.0% | 53.5% | 2.8 | 1.49% |  |
| Last Card | Home team | 5,637 | 45.7% | 46.2% | 0.9 | 0.81% |  |
| Last Card | Away team | 5,637 | 52.0% | 51.4% | 0.7 | 0.82% |  |
| Card Handicap | Home (-2.5): Home team | 5,520 | 6.6% | 7.2% | 0.6 | 1.25% |  |
| Card Handicap | Home (-1.5): Home team | 5,636 | 16.0% | 16.2% | 0.8 | 1.79% |  |
| Card Handicap | Home (-0.5): Home team | 5,637 | 33.3% | 33.0% | 1.2 | 2.55% |  |
| Card Handicap | Home (+0.5): Home team | 5,637 | 56.1% | 55.7% | 1.0 | 2.80% |  |
| Card Handicap | Home (+1.5): Home team | 5,637 | 76.3% | 75.8% | 1.2 | 1.76% |  |
| Card Handicap | Home (+2.5): Home team | 5,627 | 89.1% | 89.6% | 0.8 | 1.19% |  |
| Card Handicap | Away (-2.5): Away team | 5,627 | 10.9% | 10.4% | 0.8 | 1.19% |  |
| Card Handicap | Away (-1.5): Away team | 5,637 | 23.7% | 24.2% | 1.2 | 1.76% |  |
| Card Handicap | Away (-0.5): Away team | 5,637 | 43.9% | 44.3% | 1.0 | 2.80% |  |
| Card Handicap | Away (+0.5): Away team | 5,637 | 66.7% | 67.0% | 1.2 | 2.55% |  |
| Card Handicap | Away (+1.5): Away team | 5,636 | 84.0% | 83.8% | 0.8 | 1.79% |  |
| Card Handicap | Away (+2.5): Away team | 5,520 | 93.4% | 92.8% | 0.6 | 1.25% |  |
| Both Teams to Receive Cards | Yes | 5,637 | 78.1% | 78.7% | 1.1 | 3.49% |  |
| Both Teams to Receive Cards | No | 5,637 | 21.9% | 21.3% | 1.1 | 3.49% |  |
| Player to Be Carded | Player (starter) | 68,196 | 15.2% | 17.1% | 1.9 | 1.07% |  |
| First Player Booked | Player (starter) | 67,703 | 4.5% | 4.6% | 0.2 | 0.24% |  |

### Shots

| Market | Pick | Matches | Stated | Won | Apart in groups | Better than the average | |
|---|---|---|---|---|---|---|---|
| Total Shots Over/Under | Over 16.5 | 3,476 | 95.5% | 96.0% | 0.7 | 3.13% |  |
| Total Shots Over/Under | Under 16.5 | 3,476 | 4.5% | 4.0% | 0.7 | 3.13% |  |
| Total Shots Over/Under | Over 17.5 | 4,571 | 94.3% | 94.6% | 0.4 | 3.33% |  |
| Total Shots Over/Under | Under 17.5 | 4,571 | 5.7% | 5.4% | 0.4 | 3.33% |  |
| Total Shots Over/Under | Over 18.5 | 5,086 | 92.3% | 92.9% | 0.7 | 3.77% |  |
| Total Shots Over/Under | Under 18.5 | 5,086 | 7.7% | 7.1% | 0.7 | 3.77% |  |
| Total Shots Over/Under | Over 19.5 | 5,295 | 89.5% | 90.4% | 1.0 | 5.40% |  |
| Total Shots Over/Under | Under 19.5 | 5,295 | 10.5% | 9.6% | 1.0 | 5.40% |  |
| Total Shots Over/Under | Over 20.5 | 5,354 | 86.0% | 86.9% | 1.1 | 6.06% |  |
| Total Shots Over/Under | Under 20.5 | 5,354 | 14.0% | 13.1% | 1.1 | 6.06% |  |
| Total Shots Over/Under | Over 21.5 | 5,363 | 81.7% | 83.2% | 1.5 | 6.05% |  |
| Total Shots Over/Under | Under 21.5 | 5,363 | 18.3% | 16.8% | 1.5 | 6.05% |  |
| Total Shots Over/Under | Over 22.5 | 5,366 | 76.7% | 78.4% | 1.7 | 6.80% |  |
| Total Shots Over/Under | Under 22.5 | 5,366 | 23.3% | 21.6% | 1.7 | 6.80% |  |
| Total Shots Over/Under | Over 23.5 | 5,366 | 71.2% | 72.7% | 1.5 | 7.11% |  |
| Total Shots Over/Under | Under 23.5 | 5,366 | 28.8% | 27.3% | 1.5 | 7.11% |  |
| Total Shots Over/Under | Over 24.5 | 5,366 | 65.3% | 67.1% | 1.8 | 6.88% |  |
| Total Shots Over/Under | Under 24.5 | 5,366 | 34.7% | 32.9% | 1.8 | 6.88% |  |
| Total Shots Over/Under | Over 25.5 | 5,366 | 59.0% | 61.1% | 2.1 | 6.35% |  |
| Total Shots Over/Under | Under 25.5 | 5,366 | 41.0% | 38.9% | 2.1 | 6.35% |  |
| Total Shots Over/Under | Over 26.5 | 5,366 | 52.7% | 55.2% | 2.5 | 6.28% |  |
| Total Shots Over/Under | Under 26.5 | 5,366 | 47.3% | 44.8% | 2.5 | 6.28% |  |
| Total Shots Over/Under | Over 27.5 | 5,366 | 46.3% | 49.1% | 2.8 | 5.78% |  |
| Total Shots Over/Under | Under 27.5 | 5,366 | 53.7% | 50.9% | 2.8 | 5.78% |  |
| Total Shots Over/Under | Over 28.5 | 5,366 | 40.2% | 42.7% | 2.6 | 5.41% |  |
| Total Shots Over/Under | Under 28.5 | 5,366 | 59.8% | 57.3% | 2.6 | 5.41% |  |
| Total Shots Over/Under | Over 29.5 | 5,364 | 34.4% | 36.8% | 2.5 | 5.39% |  |
| Total Shots Over/Under | Under 29.5 | 5,364 | 65.6% | 63.2% | 2.5 | 5.39% |  |
| Total Shots Over/Under | Over 30.5 | 5,363 | 29.0% | 31.5% | 2.5 | 5.58% |  |
| Total Shots Over/Under | Under 30.5 | 5,363 | 71.0% | 68.5% | 2.5 | 5.58% |  |
| Total Shots Over/Under | Over 31.5 | 5,362 | 24.1% | 25.8% | 1.7 | 4.81% |  |
| Total Shots Over/Under | Under 31.5 | 5,362 | 75.9% | 74.2% | 1.8 | 4.81% |  |
| Total Shots Over/Under | Over 32.5 | 5,349 | 19.8% | 21.0% | 1.2 | 4.69% |  |
| Total Shots Over/Under | Under 32.5 | 5,349 | 80.2% | 79.0% | 1.2 | 4.69% |  |
| Total Shots Over/Under | Over 33.5 | 5,331 | 16.1% | 17.4% | 1.3 | 4.27% |  |
| Total Shots Over/Under | Under 33.5 | 5,331 | 83.9% | 82.6% | 1.3 | 4.27% |  |
| Home Team Shots | Over 5.5 | 2,043 | 95.3% | 94.9% | 1.0 | 3.13% |  |
| Home Team Shots | Under 5.5 | 2,043 | 4.7% | 5.1% | 1.0 | 3.13% |  |
| Home Team Shots | Over 6.5 | 3,455 | 94.0% | 93.3% | 0.8 | 4.42% |  |
| Home Team Shots | Under 6.5 | 3,455 | 6.0% | 6.7% | 0.8 | 4.42% |  |
| Home Team Shots | Over 7.5 | 4,440 | 91.7% | 91.5% | 0.9 | 5.96% |  |
| Home Team Shots | Under 7.5 | 4,440 | 8.3% | 8.5% | 0.9 | 5.96% |  |
| Home Team Shots | Over 8.5 | 4,978 | 88.4% | 88.4% | 0.7 | 7.49% |  |
| Home Team Shots | Under 8.5 | 4,978 | 11.6% | 11.6% | 0.7 | 7.49% |  |
| Home Team Shots | Over 9.5 | 5,240 | 84.0% | 83.6% | 1.2 | 9.21% |  |
| Home Team Shots | Under 9.5 | 5,240 | 16.0% | 16.4% | 1.2 | 9.21% |  |
| Home Team Shots | Over 10.5 | 5,336 | 78.5% | 78.1% | 1.2 | 10.91% |  |
| Home Team Shots | Under 10.5 | 5,336 | 21.5% | 21.9% | 1.2 | 10.91% |  |
| Home Team Shots | Over 11.5 | 5,360 | 72.1% | 71.8% | 1.3 | 12.54% |  |
| Home Team Shots | Under 11.5 | 5,360 | 27.9% | 28.2% | 1.3 | 12.54% |  |
| Home Team Shots | Over 12.5 | 5,364 | 65.0% | 65.0% | 1.3 | 13.19% |  |
| Home Team Shots | Under 12.5 | 5,364 | 35.0% | 35.0% | 1.3 | 13.19% |  |
| Home Team Shots | Over 13.5 | 5,366 | 57.7% | 57.8% | 1.0 | 13.44% |  |
| Home Team Shots | Under 13.5 | 5,366 | 42.3% | 42.2% | 1.0 | 13.44% |  |
| Home Team Shots | Over 14.5 | 5,365 | 50.3% | 50.8% | 1.4 | 13.60% |  |
| Home Team Shots | Under 14.5 | 5,365 | 49.7% | 49.2% | 1.4 | 13.60% |  |
| Home Team Shots | Over 15.5 | 5,365 | 43.0% | 43.7% | 1.4 | 13.29% |  |
| Home Team Shots | Under 15.5 | 5,365 | 57.0% | 56.3% | 1.4 | 13.29% |  |
| Home Team Shots | Over 16.5 | 5,365 | 36.2% | 37.2% | 1.4 | 13.30% |  |
| Home Team Shots | Under 16.5 | 5,365 | 63.8% | 62.8% | 1.4 | 13.30% |  |
| Home Team Shots | Over 17.5 | 5,363 | 30.0% | 31.1% | 1.7 | 13.42% |  |
| Home Team Shots | Under 17.5 | 5,363 | 70.0% | 68.9% | 1.7 | 13.42% |  |
| Home Team Shots | Over 18.5 | 5,346 | 24.5% | 25.7% | 1.5 | 12.16% |  |
| Home Team Shots | Under 18.5 | 5,346 | 75.5% | 74.3% | 1.5 | 12.16% |  |
| Home Team Shots | Over 19.5 | 5,318 | 19.7% | 21.0% | 1.5 | 10.96% |  |
| Home Team Shots | Under 19.5 | 5,318 | 80.3% | 79.0% | 1.6 | 10.96% |  |
| Home Team Shots | Over 20.5 | 5,230 | 15.8% | 17.0% | 1.7 | 10.17% |  |
| Home Team Shots | Under 20.5 | 5,230 | 84.2% | 83.0% | 1.7 | 10.17% |  |
| Away Team Shots | Over 5.5 | 4,438 | 91.4% | 91.5% | 0.2 | 4.68% |  |
| Away Team Shots | Under 5.5 | 4,438 | 8.6% | 8.5% | 0.2 | 4.68% |  |
| Away Team Shots | Over 6.5 | 5,041 | 87.6% | 88.4% | 1.0 | 5.65% |  |
| Away Team Shots | Under 6.5 | 5,041 | 12.4% | 11.6% | 1.0 | 5.65% |  |
| Away Team Shots | Over 7.5 | 5,254 | 82.2% | 83.4% | 2.1 | 6.56% |  |
| Away Team Shots | Under 7.5 | 5,254 | 17.8% | 16.6% | 2.1 | 6.56% |  |
| Away Team Shots | Over 8.5 | 5,334 | 75.7% | 77.5% | 2.1 | 8.75% |  |
| Away Team Shots | Under 8.5 | 5,334 | 24.3% | 22.5% | 2.1 | 8.75% |  |
| Away Team Shots | Over 9.5 | 5,361 | 68.3% | 69.7% | 2.2 | 9.66% |  |
| Away Team Shots | Under 9.5 | 5,361 | 31.7% | 30.3% | 2.2 | 9.66% |  |
| Away Team Shots | Over 10.5 | 5,364 | 60.4% | 62.0% | 1.6 | 10.79% |  |
| Away Team Shots | Under 10.5 | 5,364 | 39.6% | 38.0% | 1.6 | 10.79% |  |
| Away Team Shots | Over 11.5 | 5,366 | 52.4% | 53.6% | 1.5 | 11.54% |  |
| Away Team Shots | Under 11.5 | 5,366 | 47.6% | 46.4% | 1.5 | 11.54% |  |
| Away Team Shots | Over 12.5 | 5,366 | 44.5% | 45.5% | 1.1 | 12.25% |  |
| Away Team Shots | Under 12.5 | 5,366 | 55.5% | 54.5% | 1.1 | 12.25% |  |
| Away Team Shots | Over 13.5 | 5,366 | 37.2% | 37.7% | 0.7 | 12.42% |  |
| Away Team Shots | Under 13.5 | 5,366 | 62.8% | 62.3% | 0.7 | 12.42% |  |
| Away Team Shots | Over 14.5 | 5,364 | 30.5% | 31.2% | 1.5 | 11.50% |  |
| Away Team Shots | Under 14.5 | 5,364 | 69.5% | 68.8% | 1.5 | 11.50% |  |
| Away Team Shots | Over 15.5 | 5,354 | 24.6% | 25.5% | 1.2 | 11.24% |  |
| Away Team Shots | Under 15.5 | 5,354 | 75.4% | 74.5% | 1.2 | 11.24% |  |
| Away Team Shots | Over 16.5 | 5,321 | 19.5% | 20.6% | 1.1 | 10.33% |  |
| Away Team Shots | Under 16.5 | 5,321 | 80.5% | 79.4% | 1.2 | 10.33% |  |
| Away Team Shots | Over 17.5 | 5,223 | 15.5% | 16.8% | 1.3 | 8.84% |  |
| Away Team Shots | Under 17.5 | 5,223 | 84.5% | 83.2% | 1.3 | 8.84% |  |
| Away Team Shots | Over 18.5 | 4,999 | 12.3% | 13.4% | 1.1 | 7.30% |  |
| Away Team Shots | Under 18.5 | 4,999 | 87.7% | 86.6% | 1.1 | 7.30% |  |
| Away Team Shots | Over 19.5 | 4,638 | 9.9% | 10.7% | 0.8 | 6.03% |  |
| Away Team Shots | Under 19.5 | 4,638 | 90.1% | 89.3% | 0.8 | 6.03% |  |
| Away Team Shots | Over 20.5 | 4,120 | 8.1% | 8.7% | 0.6 | 5.37% |  |
| Away Team Shots | Under 20.5 | 4,120 | 91.9% | 91.3% | 0.6 | 5.37% |  |
| Total Shots on Target | Over 4.5 | 5,310 | 93.2% | 93.3% | 0.5 | 1.71% |  |
| Total Shots on Target | Under 4.5 | 5,310 | 6.8% | 6.7% | 0.5 | 1.71% |  |
| Total Shots on Target | Over 5.5 | 5,366 | 86.8% | 87.6% | 0.8 | 2.68% |  |
| Total Shots on Target | Under 5.5 | 5,366 | 13.2% | 12.4% | 0.9 | 2.68% |  |
| Total Shots on Target | Over 6.5 | 5,366 | 77.7% | 78.9% | 1.4 | 3.27% |  |
| Total Shots on Target | Under 6.5 | 5,366 | 22.3% | 21.1% | 1.4 | 3.27% |  |
| Total Shots on Target | Over 7.5 | 5,366 | 66.5% | 68.2% | 1.9 | 4.01% |  |
| Total Shots on Target | Under 7.5 | 5,366 | 33.5% | 31.8% | 1.9 | 4.01% |  |
| Total Shots on Target | Over 8.5 | 5,366 | 54.2% | 55.6% | 1.8 | 4.43% |  |
| Total Shots on Target | Under 8.5 | 5,366 | 45.8% | 44.4% | 1.8 | 4.43% |  |
| Total Shots on Target | Over 9.5 | 5,366 | 42.1% | 43.9% | 2.1 | 4.19% |  |
| Total Shots on Target | Under 9.5 | 5,366 | 57.9% | 56.1% | 2.1 | 4.19% |  |
| Total Shots on Target | Over 10.5 | 5,366 | 31.2% | 32.9% | 1.8 | 3.24% |  |
| Total Shots on Target | Under 10.5 | 5,366 | 68.8% | 67.1% | 1.7 | 3.24% |  |
| Total Shots on Target | Over 11.5 | 5,366 | 22.0% | 23.4% | 1.4 | 3.46% |  |
| Total Shots on Target | Under 11.5 | 5,366 | 78.0% | 76.6% | 1.4 | 3.46% |  |
| Total Shots on Target | Over 12.5 | 5,366 | 14.8% | 15.6% | 1.0 | 3.55% |  |
| Total Shots on Target | Under 12.5 | 5,366 | 85.2% | 84.4% | 1.0 | 3.55% |  |
| Total Shots on Target | Over 13.5 | 5,340 | 9.6% | 10.3% | 1.1 | 3.23% |  |
| Total Shots on Target | Under 13.5 | 5,340 | 90.4% | 89.7% | 1.1 | 3.23% |  |
| Home Team Shots on Target | Over 1.5 | 4,932 | 93.4% | 93.4% | 0.8 | 3.00% |  |
| Home Team Shots on Target | Under 1.5 | 4,932 | 6.6% | 6.6% | 0.8 | 3.00% |  |
| Home Team Shots on Target | Over 2.5 | 5,355 | 83.9% | 83.7% | 1.3 | 6.23% |  |
| Home Team Shots on Target | Under 2.5 | 5,355 | 16.1% | 16.3% | 1.3 | 6.23% |  |
| Home Team Shots on Target | Over 3.5 | 5,366 | 69.7% | 70.2% | 1.6 | 8.38% |  |
| Home Team Shots on Target | Under 3.5 | 5,366 | 30.3% | 29.8% | 1.6 | 8.38% |  |
| Home Team Shots on Target | Over 4.5 | 5,366 | 53.6% | 55.1% | 2.7 | 9.74% |  |
| Home Team Shots on Target | Under 4.5 | 5,366 | 46.4% | 44.9% | 2.7 | 9.74% |  |
| Home Team Shots on Target | Over 5.5 | 5,366 | 38.3% | 39.8% | 2.7 | 9.68% |  |
| Home Team Shots on Target | Under 5.5 | 5,366 | 61.7% | 60.2% | 2.7 | 9.68% |  |
| Home Team Shots on Target | Over 6.5 | 5,365 | 25.5% | 26.5% | 1.7 | 8.74% |  |
| Home Team Shots on Target | Under 6.5 | 5,365 | 74.5% | 73.5% | 1.7 | 8.74% |  |
| Home Team Shots on Target | Over 7.5 | 5,329 | 16.0% | 16.6% | 1.7 | 7.94% |  |
| Home Team Shots on Target | Under 7.5 | 5,329 | 84.0% | 83.4% | 1.7 | 7.94% |  |
| Home Team Shots on Target | Over 8.5 | 5,129 | 9.7% | 10.2% | 1.0 | 6.07% |  |
| Home Team Shots on Target | Under 8.5 | 5,129 | 90.3% | 89.8% | 1.0 | 6.07% |  |
| Away Team Shots on Target | Over 1.5 | 5,298 | 87.9% | 87.9% | 0.5 | 3.60% |  |
| Away Team Shots on Target | Under 1.5 | 5,298 | 12.1% | 12.1% | 0.5 | 3.60% |  |
| Away Team Shots on Target | Over 2.5 | 5,366 | 73.1% | 73.6% | 1.3 | 5.19% |  |
| Away Team Shots on Target | Under 2.5 | 5,366 | 26.9% | 26.4% | 1.3 | 5.19% |  |
| Away Team Shots on Target | Over 3.5 | 5,366 | 55.4% | 56.3% | 1.5 | 6.26% |  |
| Away Team Shots on Target | Under 3.5 | 5,366 | 44.6% | 43.7% | 1.5 | 6.26% |  |
| Away Team Shots on Target | Over 4.5 | 5,366 | 38.4% | 39.0% | 1.2 | 7.57% |  |
| Away Team Shots on Target | Under 4.5 | 5,366 | 61.6% | 61.0% | 1.3 | 7.57% |  |
| Away Team Shots on Target | Over 5.5 | 5,364 | 24.6% | 25.1% | 1.1 | 8.18% |  |
| Away Team Shots on Target | Under 5.5 | 5,364 | 75.4% | 74.9% | 1.1 | 8.18% |  |
| Away Team Shots on Target | Over 6.5 | 5,318 | 14.8% | 16.2% | 1.3 | 7.37% |  |
| Away Team Shots on Target | Under 6.5 | 5,318 | 85.2% | 83.8% | 1.3 | 7.37% |  |
| Away Team Shots on Target | Over 7.5 | 4,951 | 8.8% | 10.0% | 1.2 | 6.34% |  |
| Away Team Shots on Target | Under 7.5 | 4,951 | 91.2% | 90.0% | 1.2 | 6.34% |  |
| Away Team Shots on Target | Over 8.5 | 3,717 | 5.8% | 6.8% | 1.6 | 4.41% |  |
| Away Team Shots on Target | Under 8.5 | 3,717 | 94.2% | 93.2% | 1.6 | 4.41% |  |
| Player Shots | Player: 1 or more | 73,194 | 59.6% | 58.8% | 1.1 | 17.54% |  |
| Player Shots | Player: 2 or more | 73,025 | 30.2% | 31.0% | 1.2 | 23.08% |  |
| Player Shots | Player: 3 or more | 58,042 | 17.9% | 18.9% | 1.0 | 18.34% |  |
| Player Shots | Player: 4 or more | 35,588 | 13.2% | 14.1% | 0.8 | 10.91% |  |
| Player Shots on Target | Player: 1 or more | 73,266 | 28.9% | 28.6% | 1.4 | 15.85% |  |
| Player Shots on Target | Player: 2 or more | 46,572 | 11.3% | 11.8% | 0.7 | 9.94% |  |
| Player Shots on Target | Player: 3 or more | 19,455 | 6.3% | 6.5% | 0.5 | 3.74% |  |
| Player Shots on Target in 1st Half | Player: 1 or more | 30,312 | 16.6% | 17.2% | 1.4 | 11.04% |  |
| Player Shots on Target in 2nd Half | Player: 1 or more | 30,203 | 14.9% | 16.1% | 1.4 | 9.31% |  |
| Player Shots on Target Each Half | Player: 1 or more | 13,048 | 7.8% | 9.5% | 1.7 | 4.35% |  |

### Penalties and own goals

| Market | Pick | Matches | Stated | Won | Apart in groups | Better than the average | |
|---|---|---|---|---|---|---|---|
| Own Goal | Yes | 6,780 | 8.3% | 8.9% | 1.1 | -0.05% |  |
| Own Goal | No | 6,780 | 91.7% | 91.1% | 1.1 | -0.05% |  |
| Penalty Awarded | Yes | 6,768 | 25.5% | 25.1% | 1.8 | 1.58% |  |
| Penalty Awarded | No | 6,768 | 74.5% | 74.9% | 1.8 | 1.58% |  |
| Penalty Scored | Yes | 6,768 | 20.6% | 20.1% | 1.6 | 1.30% |  |
| Penalty Scored | No | 6,768 | 79.4% | 79.9% | 1.6 | 1.30% |  |

### Players

| Market | Pick | Matches | Stated | Won | Apart in groups | Better than the average | |
|---|---|---|---|---|---|---|---|
| Anytime Goalscorer | Player (starter) | 68,619 | 11.3% | 11.4% | 1.2 | 9.24% |  |
| First Goalscorer | Player (starter) | 46,938 | 5.9% | 6.0% | 0.5 | 3.19% |  |
| Last Goalscorer | Player (starter) | 39,923 | 5.0% | 4.9% | 0.5 | 2.48% |  |
| Player to Score in 1st Half | Player (starter) | 54,702 | 7.2% | 7.2% | 0.6 | 4.64% |  |
| Player to Score in 2nd Half | Player (starter) | 53,907 | 7.0% | 7.1% | 0.8 | 4.81% |  |
| Player to Score in Both Halves | Player (starter) | 5,637 | 3.4% | 4.0% | 0.7 | 1.13% |  |
| Player to Score in First 10 Minutes | Player (starter) | 11,329 | 2.9% | 3.3% | 0.7 | 0.26% |  |
| Player to Score or Assist | Player (starter) | 73,281 | 17.4% | 17.7% | 1.5 | 9.65% |  |
| Player to Score and Assist | Player (starter) | 15,382 | 3.7% | 4.4% | 0.8 | 1.06% |  |
| Player Assists | Player: 1 or more | 72,602 | 8.1% | 8.3% | 0.3 | 2.84% |  |
| Player to Score a Header | Player (starter) | 11,168 | 3.9% | 3.7% | 0.5 | 1.27% |  |
| Player to Score with Right Foot | Player (starter) | 23,771 | 7.5% | 8.3% | 1.2 | 6.60% |  |
| Player to Score with Left Foot | Player (starter) | 18,258 | 5.4% | 6.5% | 1.1 | 4.81% |  |
| Player Fouls | Player: 1 or more | 73,266 | 61.9% | 61.1% | 0.8 | 4.64% |  |
| Player Fouls | Player: 2 or more | 73,266 | 27.2% | 27.0% | 0.3 | 5.35% |  |
| Player Fouls | Player: 3 or more | 71,381 | 9.8% | 9.7% | 0.3 | 3.71% |  |
| Player Offsides | Player: 1 or more | 67,004 | 11.8% | 11.4% | 0.6 | 11.52% |  |
| Player Offsides | Player: 2 or more | 15,936 | 7.0% | 7.2% | 0.6 | 3.83% |  |
| Player Saves | Player: 1 or more | 8,839 | 92.9% | 92.5% | 0.5 | 1.26% |  |
| Player Saves | Player: 2 or more | 8,870 | 76.2% | 76.8% | 1.0 | 3.38% |  |
| Player Saves | Player: 3 or more | 8,870 | 54.9% | 56.2% | 1.5 | 4.12% |  |
| Player Saves | Player: 4 or more | 8,870 | 35.1% | 37.3% | 2.1 | 4.44% |  |
| Player Saves | Player: 5 or more | 8,869 | 20.4% | 22.4% | 2.1 | 4.31% |  |
| Player Saves | Player: 6 or more | 8,756 | 11.0% | 12.4% | 1.7 | 3.75% |  |
