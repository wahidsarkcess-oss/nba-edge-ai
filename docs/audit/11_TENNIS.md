# 11 - Tennis: can match winners be predicted well enough?

Data: every men's (ATP) and women's (WTA) singles match on ESPN's free scoreboard from January 1 2019 to December 23 2026:
62,957 matches, 60,761 of them played to the end. The app's data was not used. The feed has no tennis odds, so a comparison
with a bookmaker is not possible. Past results don't guarantee future ones.

## Question

The user asked for tennis, a sport with matches almost every day, under one condition: check it on past matches first, and add
it only if it can be predicted well enough. What "well enough" means was written down before any result was looked at.

## Method

* Every player has a rating, and one per surface (hard, clay, grass). The winner takes points from the loser: more for a
  surprise, a clear score or a new player. A rating fades after 30 days without a match. The chance comes from the difference
  of the two ratings, 70% overall and 30% on the surface. The formula is in `nba_edge/leagues/tennis.py`.
* Every day is predicted from the matches of the days before it, never from the same day.
* The settings were chosen on 2019 to 2024. The matches of 2025 and 2026 were the test and were looked at once.
* Only matches the app would show count: both players have at least 10 finished matches in the two years before. Matches that
  ended by retirement and walkovers have no result, because most bookmakers void them.

## The marks, set beforehand

Men and women are judged apart; a tour that misses one mark stays out.

1. In each of the two seasons, at least 250 matches and better than 50/50 and than a simple guess from who won more of their
   matches in the last 12 months. Over both seasons the lead over that guess is clear: its 95% range (tournaments drawn
   at random with replacement, 2,000 times) stays above zero.
2. In matches with a seeded player, better than a guess from the two seeds in each season.
3. Honest chances: picks of 60% or more win as often as stated, within 3 points in each season, and the groups 60-70%, 70-80%
   and 80% or more within 5 points.
4. Useful: on at least 200 days of each season there are three or more picks of 60% or more.

## Result: both tours reach every mark

Log loss measures how good chances are; lower is better, and a coin toss has 0.6931.

| | Men 2025 | Men 2026 | Women 2025 | Women 2026 |
|---|---|---|---|---|
| Matches | 3,083 | 3,074 | 4,373 | 5,011 |
| Log loss | 0.6299 | 0.6261 | 0.6234 | 0.6105 |
| Guess from the last 12 months | 0.6578 | 0.6555 | 0.6634 | 0.6711 |
| With a seeded player | 0.5846 | 0.5891 | 0.5989 | 0.5824 |
| Guess from the seeds | 0.6216 | 0.6290 | 0.6393 | 0.6380 |
| The likelier player won | 63.6% | 64.1% | 65.1% | 65.8% |
| Picks of 60% or more | 1,823 | 1,807 | 2,784 | 3,092 |
| Stated | 71.7% | 71.3% | 71.7% | 71.5% |
| Won | 70.2% | 71.0% | 70.4% | 72.8% |
| Days with three or more of them | 229 | 228 | 285 | 304 |

The lead over the 12-month guess is 0.029 for men (95% range 0.021 to 0.036) and 0.051 for women (0.044 to 0.058).

Both tours and seasons together, 15,541 picks:

| Chance | Picks | Stated | Won |
|---|---|---|---|
| 50 to 60% | 6,035 | 54.9% | 54.7% |
| 60 to 70% | 4,811 | 64.7% | 63.9% |
| 70 to 80% | 3,021 | 74.4% | 75.1% |
| 80% or more | 1,674 | 86.0% | 85.5% |
| 60% or more | 9,506 | 71.6% | 71.3% |

Single weeks swing by much more. In the week of the French Open 2026 that was replayed below the picks won 64% and had stated
71%, with the same chances as in the test.

## The daily run on two past weeks

The app's own daily run was played through May 22 to 30 2026 (French Open and the first grass tournaments) and October 19 to
23 2026 with ESPN's real answers, eight runs a day. Results after each moment, and players who were not known yet, were blanked
out. Every match the test would have shown got its prediction before it began (258 and 147), with the same chance to within
rounding. All 323 finished matches were settled as they ended, and those given up or not played were left without a result.

## What is known about the feed

* One answer holds the whole draw of every tournament of the day, so one question for every third day finds them all.
* The players of a match are known once the round before is over, its start time usually on the evening before. Until then ESPN
  gives a day only; such a match is predicted from 12 hours before that day and marked "Start time not out yet".
* Some matches are listed under two numbers. They count once.
* Qualifying matches are in it, doubles are left out, and team events (United Cup, Davis Cup) are missing.
* A final with a set missing has no usable score and stays open.
* The surface is not in the feed. The app takes it from the city and the month; a city it does not know counts as hard.

## Decisions

* Both tours are in. The ratings start from `nba_edge/leagues/tennis_start.csv` (the state after December 23 2026), and the
  app adds every later match by itself. `scripts/tennis_ratings.py` downloads the matches, repeats the test and writes the file.
* One market only, the winner of the match. Sets and games were not tested, so they are not offered.
* A player who gives up makes the pick void in the app, as with most bookmakers. SportyBet's own rule for this was not found
  in public, so every place that shows such a pick says that SportyBet's settlement decides.
* The AI System Operator does not build lists with tennis. It says where the picks are and how they have done.
* Unchanged: every model, prediction and record of the other sports, and the operator's selection rules.

## Not known

* Whether the picks beat a bookmaker's odds. A bookmaker knows about injuries, tiredness and form on the day; the ratings don't.
  The fair odds say from which price on a pick is worth taking, if its chance is right.
* How early ESPN names the players and start times when a new season begins, and how its live tennis scores look during a
  match. No tournament was being played while this was built (December 2026); the first ones start on January 3 2027.
* How SportyBet writes the players' names and this bet.
