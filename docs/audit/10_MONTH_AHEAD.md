# 10 - Football goals picks up to a month ahead, and picks that pay something

Data: real results from ESPN's public scoreboard (41,399 matches of 44 competitions, January 1 2024 to December 22 2026),
loaded by `scripts/month_ahead_replay.py` into a database file of its own. The app's data was not used. Everything below was
measured, nothing assumed. Past results don't guarantee future ones.

## Question

The Accumulator Builder looked five days ahead and put the most likely selection of each match first. That is nearly always
Under 5.5 or Over 0.5 goals, which pay about 1.03 or are not offered at all. Can it look a month ahead, and which picks are
both likely and worth something?

## Method

On every third day from March 1 2025 to November 22 2026 (211 days) the goals screener's own code
(`leagues.goals.screen_league`) estimated each match of the next 30 days from the results known on that day: 1,911,920
estimates for 25,304 matches. Half-time scores come from the minutes of the goals. Then the Builder's rules
(`accumulator.worth`, `accumulator.spread`) made the lists and slips of each day.

## Made a month ahead, the estimates are as good

Won minus stated, in percentage points, by how many days ahead the estimate was made:

| Market | 0-1.5 | 1.5-5 | 5-14 | 14-21 | 21-30 |
|---|---|---|---|---|---|
| Over 0.5 | +0.4 | +0.4 | +0.4 | +0.4 | +0.4 |
| Over 1.5 | +0.1 | +0.4 | +0.5 | +0.7 | +0.6 |
| Over 2.5 | 0.0 | +0.3 | +0.4 | +0.6 | +0.6 |
| Under 3.5 | 0.0 | -0.3 | -0.4 | -0.6 | -0.6 |
| Under 4.5 | -0.7 | -0.6 | -0.7 | -0.9 | -0.9 |
| Under 5.5 | -0.4 | -0.3 | -0.3 | -0.4 | -0.5 |
| Both teams to score | -0.1 | 0.0 | 0.0 | +0.2 | +0.2 |
| First-half over 0.5 | +0.8 | +1.0 | +1.1 | +1.3 | +1.3 |

An estimate is mostly the competition's own rate, which hardly moves in a month. Match winners are not offered so early: they
depend on form and are still predicted about 36 hours before kick-off. With hardly any half-time scores stored, as in the
app today, first-half over 0.5 wins 3 to 4 points more often than stated.

## What the slips look like

Matches of the next 30 days, the slider where each choice puts it, one leg per match, leagues in turn ("Fill my slip"):

| Smallest odds | Lowest chance | Legs | Stated | Won | Fair odds | Mostly |
|---|---|---|---|---|---|---|
| Any | 70% | 3 | 95% | 90% | 1.05 | Under 5.5 (97%) |
| Any | 70% | 5 | 90% | 85% | 1.11 | Under 5.5 (94%) |
| Any | 70% | 10 | 76% | 64% | 1.30 | Under 5.5 (86%) |
| 1.10 | 70% | 3 | 76% | 70% | 1.32 | Over 0.5, Under 4.5, Under 5.5 |
| 1.10 | 70% | 5 | 62% | 57% | 1.60 | Over 0.5, Under 4.5, Under 5.5 |
| 1.10 | 70% | 10 | 37% | 31% | 2.67 | Over 0.5, Under 4.5, Under 5.5 |
| 1.25 | 70% | 3 | 51% | 46% | 1.94 | Over 1.5, Under 3.5, Under 4.5 |
| 1.25 | 70% | 5 | 33% | 33% | 3.03 | Over 1.5, Under 3.5, Under 4.5 |
| 1.25 | 70% | 10 | 10% | 13% | 9.36 | Over 1.5, Under 3.5, Under 4.5 |
| 1.40 | 60% | 3 | 37% | 45% | 2.72 | Over 1.5, Under 3.5, first-half over 0.5 |
| 1.40 | 60% | 5 | 19% | 27% | 5.32 | Over 1.5, Under 3.5, first-half over 0.5 |
| 1.40 | 60% | 10 | 3% | 6% | 28.70 | Over 1.5, Under 3.5, first-half over 0.5 |
| 1.60 | 50% | 3 | 24% | 22% | 4.09 | Under 3.5, both teams to score, Over 2.5 |
| 1.60 | 50% | 5 | 9% | 4% | 10.54 | Under 3.5, both teams to score, Over 2.5 |
| 1.60 | 50% | 10 | 1% | 0% | 116.52 | Over 2.5, Under 3.5, both teams to score |

The windows overlap, so the same match is in the slips of several days and these rates swing by several points: nothing here
shows that a slip at 1.40 wins more often than it says. The picks themselves, each counted once (from the slips of ten), are
the steadier measure, and the one the Builder shows beside "Fill my slip":

| Smallest odds | Different picks | Stated | Won |
|---|---|---|---|
| Any | 1,263 | 97% | 96% |
| 1.10 | 1,225 | 90% | 89% |
| 1.25 | 997 | 80% | 78% |
| 1.40 | 1,093 | 71% | 73% |
| 1.60 | 1,011 | 62% | 61% |

Being a little too sure matters most for the shortest odds: at 1.03 a pick has to win 97 times in 100 just to break even.

## Decisions

* The Builder reaches 30 days ahead for football goals markets and starts there; the shorter windows stay.
* It starts with picks worth 1.25 or more. "Any" brings back every selection.
* A pick is worth its stored bookmaker price, or 1 divided by its chance where there is none. For football goals the lower of
  the two counts. Going by the price alone would put the picks first where the bookmaker disagrees most: on the matches of the
  month from December 23 2026, all of the first ten at 1.60 or more were such picks (for example Under 3.5 at 74% and 1.61),
  and `nba_edge/leagues/goals.py` records that the bookmaker is usually right then.
* "Fill my slip" takes the leagues in turn. Otherwise ten legs can all be the same market in the same league.
* Unchanged: the estimates and models, the 36-hour horizon of saved predictions, saved accumulators, the phone messages, Risky
  Picks and the AI System Operator's selection rules. (Since December 24 the operator starts at 1.25 as well when a number of
  picks is asked for, see `docs/CLOUD_DEPLOYMENT.md`.)

## The other pages with a month of matches

Every page was compared on two copies of the same real database, one with the near days only (89 coming matches) and one with
the whole month (732). The coming matches had the same estimates in both, and a data run saved the same predictions. Price
Check lists some more matches, because its seven days are now complete.

One old weakness showed: `leagues.goals.screen_league` sorts by kick-off without a fixed order for matches that start together.
The estimates of about 4% of the past matches move a little (2.6 points at most) whenever matches are added, as every data run
does; the Top 10's 90-day record went from 556 to 557 of 695. The phone messages had the same picks in both, but matches with
exactly the same chance can trade places. With a fixed order nothing moves. It is left as it is, because this work does not
change any prediction code.

## Not known

SportyBet's own odds, how early it opens a match, and which lines it offers. The fair odds say what a pick is good for, not
what SportyBet pays. Bookmakers usually pay a little less.
