# 09 - Accumulator quality control and evaluation (upgrade part 5)

Data: the data store's database copy of Dec 17 2026 03:46 UTC, saved accumulators as stored, settled games from
Nov 15 to Dec 16 2026. Everything below was measured, nothing assumed. No accumulator is ever certain to win, and
past results don't guarantee future ones.

## What changed

* **Leg checks** (`nba_edge/acc_quality.py`), shown on the Accumulator page's Build tab under "Leg checks". Eight
  checks on every leg: fixture, start time, not settled, prediction freshness (48 h), odds freshness (6 h, and a
  warning when no price is stored), market availability (free price feed and mixed SportyBet slip wording),
  calibration and correlation. Each is pass, warning, problem or unknown. The limits can be changed with
  `NBA_EDGE_ACC_PREDICTION_MAX_AGE_HOURS` and `NBA_EDGE_ACC_ODDS_MAX_AGE_HOURS`.
* **Correlation**: every related pair is listed. Same-match football full-time legs: combined through the score
  model as before, with the model's correlation shown. Other same-match pairs (for example an NBA moneyline and
  spread from one game): flagged as a problem, because the app has no joint model for them (the builder already
  allows only one such leg per match). The same team in two matches of one sport (shared team news): flagged as a
  warning, not adjusted.
* **Calibration is per sport and market**: NBA legs are judged only by NBA results, NHL by NHL, college basketball
  by college basketball, football goals legs by the goals screener's football results for that market, football
  1X2 and double chance by the football model's results. Nothing is borrowed across sports. College basketball
  Over/Unders (legs since December 23 2026) are judged by their own past picks, not by the winners' record.
* **Track record tab** (read-only): saved accumulators (legs, leg accuracy, combined chance against results, EV,
  hypothetical return on 1 unit, maximum drawdown), a replay of the builder's defaults on past days, and each
  market's own record (`nba_edge/acc_eval.py`, `nba_edge/market_eval.py`, `scripts/accumulator_evaluation.py`).
* **Record-adjusted combined chance**: each leg pulled towards how often similar legs (same sport and market,
  within 5 points) won before. **Off by default** (`NBA_EDGE_ACC_CALIBRATED_ESTIMATE=on` shows it); see below.

Unchanged: the pool, days window, minimum leg probability, mixed NBA and football selections, one leg per match
outside linked football legs, how combined chances and prices are worked out, saving (manual), storage, void-leg
handling, the mixed SportyBet slip and its blocking rules. The checks never block saving and never change a saved
accumulator. Nothing places a bet or talks to SportyBet.

## Calibration of each probability source (settled before Dec 17)

| Source | Settled | Calibration error | Verdict |
|---|---|---|---|
| NBA winner (live-adjusted) | 198 | 6.2 pts, too sure by 6.2 pts | warning |
| College basketball winner | 763 | 2.0 pts | pass |
| NHL winner | 114 | 5.8 pts | warning |
| NFL winner | 28 | - | too few |
| Football goals markets (each market) | 9,242 | 0.3 to 2.3 pts (first-half over 0.5: 4.3) | pass |
| Football model 1X2 and double chance | 1,257 | 3.5 pts | pass |

Overall calibration hides the top end: goals legs stated at 97-99% won 93.8% (48 legs), and each day's five
strongest over 0.5 goals legs won 83% against 96% stated (53 legs). The strongest legs are the ones accumulators
pick, so the checks also compare each leg with settled legs within 5 points of its stated chance.

## Saved accumulators

12 kept (5 removed by you are left out): 11 settled, 7 won and 4 lost, 1 pending. 107 of 111 settled legs won
(96.4%) against 98.6% stated. Settled accumulators won 64% (95% range 35-85%) against 88% average combined chance.
No settled accumulator has a price on every leg, so no return or drawdown can be worked out. No mixed SportyBet slips
are saved yet.

## Replay of the builder's defaults (Nov 15 - Dec 16)

Each day, one leg per match, strongest first, using only what was known before kick-off (10,751 settled legs).

| Rule | Legs | Days | Won | Combined chance stated | Record-adjusted |
|---|---|---|---|---|---|
| Strongest legs, 70%+ | 2 | 32 | 81% | 93% | 89% |
| Strongest legs, 70%+ | 3 | 33 | 79% | 89% | 83% |
| Strongest legs, 70%+ | 4 | 32 | 69% | 87% | 79% |
| Strongest legs, 70%+ | 5 | 32 | 59% | 83% | 74% |
| One NBA + one football first, 70%+ | 2 | 17 | 59% | 80% | 72% |
| One NBA + one football first, 70%+ | 5 | 17 | 53% | 72% | 61% |
| One NBA + one football first, 80%+ | 2 | 10 | 70% | 85% | 78% |

Legs won about 90% against 96% stated, and the gap compounds with each leg. The record-adjusted chance scored better
(lower Brier) on every strongest-legs row and most mixed rows, but worse on the priced-legs replay at 2 and 3 legs
(18 and 12 days), where legs are weaker (about 79%). With mixed results and few independent days, it stays off.

**Hypothetical return**: the strongest legs (over 0.5 goals, under 5.5 goals) have no free price, so returns exist
only when the replay is limited to priced legs: 2 legs 18 days, -1.3 units (max drawdown 3.0); 3 legs 12 days,
+5.8 units; 4 legs 8 days, -0.7; 5 legs 6 days, +1.9. Mixed priced slips: 2 days or fewer. Far too few to say
anything about profit.

## Same-match football legs: is the score-model link right?

10,969 pairs of full-time legs (both 70%+) from 996 settled matches. Both won 68.9%; multiplied 71.7%; linked 71.8%.
Brier 0.2040 multiplied vs 0.2027 linked, log loss 0.5956 vs 0.5929; the Brier difference's 95% range (resampled
by match) is -0.0017 to -0.0009. The existing link helps a little and stays as it is.

Same-team legs in different matches: no settled data separates team-news effects, so they are flagged only.

## Each market's own record (model alone; market where a free price existed)

| Sport | Market | Games | Accuracy | Calibration | Market beat model? |
|---|---|---|---|---|---|
| NBA | Moneyline | 198 | 60% | poor (7.7 pts) | yes (145 games) |
| NBA | Spread | 145 | 45% | poor (17 pts) | yes (145) |
| NBA | Game total | 112 | 52% | poor (12 pts) | yes (112) |
| NBA | Home / away team total | 198 | 56% / 52% | poor / ok | no free price |
| Football | 1X2 | 419 | 47% | ok (3.5 pts) | yes (1,236 rows) |
| Football | Double chance | 419 | 76% | ok (same scores as 1X2: it regroups it) | no free price |
| Football | Over/under goals (posted line) | 412 | 55% | ok (4.1 pts) | yes (393) |
| Football | Both teams to score | 419 | 54% | poor (7.6 pts) | no free price |
| Football | Asian handicap, home -1 to +1 | 292-419 | 59-86% | poor at every line | no free price |

The market beat the model in every market with a free price. Markets without one are judged against results only;
no profit figure is given for them.

## Risks

* The checks read stored data; a stale refresh shows as a freshness warning, not a guaranteed problem.
* Team matching for the same-team flag uses names as stored; a team spelled two ways is missed.
* Replay samples are small (10-33 days) and days are not independent; read them as direction, not proof.
