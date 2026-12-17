# 08 Market intelligence layer (upgrade part 4)

Research only. NBA EDGE AI never places bets. The new layer (`nba_edge/market_intel/`, page **Market Value Board**)
labels selections; nothing else in the app reads those labels (no alerts, picks, ledger rows or accumulator legs).

## What it does

| Area | What was added |
|---|---|
| Odds intelligence | NBA moneyline, spread, total (8 free books, Pinnacle where stored); NBA team totals (model fair odds only, no free price); football 1X2 and over/under goals (ESPN's bookmaker), double chance and draw no bet (fair price derived from the 1X2), both teams to score and Asian handicap (model fair odds only, no free price). Player markets: no free price source, not added. |
| Implied probability | Raw implied (1/odds) and fair probability with the margin removed (proportional; power and additive available) only when the full market is present. |
| Value detection | Model probability, market fair probability, model fair odds, best available price, edge, settlement-correct EV (pushes, half wins and losses on quarter lines, draw no bet refunds), EV at the cautious end of the model's uncertainty. |
| Movement | Per bookmaker: feed opening price (ESPN `open` and the NBA feed's `opening_odds`), earliest captured, current, line moves, fair-probability change; bookmaker disagreement at the most common line. Football: a new `football_odds_history` table now records ESPN's opening price and every change of the current price (switch: `NBA_EDGE_FOOTBALL_ODDS_HISTORY=0`). |
| Quality control | A selection is never labelled value when: no price; price older than 60 min; uncertain mapping or line pairing; no model probability; calibration not shown (fewer than 100 settled rows or ECE above 5 points); the model has not out-predicted the market's own fair prices (log loss, at least 100 settled games); the price is more than 10% above the market's fair price; or EV is not positive at the cautious end of the uncertainty (largest of 2 points, the market's ECE, half the ensemble spread). |
| Reporting | Board columns: model %, market fair %, edge, EV, EV cautious, model fair odds, price time and age, source, calibration, reliability warning; a market availability table. |
| Evaluation | `nba_edge/market_intel/backtest.py`, `scripts/market_intel_backtest.py`. |

All thresholds were set before the backtest was run. The only rule added after looking at results is the
"out-predicts the market" gate; it can only withhold a label, never add one, and is switchable
(`NBA_EDGE_MI_REQUIRE_MARKET_EVIDENCE=0`).

## Backtest (data store copy of 17 Dec 2026, games 15 Nov to 16 Dec 2026)

Only prices stored before each game that the prediction could have used. No odds were invented or back-filled.
Calibration and the live probability adjustment are re-fitted walk-forward (only games settled before each date).
1 unit flat stakes, one bet per game and market, 95% bootstrap ranges (2,000 resamples).

Coverage: 198 settled NBA games (145 with decision-time moneyline and spread prices, 112 with totals; 104 priced
selections with a Pinnacle close), 419 settled football games (412 with a decision-time 1X2 price), 217 goals flags.

Model against the market on identical games (lower is better):

| | Games | Brier model | Brier market | Log loss model | Log loss market |
|---|---|---|---|---|---|
| NBA moneyline | 145 | 0.236 | 0.231 | 0.665 | 0.652 |
| Football 1X2 | 412 | 0.630 | 0.616 | 1.049 | 1.026 |

The football gap is outside noise (log loss difference 95% range +0.003 to +0.041); the NBA gap is not.

Strategies:

| Strategy | Market | Bets | W-L | Units | ROI (95% range) | Mean CLV (n) |
|---|---|---|---|---|---|---|
| Model EV > 0, no checks | NBA moneyline | 120 | 51-69 | +6.7 | +5.5% (-19.6% to +33.2%) | +1.1% (59) |
| | NBA spread | 130 | 57-73 | -20.7 | -15.9% (-31.8% to +0.9%) | +0.1% (33) |
| | NBA total | 94 | 49-45 | -0.4 | -0.4% (-19.3% to +19.5%) | +0.4% (12) |
| | Football 1X2 | 331 | 91-240 | -60.7 | -18.3% (-33.8% to -3.0%) | -0.7% (331) |
| Value label (all checks) | all | 0 | - | - | - | - |
| Value label without the market check | Football 1X2 | 18 | 4-14 | -2.3 | -12.8% (-78.6% to +71.4%) | -0.7% (18) |
| Price beats market fair 2%..10% | NBA moneyline | 8 | 4-4 | +5.1 | too few bets | (2) |
| | NBA spread, total | 1 each | 1-0 each | +0.9 each | too few bets | - |
| Goals screener flags | Football goals | 217 | 109-108 | -15.9 | -7.3% (-20.1% to +5.7%) | -0.6% (204) |

Calibration (settled rows, ECE): NBA moneyline 7.7 (poor), spread 17.3 (poor), total 11.8 (poor); football 1X2
3.5 (ok), goals 4.1 (ok). The market's prices out-predicted the model in every market, so the board currently
labels nothing as value. That is the evidence, not a fault.

## Limits

- No free price for team totals, player markets, double chance, draw no bet, both teams to score or Asian handicap.
- Football has one free bookmaker, so its "market" price is that bookmaker's own; no consensus exists.
- The football close is approximate (the last pre-kickoff refresh); historical football opening prices were not
  stored before this change.
- Pinnacle closes cover a few weeks only; sharp CLV samples are small.
- One month of data. None of the results above is evidence of a profitable strategy.
