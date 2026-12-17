# 07 · Lineup and injury validation (part 3)

Question: does adjusting NBA predictions for player absences make them more accurate? Measured with Brier score
and log loss (lower is better), paired bootstrap 95% intervals, on games the model never trained on, in date order.
A result counts as "better" only when both intervals sit below zero. Run by `.github/workflows/lineup-validation.yml`
(read-only copies of the data store; nothing written back). Data as of 17 Dec 2026.

## Historical tests: the same model, lineup inputs worked out different ways

| Season (model) | Games | No absences | Official report, out only | Report, out + questionable/doubtful | Previous game | Who actually played |
|---|---|---|---|---|---|---|
| 2025-26 (v005, held out) | 1,193 | 0.2036 | **0.1996** | 0.2002 | 0.2009 | 0.1988 |
| 2026-27 (v004, live model) | 349 | 0.2188 | 0.2168 | 0.2170 | 0.2163 | 0.2163 |

(Brier score. The deployed model v004 was fitted on 2025-26 as well, so that season is tested with the research
model v005, trained on 2014-15 to 2023-24.)

* **2025-26: using the official pre-tipoff report (players listed Out) beats ignoring absences.** Brier −0.0040
  (95% −0.0069 to −0.0011), log loss −0.0106 (95% −0.0176 to −0.0039). Accuracy is unchanged (69.7% vs 69.6%):
  the gain is in how well the chances are sized, not in picking more winners.
* 2026-27 (349 games): the same direction (Brier −0.0020) but the interval spans zero. Too few games so far.
* Treating questionable and doubtful players as out does not help (2025-26: +0.0007, interval spans zero). The app
  already counts them as playing in the headline and shows the "they sit" chance as a scenario; that stays.
* The report is no clearly better than simply using the previous game's lineup (2025-26: −0.0013, spans zero).
* Knowing exactly who played (hindsight) is not clearly better than the pre-tipoff report: little is lost by
  predicting before lineups are confirmed.

## Live record (saved predictions, Nov 15 to Dec 15 2026)

* Saved lineup-adjusted chance vs the saved no-absence chance, 188 games: no clear difference
  (Brier 0.2444 vs 0.2435, interval spans zero).
* The 90-minute re-check vs the original prediction, 52 games: too few to judge.
* Adding a simple official-report edge on top of the stored chance or Elo (walk-forward, 99 out-of-sample games):
  no gain.

## The "complete vs incomplete lineup" gap from the part 1 audit

Complete-lineup records won 46% (50 games), incomplete ones 64% (138 games). Elo, which never looks at lineups,
shows the same gap on the same games (50% vs 62%). The model's edge over Elo is the same in both groups (difference
+0.005, 95% −0.021 to +0.031), and re-weighting the incomplete games to the same hours-before-tipoff leaves the
gap in place. So the gap comes from which games fell in each group (complete records only exist from late November,
with more road wins), not from how lineups are handled. This corrects the part 1 note that it was mostly timing.

## What this means for the app

* The existing approach (only confirmed "out" players change the headline; questionable and doubtful are
  scenarios) is supported by the held-out test and stays as it is.
* Nothing added in part 3 changes a headline probability. The confirmed-lineup chance is shown as a scenario;
  `NBA_EDGE_CONFIRMED_LINEUP=headline` would use it as the headline, and stays off until the stored prediction
  revisions show it helps.
* Football: line-ups are now collected for validation. A football lineup or congestion adjustment is considered
  only after 200 matches with both line-ups stored, and only if it beats the current model in date order.
